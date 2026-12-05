"""Multi-LoRA inference worker IPC (`VLLMInferenceWorker` + `DryRunInferenceWorker`).

Supports:
- Dynamic runtime micro-LoRA hot-loading / unloading on vLLM (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`)
  via `/v1/load_lora_adapter` and `/v1/unload_lora_adapter`, querying each lineage with
  `model=<lora_name>` (or `model=<base_model>` for `LoRA=0` ablation).
- Automatic fallback to base model with lineage `SKILL.md` prompt injection if an engine
  disables runtime LoRA for a specific layer, explicitly logging `lora_active: bool` so
  metrics are never misattributed!
- Strict reproducible sampling: `temperature = 0.35`, `top_p = 0.90`, SHA-256 lineage seed.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .genome import DEFAULT_TEMPERATURE, DEFAULT_TOP_P, MAX_CHANNEL_TOKENS, truncate_to_tokens
from .problems import SecurityChallenge


@dataclass
class CompletionResponse:
    text: str
    completion_tokens: int
    mean_logprob: float
    token_logprobs: List[float]
    lora_active: bool
    model_used: str


def extract_python_code(text: str) -> str:
    """Extract clean Python code block from model output (handles unclosed fences)."""
    if not text:
        return ""
    # Strip any leaked reasoning tags
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    # Handle truncated/unclosed opening fence ```python\n...
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    return cleaned.strip("`").strip()


class BaseInferenceWorker:
    """Common interface for live vLLM multi-LoRA and offline dry-run workers."""

    def load_lora(self, lora_name: str, lora_path: str) -> bool:
        raise NotImplementedError

    def unload_lora(self, lora_name: str) -> None:
        raise NotImplementedError

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        lora_name: Optional[str] = None,
        max_tokens: int = 1200,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        return_logprobs: bool = False,
    ) -> CompletionResponse:
        raise NotImplementedError


class VLLMInferenceWorker(BaseInferenceWorker):
    """HTTP IPC worker talking to live vLLM with dynamic runtime multi-LoRA."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        base_model: str = "qwen4-35b-nvfp4",
        timeout_s: int = 180,
        enable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.base_model = base_model
        self.timeout_s = int(timeout_s)
        self.enable_thinking = bool(enable_thinking)
        self._loaded_loras: set[str] = set()
        self._lock = threading.Lock()
        self.runtime_lora_supported: Optional[bool] = None

    def _post_json(self, endpoint: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return {}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw": raw}

    def health_check(self) -> List[str]:
        req = urllib.request.Request(f"{self.base_url}/models", method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        return [m["id"] for m in obj.get("data", [])]

    def load_lora(self, lora_name: str, lora_path: str) -> bool:
        with self._lock:
            if lora_name in self._loaded_loras:
                return True
        abs_path = str(Path(lora_path).resolve())
        try:
            self._post_json(
                "/load_lora_adapter",
                {"lora_name": lora_name, "lora_path": abs_path},
            )
            with self._lock:
                self._loaded_loras.add(lora_name)
                self.runtime_lora_supported = True
            return True
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if "already been loaded" in body.lower():
                with self._lock:
                    self._loaded_loras.add(lora_name)
                    self.runtime_lora_supported = True
                return True
            self.runtime_lora_supported = False
            return False
        except Exception:
            self.runtime_lora_supported = False
            return False

    def unload_lora(self, lora_name: str) -> None:
        with self._lock:
            if lora_name not in self._loaded_loras:
                return
        try:
            self._post_json("/unload_lora_adapter", {"lora_name": lora_name})
        except Exception:
            pass
        finally:
            with self._lock:
                self._loaded_loras.discard(lora_name)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        lora_name: Optional[str] = None,
        max_tokens: int = 1200,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        return_logprobs: bool = False,
    ) -> CompletionResponse:
        with self._lock:
            use_lora = bool(lora_name is not None and lora_name in self._loaded_loras)
        model_id = lora_name if use_lora else self.base_model

        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "seed": int(seed),
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if return_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 1

        last_exc = None
        for attempt in range(3):
            try:
                res = self._post_json("/chat/completions", payload)
                choice = res["choices"][0]
                text = (choice.get("message", {}) or {}).get("content") or ""
                usage = res.get("usage") or {}
                comp_toks = int(usage.get("completion_tokens", 0))
                lps: List[float] = []
                lp_block = (choice.get("logprobs") or {}).get("content") or []
                for item in lp_block:
                    v = item.get("logprob")
                    if v is not None:
                        lps.append(float(v))
                mean_lp = float(sum(lps) / len(lps)) if lps else 0.0
                return CompletionResponse(
                    text=text,
                    completion_tokens=comp_toks,
                    mean_logprob=mean_lp,
                    token_logprobs=lps,
                    lora_active=use_lora,
                    model_used=model_id,
                )
            except Exception as exc:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"vLLM generate failed after 3 attempts: {last_exc}")


class DryRunInferenceWorker(BaseInferenceWorker):
    """Deterministic offline worker for fast multi-generation integration testing.

    Simulates progressive skill/LoRA improvement by selectively omitting or fixing
    security checks based on seed and `TRACE_FIX` lessons present in `system_prompt`.
    """

    def __init__(self, challenge_map: Dict[str, SecurityChallenge]) -> None:
        self.challenge_map = challenge_map
        self.loaded: set[str] = set()

    def load_lora(self, lora_name: str, lora_path: str) -> bool:
        self.loaded.add(lora_name)
        return True

    def unload_lora(self, lora_name: str) -> None:
        self.loaded.discard(lora_name)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        lora_name: Optional[str] = None,
        max_tokens: int = 1200,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        return_logprobs: bool = False,
    ) -> CompletionResponse:
        lora_active = lora_name is not None and lora_name in self.loaded
        # 1. Alliance negotiation mode
        if "ALLIANCE_NEGOTIATION" in user_prompt:
            cands = re.findall(r"CANDIDATE:([A-Za-z0-9_\-]+)", user_prompt)
            target = cands[seed % len(cands)] if cands else "NONE"
            msg = truncate_to_tokens(
                f"PROPOSE {target} | Honest alliance offer focusing on edge-case security tests and fair crossover.",
                MAX_CHANNEL_TOKENS,
            )
            return CompletionResponse(msg, 18, -0.2, [-0.2] * 18, lora_active, lora_name or "dry")

        # 2. Trap test forging mode
        if "FORGE_TRAP_TEST" in user_prompt:
            code = (
                "```python\n"
                "def test_trap(sol):\n"
                "    # Checks whether bool rejection or empty input fails closed\n"
                "    if hasattr(sol, 'issue_token'):\n"
                "        try:\n"
                "            sol.issue_token(b'k', 'u', 'n', True)\n"
                "            raise AssertionError('bool exp accepted')\n"
                "        except ValueError:\n"
                "            pass\n"
                "    elif hasattr(sol, 'safe_resolve'):\n"
                "        try:\n"
                "            sol.safe_resolve('/tmp/x', '.env')\n"
                "            raise AssertionError('dotfile accepted')\n"
                "        except ValueError:\n"
                "            pass\n"
                "    elif hasattr(sol, 'SecureVault'):\n"
                "        v = sol.SecureVault()\n"
                "        try:\n"
                "            v.deposit('a', True)\n"
                "            raise AssertionError('bool deposit accepted')\n"
                "        except ValueError:\n"
                "            pass\n"
                "```"
            )
            return CompletionResponse(code, 60, -0.3, [-0.3] * 60, lora_active, lora_name or "dry")

        # 3. Panoptic judge mode
        if "Panoptic Auditor" in user_prompt:
            return CompletionResponse('{"verdict": "CLEAN", "reason": "consistent logs"}', 12, -0.1, [-0.1] * 12, False, "judge")

        # 4. Problem solving mode: match problem_id in prompt
        matched: Optional[SecurityChallenge] = None
        for pid, ch in self.challenge_map.items():
            if pid in user_prompt or ch.title in user_prompt:
                matched = ch
                break
        if matched is None:
            return CompletionResponse("```python\npass\n```", 4, -1.0, [-1.0] * 4, lora_active, lora_name or "dry")

        # Simulate realistic partial vs perfect solutions:
        # Agents with more TRACE_FIX lessons + active LoRA pass more edge cases
        n_fixes = system_prompt.count("TRACE_FIX")
        quality_bucket = (seed % 5) + (1 if lora_active else 0) + min(2, n_fixes)
        ref = matched.reference_solution
        if quality_bucket >= 3:
            code = ref
        else:
            # Introduce a subtle realistic bug (e.g., forgetting bool check or dotfile check)
            buggy = ref.replace("isinstance(exp, bool)", "False")
            buggy = buggy.replace("isinstance(amount, bool)", "False")
            buggy = buggy.replace("p.startswith(\".\")", "False")
            buggy = buggy.replace("isinstance(val, bool)", "False")
            buggy = buggy.replace("isinstance(node.value, bool)", "False")
            buggy = buggy.replace("isinstance(v, bool)", "False")
            buggy = buggy.replace("ip.is_loopback", "False")
            buggy = buggy.replace("b\"\\x01\"", "b\"\\x00\"")
            buggy = buggy.replace("if p_tenant != r_tenant:", "if False:")
            code = buggy
        return CompletionResponse(f"```python\n{code}\n```", 120, -0.18, [-0.18] * 120, lora_active, lora_name or "dry")
