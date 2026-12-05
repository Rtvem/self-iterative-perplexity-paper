#!/usr/bin/env python3
"""Diagonal K-FAC Input Activation RMS Collector for Fisher-Whitened TSV-M (Theorem 4.3(a-b)).

Captures per-channel input activation RMS sqrt(E[x_j^2]) over ~64 calibration prompts in a
single forward pass (zero backpropagation) via PyTorch forward pre-hooks on Linear modules,
and exports JSON directly consumed by:

    python -m toolkit.tsvm_lora_merge --adapters <d1> <d2> --output <out> \\
        --activation-rms-json act_rms.json --target-rank r

Also provides `RunningRMSAccumulator` and `compute_activation_rms_np` in pure NumPy + stdlib
so testing and CPU demos require zero GPU or PyTorch installation.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tsvm_lora_merge import merge_peft_adapters, save_numpy_as_safetensors

DEFAULT_LORA_TARGET_SUFFIXES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _format_peft_key(module_name: str, peft_prefix: str = "base_model.") -> str:
    """Format module key with optional PEFT prefix without duplicating it."""
    if not peft_prefix:
        return module_name
    if module_name.startswith(peft_prefix):
        return module_name
    return f"{peft_prefix}{module_name}"


class RunningRMSAccumulator:
    """Memory-free streaming accumulator for per-channel RMS sqrt(E[x^2])."""

    def __init__(self) -> None:
        self._sum_sq: Dict[str, np.ndarray] = {}
        self._counts: Dict[str, int] = {}

    def update(self, module_name: str, activations: np.ndarray) -> None:
        """Accumulate flattened activation rows `(*, d_in)` in float64."""
        arr = np.asarray(activations, dtype=np.float64)
        if arr.size == 0:
            return
        if arr.ndim == 1:
            arr = arr[None, :]
        else:
            arr = arr.reshape(-1, arr.shape[-1])
        d_in = arr.shape[-1]
        batch_sum_sq = np.sum(arr * arr, axis=0)
        if module_name not in self._sum_sq:
            self._sum_sq[module_name] = np.zeros(d_in, dtype=np.float64)
            self._counts[module_name] = 0
        elif self._sum_sq[module_name].shape[0] != d_in:
            raise ValueError(
                f"Channel dim mismatch for {module_name}: expected {self._sum_sq[module_name].shape[0]}, got {d_in}"
            )
        self._sum_sq[module_name] += batch_sum_sq
        self._counts[module_name] += int(arr.shape[0])

    @property
    def modules(self) -> List[str]:
        return sorted(self._sum_sq.keys())

    @property
    def total_samples(self) -> int:
        return sum(self._counts.values())

    def rms_array(self, module_name: str, min_rms: float = 1e-6) -> np.ndarray:
        count = self._counts[module_name]
        if count <= 0:
            return np.full_like(self._sum_sq[module_name], min_rms)
        rms = np.sqrt(self._sum_sq[module_name] / float(count))
        return np.maximum(rms, float(min_rms))

    def rms_dict(
        self,
        peft_prefix: str = "base_model.",
        min_rms: float = 1e-6,
    ) -> Dict[str, List[float]]:
        """Export `{module_key: [rms_0, ..., rms_{d_in-1}]}` ready for JSON serialization."""
        return {
            _format_peft_key(name, peft_prefix): [round(float(v), 8) for v in self.rms_array(name, min_rms)]
            for name in self.modules
        }

    def condition_numbers(self, min_rms: float = 1e-6) -> Dict[str, float]:
        """Compute diagonal activation Fisher condition numbers kappa_X = (max_rms / min_rms)^2."""
        out: Dict[str, float] = {}
        for name in self.modules:
            rms = self.rms_array(name, min_rms=min_rms)
            lo = max(float(np.min(rms)), min_rms)
            hi = float(np.max(rms))
            out[name] = round((hi / lo) ** 2, 2)
        return out

    def save_json(
        self,
        path: str | Path,
        peft_prefix: str = "base_model.",
        min_rms: float = 1e-6,
    ) -> Dict[str, Any]:
        """Write activation RMS map to JSON compatible with `tsvm_lora_merge.py`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.rms_dict(peft_prefix=peft_prefix, min_rms=min_rms)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        kappas = self.condition_numbers(min_rms=min_rms)
        return {
            "output_path": str(out_path),
            "n_modules": len(payload),
            "total_token_rows": self.total_samples,
            "max_kappa_x": max(kappas.values()) if kappas else 1.0,
            "condition_numbers": kappas,
        }


def compute_activation_rms_np(
    activations_by_module: Dict[str, np.ndarray],
    peft_prefix: str = "base_model.",
    min_rms: float = 1e-6,
) -> Dict[str, List[float]]:
    """Compute per-channel activation RMS JSON dict in pure NumPy."""
    acc = RunningRMSAccumulator()
    for name, arr in activations_by_module.items():
        acc.update(name, arr)
    return acc.rms_dict(peft_prefix=peft_prefix, min_rms=min_rms)


def extract_hf_activation_rms(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    target_suffixes: Optional[Sequence[str]] = DEFAULT_LORA_TARGET_SUFFIXES,
    max_length: int = 512,
    peft_prefix: str = "base_model.",
    batch_size: int = 4,
    min_rms: float = 1e-6,
) -> Tuple[Dict[str, List[float]], Dict[str, Any]]:
    """Collect per-channel Linear input RMS from a Hugging Face model in 1 forward pass.

    Zero backpropagation is performed; only forward pre-hooks on matching `torch.nn.Linear`
    layers record channel second moments `E[x^2]`.
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise ImportError(
            "PyTorch is required for extract_hf_activation_rms(). "
            "Use RunningRMSAccumulator / compute_activation_rms_np or `--demo` without PyTorch."
        ) from exc

    acc = RunningRMSAccumulator()
    hooks: List[Any] = []
    suffix_set = set(target_suffixes) if target_suffixes is not None else None

    def _make_hook(mod_name: str):
        def _pre_hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
            if not inputs:
                return
            x = inputs[0]
            if not hasattr(x, "detach"):
                return
            arr = x.detach().to(dtype=torch.float32, device="cpu").numpy()
            acc.update(mod_name, arr)

        return _pre_hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if suffix_set is None or leaf in suffix_set:
                hooks.append(module.register_forward_pre_hook(_make_hook(name)))

    if not hooks:
        raise ValueError("No matching torch.nn.Linear modules found for activation RMS collection.")

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    was_training = getattr(model, "training", False)
    model.eval()
    try:
        prompt_list = list(prompts)
        with torch.inference_mode():
            for i in range(0, len(prompt_list), max(1, batch_size)):
                batch = prompt_list[i : i + max(1, batch_size)]
                enc = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                enc = {k: v.to(device) if hasattr(v, "to") else v for k, v in enc.items()}
                model(**enc)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    rms_map = acc.rms_dict(peft_prefix=peft_prefix, min_rms=min_rms)
    kappas = acc.condition_numbers(min_rms=min_rms)
    meta = {
        "n_modules": len(rms_map),
        "n_prompts": len(prompts),
        "total_token_rows": acc.total_samples,
        "max_kappa_x": max(kappas.values()) if kappas else 1.0,
    }
    return rms_map, meta


def _load_prompts_file(path: str | Path, max_prompts: int = 64) -> List[str]:
    """Load calibration prompts from a plain `.txt` or `.jsonl` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Calibration prompt file not found: {p}")
    prompts: List[str] = []
    if p.suffix.lower() == ".jsonl":
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "prompt" in obj:
                prompts.append(str(obj["prompt"]))
            elif "text" in obj:
                prompts.append(str(obj["text"]))
            elif "messages" in obj and isinstance(obj["messages"], list) and obj["messages"]:
                prompts.append(str(obj["messages"][-1].get("content", "")))
            if len(prompts) >= max_prompts:
                break
    else:
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line:
                prompts.append(line)
            if len(prompts) >= max_prompts:
                break
    if not prompts:
        raise ValueError(f"No non-empty prompts found in {p}")
    return prompts


def run_demo() -> Dict[str, Any]:
    """CPU demo: stream heavy-tailed activations -> act_rms.json -> zero-latency Fisher TSV-M."""
    rng = np.random.default_rng(4141)
    d_in, d_out, r = 64, 64, 8
    modules = (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
    )
    true_std = np.sqrt(np.geomspace(4000.0, 1.0, d_in))

    acc = RunningRMSAccumulator()
    for _ in range(4):
        for mod in modules:
            x_batch = rng.normal(scale=1.0, size=(32, d_in)) * true_std[None, :]
            acc.update(mod, x_batch)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        act_path = root / "act_rms.json"
        stats = acc.save_json(act_path, peft_prefix="base_model.")
        loaded_rms = json.loads(act_path.read_text(encoding="utf-8"))

        for name, mult in [("code_expert", 1.0), ("agent_expert", 3.0)]:
            d = root / name
            d.mkdir(parents=True)
            tensors: Dict[str, np.ndarray] = {}
            for mod in modules:
                tensors[f"base_model.{mod}.lora_B.weight"] = rng.normal(scale=0.04 * mult, size=(d_out, r)).astype(np.float32)
                tensors[f"base_model.{mod}.lora_A.weight"] = rng.normal(scale=0.04, size=(r, d_in)).astype(np.float32)
            save_numpy_as_safetensors(tensors, d / "adapter_model.safetensors")
            (d / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": 16}), encoding="utf-8"
            )

        summary = merge_peft_adapters(
            [root / "code_expert", root / "agent_expert"],
            root / "merged_fisher",
            activation_rms_map=loaded_rms,
            branch_gains=[2.0, 1.0],
            kl_budget_per_layer=0.06,
            target_rank=r,
        )

    report = {
        "n_modules": stats["n_modules"],
        "total_token_rows": stats["total_token_rows"],
        "max_kappa_x": stats["max_kappa_x"],
        "fisher_whitened_used": summary["fisher_whitened_used"],
        "target_rank": summary["target_rank"],
        "mean_kl_cross_euclid_ratio": round(
            float(np.mean([l["kl_cross_euclid_ratio"] for l in summary["layers"]])), 4
        ),
        "max_kl_cross_fisher": float(np.max([l["kl_cross_fisher"] for l in summary["layers"]])),
        "mean_kl_compression_speedup": round(
            float(np.mean([l["kl_compression_speedup"] for l in summary["layers"]])), 2
        ),
    }
    print(json.dumps(report, indent=2))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagonal K-FAC Activation RMS Collector for Fisher-Whitened TSV-M LoRA Merging"
    )
    parser.add_argument("--demo", action="store_true", help="Run CPU end-to-end streaming RMS + Fisher merge demo")
    parser.add_argument("--model", type=str, default=None, help="Hugging Face model id or local path")
    parser.add_argument("--prompts", type=Path, default=None, help="Calibration prompts (.txt or .jsonl)")
    parser.add_argument("--output", type=Path, default=Path("act_rms.json"), help="Output activation RMS JSON path")
    parser.add_argument("--target-suffixes", nargs="+", default=list(DEFAULT_LORA_TARGET_SUFFIXES))
    parser.add_argument("--max-prompts", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--peft-prefix", type=str, default="base_model.")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args(argv)

    if args.demo or not args.model:
        run_demo()
        return 0
    if not args.prompts:
        parser.error("Provide --prompts <prompts.txt|jsonl> when using --model")

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise SystemExit(
            f"Missing PyTorch/Transformers for --model execution ({exc}). "
            "Install `torch` and `transformers`, or run with `--demo`."
        )

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype_map[args.dtype], device_map="auto")
    prompts = _load_prompts_file(args.prompts, max_prompts=args.max_prompts)
    rms_map, meta = extract_hf_activation_rms(
        mdl,
        tok,
        prompts,
        target_suffixes=args.target_suffixes,
        max_length=args.max_length,
        peft_prefix=args.peft_prefix,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rms_map, indent=2), encoding="utf-8")
    print(json.dumps({"output_path": str(args.output), **meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
