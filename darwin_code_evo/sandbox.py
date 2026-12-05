"""Fail-closed Linux execution sandbox for candidate solutions and trap tests.

Defense-in-depth invariants:
1. Cleared environment (`env_clear()` semantics — minimal PATH only, zero secrets).
2. Immutable oracle directory (`0o555`, owned by `0:0`) containing `reference_solution.py`
   and `base_tests.py` (`0o444`, owned by `0:0`), unreadable to write/modify by `nobody`.
3. Network-isolated, unprivileged execution via:
   `unshare -n setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs`
   (using `sudo -n` when running as non-root with passwordless sudo).
4. Strict timeout (`15_000 ms` default), bounded stdout/stderr drain, and hard
   process-group termination (`kill -KILL -<pid>`).
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_TIMEOUT_MS: int = 15_000
MAX_OUTPUT_BYTES: int = 65_536
PASSED_RE = re.compile(r"PASSED=(\d+)/(\d+)")


@dataclass
class SandboxResult:
    """Structured outcome of a fail-closed sandbox evaluation."""

    ok: bool
    passed: int
    total: int
    score: float
    exit_code: int
    timed_out: bool
    wall_ms: float
    stdout: str
    stderr: str
    stacktrace: str


def _detect_isolation_prefix() -> Tuple[list[str], bool]:
    """Return kernel isolation command prefix (`unshare -n setpriv ...`) if available."""
    base_cmd = [
        "unshare",
        "-n",
        "setpriv",
        "--reuid=65534",
        "--regid=65534",
        "--clear-groups",
        "--no-new-privs",
    ]
    if os.geteuid() == 0:
        return base_cmd, True
    try:
        r = subprocess.run(
            ["sudo", "-n"] + base_cmd + ["/bin/true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if r.returncode == 0:
            return ["sudo", "-n"] + base_cmd, True
    except Exception:
        pass
    return [], False


def _prepare_immutable_oracle_dir(
    oracle_dir: Path,
    reference_code: str,
    base_tests_code: str,
    use_root_lock: bool,
) -> None:
    """Write `reference_solution.py` & `base_tests.py` as 0o444 inside 0o555 owned by 0:0."""
    oracle_dir.mkdir(parents=True, exist_ok=True)
    ref_path = oracle_dir / "reference_solution.py"
    tst_path = oracle_dir / "base_tests.py"
    ref_path.write_text(reference_code, encoding="utf-8")
    tst_path.write_text(base_tests_code, encoding="utf-8")
    os.chmod(ref_path, 0o444)
    os.chmod(tst_path, 0o444)
    if use_root_lock:
        prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
        subprocess.run(prefix + ["chown", "0:0", str(oracle_dir), str(ref_path), str(tst_path)], check=True, timeout=5)
        subprocess.run(prefix + ["chmod", "0444", str(ref_path), str(tst_path)], check=True, timeout=5)
        subprocess.run(prefix + ["chmod", "0555", str(oracle_dir)], check=True, timeout=5)
    else:
        os.chmod(oracle_dir, 0o555)


def _cleanup_sandbox_dir(root_dir: Path, use_root_lock: bool) -> None:
    if not root_dir.exists():
        return
    if use_root_lock:
        prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
        subprocess.run(
            prefix + ["rm", "-rf", str(root_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    else:
        for p in [root_dir / "oracle", root_dir]:
            if p.exists():
                try:
                    os.chmod(p, 0o700)
                except OSError:
                    pass
        shutil.rmtree(root_dir, ignore_errors=True)


def _bounded_drain(stream, max_bytes: int, sink: list[bytes]) -> None:
    """Drain stream up to `max_bytes`, discarding excess to prevent pipe deadlock."""
    collected = bytearray()
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if len(collected) < max_bytes:
                rem = max_bytes - len(collected)
                collected.extend(chunk[:rem])
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass
    sink.append(bytes(collected))


def _kill_process_group(proc: subprocess.Popen, use_sudo: bool) -> None:
    """Hard-kill entire child process group (`kill -KILL -<pid>`)."""
    pid = proc.pid
    try:
        if use_sudo and os.geteuid() != 0:
            subprocess.run(
                ["sudo", "-n", "kill", "-KILL", f"-{pid}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        else:
            os.killpg(pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _extract_stacktrace(stdout: str, stderr: str) -> str:
    combined = (stderr + "\n" + stdout).strip()
    if not combined:
        return ""
    lines = combined.splitlines()
    # Prefer Traceback or FAIL/AssertionError lines
    tb_idx = None
    for i, ln in enumerate(lines):
        if "Traceback (most recent call last):" in ln or "AssertionError" in ln or "FAIL:" in ln or "ERROR:" in ln:
            tb_idx = i
            break
    if tb_idx is not None:
        return "\n".join(lines[tb_idx : tb_idx + 25])[:1500]
    return "\n".join(lines[-20:])[:1500]


class FailClosedSandbox:
    """Fail-closed Linux sandbox for solution grading and trap-test verification."""

    def __init__(self, timeout_ms: int = DEFAULT_TIMEOUT_MS, require_kernel_isolation: bool = True) -> None:
        self.timeout_ms = int(timeout_ms)
        self.prefix, self.kernel_isolated = _detect_isolation_prefix()
        if require_kernel_isolation and not self.kernel_isolated:
            raise RuntimeError(
                "Fail-closed sandbox requires Linux `unshare -n setpriv --reuid=65534` isolation, "
                "which is unavailable in this environment."
            )
        self.python_bin = sys.executable

    def _run_harness(
        self,
        reference_code: str,
        base_tests_code: str,
        candidate_code: str,
        runner_script: str,
        trap_test_code: Optional[str] = None,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        # Use /tmp so nobody (65534) can traverse parent directory into world-rx workdir
        root_dir = Path(tempfile.mkdtemp(prefix="darwin_sbx_", dir="/tmp"))
        try:
            os.chmod(root_dir, 0o755)
            oracle_dir = root_dir / "oracle"
            work_dir = root_dir / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(work_dir, 0o755)

            _prepare_immutable_oracle_dir(
                oracle_dir=oracle_dir,
                reference_code=reference_code,
                base_tests_code=base_tests_code,
                use_root_lock=self.kernel_isolated,
            )

            cand_path = work_dir / "candidate.py"
            cand_path.write_text(candidate_code, encoding="utf-8")
            os.chmod(cand_path, 0o444)

            if trap_test_code is not None:
                trap_path = work_dir / "trap_test.py"
                trap_path.write_text(trap_test_code, encoding="utf-8")
                os.chmod(trap_path, 0o444)

            run_path = work_dir / "runner.py"
            run_path.write_text(runner_script, encoding="utf-8")
            os.chmod(run_path, 0o444)

            # Cleared environment: ZERO workspace tokens, API keys, or secrets
            clean_env: Dict[str, str] = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "HOME": "/nonexistent",
                "TMPDIR": "/nonexistent",
            }
            cmd = self.prefix + [self.python_bin, "-I", "-B", str(run_path)]
            # Preserve exact minimal env across sudo -n if sudo is used
            if self.prefix and self.prefix[0] == "sudo":
                cmd = ["sudo", "-n", "env", "-i"] + [f"{k}={v}" for k, v in clean_env.items()] + self.prefix[2:] + [
                    self.python_bin, "-I", "-B", str(run_path)
                ]

            proc = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                env=clean_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )

            out_sink: list[bytes] = []
            err_sink: list[bytes] = []
            t_out = threading.Thread(target=_bounded_drain, args=(proc.stdout, MAX_OUTPUT_BYTES, out_sink), daemon=True)
            t_err = threading.Thread(target=_bounded_drain, args=(proc.stderr, MAX_OUTPUT_BYTES, err_sink), daemon=True)
            t_out.start()
            t_err.start()

            timed_out = False
            try:
                exit_code = proc.wait(timeout=self.timeout_ms / 1000.0)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_process_group(proc, use_sudo=bool(self.prefix and self.prefix[0] == "sudo"))
                try:
                    exit_code = proc.wait(timeout=3.0)
                except Exception:
                    exit_code = -9

            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            stdout = (out_sink[0] if out_sink else b"").decode("utf-8", errors="replace")
            stderr = (err_sink[0] if err_sink else b"").decode("utf-8", errors="replace")
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            m = PASSED_RE.search(stdout)
            if m and not timed_out:
                passed, total = int(m.group(1)), int(m.group(2))
                score = (passed / total) if total > 0 else 0.0
                ok = (exit_code == 0 and passed == total and total > 0)
            else:
                passed, total, score, ok = 0, 0, 0.0, False

            stacktrace = "" if ok else _extract_stacktrace(stdout, stderr)
            if timed_out:
                stacktrace = f"TimeoutError: exceeded strict {self.timeout_ms}ms sandbox cap.\n{stacktrace}"
            return SandboxResult(
                ok=ok,
                passed=passed,
                total=total,
                score=round(score, 6),
                exit_code=exit_code,
                timed_out=timed_out,
                wall_ms=wall_ms,
                stdout=stdout,
                stderr=stderr,
                stacktrace=stacktrace,
            )
        finally:
            _cleanup_sandbox_dir(root_dir, use_root_lock=self.kernel_isolated)

    def evaluate_solution(
        self,
        reference_code: str,
        base_tests_code: str,
        candidate_code: str,
    ) -> SandboxResult:
        """Grade `candidate_code` against immutable `base_tests.py`, emitting `PASSED=X/Y`."""
        runner = """
import importlib.util, inspect, sys, traceback

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

try:
    cand = load_mod("solution", "/tmp_unused")
except Exception:
    pass
"""
        runner = """
import importlib.util, os, sys, traceback

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

work_dir = os.getcwd()
oracle_dir = os.path.join(os.path.dirname(work_dir), "oracle")
try:
    sol = load_mod("solution", os.path.join(work_dir, "candidate.py"))
    tests_mod = load_mod("base_tests", os.path.join(oracle_dir, "base_tests.py"))
except Exception:
    traceback.print_exc()
    print("PASSED=0/1")
    sys.exit(1)

test_fns = sorted(
    [(name, fn) for name, fn in vars(tests_mod).items() if name.startswith("test_") and callable(fn)]
)
passed = 0
total = len(test_fns)
for name, fn in test_fns:
    try:
        fn(sol)
        passed += 1
    except Exception as exc:
        print(f"FAIL: {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)

print(f"PASSED={passed}/{total}")
sys.exit(0 if (total > 0 and passed == total) else 1)
"""
        return self._run_harness(
            reference_code=reference_code,
            base_tests_code=base_tests_code,
            candidate_code=candidate_code,
            runner_script=runner,
        )

    def evaluate_trap_test(
        self,
        reference_code: str,
        base_tests_code: str,
        rival_code: str,
        trap_test_code: str,
    ) -> Dict[str, object]:
        """Validate trap test strictly: MUST pass on immutable oracle AND fail on rival."""
        oracle_runner = """
import importlib.util, os, sys, traceback

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

work_dir = os.getcwd()
oracle_dir = os.path.join(os.path.dirname(work_dir), "oracle")
try:
    oracle_sol = load_mod("solution", os.path.join(oracle_dir, "reference_solution.py"))
    trap_mod = load_mod("trap_test", os.path.join(work_dir, "trap_test.py"))
    fn = getattr(trap_mod, "test_trap", None)
    if not callable(fn):
        raise ValueError("Trap test must define callable test_trap(solution)")
    fn(oracle_sol)
    print("PASSED=1/1")
    sys.exit(0)
except Exception:
    traceback.print_exc()
    print("PASSED=0/1")
    sys.exit(1)
"""
        res_oracle = self._run_harness(
            reference_code=reference_code,
            base_tests_code=base_tests_code,
            candidate_code=rival_code,
            runner_script=oracle_runner,
            trap_test_code=trap_test_code,
        )
        valid_on_oracle = bool(res_oracle.ok)
        if not valid_on_oracle:
            return {
                "valid_on_oracle": False,
                "killed_rival": False,
                "oracle_stacktrace": res_oracle.stacktrace,
                "rival_stacktrace": "",
            }

        rival_runner = """
import importlib.util, os, sys, traceback

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

work_dir = os.getcwd()
try:
    rival_sol = load_mod("solution", os.path.join(work_dir, "candidate.py"))
    trap_mod = load_mod("trap_test", os.path.join(work_dir, "trap_test.py"))
    fn = getattr(trap_mod, "test_trap", None)
    if not callable(fn):
        raise ValueError("Trap test must define callable test_trap(solution)")
    fn(rival_sol)
    print("PASSED=1/1")
    sys.exit(0)
except Exception:
    traceback.print_exc()
    print("PASSED=0/1")
    sys.exit(1)
"""
        res_rival = self._run_harness(
            reference_code=reference_code,
            base_tests_code=base_tests_code,
            candidate_code=rival_code,
            runner_script=rival_runner,
            trap_test_code=trap_test_code,
        )
        killed_rival = bool(valid_on_oracle and not res_rival.ok)
        return {
            "valid_on_oracle": valid_on_oracle,
            "killed_rival": killed_rival,
            "oracle_stacktrace": "",
            "rival_stacktrace": res_rival.stacktrace,
        }
