#!/usr/bin/env python3
"""Norm-Equalized Polar Task Singular Vector Merging (TSV-M) for LoRA Adapters.

Implements Theorem 4.7 (Gargiulo et al., 2024 + Polar Loewdin Orthogonalization,
Frobenius Norm Equalization, and Quadratic-KL Scale s*) directly on rank-r LoRA
pairs (B in R^{d_out x r}, A in R^{r x d_in}) without materializing dense
d_out x d_in matrices.

Supports Hugging Face PEFT `.safetensors` directories out of the box—using
`safetensors` if installed, or an exact pure-NumPy `.safetensors` binary codec
supporting F32, F16, and BF16 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as la


# ---------------------------------------------------------------------------
# Pure-NumPy Hugging Face `.safetensors` codec (with optional native fast-path)
# ---------------------------------------------------------------------------

def _bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    f32 = (u16 << 16).view(np.float32)
    return f32.reshape(shape).copy()


def load_safetensors_as_numpy(path: Path | str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Load tensors from a `.safetensors` file into float32/native NumPy arrays."""
    path = Path(path)
    try:
        from safetensors import safe_open  # type: ignore

        tensors: Dict[str, np.ndarray] = {}
        with safe_open(str(path), framework="numpy", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            for key in f.keys():
                arr = f.get_tensor(key)
                if arr.dtype != np.float32 and arr.dtype != np.float16:
                    arr = arr.astype(np.float32)
                tensors[key] = arr
        return tensors, metadata
    except Exception:
        # Pure-Python/NumPy fallback supporting F32, F16, BF16, F64, I32, I64
        data = path.read_bytes()
        header_len = struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
        body = data[8 + header_len :]
        metadata = dict(header.get("__metadata__", {}) or {})
        dtype_map = {
            "F32": np.float32,
            "F16": np.float16,
            "F64": np.float64,
            "I32": np.int32,
            "I64": np.int64,
            "U8": np.uint8,
        }
        tensors = {}
        for key, spec in header.items():
            if key == "__metadata__":
                continue
            start, end = spec["data_offsets"]
            shape = tuple(int(d) for d in spec["shape"])
            dt = spec["dtype"]
            chunk = body[start:end]
            if dt == "BF16":
                tensors[key] = _bf16_bytes_to_f32(chunk, shape)
            elif dt in dtype_map:
                arr = np.frombuffer(chunk, dtype=dtype_map[dt]).reshape(shape).copy()
                tensors[key] = arr.astype(np.float32) if dt in ("F16", "F64") else arr
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt!r} for key {key!r}")
        return tensors, metadata


def save_numpy_as_safetensors(
    tensors: Dict[str, np.ndarray],
    path: Path | str,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Write NumPy float tensors cleanly into HF `.safetensors` binary format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_tensors = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    try:
        from safetensors.numpy import save_file  # type: ignore

        save_file(clean_tensors, str(path), metadata=metadata or {"format": "pt"})
        return
    except ImportError:
        pass

    np_to_st = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.float64): "F64",
        np.dtype(np.int32): "I32",
        np.dtype(np.int64): "I64",
        np.dtype(np.uint8): "U8",
    }
    header: Dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: List[bytes] = []
    offset = 0
    for key in sorted(clean_tensors.keys()):
        arr = clean_tensors[key]
        if arr.dtype not in np_to_st:
            arr = arr.astype(np.float32)
        raw = arr.tobytes(order="C")
        header[key] = {
            "dtype": np_to_st[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)


# ---------------------------------------------------------------------------
# Fast O((d_out + d_in) r^2) Polar TSV-M Core
# ---------------------------------------------------------------------------

@dataclass
class TSVMReport:
    c_u: float
    c_v: float
    distortion_bound: float
    distortion_actual_max: float
    cross_before_fro: float
    cross_after_fro: float
    energy_shares_before: List[float]
    energy_shares_after: List[float]
    target_rank: int
    scale: float


def _fast_lora_svd(
    B: np.ndarray,
    A: np.ndarray,
    scaling: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute thin SVD U, s, Vt of `scaling * B @ A` via two small QR steps.

    Complexity is O((d_out + d_in) r^2 + r^3) instead of O(d_out * d_in * min).
    """
    B64 = np.asarray(B, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    Qb, Rb = np.linalg.qr(B64, mode="reduced")
    Qa, Ra_t = np.linalg.qr(A64.T, mode="reduced")
    core = scaling * (Rb @ Ra_t.T)
    Uc, s, Vtc = np.linalg.svd(core, full_matrices=False)
    U = Qb @ Uc
    Vt = Vtc @ Qa.T
    return U, s, Vt


def _polar_orthogonalize(X: np.ndarray, reg_eps: float = 1e-12) -> Tuple[np.ndarray, float]:
    """Return Loewdin polar factor X_tilde = X (X^T X)^{-1/2} and c = ||X^T X - I||_2."""
    G = X.T @ X
    c_val = float(np.linalg.norm(G - np.eye(G.shape[0]), ord=2))
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, reg_eps)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return X @ inv_sqrt, c_val


def merge_lora_matrices(
    branch_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    scalings: Optional[Sequence[float]] = None,
    weights: Optional[Sequence[float]] = None,
    equalize_norm: bool = True,
    scale: float = 0.65,
    target_rank: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, TSVMReport]:
    """Merge M LoRA branches [(B_1, A_1), ..., (B_M, A_M)] using Polar TSV-M.

    Args:
      branch_pairs: List of (B_m [d_out, r_m], A_m [r_m, d_in]) pairs.
      scalings: Per-branch `lora_alpha / r_m` scalars (defaults to 1.0 each).
      weights: Task weights w_m (defaults to uniform 1/M).
      equalize_norm: If True, rescales every branch to the mean Frobenius norm
        nu_bar so no branch dominates spectral energy (Theorem 4.7(c)).
      scale: Deployment multiplier s in [0.5, 0.8] targeting quadratic-KL s*
        (Theorem 4.7(d)).
      target_rank: Optional SVD truncation rank for output (B_merged, A_merged);
        defaults to sum(r_m) so the orthogonal merge is exact (scaling=1.0).

    Returns:
      (B_merged, A_merged, TSVMReport) where B_merged @ A_merged represents the
      exact merged delta weight (for scaling=1.0).
    """
    M = len(branch_pairs)
    if M == 0:
        raise ValueError("Need at least one LoRA branch pair")
    scalings = list(scalings) if scalings is not None else [1.0] * M
    weights = list(weights) if weights is not None else [1.0 / M] * M
    if len(scalings) != M or len(weights) != M:
        raise ValueError("Length mismatch between branches, scalings, and weights")

    U_list, s_list, Vt_list, ranks, norms = [], [], [], [], []
    for (B_m, A_m), sc_m in zip(branch_pairs, scalings):
        U_m, s_m, Vt_m = _fast_lora_svd(B_m, A_m, scaling=sc_m)
        U_list.append(U_m)
        s_list.append(s_m)
        Vt_list.append(Vt_m)
        ranks.append(s_m.shape[0])
        norms.append(float(np.linalg.norm(s_m)))

    total_norm_sq = sum(n ** 2 for n in norms) + 1e-30
    energy_before = [float((n ** 2) / total_norm_sq) for n in norms]

    if M == 1:
        eff_w = weights[0] * scale
        B0 = U_list[0] * (eff_w * s_list[0])[None, :]
        A0 = Vt_list[0]
        if target_rank is not None and target_rank < B0.shape[1]:
            B0 = B0[:, :target_rank]
            A0 = A0[:target_rank, :]
        rep = TSVMReport(
            c_u=0.0, c_v=0.0, distortion_bound=0.0, distortion_actual_max=0.0,
            cross_before_fro=0.0, cross_after_fro=0.0,
            energy_shares_before=[1.0], energy_shares_after=[1.0],
            target_rank=B0.shape[1], scale=scale,
        )
        return B0.astype(np.float32), A0.astype(np.float32), rep

    # Compute raw pairwise cross-interference summed across i < j efficiently:
    # ||dW_i^T dW_j||_F = ||V_i diag(s_i) (U_i^T U_j) diag(s_j) V_j^T||_F
    #                  = ||diag(s_i) (U_i^T U_j) diag(s_j)||_F
    cross_before_sq = 0.0
    for i in range(M):
        for j in range(i + 1, M):
            inner = (s_list[i][:, None] * (U_list[i].T @ U_list[j])) * s_list[j][None, :]
            cross_before_sq += float(np.sum(inner ** 2))
    cross_before_fro = math.sqrt(cross_before_sq)

    R = sum(ranks)
    d_out = U_list[0].shape[0]
    d_in = Vt_list[0].shape[1]
    if R > min(d_out, d_in):
        raise ValueError(
            f"Combined rank R={R} exceeds min(d_out={d_out}, d_in={d_in}); reduce per-branch rank."
        )

    U_cat = np.concatenate(U_list, axis=1)
    V_cat = np.concatenate([vt.T for vt in Vt_list], axis=1)
    U_tilde, c_u = _polar_orthogonalize(U_cat)
    V_tilde, c_v = _polar_orthogonalize(V_cat)

    def _bound_term(c: float) -> float:
        return c / (1.0 + math.sqrt(1.0 - c)) if c < 1.0 else float("inf")

    dist_bound = _bound_term(c_u) + _bound_term(c_v)

    nu_bar = float(np.mean(norms))
    eq_multipliers: List[float] = []
    for nrm in norms:
        if equalize_norm and nrm > 1e-12:
            eq_multipliers.append(nu_bar / nrm)
        else:
            eq_multipliers.append(1.0)

    offsets = np.cumsum([0] + ranks)
    tilde_U_blocks = [U_tilde[:, offsets[m] : offsets[m + 1]] for m in range(M)]
    tilde_V_blocks = [V_tilde[:, offsets[m] : offsets[m + 1]] for m in range(M)]

    # Check principal-angle distortion per branch & post-merge orthogonality in O(R^2)
    dist_actual_max = 0.0
    for m in range(M):
        if norms[m] > 1e-12:
            # Exact ||U~_m S_m V~_m^T - U_m S_m V_m^T||_F via augmented R_m rank factors
            B_aug = np.concatenate([tilde_U_blocks[m] * s_list[m][None, :], -U_list[m] * s_list[m][None, :]], axis=1)
            A_aug = np.concatenate([tilde_V_blocks[m].T, Vt_list[m]], axis=0)
            _, r1 = np.linalg.qr(B_aug, mode="reduced")
            _, r2 = np.linalg.qr(A_aug.T, mode="reduced")
            diff_fro = float(np.linalg.norm(r1 @ r2.T, ord="fro"))
            dist_actual_max = max(dist_actual_max, diff_fro / norms[m])

    cross_after_sq = 0.0
    for i in range(M):
        for j in range(i + 1, M):
            inner_a = (s_list[i][:, None] * (tilde_U_blocks[i].T @ tilde_U_blocks[j])) * s_list[j][None, :]
            cross_after_sq += float(np.sum(inner_a ** 2))
    cross_after_fro = math.sqrt(cross_after_sq)

    eff_sigmas: List[np.ndarray] = []
    branch_after_sq: List[float] = []
    for m in range(M):
        coeff = scale * weights[m] * eq_multipliers[m]
        sig_m = coeff * s_list[m]
        eff_sigmas.append(sig_m)
        branch_after_sq.append(float(np.sum(sig_m ** 2)))
    tot_after_sq = sum(branch_after_sq) + 1e-30
    energy_after = [float(x / tot_after_sq) for x in branch_after_sq]

    # Exact block diagonal construction in orthogonal U_tilde / V_tilde bases:
    # dW_merged = U_tilde diag(cat(eff_sigmas)) V_tilde^T
    sigma_cat = np.concatenate(eff_sigmas)
    out_rank = R if target_rank is None else min(int(target_rank), R)
    if out_rank < R:
        # Sort singular triplets descending by |coeff * s| when truncating rank
        order = np.argsort(-np.abs(sigma_cat))[:out_rank]
        U_sel = U_tilde[:, order]
        V_sel = V_tilde[:, order]
        s_sel = sigma_cat[order]
    else:
        U_sel = U_tilde
        V_sel = V_tilde
        s_sel = sigma_cat

    B_merged = U_sel * s_sel[None, :]
    A_merged = V_sel.T

    rep = TSVMReport(
        c_u=round(c_u, 6),
        c_v=round(c_v, 6),
        distortion_bound=round(dist_bound, 6),
        distortion_actual_max=round(dist_actual_max, 6),
        cross_before_fro=cross_before_fro,
        cross_after_fro=cross_after_fro,
        energy_shares_before=[round(x, 6) for x in energy_before],
        energy_shares_after=[round(x, 6) for x in energy_after],
        target_rank=out_rank,
        scale=scale,
    )
    return B_merged.astype(np.float32), A_merged.astype(np.float32), rep


def _group_lora_keys(tensors: Dict[str, np.ndarray]) -> Dict[str, Tuple[str, str]]:
    """Map base module prefix -> (lora_A_key, lora_B_key)."""
    pairs: Dict[str, Dict[str, str]] = {}
    for k in tensors:
        if ".lora_A." in k:
            prefix = k.split(".lora_A.", 1)[0]
            pairs.setdefault(prefix, {})["A"] = k
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.", 1)[0]
            pairs.setdefault(prefix, {})["B"] = k
    return {p: (d["A"], d["B"]) for p, d in pairs.items() if "A" in d and "B" in d}


def merge_peft_adapters(
    adapter_dirs: Sequence[Path | str],
    output_dir: Path | str,
    weights: Optional[Sequence[float]] = None,
    equalize_norm: bool = True,
    scale: float = 0.65,
    target_rank: Optional[int] = None,
) -> Dict[str, Any]:
    """Merge M HF PEFT LoRA adapter directories cleanly into `output_dir`."""
    dirs = [Path(d) for d in adapter_dirs]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    loaded_weights: List[Dict[str, np.ndarray]] = []
    configs: List[Dict[str, Any]] = []
    scalings: List[float] = []
    key_maps: List[Dict[str, Tuple[str, str]]] = []
    all_prefixes: set[str] = set()

    for d in dirs:
        w_path = d / "adapter_model.safetensors"
        c_path = d / "adapter_config.json"
        if not w_path.is_file():
            raise FileNotFoundError(f"Missing {w_path}")
        tensors, _ = load_safetensors_as_numpy(w_path)
        cfg = json.loads(c_path.read_text(encoding="utf-8")) if c_path.is_file() else {}
        r = max(1, int(cfg.get("r", 16)))
        alpha = float(cfg.get("lora_alpha", r))
        scalings.append(alpha / float(r))
        configs.append(cfg)
        loaded_weights.append(tensors)
        km = _group_lora_keys(tensors)
        key_maps.append(km)
        all_prefixes.update(km.keys())

    merged_tensors: Dict[str, np.ndarray] = {}
    layer_reports: List[Dict[str, Any]] = []
    out_r: Optional[int] = None

    for prefix in sorted(all_prefixes):
        present = [m for m in range(len(dirs)) if prefix in key_maps[m]]
        branch_pairs = []
        branch_scalings = []
        branch_weights = []
        w_base = weights if weights is not None else [1.0 / len(present)] * len(dirs)
        for m in present:
            kA, kB = key_maps[m][prefix]
            branch_pairs.append((loaded_weights[m][kB], loaded_weights[m][kA]))
            branch_scalings.append(scalings[m])
            branch_weights.append(w_base[m])
        # Renormalize missing-layer weights cleanly
        w_sum = sum(branch_weights)
        if w_sum > 0 and len(present) < len(dirs):
            branch_weights = [bw / w_sum for bw in branch_weights]

        Bm, Am, rep = merge_lora_matrices(
            branch_pairs,
            scalings=branch_scalings,
            weights=branch_weights,
            equalize_norm=equalize_norm,
            scale=scale,
            target_rank=target_rank,
        )
        out_r = Bm.shape[1]
        kA_out = key_maps[present[0]][prefix][0]
        kB_out = key_maps[present[0]][prefix][1]
        merged_tensors[kA_out] = Am
        merged_tensors[kB_out] = Bm
        layer_reports.append({"module": prefix, "n_branches": len(present), **rep.__dict__})

    save_numpy_as_safetensors(merged_tensors, out / "adapter_model.safetensors", metadata={"format": "pt"})
    base_cfg = dict(configs[0]) if configs and configs[0] else {"peft_type": "LORA"}
    final_r = out_r if out_r is not None else int(base_cfg.get("r", 16))
    base_cfg["r"] = final_r
    base_cfg["lora_alpha"] = final_r  # exact scaling = 1.0 matches merged B @ A
    (out / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

    summary = {
        "n_adapters": len(dirs),
        "n_modules_merged": len(layer_reports),
        "equalize_norm": equalize_norm,
        "scale": scale,
        "mean_cross_before_fro": round(float(np.mean([r["cross_before_fro"] for r in layer_reports])), 6) if layer_reports else 0.0,
        "max_cross_after_fro": float(np.max([r["cross_after_fro"] for r in layer_reports])) if layer_reports else 0.0,
        "mean_energy_shares_before": np.mean([r["energy_shares_before"] for r in layer_reports], axis=0).tolist() if layer_reports and len(dirs) > 1 else [],
        "mean_energy_shares_after": np.mean([r["energy_shares_after"] for r in layer_reports], axis=0).tolist() if layer_reports and len(dirs) > 1 else [],
        "layers": layer_reports,
    }
    (out / "merge_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_demo() -> None:
    """Create two synthetic PEFT adapters with 9:1 norm skew and merge cleanly via TSV-M."""
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, mult in [("code_expert", 1.0), ("agent_expert", 3.0)]:
            d = root / name
            d.mkdir(parents=True)
            B = rng.normal(scale=0.05 * mult, size=(256, 8)).astype(np.float32)
            A = rng.normal(scale=0.05, size=(8, 256)).astype(np.float32)
            save_numpy_as_safetensors(
                {
                    "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
                    "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
                },
                d / "adapter_model.safetensors",
            )
            (d / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}), encoding="utf-8"
            )
        summary = merge_peft_adapters(
            [root / "code_expert", root / "agent_expert"],
            root / "merged_tsvm",
            equalize_norm=True,
            scale=0.65,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Norm-Equalized Polar TSV-M Merger for PEFT LoRA Adapters")
    parser.add_argument("--adapters", nargs="+", type=Path, help="Paths to input PEFT LoRA directories")
    parser.add_argument("--output", type=Path, help="Output directory for merged adapter")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional branch weights")
    parser.add_argument("--scale", type=float, default=0.65, help="Deployment scale s* (default: 0.65)")
    parser.add_argument("--equalize-norm", dest="equalize_norm", action="store_true", default=True)
    parser.add_argument("--no-equalize-norm", dest="equalize_norm", action="store_false")
    parser.add_argument("--target-rank", type=int, default=None, help="Optional truncated output rank")
    parser.add_argument("--demo", action="store_true", help="Run synthetic 2-adapter safetensors merge demo")
    args = parser.parse_args(argv)

    if args.demo:
        run_demo()
        return 0
    if not args.adapters or not args.output:
        parser.error("Provide --adapters <dir1> <dir2> ... --output <out_dir> or use --demo")
    summary = merge_peft_adapters(
        args.adapters,
        args.output,
        weights=args.weights,
        equalize_norm=args.equalize_norm,
        scale=args.scale,
        target_rank=args.target_rank,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
