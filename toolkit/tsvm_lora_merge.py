#!/usr/bin/env python3
"""Norm-Equalized Polar Task Singular Vector Merging (TSV-M) for LoRA Adapters.

Implements tab:excluded_known #6 (ex-Thm 4.7: Gargiulo et al., 2024 + Polar Loewdin Orthogonalization,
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


@dataclass
class FisherTSVMReport:
    c_u_whitened: float
    c_v_whitened: float
    kl_cross_euclid_ratio: float
    kl_cross_fisher: float
    optimal_scales: List[float]
    fisher_kl_compression_loss: float
    euclid_kl_compression_loss: float
    kl_compression_speedup: float
    target_rank: int


def compute_kl_optimal_scales(
    gains: Sequence[float],
    fisher_norms: Sequence[float],
    kl_budget: float,
    task_weights: Optional[Sequence[float]] = None,
) -> List[float]:
    """Exact Cauchy-Schwarz closed-form KL-optimal per-branch scales s_m* (Theorem 4.3(b))."""
    M = len(gains)
    if M == 0:
        raise ValueError("Need at least one branch")
    if kl_budget <= 0.0:
        return [0.0] * M
    weights = list(task_weights) if task_weights is not None else [1.0] * M
    ag = [max(0.0, float(a) * float(g)) for a, g in zip(weights, gains)]
    denom_sq = sum((ag_m / max(float(nu), 1e-12)) ** 2 for ag_m, nu in zip(ag, fisher_norms))
    if denom_sq <= 1e-30:
        return [0.0] * M
    pref = math.sqrt(2.0 * kl_budget) / math.sqrt(denom_sq)
    return [float(pref * ag_m / (max(float(nu), 1e-12) ** 2)) for ag_m, nu in zip(ag, fisher_norms)]


def _to_spd_factors(metric: Optional[np.ndarray], dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (M^{1/2}, M^{-1/2}) supporting None (identity), 1D RMS diagonal vector, or 2D SPD matrix."""
    if metric is None:
        eye = np.eye(dim, dtype=np.float64)
        return eye, eye
    arr = np.asarray(metric, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != dim:
            raise ValueError(f"Expected 1D RMS metric of length {dim}, got {arr.shape}")
        # Clamp strictly positive activation/output RMS (sqrt of second moment -> directly sqrt of diagonal Sigma!)
        rms = np.maximum(arr, 1e-8)
        return np.diag(rms), np.diag(1.0 / rms)
    if arr.ndim == 2 and arr.shape == (dim, dim):
        eigvals, eigvecs = np.linalg.eigh(0.5 * (arr + arr.T))
        eigvals = np.maximum(eigvals, 1e-10)
        sq = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        isq = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        return sq, isq
    raise ValueError(f"Unsupported Fisher factor shape {arr.shape} for dim={dim}")


def merge_lora_fisher_tsvm(
    branch_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    activation_rms: Optional[np.ndarray] = None,
    output_fisher_rms: Optional[np.ndarray] = None,
    scalings: Optional[Sequence[float]] = None,
    branch_gains: Optional[Sequence[float]] = None,
    task_weights: Optional[Sequence[float]] = None,
    kl_budget: Optional[float] = None,
    equalize_kl_norm: bool = True,
    scale: float = 0.65,
    target_rank: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, FisherTSVMReport]:
    """Riemannian Fisher-Whitened TSV-M with KL-optimal scales & zero-latency rank-r compression (Theorem 4.3(a-b)).

    Eliminates functional KL cross-interference even when activation outlier condition numbers kappa_X >> 1
    break Euclidean bi-orthogonal merging, computes closed-form Cauchy-Schwarz per-branch scales s_m* under
    a KL budget B, and compresses back to `target_rank` via exact Fisher-Eckart-Young optimality.
    """
    M = len(branch_pairs)
    if M == 0:
        raise ValueError("Need at least one LoRA branch pair")
    scalings = list(scalings) if scalings is not None else [1.0] * M
    weights = list(task_weights) if task_weights is not None else [1.0 / M] * M

    d_out = branch_pairs[0][0].shape[0]
    d_in = branch_pairs[0][1].shape[1]
    Gy_s, Gy_is = _to_spd_factors(output_fisher_rms, d_out)
    Sx_s, Sx_is = _to_spd_factors(activation_rms, d_in)

    U_hat_list, s_hat_list, Vt_hat_list, ranks, f_norms = [], [], [], [], []
    U_euc_list, s_euc_list, Vt_euc_list = [], [], []
    for (B_m, A_m), sc_m in zip(branch_pairs, scalings):
        # Fast O((d_out + d_in) r^2) whitened SVD: Gy^{1/2} (sc*B) @ (A Sx^{1/2})
        B64 = Gy_s @ np.asarray(B_m, dtype=np.float64)
        A64 = np.asarray(A_m, dtype=np.float64) @ Sx_s
        U_w, s_w, Vt_w = _fast_lora_svd(B64, A64, scaling=sc_m)
        U_hat_list.append(U_w)
        s_hat_list.append(s_w)
        Vt_hat_list.append(Vt_w)
        ranks.append(s_w.shape[0])
        f_norms.append(float(np.linalg.norm(s_w)))

        Ue, se, Vte = _fast_lora_svd(B_m, A_m, scaling=sc_m)
        U_euc_list.append(Ue)
        s_euc_list.append(se)
        Vt_euc_list.append(Vte)

    R = sum(ranks)
    if R > min(d_out, d_in):
        raise ValueError(f"Combined rank R={R} exceeds min(d_out={d_out}, d_in={d_in})")

    U_cat = np.concatenate(U_hat_list, axis=1)
    V_cat = np.concatenate([vt.T for vt in Vt_hat_list], axis=1)
    U_til, c_u = _polar_orthogonalize(U_cat)
    V_til, c_v = _polar_orthogonalize(V_cat)
    offsets = np.cumsum([0] + ranks)

    if kl_budget is not None and branch_gains is not None:
        scales_used = compute_kl_optimal_scales(branch_gains, f_norms, kl_budget, task_weights=weights)
    elif equalize_kl_norm and M > 1:
        nu_bar = float(np.mean(f_norms))
        scales_used = [float(scale * weights[m] * (nu_bar / max(fn, 1e-12))) for m, fn in enumerate(f_norms)]
    else:
        scales_used = [float(scale * weights[m]) for m in range(M)]

    # Measure Euclidean TSV-M functional KL leak ratio vs F-TSV-M zero leak on first two branches
    kl_cross_euc_ratio = 0.0
    kl_cross_fisher = 0.0
    if M >= 2:
        r0, r1 = ranks[0], ranks[1]
        kl_cross_fisher = abs(
            float(
                np.trace(
                    ((U_til[:, :r0] * s_hat_list[0][None, :]) @ V_til[:, :r0].T).T
                    @ ((U_til[:, r0 : r0 + r1] * s_hat_list[1][None, :]) @ V_til[:, r0 : r0 + r1].T)
                )
            )
        )
        Ue_cat = np.concatenate(U_euc_list, axis=1)
        Ve_cat = np.concatenate([vt.T for vt in Vt_euc_list], axis=1)
        Ue_til, _ = _polar_orthogonalize(Ue_cat)
        Ve_til, _ = _polar_orthogonalize(Ve_cat)
        B1_e = Gy_s @ (Ue_til[:, :r0] * (scales_used[0] * s_euc_list[0])[None, :])
        A1_e = Ve_til[:, :r0].T @ Sx_s
        B2_e = Gy_s @ (Ue_til[:, r0 : r0 + r1] * (scales_used[1] * s_euc_list[1])[None, :])
        A2_e = Ve_til[:, r0 : r0 + r1].T @ Sx_s
        # <dW1_e, dW2_e>_Fisher = tr((A1_e^T B1_e^T)(B2_e A2_e)) = tr((B1_e^T B2_e)(A2_e A1_e^T))
        inner_e = abs(float(np.sum((B1_e.T @ B2_e) * (A1_e @ A2_e.T))))
        n1_e = math.sqrt(max(float(np.sum((B1_e.T @ B1_e) * (A1_e @ A1_e.T))), 1e-30))
        n2_e = math.sqrt(max(float(np.sum((B2_e.T @ B2_e) * (A2_e @ A2_e.T))), 1e-30))
        kl_cross_euc_ratio = float(inner_e / (n1_e * n2_e))

    sigma_cat = np.concatenate([scales_used[m] * s_hat_list[m] for m in range(M)])
    out_rank = R if target_rank is None else min(int(target_rank), R)

    # Full whitened factors B_w @ A_w = W_hat_merged (rank R)
    B_w_full = U_til * sigma_cat[None, :]
    A_w_full = V_til.T

    fisher_loss = 0.0
    euclid_loss = 0.0
    if out_rank < R:
        # Exact Fisher-Eckart-Young rank-r truncation via SVD of merged whitened matrix
        Uw_m, sw_m, Vtw_m = _fast_lora_svd(B_w_full, A_w_full, scaling=1.0)
        fisher_loss = 0.5 * float(np.sum(sw_m[out_rank:] ** 2))
        B_w_out = Uw_m[:, :out_rank] * sw_m[:out_rank][None, :]
        A_w_out = Vtw_m[:out_rank, :]

        # Compare Euclidean SVD truncation KL loss on un-whitened merged matrix
        B_unw_full = Gy_is @ B_w_full
        A_unw_full = A_w_full @ Sx_is
        Ue_m, se_m, Vte_m = _fast_lora_svd(B_unw_full, A_unw_full, scaling=1.0)
        B_res_left = Gy_s @ (Ue_m[:, out_rank:] * se_m[out_rank:][None, :])
        A_res_right = Vte_m[out_rank:, :] @ Sx_s
        euclid_loss = 0.5 * float(np.sum((B_res_left.T @ B_res_left) * (A_res_right @ A_res_right.T)))
    else:
        B_w_out = B_w_full
        A_w_out = A_w_full

    B_out = Gy_is @ B_w_out
    A_out = A_w_out @ Sx_is
    speedup = float(euclid_loss / fisher_loss) if fisher_loss > 1e-18 else (1.0 if euclid_loss <= 1e-18 else float("inf"))

    rep = FisherTSVMReport(
        c_u_whitened=round(c_u, 6),
        c_v_whitened=round(c_v, 6),
        kl_cross_euclid_ratio=round(kl_cross_euc_ratio, 6),
        kl_cross_fisher=kl_cross_fisher,
        optimal_scales=[round(s, 6) for s in scales_used],
        fisher_kl_compression_loss=round(fisher_loss, 8),
        euclid_kl_compression_loss=round(euclid_loss, 8),
        kl_compression_speedup=round(speedup, 2) if math.isfinite(speedup) else speedup,
        target_rank=out_rank,
    )
    return B_out.astype(np.float32), A_out.astype(np.float32), rep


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
        nu_bar so no branch dominates spectral energy (tab:excluded_known #6 / ex-Thm 4.7(c)).
      scale: Deployment multiplier s in [0.5, 0.8] targeting quadratic-KL s*
        (Theorem 4.3(b) / tab:excluded_known #6).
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


def _lookup_activation_rms(
    activation_rms_map: Optional[Dict[str, Sequence[float]]],
    prefix: str,
) -> Optional[Sequence[float]]:
    """Resolve PEFT module prefix against `activation_rms_map` with or without `base_model.`."""
    if not activation_rms_map:
        return None
    if prefix in activation_rms_map:
        return activation_rms_map[prefix]
    if prefix.startswith("base_model."):
        stripped = prefix[len("base_model.") :]
        if stripped in activation_rms_map:
            return activation_rms_map[stripped]
    else:
        prefixed = f"base_model.{prefix}"
        if prefixed in activation_rms_map:
            return activation_rms_map[prefixed]
    return None


def merge_peft_adapters(
    adapter_dirs: Sequence[Path | str],
    output_dir: Path | str,
    weights: Optional[Sequence[float]] = None,
    equalize_norm: bool = True,
    scale: float = 0.65,
    target_rank: Optional[int] = None,
    activation_rms_map: Optional[Dict[str, Sequence[float]]] = None,
    kl_budget_per_layer: Optional[float] = None,
    branch_gains: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Merge M HF PEFT LoRA adapter directories cleanly into `output_dir`.

    When `activation_rms_map` (mapping module prefix -> input RMS vector) is provided, uses
    Riemannian Fisher-Whitened TSV-M and Fisher-Eckart-Young rank-r compression (Theorem 4.3(a-b)).
    """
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
    used_fisher = bool(activation_rms_map)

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

        rms_vec = _lookup_activation_rms(activation_rms_map, prefix)
        if rms_vec is not None:
            gains_p = [branch_gains[m] for m in present] if branch_gains is not None else None
            Bm, Am, frep = merge_lora_fisher_tsvm(
                branch_pairs,
                activation_rms=np.asarray(rms_vec, dtype=np.float64),
                scalings=branch_scalings,
                branch_gains=gains_p,
                task_weights=branch_weights,
                kl_budget=kl_budget_per_layer,
                equalize_kl_norm=equalize_norm,
                scale=scale,
                target_rank=target_rank,
            )
            out_r = Bm.shape[1]
            kA_out = key_maps[present[0]][prefix][0]
            kB_out = key_maps[present[0]][prefix][1]
            merged_tensors[kA_out] = Am
            merged_tensors[kB_out] = Bm
            layer_reports.append({"module": prefix, "n_branches": len(present), "mode": "fisher_tsvm", **frep.__dict__})
        else:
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
            layer_reports.append({"module": prefix, "n_branches": len(present), "mode": "euclid_tsvm", **rep.__dict__})

    save_numpy_as_safetensors(merged_tensors, out / "adapter_model.safetensors", metadata={"format": "pt"})
    base_cfg = dict(configs[0]) if configs and configs[0] else {"peft_type": "LORA"}
    final_r = out_r if out_r is not None else int(base_cfg.get("r", 16))
    base_cfg["r"] = final_r
    base_cfg["lora_alpha"] = final_r  # exact scaling = 1.0 matches merged B @ A
    (out / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

    euclid_layers = [r for r in layer_reports if r.get("mode") == "euclid_tsvm"]
    summary = {
        "n_adapters": len(dirs),
        "n_modules_merged": len(layer_reports),
        "fisher_whitened_used": used_fisher,
        "equalize_norm": equalize_norm,
        "scale": scale,
        "target_rank": final_r,
        "mean_cross_before_fro": round(float(np.mean([r["cross_before_fro"] for r in euclid_layers])), 6) if euclid_layers else 0.0,
        "max_cross_after_fro": float(np.max([r["cross_after_fro"] for r in euclid_layers])) if euclid_layers else 0.0,
        "mean_energy_shares_before": np.mean([r["energy_shares_before"] for r in euclid_layers], axis=0).tolist() if euclid_layers and len(dirs) > 1 else [],
        "mean_energy_shares_after": np.mean([r["energy_shares_after"] for r in euclid_layers], axis=0).tolist() if euclid_layers and len(dirs) > 1 else [],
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
    parser.add_argument("--activation-rms-json", type=Path, default=None, help="Optional JSON mapping module prefix -> input RMS vector for Fisher-Whitened TSV-M")
    parser.add_argument("--kl-budget", type=float, default=None, help="Optional per-layer Fisher KL budget B for closed-form Cauchy-Schwarz scales")
    parser.add_argument("--gains", nargs="+", type=float, default=None, help="Optional per-branch capability gains g_m for --kl-budget scaling")
    parser.add_argument("--demo", action="store_true", help="Run synthetic 2-adapter safetensors merge demo")
    args = parser.parse_args(argv)

    if args.demo:
        run_demo()
        return 0
    if not args.adapters or not args.output:
        parser.error("Provide --adapters <dir1> <dir2> ... --output <out_dir> or use --demo")
    act_map = (
        json.loads(args.activation_rms_json.read_text(encoding="utf-8"))
        if args.activation_rms_json is not None
        else None
    )
    summary = merge_peft_adapters(
        args.adapters,
        args.output,
        weights=args.weights,
        equalize_norm=args.equalize_norm,
        scale=args.scale,
        target_rank=args.target_rank,
        activation_rms_map=act_map,
        kl_budget_per_layer=args.kl_budget,
        branch_gains=args.gains,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
