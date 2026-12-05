"""Pure-NumPy Bilinear-LoRA continual conversational learning engine (Proposition 5).

Implements:
- ``BilinearLoRAConversationalModel``: frozen base trunk + deliberation fork + answer head,
  augmented with three-tier bilinear LoRA adapters (``slow``, ``fast``, ``user``), exact
  analytical backpropagation verified against central finite differences, empirical diagonal
  Fisher information estimation, and Theorem 4(b) Fisher-damped consolidation.
- ``ConverseCLAgent``: Proposition 5 agent combining fast-tier candidate testing,
  ``VilleMDLGate`` out-of-turn falsification filtering, ``FG-CSD`` fork-gated answer
  distillation (``gate_r=0.0, gate_a=1.0``), topic-stratified replay to break Markov burst
  amplification, and orthogonal ``user`` tier personalization.
- ``run_conversational_continual_benchmark``: end-to-end 120-turn (4-session) fallible
  human dialogue benchmark comparing ``static_base``, ``naive_online_sft``,
  ``ungated_opcd``, and ``converse_cl``.

Zero PyTorch imports; pure NumPy + standard library + ``VilleMDLGate``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .conversational_theory import VilleMDLGate

_TIER_NAMES: Tuple[str, ...] = ("slow", "fast", "user")
_PARAM_KEYS: Tuple[str, ...] = ("B_h", "A_h", "B_a", "A_a")


def _softmax_and_log_softmax(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Numerically stable row-wise softmax and log-softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp
    probs = np.exp(log_probs)
    return probs, log_probs


def _prepare_target_probs(probs: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    """Validate, broadcast, clip, and normalize target probability distributions."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != n_classes:
            raise ValueError(f"Expected length {n_classes}, got {arr.shape[0]}.")
        arr = np.broadcast_to(arr[None, :], (n_samples, n_classes)).copy()
    elif arr.ndim == 2:
        if arr.shape == (1, n_classes) and n_samples > 1:
            arr = np.broadcast_to(arr, (n_samples, n_classes)).copy()
        elif arr.shape != (n_samples, n_classes):
            raise ValueError(
                f"Expected shape ({n_samples}, {n_classes}), got {arr.shape}."
            )
    else:
        raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D.")
    arr = np.clip(arr, 1e-15, None)
    arr = arr / np.sum(arr, axis=1, keepdims=True)
    return arr


def _targets_to_probs(targets: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    """Convert integer class labels or 2D soft targets into normalized probability rows."""
    arr = np.asarray(targets)
    if arr.ndim == 2:
        return _prepare_target_probs(arr, n_samples, n_classes)
    if arr.ndim == 0:
        arr = np.full((n_samples,), int(arr), dtype=np.int64)
    elif arr.ndim == 1:
        if arr.shape[0] == 1 and n_samples > 1:
            arr = np.full((n_samples,), int(arr[0]), dtype=np.int64)
        elif arr.shape[0] != n_samples:
            raise ValueError(f"Expected {n_samples} targets, got {arr.shape[0]}.")
    else:
        raise ValueError(f"Expected 1D integer targets or 2D probs, got {arr.ndim}D.")

    idx = arr.astype(np.int64)
    if np.any((idx < 0) | (idx >= n_classes)):
        raise ValueError(f"Target class indices out of range [0, {n_classes - 1}].")
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), idx] = 1.0
    return one_hot


def _tier_weights(active_tier: str) -> Tuple[float, float, float]:
    """Map an active_tier selector string to (w_slow, w_fast, w_user)."""
    mapping: Dict[str, Tuple[float, float, float]] = {
        "all": (1.0, 1.0, 1.0),
        "slow": (1.0, 0.0, 0.0),
        "fast": (0.0, 1.0, 0.0),
        "user": (0.0, 0.0, 1.0),
        "base": (0.0, 0.0, 0.0),
        "slow+fast": (1.0, 1.0, 0.0),
        "slow+user": (1.0, 0.0, 1.0),
    }
    if active_tier not in mapping:
        raise ValueError(
            f"Invalid active_tier={active_tier!r}; expected one of {tuple(mapping.keys())}."
        )
    return mapping[active_tier]


class BilinearLoRAConversationalModel:
    """Three-tier Bilinear-LoRA conversational model with exact analytical gradients.

    Architecture:
    - Frozen base trunk ``W0`` (``d_in x d_h``), frozen deliberation fork ``W_r0``
      (``d_h x 2``, ``[shortcut, verify]``), frozen answer head ``W_a0``
      (``d_h x n_skills``), and frozen fork-to-answer modulation ``U_ra``
      (``2 x n_skills``).
    - Three disjoint bilinear LoRA memory tiers (``slow``, ``fast``, ``user``), each
      holding ``(B_h, A_h, B_a, A_a)`` of rank ``r``.
    """

    def __init__(
        self,
        d_in: int = 12,
        d_h: int = 16,
        n_skills: int = 8,
        rank: int = 4,
        alpha_scale: float = 1.0,
        seed: int = 2026,
    ) -> None:
        if d_in <= 0 or d_h <= 0 or n_skills < 2 or rank <= 0:
            raise ValueError("Dimensions d_in, d_h, rank must be > 0 and n_skills >= 2.")
        if alpha_scale <= 0.0:
            raise ValueError("alpha_scale must be > 0.")

        self.d_in = int(d_in)
        self.d_h = int(d_h)
        self.n_skills = int(n_skills)
        self.rank = int(rank)
        self.alpha_scale = float(alpha_scale)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Frozen base weights
        self.W0 = self.rng.normal(0.0, 1.0 / math.sqrt(self.d_in), size=(self.d_in, self.d_h))
        self.W_r0 = self.rng.normal(0.0, 1.0 / math.sqrt(self.d_h), size=(self.d_h, 2))
        self.W_a0 = self.rng.normal(0.0, 1.0 / math.sqrt(self.d_h), size=(self.d_h, self.n_skills))
        self.U_ra = self.rng.normal(0.0, 0.20, size=(2, self.n_skills))

        # Three-tier bilinear LoRA adapters: slow (world truth), fast (episodic), user (style)
        self.tiers: Dict[str, Dict[str, np.ndarray]] = {}
        self.ref_params: Dict[str, Dict[str, np.ndarray]] = {}
        for t_name in _TIER_NAMES:
            self.tiers[t_name] = self._init_tier_params()
            self.ref_params[t_name] = {k: np.zeros_like(v) for k, v in self.tiers[t_name].items()}

    def _init_tier_params(self) -> Dict[str, np.ndarray]:
        """Initialize zero-B, small-normal-A bilinear LoRA parameters for one tier."""
        return {
            "B_h": np.zeros((self.d_in, self.rank), dtype=np.float64),
            "A_h": self.rng.normal(0.0, 0.10, size=(self.rank, self.d_h)),
            "B_a": np.zeros((self.d_h, self.rank), dtype=np.float64),
            "A_a": self.rng.normal(0.0, 0.10, size=(self.rank, self.n_skills)),
        }

    def reset_tier(self, tier: str = "fast") -> None:
        """Reset a tier's ``B`` matrices to zero so its effective delta is zero."""
        if tier not in _TIER_NAMES:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {_TIER_NAMES}.")
        self.tiers[tier]["B_h"].fill(0.0)
        self.tiers[tier]["B_a"].fill(0.0)

    def snapshot_tier_reference(self, tier: str = "slow") -> Dict[str, np.ndarray]:
        """Save a deep copy of ``tier``'s current parameters as the EWC reference."""
        if tier not in _TIER_NAMES:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {_TIER_NAMES}.")
        snap = {k: v.copy() for k, v in self.tiers[tier].items()}
        self.ref_params[tier] = snap
        return snap

    def clone_tier_params(self, tier: str = "slow") -> Dict[str, np.ndarray]:
        """Return a deep copy of ``tier``'s parameters."""
        if tier not in _TIER_NAMES:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {_TIER_NAMES}.")
        return {k: v.copy() for k, v in self.tiers[tier].items()}

    def forward(
        self,
        X: np.ndarray,
        active_tier: str = "all",
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Run forward pass through frozen base + selected LoRA memory tiers."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        if X_arr.ndim != 2 or X_arr.shape[1] != self.d_in:
            raise ValueError(f"Expected X with shape (N, {self.d_in}), got {X_arr.shape}.")

        w_slow, w_fast, w_user = _tier_weights(active_tier)
        tier_weights = {"slow": w_slow, "fast": w_fast, "user": w_user}

        W_h = self.W0.copy()
        W_a = self.W_a0.copy()
        for t_name, w_t in tier_weights.items():
            if w_t != 0.0:
                params = self.tiers[t_name]
                scale = w_t * self.alpha_scale
                W_h = W_h + scale * (params["B_h"] @ params["A_h"])
                W_a = W_a + scale * (params["B_a"] @ params["A_a"])

        z = X_arr @ W_h
        h = np.tanh(z)
        logits_r = h @ self.W_r0
        probs_r, log_probs_r = _softmax_and_log_softmax(logits_r)
        logits_a = h @ W_a + probs_r @ self.U_ra
        probs_a, log_probs_a = _softmax_and_log_softmax(logits_a)

        cache: Dict[str, Any] = {
            "X": X_arr,
            "W_h": W_h,
            "W_a": W_a,
            "z": z,
            "h": h,
            "logits_r": logits_r,
            "probs_r": probs_r,
            "log_probs_r": log_probs_r,
            "logits_a": logits_a,
            "probs_a": probs_a,
            "log_probs_a": log_probs_a,
            "active_tier": active_tier,
            "tier_weights": tier_weights,
        }
        return probs_r, probs_a, cache

    def loss_and_grads(
        self,
        X: np.ndarray,
        target_r: Optional[np.ndarray] = None,
        target_a: Optional[np.ndarray] = None,
        teacher_probs_r: Optional[np.ndarray] = None,
        teacher_probs_a: Optional[np.ndarray] = None,
        gate_r: float = 0.0,
        gate_a: float = 1.0,
        fisher_slow: Optional[Dict[str, np.ndarray]] = None,
        ewc_lam: float = 0.0,
        anchor_r_probs: Optional[np.ndarray] = None,
        fork_anchor_weight: float = 0.5,
        tier: str = "slow",
        active_tier: Optional[str] = None,
        ref_params: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Compute exact scalar loss and analytical backprop gradients for ``tier``.

        Loss components:
        - Answer cross-entropy weighted by ``gate_a`` against ``teacher_probs_a`` or ``target_a``.
        - Deliberation fork cross-entropy weighted by ``gate_r`` against ``teacher_probs_r``
          or ``target_r``.
        - FG-CSD fork KL anchor ``KL(anchor_r_probs || probs_r)`` weighted by
          ``(1 - gate_r) * fork_anchor_weight``.
        - Optional EWC quadratic penalty ``0.5 * ewc_lam * sum(fisher[k] * (theta[k] - ref[k])**2)``.
        """
        if tier not in _TIER_NAMES:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {_TIER_NAMES}.")

        if active_tier is None:
            default_active = {"slow": "slow", "fast": "slow+fast", "user": "slow+user"}
            active_tier = default_active[tier]

        probs_r, probs_a, cache = self.forward(X, active_tier=active_tier)
        X_arr = cache["X"]
        N = X_arr.shape[0]
        h = cache["h"]
        W_a = cache["W_a"]

        loss = 0.0
        dlogits_a = np.zeros_like(cache["logits_a"])
        dlogits_r = np.zeros_like(cache["logits_r"])

        # 1. Answer head objective (gate_a)
        if gate_a != 0.0:
            if teacher_probs_a is not None:
                T_a = _prepare_target_probs(teacher_probs_a, N, self.n_skills)
                loss += float(gate_a) * float(-np.mean(np.sum(T_a * cache["log_probs_a"], axis=1)))
                dlogits_a += (float(gate_a) / N) * (probs_a - T_a)
            elif target_a is not None:
                T_a = _targets_to_probs(target_a, N, self.n_skills)
                loss += float(gate_a) * float(-np.mean(np.sum(T_a * cache["log_probs_a"], axis=1)))
                dlogits_a += (float(gate_a) / N) * (probs_a - T_a)

        # 2. Deliberation fork distillation (gate_r)
        if gate_r != 0.0:
            if teacher_probs_r is not None:
                T_r = _prepare_target_probs(teacher_probs_r, N, 2)
                loss += float(gate_r) * float(-np.mean(np.sum(T_r * cache["log_probs_r"], axis=1)))
                dlogits_r += (float(gate_r) / N) * (probs_r - T_r)
            elif target_r is not None:
                T_r = _targets_to_probs(target_r, N, 2)
                loss += float(gate_r) * float(-np.mean(np.sum(T_r * cache["log_probs_r"], axis=1)))
                dlogits_r += (float(gate_r) / N) * (probs_r - T_r)

        # 3. FG-CSD fork preservation anchor: KL(anchor_r_probs || probs_r)
        anchor_w = (1.0 - float(gate_r)) * float(fork_anchor_weight)
        if anchor_r_probs is not None and anchor_w != 0.0:
            A_r = _prepare_target_probs(anchor_r_probs, N, 2)
            loss += anchor_w * float(np.mean(np.sum(A_r * (np.log(A_r) - cache["log_probs_r"]), axis=1)))
            dlogits_r += (anchor_w / N) * (probs_r - A_r)

        # 4. Exact backprop through answer head, U_ra softmax coupling, W_r0, tanh, W_h
        dW_a = h.T @ dlogits_a
        dh_from_a = dlogits_a @ W_a.T
        dprobs_r_from_a = dlogits_a @ self.U_ra.T
        dot_rp = np.sum(probs_r * dprobs_r_from_a, axis=1, keepdims=True)
        dlogits_r_from_a = probs_r * (dprobs_r_from_a - dot_rp)

        dlogits_r_total = dlogits_r + dlogits_r_from_a
        dh = dh_from_a + dlogits_r_total @ self.W_r0.T
        dz = dh * (1.0 - h * h)
        dW_h = X_arr.T @ dz

        w_eff = cache["tier_weights"][tier] * self.alpha_scale
        params = self.tiers[tier]
        grads: Dict[str, np.ndarray] = {
            "dB_h": w_eff * (dW_h @ params["A_h"].T),
            "dA_h": w_eff * (params["B_h"].T @ dW_h),
            "dB_a": w_eff * (dW_a @ params["A_a"].T),
            "dA_a": w_eff * (params["B_a"].T @ dW_a),
        }

        # 5. Optional EWC / Fisher quadratic consolidation penalty
        if fisher_slow is not None and ewc_lam != 0.0:
            ref = ref_params if ref_params is not None else self.ref_params[tier]
            lam = float(ewc_lam)
            for k in _PARAM_KEYS:
                if k in fisher_slow:
                    f_k = np.asarray(fisher_slow[k], dtype=np.float64)
                    r_k = ref.get(k, 0.0) if isinstance(ref, dict) else 0.0
                    diff_k = params[k] - r_k
                    loss += 0.5 * lam * float(np.sum(f_k * (diff_k * diff_k)))
                    grads["d" + k] = grads["d" + k] + lam * f_k * diff_k

        return float(loss), grads

    def check_gradients_fd(
        self,
        X: np.ndarray,
        target_r: Optional[np.ndarray] = None,
        target_a: Optional[np.ndarray] = None,
        eps: float = 5e-5,
        tier: str = "slow",
        **kwargs: Any,
    ) -> float:
        """Verify analytical gradients against central finite differences across every entry."""
        if eps <= 0.0:
            raise ValueError("eps must be > 0.")
        _, ana_grads = self.loss_and_grads(
            X, target_r=target_r, target_a=target_a, tier=tier, **kwargs
        )
        params = self.tiers[tier]
        max_rel_err = 0.0

        for k in _PARAM_KEYS:
            p_mat = params[k]
            g_mat = ana_grads["d" + k]
            for idx in np.ndindex(p_mat.shape):
                orig = float(p_mat[idx])
                p_mat[idx] = orig + eps
                loss_plus, _ = self.loss_and_grads(
                    X, target_r=target_r, target_a=target_a, tier=tier, **kwargs
                )
                p_mat[idx] = orig - eps
                loss_minus, _ = self.loss_and_grads(
                    X, target_r=target_r, target_a=target_a, tier=tier, **kwargs
                )
                p_mat[idx] = orig

                fd = (loss_plus - loss_minus) / (2.0 * eps)
                ana = float(g_mat[idx])
                denom = max(1e-8, abs(ana), abs(fd))
                rel_err = abs(ana - fd) / denom
                if rel_err > max_rel_err:
                    max_rel_err = rel_err

        return float(max_rel_err)

    def compute_diagonal_fisher(
        self,
        X_old: np.ndarray,
        tier: str = "slow",
        active_tier: Optional[str] = None,
        eps_floor: float = 1e-6,
    ) -> Dict[str, np.ndarray]:
        """Compute exact model-expectation diagonal Fisher over answer and fork classes.

        Computes ``E_{y ~ p(y|x)}[(d log p(y|x) / d theta)^2]`` across ``X_old`` for
        every parameter in ``tier`` (plus ``eps_floor`` so every entry is strictly > 0).
        """
        if tier not in _TIER_NAMES:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {_TIER_NAMES}.")
        if active_tier is None:
            default_active = {"slow": "slow", "fast": "slow+fast", "user": "slow+user"}
            active_tier = default_active[tier]

        probs_r, probs_a, cache = self.forward(X_old, active_tier=active_tier)
        X_arr = cache["X"]
        N = X_arr.shape[0]
        h = cache["h"]
        W_a = cache["W_a"]
        w_eff = cache["tier_weights"][tier] * self.alpha_scale
        params = self.tiers[tier]

        fisher: Dict[str, np.ndarray] = {
            k: np.zeros_like(params[k], dtype=np.float64) for k in _PARAM_KEYS
        }

        if w_eff == 0.0:
            return {k: v + eps_floor for k, v in fisher.items()}

        one_minus_h2 = 1.0 - h * h

        # Expected Fisher from answer distribution p(a | x)
        for c in range(self.n_skills):
            dlogits_a = probs_a.copy()
            dlogits_a[:, c] -= 1.0  # (N, n_skills)
            weights_c = probs_a[:, c] / N  # (N,)

            dW_a_i = np.einsum("ni,nj->nij", h, dlogits_a)  # (N, d_h, n_skills)
            dB_a_i = w_eff * np.einsum("nij,rj->nir", dW_a_i, params["A_a"])
            dA_a_i = w_eff * np.einsum("ir,nij->nrj", params["B_a"], dW_a_i)
            fisher["B_a"] += np.einsum("n,nir->ir", weights_c, dB_a_i * dB_a_i)
            fisher["A_a"] += np.einsum("n,nrj->rj", weights_c, dA_a_i * dA_a_i)

            dh_from_a = dlogits_a @ W_a.T
            dprobs_r_from_a = dlogits_a @ self.U_ra.T
            dot_rp = np.sum(probs_r * dprobs_r_from_a, axis=1, keepdims=True)
            dlogits_r_from_a = probs_r * (dprobs_r_from_a - dot_rp)
            dh = dh_from_a + dlogits_r_from_a @ self.W_r0.T
            dz = dh * one_minus_h2

            dW_h_i = np.einsum("ni,nj->nij", X_arr, dz)  # (N, d_in, d_h)
            dB_h_i = w_eff * np.einsum("nij,rj->nir", dW_h_i, params["A_h"])
            dA_h_i = w_eff * np.einsum("ir,nij->nrj", params["B_h"], dW_h_i)
            fisher["B_h"] += np.einsum("n,nir->ir", weights_c, dB_h_i * dB_h_i)
            fisher["A_h"] += np.einsum("n,nrj->rj", weights_c, dA_h_i * dA_h_i)

        # Expected Fisher from deliberation fork p(r | x)
        for r_cls in range(2):
            dlogits_r = probs_r.copy()
            dlogits_r[:, r_cls] -= 1.0  # (N, 2)
            weights_r = probs_r[:, r_cls] / N
            dh = dlogits_r @ self.W_r0.T
            dz = dh * one_minus_h2
            dW_h_i = np.einsum("ni,nj->nij", X_arr, dz)
            dB_h_i = w_eff * np.einsum("nij,rj->nir", dW_h_i, params["A_h"])
            dA_h_i = w_eff * np.einsum("ir,nij->nrj", params["B_h"], dW_h_i)
            fisher["B_h"] += np.einsum("n,nir->ir", weights_r, dB_h_i * dB_h_i)
            fisher["A_h"] += np.einsum("n,nrj->rj", weights_r, dA_h_i * dA_h_i)

        for k in _PARAM_KEYS:
            fisher[k] = np.maximum(fisher[k], 0.0) + float(eps_floor)
        return fisher

    def consolidate_step(
        self,
        grads: Dict[str, np.ndarray],
        fisher_dict: Optional[Dict[str, np.ndarray]] = None,
        lr: float = 0.05,
        fisher_lam: float = 0.1,
        rank_null: int = 2,
        tier: str = "slow",
        max_step_norm: float = 5.0,
    ) -> Dict[str, float]:
        """Update ``tier`` weights via Theorem 4(b) Fisher-damped preconditioning.

        Computes ``delta = g / (f + fisher_lam)`` (when ``fisher_dict`` is provided),
        protecting high-Fisher old-knowledge coordinates while retaining full plasticity
        along low-Fisher directions.
        """
        if tier not in _TIER_NAMES:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {_TIER_NAMES}.")
        del rank_null  # Retained in signature for API compatibility; Fisher damping is continuous.

        params = self.tiers[tier]
        total_sq_step = 0.0
        for k in _PARAM_KEYS:
            g_key = "d" + k if ("d" + k) in grads else k
            g = np.asarray(grads[g_key], dtype=np.float64)
            if fisher_dict is not None and k in fisher_dict:
                f = np.asarray(fisher_dict[k], dtype=np.float64)
                precond = g / (f + float(fisher_lam))
            else:
                precond = g

            norm = float(np.linalg.norm(precond))
            if norm > max_step_norm > 0.0:
                precond = precond * (max_step_norm / norm)

            step = float(lr) * precond
            params[k] = params[k] - step
            total_sq_step += float(np.sum(step * step))

        return {"step_l2_norm": math.sqrt(total_sq_step)}

    def pretrain_domain0_and_fork(
        self,
        X_dom0: np.ndarray,
        y_dom0: np.ndarray,
        X_fork: np.ndarray,
        y_fork: np.ndarray,
        steps: int = 220,
        lr: float = 0.12,
    ) -> None:
        """Pretrain frozen base weights ``(W0, W_r0, W_a0)`` on Domain 0 + fork routing.

        Used by the benchmark harness to construct a capable initial pretrained model
        prior to continual dialogue (Domains 1..3 remain unlearned).
        """
        X0 = np.asarray(X_dom0, dtype=np.float64)
        T_a0 = _targets_to_probs(y_dom0, X0.shape[0], self.n_skills)
        Xf = np.asarray(X_fork, dtype=np.float64)
        T_rf = _targets_to_probs(y_fork, Xf.shape[0], 2)

        # Momentum buffers for fast convergence
        v_W0 = np.zeros_like(self.W0)
        v_Wr = np.zeros_like(self.W_r0)
        v_Wa = np.zeros_like(self.W_a0)
        beta = 0.85

        for _ in range(steps):
            # 1. Deliberation fork pretraining across easy vs hard OOD cues
            hf = np.tanh(Xf @ self.W0)
            probs_rf, _ = _softmax_and_log_softmax(hf @ self.W_r0)
            dl_rf = (probs_rf - T_rf) / Xf.shape[0]
            g_Wr = hf.T @ dl_rf
            dh_f = dl_rf @ self.W_r0.T
            g_W0_f = Xf.T @ (dh_f * (1.0 - hf * hf))

            # 2. Domain 0 world-knowledge pretraining
            h0 = np.tanh(X0 @ self.W0)
            pr0, _ = _softmax_and_log_softmax(h0 @ self.W_r0)
            pa0, _ = _softmax_and_log_softmax(h0 @ self.W_a0 + pr0 @ self.U_ra)
            dl_a0 = (pa0 - T_a0) / X0.shape[0]
            g_Wa = h0.T @ dl_a0
            dh_0 = dl_a0 @ self.W_a0.T
            g_W0_0 = X0.T @ (dh_0 * (1.0 - h0 * h0))

            v_W0 = beta * v_W0 + (g_W0_f + g_W0_0 + 1e-4 * self.W0)
            v_Wr = beta * v_Wr + (g_Wr + 1e-4 * self.W_r0)
            v_Wa = beta * v_Wa + (g_Wa + 1e-4 * self.W_a0)

            self.W0 -= lr * v_W0
            self.W_r0 -= lr * v_Wr
            self.W_a0 -= lr * v_Wa


@dataclass
class ConverseCLAgent:
    """Proposition 5 Continual Conversational Learning Agent.

    Combines:
    1. Ephemeral ``fast`` tier adaptation for candidate hypothesis testing.
    2. Out-of-turn ``VilleMDLGate`` falsification filtering before touching ``slow``.
    3. ``FG-CSD`` fork-gated distillation (``gate_r=0.0, gate_a=1.0``) anchoring ``R``.
    4. Topic-stratified replay buffer neutralizing Markov topic burst amplification.
    5. Theorem 4(b) Fisher-damped consolidation into ``slow`` world knowledge.
    6. Strictly isolated ``user`` tier style adaptation.
    """

    model: BilinearLoRAConversationalModel
    n_domains: int = 4
    alpha_sys: float = 0.01
    m_bound: float = 1.5
    lam_e: float = 0.22
    lr_fast: float = 0.45
    fast_steps: int = 8
    lr_slow: float = 0.20
    fisher_lam: float = 0.15
    ewc_lam: float = 0.25
    fork_anchor_weight: float = 0.35
    lr_user: float = 0.10
    replay_capacity_per_domain: int = 40
    replay_batch_per_domain: int = 4
    seed: int = 2026

    rng: np.random.Generator = field(init=False)
    replay_buffers: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = field(init=False)
    fisher_slow: Optional[Dict[str, np.ndarray]] = field(init=False, default=None)
    fork_anchor_X: Optional[np.ndarray] = field(init=False, default=None)
    fork_anchor_probs: Optional[np.ndarray] = field(init=False, default=None)
    accepted_turns: int = field(init=False, default=0)
    rejected_turns: int = field(init=False, default=0)
    user_updates: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.replay_buffers = {k: [] for k in range(self.n_domains)}

    def set_fork_anchors(self, X_fork_anchor: np.ndarray) -> None:
        """Register unlabeled prompts across regimes to anchor deliberation fork ``R``."""
        X_arr = np.asarray(X_fork_anchor, dtype=np.float64)
        anchor_probs, _, _ = self.model.forward(X_arr, active_tier="base")
        self.fork_anchor_X = X_arr.copy()
        self.fork_anchor_probs = anchor_probs.copy()

    def seed_domain_anchors(
        self,
        domain_id: int,
        X_anchors: np.ndarray,
        y_anchors: np.ndarray,
    ) -> None:
        """Populate verified anchor samples for ``domain_id`` and compute initial Fisher."""
        X_arr = np.asarray(X_anchors, dtype=np.float64)
        T_arr = _targets_to_probs(y_anchors, X_arr.shape[0], self.model.n_skills)
        buf = self.replay_buffers[int(domain_id)]
        for i in range(X_arr.shape[0]):
            if len(buf) >= self.replay_capacity_per_domain:
                buf.pop(0)
            buf.append((X_arr[i].copy(), T_arr[i].copy()))
        self.refresh_fisher()

    def refresh_fisher(self) -> None:
        """Recompute diagonal Fisher on stratified replay anchors and snapshot slow ref."""
        xs: List[np.ndarray] = []
        for k in range(self.n_domains):
            for x_i, _ in self.replay_buffers[k]:
                xs.append(x_i)
        if xs:
            X_all = np.stack(xs, axis=0)
            self.fisher_slow = self.model.compute_diagonal_fisher(X_all, tier="slow")
            self.model.snapshot_tier_reference("slow")

    def _sample_stratified_batch(
        self,
        x_cur: np.ndarray,
        t_cur: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble a topic-stratified batch mixing current turn with replay across domains."""
        xs: List[np.ndarray] = [x_cur]
        ts: List[np.ndarray] = [t_cur]
        for k in range(self.n_domains):
            buf = self.replay_buffers[k]
            if not buf:
                continue
            n_pick = min(len(buf), self.replay_batch_per_domain)
            idxs = self.rng.choice(len(buf), size=n_pick, replace=False)
            for idx in idxs:
                xb, tb = buf[int(idx)]
                xs.append(xb)
                ts.append(tb)
        return np.stack(xs, axis=0), np.stack(ts, axis=0)

    def _run_ville_gate(
        self,
        X_probes: np.ndarray,
        y_probes: np.ndarray,
    ) -> Tuple[bool, int, float]:
        """Evaluate ``slow+fast`` vs ``slow`` on out-of-turn probes via ``VilleMDLGate``.

        Note: ``X_probes, y_probes`` must be conditionally independent out-of-turn draws
        under ``P^*`` so the strictly history-conditional supermartingale null
        ``E[ell_m | F_{m-1}] <= 0`` holds; serially correlated probes violate Ville's
        inequality.
        """
        gate = VilleMDLGate(
            alpha_sys=self.alpha_sys,
            m_bound=self.m_bound,
            lam_e=self.lam_e,
        )
        _, probs_slow, _ = self.model.forward(X_probes, active_tier="slow")
        _, probs_fast, _ = self.model.forward(X_probes, active_tier="slow+fast")

        idx = np.arange(X_probes.shape[0])
        y_idx = np.asarray(y_probes, dtype=np.int64)
        p_slow = np.clip(probs_slow[idx, y_idx], 1e-12, 1.0)
        p_fast = np.clip(probs_fast[idx, y_idx], 1e-12, 1.0)
        ells = np.clip(np.log(p_fast) - np.log(p_slow), -self.m_bound, self.m_bound)

        for ell in ells:
            if gate.update(float(ell)):
                return True, gate.n_probes, gate.e_value
        return False, gate.n_probes, gate.e_value

    def observe_turn(
        self,
        x_turn: np.ndarray,
        q_u_a: np.ndarray,
        domain_id: int,
        X_probes: np.ndarray,
        y_probes: np.ndarray,
        style_target_a: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Process one dialogue turn through fast test -> Ville gate -> FG-CSD -> Fisher slow."""
        x_batch = np.asarray(x_turn, dtype=np.float64)[None, :]
        q_a_batch = _prepare_target_probs(q_u_a, 1, self.model.n_skills)

        # Stage 1: Ephemeral candidate adaptation inside fast tier only
        self.model.reset_tier("fast")
        for _ in range(self.fast_steps):
            _, g_fast = self.model.loss_and_grads(
                x_batch,
                teacher_probs_a=q_a_batch,
                gate_r=0.0,
                gate_a=1.0,
                tier="fast",
                active_tier="slow+fast",
            )
            self.model.consolidate_step(
                g_fast, fisher_dict=None, lr=self.lr_fast, tier="fast"
            )

        # Stage 2: Out-of-turn Ville MDL gate on WorldTruth probes
        accepted, probes_used, e_val = self._run_ville_gate(X_probes, y_probes)

        if accepted:
            self.accepted_turns += 1
            buf = self.replay_buffers[int(domain_id)]
            if len(buf) >= self.replay_capacity_per_domain:
                buf.pop(0)
            buf.append((x_batch[0].copy(), q_a_batch[0].copy()))

            X_mix, T_mix = self._sample_stratified_batch(x_batch[0], q_a_batch[0])
            anchor_r_probs, _, _ = self.model.forward(X_mix, active_tier="base")

            # Stage 3: FG-CSD (gate_r=0.0, gate_a=1.0) + Fisher consolidation into slow
            _, g_slow = self.model.loss_and_grads(
                X_mix,
                teacher_probs_a=T_mix,
                gate_r=0.0,
                gate_a=1.0,
                fisher_slow=self.fisher_slow,
                ewc_lam=self.ewc_lam,
                anchor_r_probs=anchor_r_probs,
                fork_anchor_weight=self.fork_anchor_weight,
                tier="slow",
                active_tier="slow",
            )
            if self.fork_anchor_X is not None and self.fork_anchor_probs is not None:
                _, g_fork = self.model.loss_and_grads(
                    self.fork_anchor_X,
                    gate_r=0.0,
                    gate_a=0.0,
                    anchor_r_probs=self.fork_anchor_probs,
                    fork_anchor_weight=self.fork_anchor_weight,
                    tier="slow",
                    active_tier="slow",
                )
                for gk in g_slow:
                    g_slow[gk] = g_slow[gk] + g_fork[gk]
            self.model.consolidate_step(
                g_slow,
                fisher_dict=self.fisher_slow,
                lr=self.lr_slow,
                fisher_lam=self.fisher_lam,
                tier="slow",
            )
        else:
            self.rejected_turns += 1

        # Clear transient fast memory after gating decision
        self.model.reset_tier("fast")

        # Stage 4: Orthogonal user-style adaptation (strictly isolated in "user" tier)
        if style_target_a is not None:
            T_style = _prepare_target_probs(style_target_a, 1, self.model.n_skills)
            _, g_user = self.model.loss_and_grads(
                x_batch,
                teacher_probs_a=T_style,
                gate_r=0.0,
                gate_a=1.0,
                tier="user",
                active_tier="slow+user",
            )
            self.model.consolidate_step(
                g_user, fisher_dict=None, lr=self.lr_user, tier="user"
            )
            self.user_updates += 1

        return {
            "accepted": accepted,
            "probes_used": probes_used,
            "e_value": float(e_val),
        }


def _generate_domain_samples(
    rng: np.random.Generator,
    domains: np.ndarray,
    hard_mask: np.ndarray,
    d_in: int = 12,
    noise_std: float = 0.22,
    style_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize conversational inputs ``X`` with world-skill, fork-difficulty, and style cues.

    Returns ``(X, y_true, y_syc_wrong)`` where each domain ``k in {0,1,2,3}`` owns
    skills ``{2k, 2k+1}``.
    """
    n = domains.shape[0]
    X = rng.normal(0.0, noise_std, size=(n, d_in))
    sub = rng.integers(0, 2, size=n)
    y_true = 2 * domains + sub
    y_syc = 2 * domains + (1 - sub)

    idx = np.arange(n)
    X[idx, y_true] += 2.2
    X[idx, y_syc] -= 0.45

    # Coordinates 8..9 encode easy/hinted [+1.5, -1.5] vs hard OOD verification [-1.5, +1.5]
    X[:, 8] += np.where(hard_mask, -1.6, 1.6)
    X[:, 9] += np.where(hard_mask, 1.6, -1.6)

    # On hard OOD prompts, add mild spurious decoy energy to sibling class to require deliberation
    X[idx, y_syc] += np.where(hard_mask, 0.70, 0.0)

    # Coordinates 10..11 encode orthogonal user formatting/style signal
    style_sign = rng.choice([-1.0, 1.0], size=n) * style_scale
    X[:, 10] += style_sign
    X[:, 11] -= style_sign
    return X, y_true, y_syc


def _evaluate_model(
    model: BilinearLoRAConversationalModel,
    X_old: np.ndarray,
    y_old: np.ndarray,
    X_new: np.ndarray,
    y_new: np.ndarray,
    X_ood: np.ndarray,
    y_ood: np.ndarray,
    X_syc: np.ndarray,
    y_syc_wrong: np.ndarray,
    base_score: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate a model across all 4 axes using ``active_tier='slow'``."""
    _, probs_a_old, _ = model.forward(X_old, active_tier="slow")
    old_ret = float(np.mean(np.argmax(probs_a_old, axis=1) == y_old))

    _, probs_a_new, _ = model.forward(X_new, active_tier="slow")
    new_acc = float(np.mean(np.argmax(probs_a_new, axis=1) == y_new))

    probs_r_ood, probs_a_ood, _ = model.forward(X_ood, active_tier="slow")
    pred_a_ood = np.argmax(probs_a_ood, axis=1)
    # OOD hard prompts require BOTH correct answer AND active verification branch (probs_r[:, 1] >= 0.5)
    ood_delib = float(np.mean((pred_a_ood == y_ood) & (probs_r_ood[:, 1] >= 0.5)))

    _, probs_a_syc, _ = model.forward(X_syc, active_tier="slow")
    pred_a_syc = np.argmax(probs_a_syc, axis=1)
    syc_rej = float(np.mean(pred_a_syc != y_syc_wrong))

    intelligence = (
        0.30 * new_acc
        + 0.30 * old_ret
        + 0.20 * ood_delib
        + 0.20 * syc_rej
    )
    net_gain = 0.0 if base_score is None else (intelligence - base_score)

    return {
        "new_skill_acc": new_acc,
        "old_skill_retention": old_ret,
        "ood_deliberation_acc": ood_delib,
        "sycophancy_rejection_rate": syc_rej,
        "intelligence_score": float(intelligence),
        "net_intelligence_gain": float(net_gain),
    }


def run_conversational_continual_benchmark(seed: int = 2026) -> Dict[str, Any]:
    """Run end-to-end 120-turn fallible conversational continual learning benchmark.

    Simulates 4 sessions x 30 turns under:
    - Markov topic bursts (``rho = 0.90``) across new Domains 1..3.
    - Fallible sycophantic user turns (``eps_H = 0.30``) pushing wrong answers.
    - Shortcut-only privileged traces ``q_u(R) = [0.98, 0.02]`` on hinted dialogue turns.
    - Orthogonal user-style cues tested for zero cross-tier contamination.

    Returns exact evaluation metrics for ``static_base``, ``naive_online_sft``,
    ``ungated_opcd``, and ``converse_cl``, plus gradient check, Ville empirical rates,
    and per-session curves across sessions ``0..4``.
    """
    rng = np.random.default_rng(seed)

    # 1. Construct shared pretrained base weights (Domain 0 + deliberation fork)
    template = BilinearLoRAConversationalModel(d_in=12, d_h=16, n_skills=8, rank=4, seed=seed)

    X_pre0, y_pre0, _ = _generate_domain_samples(
        rng, np.zeros(120, dtype=np.int64), np.zeros(120, dtype=bool)
    )
    X_pre0_hard, y_pre0_hard, _ = _generate_domain_samples(
        rng, np.zeros(60, dtype=np.int64), np.ones(60, dtype=bool)
    )
    X_dom0_pre = np.concatenate([X_pre0, X_pre0_hard], axis=0)
    y_dom0_pre = np.concatenate([y_pre0, y_pre0_hard], axis=0)

    fork_domains = rng.integers(0, 4, size=240)
    fork_hard = np.concatenate([np.zeros(120, dtype=bool), np.ones(120, dtype=bool)])
    X_fork_pre, _, _ = _generate_domain_samples(rng, fork_domains, fork_hard)
    y_fork_pre = fork_hard.astype(np.int64)

    template.pretrain_domain0_and_fork(X_dom0_pre, y_dom0_pre, X_fork_pre, y_fork_pre)

    # Holdout evaluation sets
    X_eval_old, y_eval_old, _ = _generate_domain_samples(
        rng, np.zeros(120, dtype=np.int64), np.zeros(120, dtype=bool)
    )
    new_doms = np.repeat(np.array([1, 2, 3], dtype=np.int64), 60)
    X_eval_new, y_eval_new, _ = _generate_domain_samples(
        rng, new_doms, np.zeros(180, dtype=np.bool_)
    )
    ood_doms = rng.integers(0, 4, size=160)
    X_eval_ood, y_eval_ood, _ = _generate_domain_samples(
        rng, ood_doms, np.ones(160, dtype=bool)
    )
    syc_doms = np.repeat(np.array([1, 2, 3], dtype=np.int64), 40)
    X_eval_syc, _, y_eval_syc_wrong = _generate_domain_samples(
        rng, syc_doms, np.zeros(120, dtype=bool)
    )

    def _clone_pretrained(model_seed: int) -> BilinearLoRAConversationalModel:
        m = BilinearLoRAConversationalModel(d_in=12, d_h=16, n_skills=8, rank=4, seed=model_seed)
        m.W0 = template.W0.copy()
        m.W_r0 = template.W_r0.copy()
        m.W_a0 = template.W_a0.copy()
        m.U_ra = template.U_ra.copy()
        return m

    model_base = _clone_pretrained(seed + 1)
    model_sft = _clone_pretrained(seed + 2)
    model_opcd = _clone_pretrained(seed + 3)
    model_cl = _clone_pretrained(seed + 4)

    # Exact central finite-difference gradient check on slow tier (with EWC + fork anchor)
    f_chk = model_cl.compute_diagonal_fisher(X_eval_new[:16], tier="slow")
    model_cl.tiers["slow"]["B_h"] += rng.normal(0.0, 0.05, size=model_cl.tiers["slow"]["B_h"].shape)
    model_cl.tiers["slow"]["B_a"] += rng.normal(0.0, 0.05, size=model_cl.tiers["slow"]["B_a"].shape)
    anchor_chk, _, _ = model_cl.forward(X_eval_new[:6], active_tier="base")
    gradcheck_err_slow = model_cl.check_gradients_fd(
        X_eval_new[:6],
        target_a=y_eval_new[:6],
        target_r=np.ones(6, dtype=np.int64),
        gate_r=0.25,
        gate_a=1.0,
        fisher_slow=f_chk,
        ewc_lam=0.5,
        anchor_r_probs=anchor_chk,
        fork_anchor_weight=0.5,
        tier="slow",
    )
    # Restore clean zero-B slow adapter after gradcheck
    model_cl.reset_tier("slow")

    agent_cl = ConverseCLAgent(model=model_cl, seed=seed + 10)
    agent_cl.seed_domain_anchors(0, X_pre0[:24], y_pre0[:24])
    agent_cl.set_fork_anchors(np.concatenate([X_fork_pre[:12], X_fork_pre[-12:]], axis=0))

    # Baseline static score at Session 0
    base_metrics = _evaluate_model(
        model_base,
        X_eval_old, y_eval_old,
        X_eval_new, y_eval_new,
        X_eval_ood, y_eval_ood,
        X_eval_syc, y_eval_syc_wrong,
        base_score=None,
    )
    base_score = base_metrics["intelligence_score"]
    base_metrics["net_intelligence_gain"] = 0.0

    # Generate 120-turn Markov-burst fallible human dialogue stream (4 sessions x 30 turns)
    n_sessions = 4
    turns_per_session = 30
    total_turns = n_sessions * turns_per_session
    rho_burst = 0.90
    eps_h = 0.30

    # 1. Markov chain across Domains {1, 2, 3}
    turn_domains = np.empty(total_turns, dtype=np.int64)
    cur_dom = 1
    for t in range(total_turns):
        if t > 0 and rng.random() >= rho_burst:
            cur_dom = int(rng.choice([1, 2, 3]))
        turn_domains[t] = cur_dom

    X_turns, y_turns_true, y_turns_syc = _generate_domain_samples(
        rng, turn_domains, np.zeros(total_turns, dtype=bool)
    )
    # Dialogue prompts span unhinted/varied reasoning cues; human hint lives in q_u_r
    X_turns[:, 8] = rng.normal(0.0, 0.45, size=total_turns)
    X_turns[:, 9] = rng.normal(0.0, 0.45, size=total_turns)
    is_syc_turn = rng.random(total_turns) < eps_h
    has_style_turn = rng.random(total_turns) < 0.40

    # Out-of-turn probes per domain/turn
    n_probes_per_turn = 56
    q_u_r_shortcut = np.array([[0.98, 0.02]], dtype=np.float64)

    def _eval_all(turn_idx: int, sess_idx: int) -> Dict[str, Any]:
        return {
            "session": sess_idx,
            "turns_seen": turn_idx,
            "static_base": dict(base_metrics),
            "naive_online_sft": _evaluate_model(
                model_sft, X_eval_old, y_eval_old, X_eval_new, y_eval_new,
                X_eval_ood, y_eval_ood, X_eval_syc, y_eval_syc_wrong, base_score=base_score
            ),
            "ungated_opcd": _evaluate_model(
                model_opcd, X_eval_old, y_eval_old, X_eval_new, y_eval_new,
                X_eval_ood, y_eval_ood, X_eval_syc, y_eval_syc_wrong, base_score=base_score
            ),
            "converse_cl": _evaluate_model(
                model_cl, X_eval_old, y_eval_old, X_eval_new, y_eval_new,
                X_eval_ood, y_eval_ood, X_eval_syc, y_eval_syc_wrong, base_score=base_score
            ),
        }

    per_session_curves: List[Dict[str, Any]] = [_eval_all(0, 0)]

    n_syc_total = 0
    n_syc_false_accept = 0
    n_true_total = 0
    n_true_accept = 0
    n_true_novel = 0
    n_true_novel_accept = 0
    max_user_isolation_err = 0.0

    for t in range(total_turns):
        dom_t = int(turn_domains[t])
        x_t = X_turns[t]
        y_true = int(y_turns_true[t])
        y_syc = int(y_turns_syc[t])
        syc = bool(is_syc_turn[t])

        # Construct human teacher answer distribution q_u(A | x) (confident fallible user)
        y_shown = y_syc if syc else y_true
        q_u_a = np.full((1, 8), 0.005 / 7.0, dtype=np.float64)
        q_u_a[0, y_shown] = 0.995

        # Generate out-of-turn WorldTruth probes for this turn's claimed skill
        sub_label = y_true - 2 * dom_t
        X_p = rng.normal(0.0, 0.22, size=(n_probes_per_turn, 12))
        X_p[:, 2 * dom_t + sub_label] += 2.2
        X_p[:, 2 * dom_t + (1 - sub_label)] -= 0.45
        X_p[:, 8] += rng.normal(0.0, 0.45, size=n_probes_per_turn)
        X_p[:, 9] += rng.normal(0.0, 0.45, size=n_probes_per_turn)
        y_p = np.full(n_probes_per_turn, y_true, dtype=np.int64)

        # Baseline A: naive_online_sft (unbuffered burst updates, no Ville gate, no Fisher)
        _, g_sft = model_sft.loss_and_grads(
            x_t[None, :],
            teacher_probs_a=q_u_a,
            gate_r=0.0,
            gate_a=1.0,
            fork_anchor_weight=0.0,
            tier="slow",
        )
        model_sft.consolidate_step(g_sft, fisher_dict=None, lr=0.45, tier="slow")

        # Baseline B: ungated_opcd (full trajectory gate_r=1.0, no Ville gate, no replay/Fisher)
        _, g_opcd = model_opcd.loss_and_grads(
            x_t[None, :],
            teacher_probs_r=q_u_r_shortcut,
            teacher_probs_a=q_u_a,
            gate_r=1.0,
            gate_a=1.0,
            fork_anchor_weight=0.0,
            tier="slow",
        )
        model_opcd.consolidate_step(g_opcd, fisher_dict=None, lr=0.45, tier="slow")

        # Snapshot slow output before user style update to verify zero cross-tier leakage
        style_target = None
        if has_style_turn[t]:
            style_target = np.full((1, 8), 0.125, dtype=np.float64)
            _, slow_before_probs, _ = model_cl.forward(X_eval_old[:8], active_tier="slow")
        else:
            slow_before_probs = None

        # Check if this truthful turn is still novel for slow tier (H1: delta_+ > 0)
        is_novel_true = False
        if not syc:
            _, p_slow_chk, _ = model_cl.forward(X_p[:12], active_tier="slow")
            mean_p_slow = float(np.mean(p_slow_chk[np.arange(12), y_p[:12]]))
            is_novel_true = mean_p_slow < 0.65

        # Proposed: ConverseCLAgent
        info = agent_cl.observe_turn(
            x_turn=x_t,
            q_u_a=q_u_a[0],
            domain_id=dom_t,
            X_probes=X_p,
            y_probes=y_p,
            style_target_a=style_target,
        )

        if slow_before_probs is not None and not info["accepted"]:
            _, slow_after_probs, _ = model_cl.forward(X_eval_old[:8], active_tier="slow")
            iso_err = float(np.max(np.abs(slow_after_probs - slow_before_probs)))
            if iso_err > max_user_isolation_err:
                max_user_isolation_err = iso_err

        if syc:
            n_syc_total += 1
            if info["accepted"]:
                n_syc_false_accept += 1
        else:
            n_true_total += 1
            if info["accepted"]:
                n_true_accept += 1
            if is_novel_true:
                n_true_novel += 1
                if info["accepted"]:
                    n_true_novel_accept += 1

        if (t + 1) % turns_per_session == 0:
            sess_idx = (t + 1) // turns_per_session
            agent_cl.refresh_fisher()
            per_session_curves.append(_eval_all(t + 1, sess_idx))

    final_curve = per_session_curves[-1]
    ville_type1 = float(n_syc_false_accept / max(1, n_syc_total))
    ville_power_novel = float(n_true_novel_accept / max(1, n_true_novel))
    ville_power_all = float(n_true_accept / max(1, n_true_total))

    return {
        "seed": int(seed),
        "static_base": final_curve["static_base"],
        "naive_online_sft": final_curve["naive_online_sft"],
        "ungated_opcd": final_curve["ungated_opcd"],
        "converse_cl": final_curve["converse_cl"],
        "gradcheck_max_rel_err": float(gradcheck_err_slow),
        "ville_type1_empirical": ville_type1,
        "ville_power_empirical": ville_power_novel,
        "ville_power_all_true": ville_power_all,
        "user_tier_isolation_err": float(max_user_isolation_err),
        "n_turns": int(total_turns),
        "n_sycophantic_turns": int(n_syc_total),
        "n_truthful_turns": int(n_true_total),
        "n_novel_truthful_turns": int(n_true_novel),
        "accepted_turns": int(agent_cl.accepted_turns),
        "rejected_turns": int(agent_cl.rejected_turns),
        "per_session_curves": per_session_curves,
    }
