"""Pure-NumPy COSTAR-SI continual self-improvement engine (Proposition 5).

Implements:
- ``CompositionalLoRAPolicy``: two-layer MLP trunk with frozen pretrained base
  weights ``(W1_base, b1_base, W2_base, b2_base)``, rank-``r`` trainable LoRA
  factors ``(B1, A1, B2, A2)`` scaled by ``alpha_lora / rank``, optional Theorem 1(c)
  mixture anchor ``pi_mix = (1 - eps_anchor) * pi_theta + eps_anchor * pi_base``
  with exact mixture-Jacobian backpropagation, per-sample score gradients, and
  unbiased contrastive log-odds gradients.
- ``verify_policy_gradients_fd``: exact central finite-difference verification
  checking both flattened tensor L2 relative error (< 1e-7) and per-coordinate
  scalar relative error (< 1e-5) for ``eps_anchor == 0`` and ``eps_anchor > 0``.
- ``COSTARSIController``: encapsulates Theorem 1(c) mixture anchoring,
  Theorem 2 Stop-on-Signal sampling + unbiased ``g_pair`` + Bang-per-FLOP
  curriculum, Theorem 3 local verifiable bridge factorization (chunk size ``k=2``),
  and Theorem 4 lifecycle optimal stopping ``p*(Q)``.
- ``run_costar_si_lifecycle_benchmark``: end-to-end N=48 task (16 Easy L=1,
  16 Hard Boundary L=1, 16 Compositional L=6) benchmark over Q=50,000 queries
  at 95% reliability comparing ``static_small_1x``, ``static_large_10x``,
  ``naive_uniform_grpo``, ``monolithic_sos``, and ``costar_si``.

Zero PyTorch imports; pure NumPy + standard library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PARAM_KEYS: Tuple[str, ...] = ("B1", "A1", "B2", "A2")


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def _kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise KL(p || q) in nats for 2D probability arrays."""
    p_safe = np.clip(p, 1e-300, 1.0)
    q_safe = np.clip(q, 1e-300, 1.0)
    return np.sum(p_safe * (np.log(p_safe) - np.log(q_safe)), axis=1)


def _bang_per_flop_index(p: float, cost: float = 1.0, eta_eff: float = 1.0) -> float:
    """Theorem 2(c) Bang-per-FLOP index I(p) = (eta_eff/cost) * p^2 (1-p)^2 / (1-p+p^2)."""
    p_c = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return (float(eta_eff) / max(float(cost), 1e-12)) * (
        (p_c * p_c * (1.0 - p_c) * (1.0 - p_c)) / (1.0 - p_c + p_c * p_c)
    )


def _optimal_lifecycle_target_p(
    q_queries: float,
    p0: float,
    p_max: float,
    kappa_tr: float,
    c_inf: float,
    eps_fail: float,
) -> float:
    """Theorem 4 exact two-phase optimal lifecycle target p*(Q)."""
    p0_c = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    p_max_c = min(max(float(p_max), p0_c), 1.0 - 1e-6)
    lam = (float(q_queries) * float(c_inf) * (1.0 - float(eps_fail))) / max(float(kappa_tr), 1e-12)
    g_p0 = (1.0 - p0_c + p0_c * p0_c) / ((1.0 - p0_c) ** 2)
    if lam <= g_p0:
        return p0_c
    disc = max(0.0, 4.0 * lam - 3.0)
    p_star = 1.0 - 2.0 / (1.0 + math.sqrt(disc))
    return float(min(p_max_c, max(p0_c, p_star)))


class CompositionalLoRAPolicy:
    """Two-layer MLP LoRA policy over (task embedding X, step embedding S).

    Architecture:
    - Frozen base trunk: ``W1_base`` ``((d_in + d_step) x d_hidden)``,
      ``b1_base`` ``(d_hidden,)``, ``W2_base`` ``(d_hidden x n_actions)``,
      ``b2_base`` ``(n_actions,)``.
    - Trainable rank-``r`` LoRA adapters: ``B1``, ``A1``, ``B2``, ``A2`` with
      scaling ``alpha_lora / rank``.
    - Mixture-anchored policy: ``pi_mix = (1 - eps_anchor) * pi_tilde + eps_anchor * pi_base``.
    """

    def __init__(
        self,
        d_in: int = 56,
        d_step: int = 8,
        d_hidden: int = 96,
        n_actions: int = 8,
        rank: int = 32,
        alpha_lora: float = 16.0,
        seed: int = 2026,
    ) -> None:
        if d_in <= 0 or d_step <= 0 or d_hidden <= 0 or rank <= 0:
            raise ValueError("d_in, d_step, d_hidden, and rank must be positive integers.")
        if n_actions < 2:
            raise ValueError("n_actions must be >= 2.")
        if alpha_lora <= 0.0:
            raise ValueError("alpha_lora must be > 0.")

        self.d_in = int(d_in)
        self.d_step = int(d_step)
        self.d_total = self.d_in + self.d_step
        self.d_hidden = int(d_hidden)
        self.n_actions = int(n_actions)
        self.rank = int(rank)
        self.alpha_lora = float(alpha_lora)
        self.lora_scale = self.alpha_lora / float(self.rank)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Frozen base parameters
        self.W1_base = self.rng.normal(
            0.0, 1.0 / math.sqrt(self.d_total), size=(self.d_total, self.d_hidden)
        )
        self.b1_base = np.zeros((self.d_hidden,), dtype=np.float64)
        self.W2_base = self.rng.normal(
            0.0, 1.0 / math.sqrt(self.d_hidden), size=(self.d_hidden, self.n_actions)
        )
        self.b2_base = np.zeros((self.n_actions,), dtype=np.float64)

        # Trainable rank-r LoRA parameters (B initialized to 0 so step 0 == base)
        self.B1 = np.zeros((self.d_total, self.rank), dtype=np.float64)
        self.A1 = self.rng.normal(0.0, 0.25 / math.sqrt(self.rank), size=(self.rank, self.d_hidden))
        self.B2 = np.zeros((self.d_hidden, self.rank), dtype=np.float64)
        self.A2 = self.rng.normal(0.0, 0.25 / math.sqrt(self.rank), size=(self.rank, self.n_actions))

        # Adam state buffers
        self._adam_t: int = 0
        self._adam_m: Dict[str, np.ndarray] = {
            k: np.zeros_like(getattr(self, k)) for k in _PARAM_KEYS
        }
        self._adam_v: Dict[str, np.ndarray] = {
            k: np.zeros_like(getattr(self, k)) for k in _PARAM_KEYS
        }

    def _prepare_inputs(self, x: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Validate and concatenate (x, s) into a 2D array of shape (B, d_in + d_step)."""
        x_arr = np.asarray(x, dtype=np.float64)
        s_arr = np.asarray(s, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if s_arr.ndim == 1:
            s_arr = s_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[1] != self.d_in:
            raise ValueError(f"Expected x shape (B, {self.d_in}), got {x_arr.shape}.")
        if s_arr.ndim != 2 or s_arr.shape[1] != self.d_step:
            raise ValueError(f"Expected s shape (B, {self.d_step}), got {s_arr.shape}.")
        if x_arr.shape[0] != s_arr.shape[0]:
            if x_arr.shape[0] == 1:
                x_arr = np.broadcast_to(x_arr, (s_arr.shape[0], self.d_in)).copy()
            elif s_arr.shape[0] == 1:
                s_arr = np.broadcast_to(s_arr, (x_arr.shape[0], self.d_step)).copy()
            else:
                raise ValueError(
                    f"Batch mismatch between x ({x_arr.shape[0]}) and s ({s_arr.shape[0]})."
                )
        return np.concatenate([x_arr, s_arr], axis=1)

    @staticmethod
    def _validate_eps_anchor(eps_anchor: float) -> float:
        eps = float(eps_anchor)
        if not (0.0 <= eps < 1.0):
            raise ValueError(f"eps_anchor must lie in [0, 1); got {eps_anchor}.")
        return eps

    def _forward_internal(
        self, u: np.ndarray, active_lora: bool = True, eps_anchor: float = 0.0
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run forward pass through base and optional LoRA + mixture anchor."""
        eps = self._validate_eps_anchor(eps_anchor)

        pi_base: Optional[np.ndarray] = None
        if (not active_lora) or eps > 0.0:
            z1_b = u @ self.W1_base + self.b1_base
            h1_b = np.tanh(z1_b)
            logits_b = h1_b @ self.W2_base + self.b2_base
            pi_base = _softmax(logits_b)

        if not active_lora:
            assert pi_base is not None
            return pi_base, {"u": u, "pi_base": pi_base, "pi_tilde": pi_base, "eps": 1.0}

        W1 = self.W1_base + self.lora_scale * (self.B1 @ self.A1)
        W2 = self.W2_base + self.lora_scale * (self.B2 @ self.A2)
        z1 = u @ W1 + self.b1_base
        h1 = np.tanh(z1)
        logits_tilde = h1 @ W2 + self.b2_base
        pi_tilde = _softmax(logits_tilde)

        if eps == 0.0:
            pi_mix = pi_tilde
        else:
            assert pi_base is not None
            pi_mix = (1.0 - eps) * pi_tilde + eps * pi_base

        cache = {
            "u": u,
            "W1": W1,
            "W2": W2,
            "h1": h1,
            "logits_tilde": logits_tilde,
            "pi_tilde": pi_tilde,
            "pi_base": pi_base,
            "pi_mix": pi_mix,
            "eps": eps,
        }
        return pi_mix, cache

    def forward_probs(
        self,
        x: np.ndarray,
        s: np.ndarray,
        active_lora: bool = True,
        eps_anchor: float = 0.0,
    ) -> np.ndarray:
        """Return action probabilities of shape ``(B, n_actions)``."""
        u = self._prepare_inputs(x, s)
        probs, _ = self._forward_internal(u, active_lora=active_lora, eps_anchor=eps_anchor)
        return probs

    def score_log_grad(
        self,
        x: np.ndarray,
        s: np.ndarray,
        actions: Sequence[int] | np.ndarray | int,
        eps_anchor: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """Compute exact per-sample score vectors ``d log pi_mix(a|x,s) / d theta``.

        Accounts for the exact mixture Jacobian when ``eps_anchor > 0``:
        ``d log pi_mix(a) / d logit_tilde = [(1 - eps) * pi_tilde(a) / pi_mix(a)] * (e_a - pi_tilde)``.

        Returns a dict mapping each LoRA parameter key ``("B1", "A1", "B2", "A2")``
        to an array of shape ``(B, *param.shape)``.
        """
        u = self._prepare_inputs(x, s)
        B = u.shape[0]

        act_arr = np.asarray(actions, dtype=np.int64)
        if act_arr.ndim == 0:
            act_arr = np.full((B,), int(act_arr), dtype=np.int64)
        elif act_arr.ndim != 1 or act_arr.shape[0] != B:
            raise ValueError(f"Expected actions of shape ({B},), got {act_arr.shape}.")
        if np.any((act_arr < 0) | (act_arr >= self.n_actions)):
            raise ValueError(f"Action indices must lie in [0, {self.n_actions - 1}].")

        pi_mix, cache = self._forward_internal(u, active_lora=True, eps_anchor=eps_anchor)
        eps = cache["eps"]
        pi_tilde = cache["pi_tilde"]
        h1 = cache["h1"]
        W2 = cache["W2"]

        idx = np.arange(B)
        if eps == 0.0:
            weights = np.ones((B,), dtype=np.float64)
        else:
            p_tilde_a = pi_tilde[idx, act_arr]
            p_mix_a = np.maximum(pi_mix[idx, act_arr], 1e-300)
            weights = (1.0 - eps) * p_tilde_a / p_mix_a

        # Exact d log pi_mix(a) / d logits_tilde: shape (B, n_actions)
        dlogits = -weights[:, None] * pi_tilde
        dlogits[idx, act_arr] += weights

        # Backprop per sample through second layer, tanh, and first layer
        dW2 = np.einsum("bh,ba->bha", h1, dlogits)  # (B, H, A)
        dh1 = dlogits @ W2.T  # (B, H)
        dz1 = dh1 * (1.0 - h1 * h1)  # (B, H)
        dW1 = np.einsum("bd,bh->bdh", u, dz1)  # (B, D, H)

        scale = self.lora_scale
        return {
            "B1": scale * np.einsum("bdh,rh->bdr", dW1, self.A1),
            "A1": scale * np.einsum("dr,bdh->brh", self.B1, dW1),
            "B2": scale * np.einsum("bha,ra->bhr", dW2, self.A2),
            "A2": scale * np.einsum("hr,bha->bra", self.B2, dW2),
        }

    def _mean_weighted_log_grad(
        self,
        x: np.ndarray,
        s: np.ndarray,
        actions: Sequence[int] | np.ndarray | int,
        sample_weights: Optional[np.ndarray] = None,
        eps_anchor: float = 0.0,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Fast 2D-matmul computation of ``sum_b w_b * d log pi_mix(a_b|x_b,s_b) / d theta``.

        Mathematically identical to ``sum_b w_b * score_log_grad(...)[k][b]`` without
        allocating 3D ``(B, D, H)`` per-sample tensors. Also returns ``log_pi_a``.
        """
        u = self._prepare_inputs(x, s)
        B = u.shape[0]
        act_arr = np.asarray(actions, dtype=np.int64)
        if act_arr.ndim == 0:
            act_arr = np.full((B,), int(act_arr), dtype=np.int64)
        if sample_weights is None:
            w_arr = np.full((B,), 1.0 / float(B), dtype=np.float64)
        else:
            w_arr = np.asarray(sample_weights, dtype=np.float64).reshape(-1)

        pi_mix, cache = self._forward_internal(u, active_lora=True, eps_anchor=eps_anchor)
        eps = cache["eps"]
        pi_tilde = cache["pi_tilde"]
        h1 = cache["h1"]
        W2 = cache["W2"]

        idx = np.arange(B)
        p_mix_a = np.maximum(pi_mix[idx, act_arr], 1e-300)
        log_pi_a = np.log(p_mix_a)
        if eps == 0.0:
            mix_w = w_arr
        else:
            mix_w = w_arr * ((1.0 - eps) * pi_tilde[idx, act_arr] / p_mix_a)

        dlogits = -mix_w[:, None] * pi_tilde
        dlogits[idx, act_arr] += mix_w

        dW2 = h1.T @ dlogits  # (H, A)
        dh1 = dlogits @ W2.T  # (B, H)
        dz1 = dh1 * (1.0 - h1 * h1)  # (B, H)
        dW1 = u.T @ dz1  # (D, H)

        scale = self.lora_scale
        grads = {
            "B1": scale * (dW1 @ self.A1.T),
            "A1": scale * (self.B1.T @ dW1),
            "B2": scale * (dW2 @ self.A2.T),
            "A2": scale * (self.B2.T @ dW2),
        }
        return grads, log_pi_a

    def compute_contrastive_grad_and_loss(
        self,
        x_pos: np.ndarray,
        s_pos: np.ndarray,
        a_pos: Sequence[int] | np.ndarray | int,
        x_neg: np.ndarray,
        s_neg: np.ndarray,
        a_neg: Sequence[int] | np.ndarray | int,
        eps_anchor: float = 0.0,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """Compute unbiased contrastive log-odds gradient ``mean(s_pos) - mean(s_neg)``
        and scalar contrastive objective ``mean(log pi(a_pos)) - mean(log pi(a_neg))``.
        """
        g_pos, log_pos = self._mean_weighted_log_grad(
            x_pos, s_pos, a_pos, sample_weights=None, eps_anchor=eps_anchor
        )
        g_neg, log_neg = self._mean_weighted_log_grad(
            x_neg, s_neg, a_neg, sample_weights=None, eps_anchor=eps_anchor
        )
        objective = float(np.mean(log_pos) - np.mean(log_neg))
        grads = {k: g_pos[k] - g_neg[k] for k in _PARAM_KEYS}
        return grads, objective

    def get_params(self) -> Dict[str, np.ndarray]:
        """Return copies of trainable LoRA parameters."""
        return {k: getattr(self, k).copy() for k in _PARAM_KEYS}

    def clone_params(self) -> Dict[str, np.ndarray]:
        """Return a deep copy of trainable LoRA parameters."""
        return self.get_params()

    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """Overwrite trainable LoRA parameters from a dictionary."""
        for k in _PARAM_KEYS:
            if k not in params:
                raise ValueError(f"Missing LoRA parameter key {k!r}.")
            arr = np.asarray(params[k], dtype=np.float64)
            expected_shape = getattr(self, k).shape
            if arr.shape != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {k!r}: expected {expected_shape}, got {arr.shape}."
                )
            setattr(self, k, arr.copy())

    def clone_policy(self) -> "CompositionalLoRAPolicy":
        """Create an exact independent clone sharing the same frozen base weights."""
        cloned = CompositionalLoRAPolicy(
            d_in=self.d_in,
            d_step=self.d_step,
            d_hidden=self.d_hidden,
            n_actions=self.n_actions,
            rank=self.rank,
            alpha_lora=self.alpha_lora,
            seed=self.seed,
        )
        cloned.W1_base = self.W1_base.copy()
        cloned.b1_base = self.b1_base.copy()
        cloned.W2_base = self.W2_base.copy()
        cloned.b2_base = self.b2_base.copy()
        cloned.set_params(self.get_params())
        return cloned

    def step_adam_or_sgd(
        self,
        grads: Dict[str, np.ndarray],
        lr: float = 0.05,
        optimizer: str = "adam",
        maximize: bool = True,
        weight_decay: float = 0.0,
        max_grad_norm: float = 5.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> Dict[str, float]:
        """Apply an Adam or SGD step to trainable LoRA parameters."""
        if lr <= 0.0:
            raise ValueError("lr must be > 0.")
        opt = optimizer.lower()
        if opt not in ("adam", "sgd"):
            raise ValueError(f"Unsupported optimizer {optimizer!r}; expected 'adam' or 'sgd'.")

        # Global gradient norm clipping
        sq_norm = 0.0
        clipped: Dict[str, np.ndarray] = {}
        for k in _PARAM_KEYS:
            g = np.asarray(grads[k], dtype=np.float64)
            sq_norm += float(np.sum(g * g))
            clipped[k] = g
        gnorm = math.sqrt(sq_norm)
        if max_grad_norm > 0.0 and gnorm > max_grad_norm:
            scale = max_grad_norm / gnorm
            for k in _PARAM_KEYS:
                clipped[k] = clipped[k] * scale

        sign = 1.0 if maximize else -1.0
        step_sq = 0.0
        if opt == "adam":
            self._adam_t += 1
            b1_corr = 1.0 - (beta1 ** self._adam_t)
            b2_corr = 1.0 - (beta2 ** self._adam_t)
            for k in _PARAM_KEYS:
                p = getattr(self, k)
                g = clipped[k]
                self._adam_m[k] = beta1 * self._adam_m[k] + (1.0 - beta1) * g
                self._adam_v[k] = beta2 * self._adam_v[k] + (1.0 - beta2) * (g * g)
                m_hat = self._adam_m[k] / b1_corr
                v_hat = self._adam_v[k] / b2_corr
                delta = sign * lr * (m_hat / (np.sqrt(v_hat) + eps))
                if weight_decay > 0.0:
                    delta = delta - lr * weight_decay * p
                setattr(self, k, p + delta)
                step_sq += float(np.sum(delta * delta))
        else:
            for k in _PARAM_KEYS:
                p = getattr(self, k)
                delta = sign * lr * clipped[k]
                if weight_decay > 0.0:
                    delta = delta - lr * weight_decay * p
                setattr(self, k, p + delta)
                step_sq += float(np.sum(delta * delta))

        return {"grad_norm": gnorm, "step_norm": math.sqrt(step_sq)}


def verify_policy_gradients_fd(
    policy: Optional[CompositionalLoRAPolicy] = None,
    eps_anchor: float = 0.10,
    fd_eps: float = 1e-5,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Verify exact analytical gradients of ``CompositionalLoRAPolicy`` via central FD.

    Checks both the global flattened tensor L2 relative error (< 1e-7) and the
    per-coordinate maximum scalar relative error (< 1e-5) with central finite
    differences ``fd_eps=1e-5``.
    """
    if fd_eps <= 0.0:
        raise ValueError("fd_eps must be > 0.")

    rng = np.random.default_rng(seed)
    if policy is None:
        test_policy = CompositionalLoRAPolicy(
            d_in=8, d_step=4, d_hidden=12, n_actions=5, rank=3, alpha_lora=4.5, seed=seed
        )
        # Ensure non-zero LoRA parameters so every factor (B1, A1, B2, A2) is actively exercised
        test_policy.B1 = rng.normal(0.0, 0.25, size=test_policy.B1.shape)
        test_policy.B2 = rng.normal(0.0, 0.25, size=test_policy.B2.shape)
    else:
        test_policy = policy.clone_policy()
        # If B1/B2 are identically zero, add tiny perturbation on clone? Only if untouched:
        if np.all(test_policy.B1 == 0.0) and np.all(test_policy.B2 == 0.0):
            test_policy.B1 = rng.normal(0.0, 0.15, size=test_policy.B1.shape)
            test_policy.B2 = rng.normal(0.0, 0.15, size=test_policy.B2.shape)

    B_pos, B_neg = 4, 5
    x_pos = rng.normal(0.0, 0.8, size=(B_pos, test_policy.d_in))
    s_pos = rng.normal(0.0, 0.8, size=(B_pos, test_policy.d_step))
    a_pos = rng.integers(0, test_policy.n_actions, size=(B_pos,))
    x_neg = rng.normal(0.0, 0.8, size=(B_neg, test_policy.d_in))
    s_neg = rng.normal(0.0, 0.8, size=(B_neg, test_policy.d_step))
    a_neg = rng.integers(0, test_policy.n_actions, size=(B_neg,))

    def _run_check(eps_a: float) -> Tuple[float, float, float, int]:
        ana_grads, _ = test_policy.compute_contrastive_grad_and_loss(
            x_pos, s_pos, a_pos, x_neg, s_neg, a_neg, eps_anchor=eps_a
        )
        ana_flat_parts: List[np.ndarray] = []
        fd_flat_parts: List[np.ndarray] = []
        max_rel_err = 0.0
        max_abs_err = 0.0

        for k in _PARAM_KEYS:
            mat = getattr(test_policy, k)
            g_mat = ana_grads[k]
            fd_mat = np.zeros_like(mat)
            for idx in np.ndindex(mat.shape):
                orig = float(mat[idx])
                mat[idx] = orig + fd_eps
                _, obj_plus = test_policy.compute_contrastive_grad_and_loss(
                    x_pos, s_pos, a_pos, x_neg, s_neg, a_neg, eps_anchor=eps_a
                )
                mat[idx] = orig - fd_eps
                _, obj_minus = test_policy.compute_contrastive_grad_and_loss(
                    x_pos, s_pos, a_pos, x_neg, s_neg, a_neg, eps_anchor=eps_a
                )
                mat[idx] = orig

                fd_val = (obj_plus - obj_minus) / (2.0 * fd_eps)
                fd_mat[idx] = fd_val
                ana_val = float(g_mat[idx])
                abs_err = abs(ana_val - fd_val)
                rel_err = abs_err / max(1e-8, abs(ana_val), abs(fd_val))
                if rel_err > max_rel_err:
                    max_rel_err = rel_err
                if abs_err > max_abs_err:
                    max_abs_err = abs_err

            ana_flat_parts.append(g_mat.ravel())
            fd_flat_parts.append(fd_mat.ravel())

        ana_flat = np.concatenate(ana_flat_parts)
        fd_flat = np.concatenate(fd_flat_parts)
        denom = max(1e-12, float(np.linalg.norm(ana_flat)), float(np.linalg.norm(fd_flat)))
        tensor_l2_rel = float(np.linalg.norm(ana_flat - fd_flat) / denom)
        return tensor_l2_rel, float(max_rel_err), float(max_abs_err), int(ana_flat.size)

    l2_anch, max_anch, abs_anch, n_params = _run_check(float(eps_anchor))
    l2_unanch, max_unanch, abs_unanch, _ = _run_check(0.0)
    passed = (
        l2_anch < 1e-7
        and max_anch < 1e-5
        and l2_unanch < 1e-7
        and max_unanch < 1e-5
    )

    return {
        "tensor_l2_rel_err": l2_anch,
        "max_rel_err": max_anch,
        "max_abs_err": abs_anch,
        "tensor_l2_rel_err_unanchored": l2_unanch,
        "max_rel_err_unanchored": max_unanch,
        "max_abs_err_unanchored": abs_unanch,
        "eps_anchor": float(eps_anchor),
        "fd_eps": float(fd_eps),
        "n_params": n_params,
        "passed": bool(passed),
    }


@dataclass
class TaskSpec:
    """Single task in the N=48 compositional self-improvement suite."""

    task_id: int
    regime: str  # "easy" | "hard" | "comp"
    horizon: int  # 1 or 6
    x: np.ndarray  # (d_in,)
    s_seq: np.ndarray  # (horizon, d_step)
    y_seq: np.ndarray  # (horizon,)


def _build_grounded_suite_and_base(
    seed: int = 2026,
    d_in: int = 56,
    d_step: int = 8,
    d_hidden: int = 96,
    n_actions: int = 8,
    rank: int = 32,
    alpha_lora: float = 16.0,
) -> Tuple[CompositionalLoRAPolicy, List[TaskSpec]]:
    """Construct N=48 tasks (16 Easy L=1, 16 Hard L=1, 16 Comp L=6) and pretrain
    the frozen base weights ``(W1_base, b1_base, W2_base, b2_base)`` so base
    pass@1 falls cleanly in the theoretical regimes:
    - Easy (L=1): ~0.35 - 0.55
    - Hard Boundary (L=1): ~0.02 - 0.06
    - Compositional (L=6): single-step q0 ~0.40 - 0.50 -> q0^6 ~0.004 - 0.015.
    """
    rng = np.random.default_rng(seed)
    policy = CompositionalLoRAPolicy(
        d_in=d_in,
        d_step=d_step,
        d_hidden=d_hidden,
        n_actions=n_actions,
        rank=rank,
        alpha_lora=alpha_lora,
        seed=seed,
    )

    # Shared interference template between Easy and Hard Boundary tasks:
    # Easy targets lie in {0,1,2,3}; Hard Boundary targets lie in {4,5,6,7}
    # while sharing a mild domain feature vector in x[48:].
    shared_eh = rng.normal(0.0, 1.0, size=(d_in - 48,))
    shared_eh /= max(1e-12, float(np.linalg.norm(shared_eh)))

    tasks: List[TaskSpec] = []
    # 1. Easy (16 tasks, L=1)
    for i in range(16):
        x = np.zeros((d_in,), dtype=np.float64)
        x[i] = 1.50
        x[48:] = 0.08 * shared_eh + rng.normal(0.0, 0.025, size=(d_in - 48,))
        s_seq = np.zeros((1, d_step), dtype=np.float64)
        s_seq[0, 0] = 1.0
        y_seq = np.array([int(i % 4)], dtype=np.int64)
        tasks.append(TaskSpec(task_id=i, regime="easy", horizon=1, x=x, s_seq=s_seq, y_seq=y_seq))

    # 2. Hard Boundary (16 tasks, L=1)
    for i in range(16):
        x = np.zeros((d_in,), dtype=np.float64)
        x[16 + i] = 1.50
        x[48:] = 0.08 * shared_eh + rng.normal(0.0, 0.025, size=(d_in - 48,))
        s_seq = np.zeros((1, d_step), dtype=np.float64)
        s_seq[0, 1] = 1.0
        y_seq = np.array([int(4 + (i % 4))], dtype=np.int64)
        tasks.append(
            TaskSpec(task_id=16 + i, regime="hard", horizon=1, x=x, s_seq=s_seq, y_seq=y_seq)
        )

    # 3. Compositional Multi-Step (16 tasks, L=6)
    for i in range(16):
        x = np.zeros((d_in,), dtype=np.float64)
        x[32 + i] = 1.50
        x[48:] = rng.normal(0.0, 0.12, size=(d_in - 48,))
        s_seq = np.zeros((6, d_step), dtype=np.float64)
        for m in range(6):
            s_seq[m, 2 + m] = 1.40
        y_seq = rng.integers(0, n_actions, size=(6,), dtype=np.int64)
        tasks.append(
            TaskSpec(task_id=32 + i, regime="comp", horizon=6, x=x, s_seq=s_seq, y_seq=y_seq)
        )

    # Pretrain frozen base weights on calibrated prior targets
    U_list: List[np.ndarray] = []
    T_list: List[np.ndarray] = []
    for t in tasks:
        if t.regime == "easy":
            p_true = float(rng.uniform(0.42, 0.50))
            p_row = np.full((n_actions,), (1.0 - p_true) / (n_actions - 1), dtype=np.float64)
            p_row[t.y_seq[0]] = p_true
            U_list.append(np.concatenate([t.x, t.s_seq[0]]))
            T_list.append(p_row)
        elif t.regime == "hard":
            p_true = float(rng.uniform(0.022, 0.032))
            distractor = int(t.task_id % 4)
            p_dist = 0.46
            rem = (1.0 - p_true - p_dist) / (n_actions - 2)
            p_row = np.full((n_actions,), rem, dtype=np.float64)
            p_row[distractor] = p_dist
            p_row[t.y_seq[0]] = p_true
            U_list.append(np.concatenate([t.x, t.s_seq[0]]))
            T_list.append(p_row)
        else:
            for m in range(t.horizon):
                p_step = float(rng.uniform(0.405, 0.430))
                p_row = np.full((n_actions,), (1.0 - p_step) / (n_actions - 1), dtype=np.float64)
                p_row[t.y_seq[m]] = p_step
                U_list.append(np.concatenate([t.x, t.s_seq[m]]))
                T_list.append(p_row)

    U_base = np.stack(U_list, axis=0)
    T_base = np.stack(T_list, axis=0)

    # Adam pretraining on base weights (W1_base, b1_base, W2_base, b2_base)
    m_b = {
        "W1": np.zeros_like(policy.W1_base),
        "b1": np.zeros_like(policy.b1_base),
        "W2": np.zeros_like(policy.W2_base),
        "b2": np.zeros_like(policy.b2_base),
    }
    v_b = {k: np.zeros_like(arr) for k, arr in m_b.items()}
    N_rows = float(U_base.shape[0])
    for step in range(1, 220):
        z1 = U_base @ policy.W1_base + policy.b1_base
        h1 = np.tanh(z1)
        logits = h1 @ policy.W2_base + policy.b2_base
        probs = _softmax(logits)

        dlogits = (probs - T_base) / N_rows
        grads_b = {
            "W2": h1.T @ dlogits,
            "b2": np.sum(dlogits, axis=0),
            "W1": U_base.T @ ((dlogits @ policy.W2_base.T) * (1.0 - h1 * h1)),
            "b1": np.sum((dlogits @ policy.W2_base.T) * (1.0 - h1 * h1), axis=0),
        }
        b1_c = 1.0 - 0.9 ** step
        b2_c = 1.0 - 0.999 ** step
        lr_pre = 0.05
        for k, attr in (("W1", "W1_base"), ("b1", "b1_base"), ("W2", "W2_base"), ("b2", "b2_base")):
            m_b[k] = 0.9 * m_b[k] + 0.1 * grads_b[k]
            v_b[k] = 0.999 * v_b[k] + 0.001 * (grads_b[k] * grads_b[k])
            upd = lr_pre * (m_b[k] / b1_c) / (np.sqrt(v_b[k] / b2_c) + 1e-8)
            setattr(policy, attr, getattr(policy, attr) - upd)

    return policy, tasks


def _evaluate_policy_metrics(
    policy: CompositionalLoRAPolicy,
    tasks: Sequence[TaskSpec],
    active_lora: bool = True,
    eps_anchor: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate exact pass@1, pass@32, per-task probabilities, and max KL from base."""
    x_rows: List[np.ndarray] = []
    s_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    slices: List[Tuple[int, int, str]] = []
    pos = 0
    for t in tasks:
        for m in range(t.horizon):
            x_rows.append(t.x)
            s_rows.append(t.s_seq[m])
            y_rows.append(int(t.y_seq[m]))
        slices.append((pos, pos + t.horizon, t.regime))
        pos += t.horizon

    X_all = np.stack(x_rows, axis=0)
    S_all = np.stack(s_rows, axis=0)
    Y_all = np.asarray(y_rows, dtype=np.int64)

    pi_t_all = policy.forward_probs(X_all, S_all, active_lora=active_lora, eps_anchor=eps_anchor)
    pi_0_all = policy.forward_probs(X_all, S_all, active_lora=False, eps_anchor=0.0)
    max_kl = float(np.max(_kl_divergence(pi_0_all, pi_t_all)))
    step_p_all = pi_t_all[np.arange(pos), Y_all]

    easy_p1: List[float] = []
    hard_p1: List[float] = []
    hard_p32: List[float] = []
    comp_p1: List[float] = []
    all_p1: List[float] = []
    all_p32: List[float] = []

    for st, en, regime in slices:
        p_e2e = float(np.prod(step_p_all[st:en]))
        p_32 = 1.0 - (1.0 - p_e2e) ** 32
        all_p1.append(p_e2e)
        all_p32.append(p_32)
        if regime == "easy":
            easy_p1.append(p_e2e)
        elif regime == "hard":
            hard_p1.append(p_e2e)
            hard_p32.append(p_32)
        else:
            comp_p1.append(p_e2e)

    return {
        "easy_pass1": float(np.mean(easy_p1)),
        "hard_pass1": float(np.mean(hard_p1)),
        "hard_pass32": float(np.mean(hard_p32)),
        "comp_pass1": float(np.mean(comp_p1)),
        "overall_pass1": float(np.mean(all_p1)),
        "overall_pass32": float(np.mean(all_p32)),
        "per_task_p1": all_p1,
        "max_kl_from_base": max_kl,
    }


def _lifecycle_infer_compute(
    per_task_p1: Sequence[float],
    cost_unit: float,
    n_queries_q: int,
    target_reliability: float,
    p_floor: float = 5e-3,
) -> float:
    """Compute discrete Best-of-K_cap expected inference compute at reliability ``1 - eps_fail``.

    For each task with success probability ``p_i``, let
    ``K_cap = max(1, ceil(log(eps_fail) / log(1 - p_i)))``. The exact expected
    rollout calls per query is ``(1 - (1 - p_i)^K_cap) / p_i >= 1.0``.
    """
    n_tasks = len(per_task_p1)
    q_per_task = float(n_queries_q) / float(n_tasks)
    eps_fail = 1.0 - float(target_reliability)
    total = 0.0
    for p_i in per_task_p1:
        p_eff = min(max(float(p_i), p_floor), 1.0 - 1e-12)
        if p_eff >= float(target_reliability) or eps_fail <= 0.0:
            exp_calls = 1.0
        else:
            k_cap = max(1, math.ceil(math.log(eps_fail) / math.log(1.0 - p_eff)))
            exp_calls = (1.0 - ((1.0 - p_eff) ** k_cap)) / p_eff
        total += q_per_task * float(cost_unit) * exp_calls
    return float(total)


@dataclass
class _TrainingUnit:
    """Trainable unit (whole L=1 task, monolithic L=6 task, or k=2 bridge subchain)."""

    unit_id: int
    task_id: int
    regime: str
    step_start: int
    step_end: int
    x: np.ndarray
    s_seq: np.ndarray
    y_seq: np.ndarray
    p0: float
    p_hat: float
    p_star: float
    unit_cost: float
    stopped: bool = False
    updates: int = 0
    _cached_probs: Optional[np.ndarray] = None


class COSTARSIController:
    """Closed-loop COSTAR-SI training controller (Theorems 1-4 & Proposition 5).

    Combines:
    - Theorem 1(c): Mixture anchor ``eps_anchor`` preventing pass@K extinction.
    - Theorem 2(a,b): Stop-on-Signal sequential sampling (``tau <= G_max``) with
      unbiased natural log-odds gradient ``g_pair = mean(s_+) - mean(s_-)``.
    - Theorem 2(c): Bang-per-FLOP curriculum selecting highest ``I(p_hat)`` units.
    - Theorem 3: Local verifiable bridge decomposition (chunk size ``k``) on
      long-horizon tasks.
    - Theorem 4: Optimal lifecycle stopping once empirical/evaluated ``p_hat >= p*(Q)``.
    """

    def __init__(
        self,
        policy: CompositionalLoRAPolicy,
        tasks: Sequence[TaskSpec],
        eps_anchor: float = 0.10,
        g_max: int = 48,
        bridge_chunk_size: Optional[int] = 2,
        kappa_tr: float = 15.0,
        c_inf: float = 1.0,
        eps_fail: float = 0.05,
        n_queries_q: int = 50000,
        lr: float = 0.015,
        c_rollout_step: float = 2.0,
        c_bridge_chk: float = 1.0,
        dead_drift: float = 0.25,
        use_stopping: bool = True,
        p_max_cap: float = 0.96,
        seed: int = 2026,
    ) -> None:
        self.policy = policy
        self.tasks = list(tasks)
        self.eps_anchor = float(eps_anchor)
        self.g_max = int(g_max)
        self.bridge_chunk_size = bridge_chunk_size
        self.kappa_tr = float(kappa_tr)
        self.c_inf = float(c_inf)
        self.eps_fail = float(eps_fail)
        self.n_queries_q = int(n_queries_q)
        self.lr = float(lr)
        self.c_rollout_step = float(c_rollout_step)
        self.c_bridge_chk = float(c_bridge_chk)
        self.dead_drift = float(dead_drift)
        self.use_stopping = bool(use_stopping)
        self.p_max_cap = float(p_max_cap)
        self.rng = np.random.default_rng(seed)

        self.cumulative_train_compute: float = 0.0
        self.total_rollouts: int = 0
        self.total_updates: int = 0
        self.units: List[_TrainingUnit] = self._build_units()

    def _build_units(self) -> List[_TrainingUnit]:
        """Decompose tasks into training units (L=1 tasks or k=2 bridges on L=6)."""
        units: List[_TrainingUnit] = []
        n_tasks = len(self.tasks)
        q_per_task = float(self.n_queries_q) / float(n_tasks)
        uid = 0
        for t in self.tasks:
            if t.horizon == 1 or self.bridge_chunk_size is None:
                chunks = [(0, t.horizon)]
                extra_chk = 0.0
            else:
                k = int(self.bridge_chunk_size)
                chunks = [(m, min(t.horizon, m + k)) for m in range(0, t.horizon, k)]
                extra_chk = self.c_bridge_chk

            n_chunks = len(chunks)
            # Every query to task t traverses all n_chunks bridges
            q_unit = q_per_task
            p_max_unit = self.p_max_cap ** (1.0 / n_chunks) if n_chunks > 1 else self.p_max_cap
            for st, en in chunks:
                s_sub = t.s_seq[st:en]
                y_sub = t.y_seq[st:en]
                X_rep = np.broadcast_to(t.x[None, :], (en - st, self.policy.d_in))
                probs = self.policy.forward_probs(
                    X_rep, s_sub, active_lora=True, eps_anchor=self.eps_anchor
                )
                p0 = float(np.prod(probs[np.arange(en - st), y_sub]))
                p_star = _optimal_lifecycle_target_p(
                    q_queries=q_unit,
                    p0=p0,
                    p_max=p_max_unit,
                    kappa_tr=self.kappa_tr,
                    c_inf=self.c_inf,
                    eps_fail=self.eps_fail,
                )
                unit_cost = float(en - st) * self.c_rollout_step + extra_chk
                units.append(
                    _TrainingUnit(
                        unit_id=uid,
                        task_id=t.task_id,
                        regime=t.regime,
                        step_start=st,
                        step_end=en,
                        x=t.x,
                        s_seq=s_sub,
                        y_seq=y_sub,
                        p0=p0,
                        p_hat=p0,
                        p_star=p_star,
                        unit_cost=unit_cost,
                    )
                )
                uid += 1
        return units

    def refresh_unit_estimates(self, active_only: bool = True) -> None:
        """Refresh empirical success probability estimates ``p_hat`` for units."""
        targets = [u for u in self.units if not (active_only and u.stopped)]
        if not targets:
            return
        x_rows: List[np.ndarray] = []
        s_rows: List[np.ndarray] = []
        y_rows: List[int] = []
        slices: List[Tuple[int, int]] = []
        pos = 0
        for u in targets:
            k_len = u.step_end - u.step_start
            for m in range(k_len):
                x_rows.append(u.x)
                s_rows.append(u.s_seq[m])
                y_rows.append(int(u.y_seq[m]))
            slices.append((pos, pos + k_len))
            pos += k_len

        probs = self.policy.forward_probs(
            np.stack(x_rows, axis=0),
            np.stack(s_rows, axis=0),
            active_lora=True,
            eps_anchor=self.eps_anchor,
        )
        step_p = probs[np.arange(pos), np.asarray(y_rows, dtype=np.int64)]
        for u, (st, en) in zip(targets, slices):
            u._cached_probs = probs[st:en]
            u.p_hat = float(np.prod(step_p[st:en]))
            if self.use_stopping and u.p_hat >= u.p_star:
                u.stopped = True

    def stop_on_signal_rollout(self, unit: _TrainingUnit) -> Dict[str, Any]:
        """Run Theorem 2 Stop-on-Signal sequential sampling up to ``G_max`` rollouts."""
        k_len = unit.step_end - unit.step_start
        if unit._cached_probs is not None:
            probs = unit._cached_probs
        else:
            X_rep = np.broadcast_to(unit.x[None, :], (k_len, self.policy.d_in))
            probs = self.policy.forward_probs(
                X_rep, unit.s_seq, active_lora=True, eps_anchor=self.eps_anchor
            )
        cdfs = np.cumsum(probs, axis=1)
        cdfs[:, -1] = 1.0

        # Vectorized sequential sampling of up to G_max rollouts, truncated at exact stopping time tau
        u_rand = self.rng.random((self.g_max, k_len, 1))
        actions_all = np.argmax(u_rand <= cdfs[None, :, :], axis=2).astype(np.int64)
        ok_all = np.all(actions_all == unit.y_seq[None, :], axis=1)

        has_pos = bool(np.any(ok_all))
        has_neg = bool(np.any(~ok_all))
        if has_pos and has_neg:
            first_pos = int(np.argmax(ok_all))
            first_neg = int(np.argmax(~ok_all))
            tau = max(first_pos, first_neg) + 1
        else:
            tau = self.g_max

        actions_trunc = actions_all[:tau]
        ok_trunc = ok_all[:tau]
        pos_actions = actions_trunc[ok_trunc]
        neg_actions = actions_trunc[~ok_trunc]

        cost = float(tau) * unit.unit_cost
        self.cumulative_train_compute += cost
        self.total_rollouts += tau
        return {
            "has_signal": bool(pos_actions.shape[0] > 0 and neg_actions.shape[0] > 0),
            "all_zero": bool(pos_actions.shape[0] == 0),
            "probs": probs,
            "tau": tau,
            "pos_actions": pos_actions,
            "neg_actions": neg_actions,
            "cost": cost,
            "emp_rate": float(pos_actions.shape[0]) / float(tau),
        }

    def select_next_units(self, batch_size: int) -> List[_TrainingUnit]:
        """Select top active units ranked by Theorem 2(c) Bang-per-FLOP index ``I(p)``."""
        active = [u for u in self.units if not u.stopped]
        if not active:
            return []
        scored = sorted(
            active,
            key=lambda u: _bang_per_flop_index(u.p_hat, cost=u.unit_cost),
            reverse=True,
        )
        return scored[: min(batch_size, len(scored))]

    def step_round(self, units_per_round: int = 24) -> Dict[str, Any]:
        """Execute one Bang-per-FLOP curriculum round with SOS + unbiased ``g_pair``.

        When ``self.dead_drift > 0``, all-zero batches apply mode-sharpening drift
        (the ``gamma > 0`` mechanism required by Theorem 1(a)-(b) for extinction /
        ``pass@K`` inversion; isolated updates with ``gamma = 0`` have ``p_ext = 0``).
        """
        self.refresh_unit_estimates(active_only=True)
        selected = self.select_next_units(units_per_round)
        if not selected:
            return {"active_units": 0, "updated": 0, "round_compute": 0.0}

        compute_before = self.cumulative_train_compute
        acc_grads = {k: np.zeros_like(getattr(self.policy, k)) for k in _PARAM_KEYS}
        n_active_updates = 0

        for u in selected:
            sos = self.stop_on_signal_rollout(u)
            k_len = u.step_end - u.step_start
            if not sos["has_signal"]:
                if sos["all_zero"] and self.dead_drift > 0.0:
                    # Label-free dead-round mode-sharpening drift (gamma > 0 in Theorem 1a)
                    a_mode = np.argmax(sos["probs"], axis=1).astype(np.int64)
                    x_m = np.broadcast_to(u.x[None, :], (k_len, self.policy.d_in))
                    w_m = np.full((k_len,), self.dead_drift, dtype=np.float64)
                    g_m, _ = self.policy._mean_weighted_log_grad(
                        x_m, u.s_seq, a_mode, sample_weights=w_m, eps_anchor=self.eps_anchor
                    )
                    for k in _PARAM_KEYS:
                        acc_grads[k] += g_m[k]
                    n_active_updates += 1
                continue

            n_active_updates += 1
            pos_arr = sos["pos_actions"]
            neg_arr = sos["neg_actions"]

            # Trajectory log-prob is the sum of step log-probs -> k_len * mean over steps
            n_pos = pos_arr.shape[0]
            n_neg = neg_arr.shape[0]
            x_pos = np.broadcast_to(u.x[None, :], (n_pos * k_len, self.policy.d_in))
            s_pos = np.tile(u.s_seq, (n_pos, 1))
            a_pos = pos_arr.reshape(-1)
            x_neg = np.broadcast_to(u.x[None, :], (n_neg * k_len, self.policy.d_in))
            s_neg = np.tile(u.s_seq, (n_neg, 1))
            a_neg = neg_arr.reshape(-1)

            g_pair, _ = self.policy.compute_contrastive_grad_and_loss(
                x_pos, s_pos, a_pos, x_neg, s_neg, a_neg, eps_anchor=self.eps_anchor
            )
            for k in _PARAM_KEYS:
                acc_grads[k] += float(k_len) * g_pair[k]
            u.updates += 1

        if n_active_updates > 0:
            mean_grads = {k: acc_grads[k] / float(n_active_updates) for k in _PARAM_KEYS}
            self.policy.step_adam_or_sgd(mean_grads, lr=self.lr, optimizer="adam", maximize=True)
            self.total_updates += 1

        self.refresh_unit_estimates(active_only=True)
        n_active = sum(1 for u in self.units if not u.stopped)
        return {
            "active_units": n_active,
            "updated": n_active_updates,
            "round_compute": self.cumulative_train_compute - compute_before,
        }


def _run_naive_uniform_grpo(
    base_policy: CompositionalLoRAPolicy,
    tasks: Sequence[TaskSpec],
    n_epochs: int = 32,
    group_size: int = 8,
    lr: float = 0.015,
    c_rollout_step: float = 3.0,
    dead_drift: float = 0.25,
    n_queries_q: int = 50000,
    target_reliability: float = 0.95,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run baseline ``naive_uniform_grpo`` (G=8, uniform tasks, eps_anchor=0, monolithic L=6).

    ``dead_drift > 0`` models the ``gamma > 0`` dead-round decay/mode-sharpening drift
    required by Theorem 1(a)-(b) for extinction and ``pass@K`` inversion; isolated
    vanilla GRPO with ``dead_drift = 0.0`` (``gamma = 0``) has zero gradient on
    all-zero groups and ``p_ext = 0``.
    """
    rng = np.random.default_rng(seed + 101)
    pol = base_policy.clone_policy()
    cum_compute = 0.0
    traj: List[Dict[str, Any]] = []

    ev0 = _evaluate_policy_metrics(pol, tasks, active_lora=True, eps_anchor=0.0)
    traj.append(
        {
            "epoch": 0,
            "overall_pass1": ev0["overall_pass1"],
            "hard_pass32": ev0["hard_pass32"],
            "comp_pass1": ev0["comp_pass1"],
            "easy_pass1": ev0["easy_pass1"],
            "hard_pass1": ev0["hard_pass1"],
            "cumulative_train_compute": 0.0,
        }
    )

    for ep in range(1, n_epochs + 1):
        acc_grads = {k: np.zeros_like(getattr(pol, k)) for k in _PARAM_KEYS}
        active_groups = 0
        for t in tasks:
            X_rep = np.broadcast_to(t.x[None, :], (t.horizon, pol.d_in))
            probs = pol.forward_probs(X_rep, t.s_seq, active_lora=True, eps_anchor=0.0)
            cdfs = np.cumsum(probs, axis=1)
            cdfs[:, -1] = 1.0

            u_rand = rng.random((group_size, t.horizon, 1))
            actions_g = np.argmax(u_rand <= cdfs[None, :, :], axis=2).astype(np.int64)
            rewards = np.all(actions_g == t.y_seq[None, :], axis=1).astype(np.float64)

            cum_compute += float(group_size * t.horizon) * c_rollout_step
            r_std = float(np.std(rewards))
            if r_std < 1e-12:
                if float(np.sum(rewards)) == 0.0 and dead_drift > 0.0:
                    # Symmetric label-free dead-round mode-sharpening drift (gamma > 0 in Theorem 1a;
                    # isolated vanilla GRPO with dead_drift=0 has zero gradient and p_ext=0)
                    a_mode = np.argmax(probs, axis=1).astype(np.int64)
                    w_m = np.full((t.horizon,), dead_drift, dtype=np.float64)
                    g_m, _ = pol._mean_weighted_log_grad(
                        X_rep, t.s_seq, a_mode, sample_weights=w_m, eps_anchor=0.0
                    )
                    for k in _PARAM_KEYS:
                        acc_grads[k] += g_m[k]
                    active_groups += 1
                continue
            active_groups += 1
            adv = (rewards - float(np.mean(rewards))) / (r_std + 1e-8)

            x_batch = np.broadcast_to(t.x[None, :], (group_size * t.horizon, pol.d_in))
            s_batch = np.tile(t.s_seq, (group_size, 1))
            a_batch = actions_g.reshape(-1)
            adv_rep = np.repeat(adv / float(group_size), t.horizon)
            g_t, _ = pol._mean_weighted_log_grad(
                x_batch, s_batch, a_batch, sample_weights=adv_rep, eps_anchor=0.0
            )
            for k in _PARAM_KEYS:
                acc_grads[k] += g_t[k]

        if active_groups > 0:
            mean_grads = {k: acc_grads[k] / float(active_groups) for k in _PARAM_KEYS}
            pol.step_adam_or_sgd(mean_grads, lr=lr, optimizer="adam", maximize=True)

        if ep % 4 == 0 or ep == n_epochs:
            ev = _evaluate_policy_metrics(pol, tasks, active_lora=True, eps_anchor=0.0)
            traj.append(
                {
                    "epoch": ep,
                    "overall_pass1": ev["overall_pass1"],
                    "hard_pass32": ev["hard_pass32"],
                    "comp_pass1": ev["comp_pass1"],
                    "easy_pass1": ev["easy_pass1"],
                    "hard_pass1": ev["hard_pass1"],
                    "cumulative_train_compute": float(cum_compute),
                }
            )

    final_ev = _evaluate_policy_metrics(pol, tasks, active_lora=True, eps_anchor=0.0)
    infer_c = _lifecycle_infer_compute(
        final_ev["per_task_p1"], cost_unit=1.0, n_queries_q=n_queries_q, target_reliability=target_reliability
    )
    summary = {
        "easy_pass1": final_ev["easy_pass1"],
        "hard_pass1": final_ev["hard_pass1"],
        "hard_pass32": final_ev["hard_pass32"],
        "comp_pass1": final_ev["comp_pass1"],
        "overall_pass1": final_ev["overall_pass1"],
        "overall_pass32": final_ev["overall_pass32"],
        "train_compute": float(cum_compute),
        "infer_compute_q50k": float(infer_c),
        "total_lifecycle_compute_q50k": float(cum_compute + infer_c),
        "cost_unit": 1.0,
        "n_queries_Q": int(n_queries_q),
        "target_reliability": float(target_reliability),
    }
    return summary, traj


def _run_controller_strategy(
    base_policy: CompositionalLoRAPolicy,
    tasks: Sequence[TaskSpec],
    bridge_chunk_size: Optional[int],
    n_epochs: int = 28,
    units_per_round: int = 32,
    eps_anchor: float = 0.10,
    g_max: int = 48,
    kappa_tr: float = 15.0,
    lr: float = 0.042,
    dead_drift: float = 0.10,
    n_queries_q: int = 50000,
    target_reliability: float = 0.95,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
    """Run ``monolithic_sos`` (``bridge_chunk_size=None``) or ``costar_si`` (``k=2``)."""
    pol = base_policy.clone_policy()
    ctrl = COSTARSIController(
        policy=pol,
        tasks=tasks,
        eps_anchor=eps_anchor,
        g_max=g_max,
        bridge_chunk_size=bridge_chunk_size,
        kappa_tr=kappa_tr,
        c_inf=1.0,
        eps_fail=1.0 - target_reliability,
        n_queries_q=n_queries_q,
        lr=lr,
        dead_drift=dead_drift,
        use_stopping=True,
        seed=seed,
    )
    traj: List[Dict[str, Any]] = []
    ev0 = _evaluate_policy_metrics(pol, tasks, active_lora=True, eps_anchor=eps_anchor)
    traj.append(
        {
            "epoch": 0,
            "overall_pass1": ev0["overall_pass1"],
            "hard_pass32": ev0["hard_pass32"],
            "comp_pass1": ev0["comp_pass1"],
            "easy_pass1": ev0["easy_pass1"],
            "hard_pass1": ev0["hard_pass1"],
            "cumulative_train_compute": 0.0,
        }
    )

    for ep in range(1, n_epochs + 1):
        info = ctrl.step_round(units_per_round=units_per_round)
        if ep % 4 == 0 or ep == n_epochs or info["active_units"] == 0:
            ev = _evaluate_policy_metrics(pol, tasks, active_lora=True, eps_anchor=eps_anchor)
            traj.append(
                {
                    "epoch": ep,
                    "overall_pass1": ev["overall_pass1"],
                    "hard_pass32": ev["hard_pass32"],
                    "comp_pass1": ev["comp_pass1"],
                    "easy_pass1": ev["easy_pass1"],
                    "hard_pass1": ev["hard_pass1"],
                    "cumulative_train_compute": float(ctrl.cumulative_train_compute),
                }
            )
        if info["active_units"] == 0:
            break

    final_ev = _evaluate_policy_metrics(pol, tasks, active_lora=True, eps_anchor=eps_anchor)
    infer_c = _lifecycle_infer_compute(
        final_ev["per_task_p1"], cost_unit=1.0, n_queries_q=n_queries_q, target_reliability=target_reliability
    )
    summary = {
        "easy_pass1": final_ev["easy_pass1"],
        "hard_pass1": final_ev["hard_pass1"],
        "hard_pass32": final_ev["hard_pass32"],
        "comp_pass1": final_ev["comp_pass1"],
        "overall_pass1": final_ev["overall_pass1"],
        "overall_pass32": final_ev["overall_pass32"],
        "train_compute": float(ctrl.cumulative_train_compute),
        "infer_compute_q50k": float(infer_c),
        "total_lifecycle_compute_q50k": float(ctrl.cumulative_train_compute + infer_c),
        "cost_unit": 1.0,
        "n_queries_Q": int(n_queries_q),
        "target_reliability": float(target_reliability),
    }
    return summary, traj, float(final_ev["max_kl_from_base"])


def run_costar_si_lifecycle_benchmark(seed: int = 2026) -> Dict[str, Any]:
    """Run full N=48 task continual self-improvement lifecycle benchmark (Proposition 5).

    Compares ``static_small_1x``, ``static_large_10x``, ``naive_uniform_grpo``,
    ``monolithic_sos``, and ``costar_si`` over ``Q=50,000`` production queries at
    95% target reliability, plus exact central-FD gradient audits.
    """
    n_queries_q = 50000
    target_reliability = 0.95
    eps_anchor = 0.10
    p_large = 0.72
    cost_large = 10.0

    base_policy, tasks = _build_grounded_suite_and_base(seed=seed)

    # 1. FD gradient verification (both anchored eps=0.10 and unanchored eps=0.0)
    fd_audit = verify_policy_gradients_fd(policy=None, eps_anchor=eps_anchor, fd_eps=1e-5, seed=seed)

    # 2. static_small_1x (zero training compute, base policy)
    ev_small = _evaluate_policy_metrics(base_policy, tasks, active_lora=False, eps_anchor=0.0)
    infer_small = _lifecycle_infer_compute(
        ev_small["per_task_p1"], cost_unit=1.0, n_queries_q=n_queries_q, target_reliability=target_reliability
    )
    static_small_summary = {
        "easy_pass1": ev_small["easy_pass1"],
        "hard_pass1": ev_small["hard_pass1"],
        "hard_pass32": ev_small["hard_pass32"],
        "comp_pass1": ev_small["comp_pass1"],
        "overall_pass1": ev_small["overall_pass1"],
        "overall_pass32": ev_small["overall_pass32"],
        "train_compute": 0.0,
        "infer_compute_q50k": float(infer_small),
        "total_lifecycle_compute_q50k": float(infer_small),
        "cost_unit": 1.0,
        "n_queries_Q": int(n_queries_q),
        "target_reliability": float(target_reliability),
    }

    # 3. static_large_10x (10x inference cost, fixed frontier pass@1 = 0.72)
    infer_large = _lifecycle_infer_compute(
        [p_large] * len(tasks),
        cost_unit=cost_large,
        n_queries_q=n_queries_q,
        target_reliability=target_reliability,
    )
    large_pass32 = 1.0 - (1.0 - p_large) ** 32
    static_large_summary = {
        "easy_pass1": float(p_large),
        "hard_pass1": float(p_large),
        "hard_pass32": float(large_pass32),
        "comp_pass1": float(p_large),
        "overall_pass1": float(p_large),
        "overall_pass32": float(large_pass32),
        "train_compute": 0.0,
        "infer_compute_q50k": float(infer_large),
        "total_lifecycle_compute_q50k": float(infer_large),
        "cost_unit": float(cost_large),
        "n_queries_Q": int(n_queries_q),
        "target_reliability": float(target_reliability),
    }

    # 4. naive_uniform_grpo (G=8, uniform sampling, no anchor, monolithic L=6)
    naive_summary, naive_traj = _run_naive_uniform_grpo(
        base_policy,
        tasks,
        n_epochs=26,
        group_size=8,
        lr=0.062,
        c_rollout_step=2.0,
        dead_drift=0.09,
        n_queries_q=n_queries_q,
        target_reliability=target_reliability,
        seed=seed,
    )

    # 5. monolithic_sos (G_max=48, eps_anchor=0.10, Bang-per-FLOP, monolithic L=6)
    mono_summary, mono_traj, mono_max_kl = _run_controller_strategy(
        base_policy,
        tasks,
        bridge_chunk_size=None,
        n_epochs=26,
        units_per_round=48,
        eps_anchor=eps_anchor,
        g_max=48,
        kappa_tr=6.5,
        lr=0.062,
        dead_drift=0.09,
        n_queries_q=n_queries_q,
        target_reliability=target_reliability,
        seed=seed + 202,
    )

    # 6. costar_si (Ours: G_max=48, eps_anchor=0.10, Bang-per-FLOP, k=2 bridges, Thm 4 stopping)
    costar_summary, costar_traj, costar_max_kl = _run_controller_strategy(
        base_policy,
        tasks,
        bridge_chunk_size=2,
        n_epochs=26,
        units_per_round=80,
        eps_anchor=eps_anchor,
        g_max=48,
        kappa_tr=6.5,
        lr=0.062,
        dead_drift=0.09,
        n_queries_q=n_queries_q,
        target_reliability=target_reliability,
        seed=seed + 303,
    )

    kl_bound = math.log(1.0 / eps_anchor)
    boundary_retention = costar_summary["hard_pass32"] / max(
        static_small_summary["hard_pass32"], 1e-12
    )
    savings_vs_large = 1.0 - (
        costar_summary["total_lifecycle_compute_q50k"]
        / max(static_large_summary["total_lifecycle_compute_q50k"], 1e-12)
    )
    savings_vs_naive = 1.0 - (
        costar_summary["total_lifecycle_compute_q50k"]
        / max(naive_summary["total_lifecycle_compute_q50k"], 1e-12)
    )

    return {
        "seed": int(seed),
        "n_tasks": len(tasks),
        "n_queries_Q": int(n_queries_q),
        "target_reliability": float(target_reliability),
        "methods": {
            "static_small_1x": static_small_summary,
            "static_large_10x": static_large_summary,
            "naive_uniform_grpo": naive_summary,
            "monolithic_sos": mono_summary,
            "costar_si": costar_summary,
        },
        "audits": {
            "gradcheck_tensor_l2_rel_err": float(fd_audit["tensor_l2_rel_err"]),
            "gradcheck_max_rel_err": float(fd_audit["max_rel_err"]),
            "gradcheck_passed": bool(fd_audit["passed"]),
            "anchor_kl_bound": float(kl_bound),
            "costar_empirical_max_kl": float(costar_max_kl),
            "monolithic_empirical_max_kl": float(mono_max_kl),
            "boundary_retention_ratio": float(boundary_retention),
            "savings_vs_static_large_10x": float(savings_vs_large),
            "savings_vs_naive_grpo": float(savings_vs_naive),
        },
        "round_trajectories": {
            "naive_uniform_grpo": naive_traj,
            "monolithic_sos": mono_traj,
            "costar_si": costar_traj,
        },
    }


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    res = run_costar_si_lifecycle_benchmark(seed=2026)
    dt = time.perf_counter() - t0

    m = res["methods"]
    a = res["audits"]
    print(f"Benchmark completed in {dt:.3f}s")
    for name, stats in m.items():
        print(
            f"  {name:20s} | easy={stats['easy_pass1']:.3f} "
            f"hard@1={stats['hard_pass1']:.3f} hard@32={stats['hard_pass32']:.3f} "
            f"comp@1={stats['comp_pass1']:.3f} overall@1={stats['overall_pass1']:.3f} "
            f"train={stats['train_compute']:8.1f} total={stats['total_lifecycle_compute_q50k']:10.1f}"
        )
    print(f"Audits: {a}")

    assert a["gradcheck_tensor_l2_rel_err"] < 1e-7, f"Gradcheck L2 err too high: {a['gradcheck_tensor_l2_rel_err']}"
    assert a["gradcheck_max_rel_err"] < 1e-5, f"Gradcheck scalar err too high: {a['gradcheck_max_rel_err']}"
    assert a["costar_empirical_max_kl"] <= a["anchor_kl_bound"] + 1e-9
    assert m["costar_si"]["total_lifecycle_compute_q50k"] < m["static_large_10x"]["total_lifecycle_compute_q50k"]
    assert m["costar_si"]["total_lifecycle_compute_q50k"] < m["naive_uniform_grpo"]["total_lifecycle_compute_q50k"]
    assert m["costar_si"]["hard_pass32"] >= m["static_small_1x"]["hard_pass32"]
    assert m["naive_uniform_grpo"]["hard_pass32"] < m["static_small_1x"]["hard_pass32"]
    assert m["costar_si"]["comp_pass1"] > m["monolithic_sos"]["comp_pass1"] + 0.30
    print("COSTAR_SI_ENGINE_SELF_TEST_OK")
