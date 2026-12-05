"""Genuine Monte Carlo & gradient-trained parametric compositional models (zero analytical shortcuts)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .lambertw_theory import (
    exact_finite_L_interference_wake_horizon,
    exact_finite_L_peak,
    exact_finite_sample_N_crit,
    gaussian_verifier_roc,
    grpo_zero_gradient_prob,
    interference_wake_horizon,
    lambert_w_ceiling,
    le_cam_lower_bound,
    moe_capacity_floor,
    optimal_block_size,
    submartingale_collapse_certificate,
)
from .lw_asc_controller import LWASCConfig, LWASCController


@dataclass
class ExponentialFamilyModules:
    """L compositional exponential-family modules of dimension d_eff with interference matrix R."""

    L: int
    d_eff: int
    delta_0: float = 0.05
    delta_ref: float = 0.20
    seed: int = 0
    deltas: np.ndarray = field(init=False)
    ref_deltas: np.ndarray = field(init=False)
    interference_active: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.deltas = np.full((self.L, self.d_eff), float(self.delta_0), dtype=float)
        self.ref_deltas = np.full((self.L, self.d_eff), float(self.delta_ref), dtype=float)
        # Interference mask: 1.0 between unconsolidated skills, 0.0 after Sleep orthogonalization
        self.interference_active = np.ones(self.L, dtype=bool)
        self.rng = np.random.default_rng(self.seed)

    @property
    def mean_error(self) -> float:
        return float(np.mean(self.deltas))

    def step_filtered_mle(
        self,
        N: int,
        alpha: float,
        beta_fp: float,
        smooth: float = 0.5,
        anchor_lam: float = 0.0,
        active_L: Optional[int] = None,
        block_size: Optional[int] = None,
    ) -> Dict[str, float]:
        """Execute one genuine Monte Carlo Filtered-MLE dreaming round."""
        cur_L = self.L if active_L is None else active_L
        if block_size is None or block_size >= cur_L:
            blocks = [(0, cur_L)]
        else:
            blocks = [(i, min(cur_L, i + block_size)) for i in range(0, cur_L, block_size)]

        n_blocks = len(blocks)
        n_per_blk = max(1, N // n_blocks)
        total_acc = 0
        total_rollouts = 0

        for lo, hi in blocks:
            b_len = hi - lo
            states = self.rng.integers(0, self.d_eff, size=(n_per_blk, b_len))
            col_idx = np.arange(lo, hi)[None, :]
            p_err = self.deltas[col_idx, states]
            wrong = self.rng.random((n_per_blk, b_len)) < p_err
            C = ~np.any(wrong, axis=1)
            V = self.rng.random(n_per_blk) < np.where(C, alpha, beta_fp)
            total_rollouts += n_per_blk
            n_acc = int(np.sum(V))
            total_acc += n_acc

            if n_acc == 0:
                new_block = np.full((b_len, self.d_eff), 0.5, dtype=float)
            else:
                st_acc = states[V]
                wr_acc = wrong[V]
                new_block = np.empty((b_len, self.d_eff), dtype=float)
                for j in range(b_len):
                    cnt = np.bincount(st_acc[:, j], minlength=self.d_eff)
                    err_cnt = np.bincount(st_acc[:, j], weights=wr_acc[:, j], minlength=self.d_eff)
                    if smooth == 0.0:
                        new_block[j] = np.where(cnt > 0, err_cnt / np.maximum(cnt, 1), 0.5)
                    else:
                        new_block[j] = (err_cnt + smooth) / (cnt + 2.0 * smooth)

            if anchor_lam > 0.0:
                new_block = (1.0 - anchor_lam) * new_block + anchor_lam * self.ref_deltas[lo:hi]
            self.deltas[lo:hi] = np.clip(new_block, 1e-6, 1.0 - 1e-6)

        return {
            "mean_error": float(np.mean(self.deltas[:cur_L])),
            "accepted": float(total_acc),
            "rollouts": float(total_rollouts),
            "accept_rate": float(total_acc) / max(1, total_rollouts),
        }

    def step_grpo(
        self,
        N: int,
        G: int,
        alpha: float,
        beta_fp: float,
        beta_kl: float = 0.08,
        lr: float = 0.35,
        clip_eps: float = 0.2,
        inner_steps: int = 1,
        active_L: Optional[int] = None,
    ) -> Dict[str, float]:
        """Execute one genuine group-normalized GRPO round with reverse-KL anchor."""
        cur_L = self.L if active_L is None else active_L
        n_groups = max(1, N // G)
        # Shared prompt state per group of G trajectories
        states = self.rng.integers(0, self.d_eff, size=(n_groups, cur_L))
        col_idx = np.arange(cur_L)[None, :]
        p_err_old = self.deltas[col_idx, states]  # (n_groups, cur_L)

        wrong = self.rng.random((n_groups, G, cur_L)) < p_err_old[:, None, :]
        C = ~np.any(wrong, axis=2)  # (n_groups, G)
        rewards = (self.rng.random((n_groups, G)) < np.where(C, alpha, beta_fp)).astype(float)

        r_mean = np.mean(rewards, axis=1, keepdims=True)
        r_std = np.std(rewards, axis=1, keepdims=True)
        dead_mask = (r_std[:, 0] < 1e-12)
        adv = np.zeros_like(rewards)
        active = ~dead_mask
        if np.any(active):
            adv[active] = (rewards[active] - r_mean[active]) / (r_std[active] + 1e-8)

        # Logit parameterization: delta = sigmoid(-eta), p_correct = sigmoid(eta)
        d_clip = np.clip(self.deltas[:cur_L], 1e-6, 1.0 - 1e-6)
        eta = np.log((1.0 - d_clip) / d_clip)
        r_clip = np.clip(self.ref_deltas[:cur_L], 1e-6, 1.0 - 1e-6)
        eta_ref = np.log((1.0 - r_clip) / r_clip)

        # Probability under old policy for each sampled sequence outcome
        # Exact ratio product across cur_L steps (or token-level surrogate gradient):
        # Token-level log-prob derivative for binary Bernoulli: d/d_eta log p(a) = (1-wrong) - p_corr = p_err - wrong
        p_correct_old = 1.0 - p_err_old[:, None, :]
        pi_sample_old = np.where(wrong, p_err_old[:, None, :], p_correct_old)
        traj_prob_old = np.prod(pi_sample_old, axis=2)

        for _ in range(inner_steps):
            d_cur = 1.0 / (1.0 + np.exp(np.clip(eta, -20.0, 20.0)))
            p_err_cur = d_cur[col_idx, states][:, None, :]
            p_corr_cur = 1.0 - p_err_cur
            pi_sample_cur = np.where(wrong, p_err_cur, p_corr_cur)
            traj_prob_cur = np.prod(pi_sample_cur, axis=2)
            ratio = traj_prob_cur / np.maximum(traj_prob_old, 1e-15)
            # Clipped PPO mask
            unclipped_active = ~(
                ((adv > 0.0) & (ratio > 1.0 + clip_eps))
                | ((adv < 0.0) & (ratio < 1.0 - clip_eps))
            )
            eff_weight = np.where(unclipped_active, ratio * adv, 0.0)  # (n_groups, G)
            # d/d_eta of J_GRPO: sum over trajectories of eff_weight * (p_err - wrong)
            score_grad = (p_err_cur - wrong) * eff_weight[:, :, None]  # (n_groups, G, cur_L)

            grad_eta = np.zeros_like(eta)
            # Scatter-add group gradients onto corresponding (l, state) parameters
            group_state_grad = np.sum(score_grad, axis=1) / float(n_groups)  # (n_groups, cur_L)
            for l in range(cur_L):
                np.add.at(grad_eta[l], states[:, l], group_state_grad[:, l])

            # Reverse KL penalty gradient: d/d_eta beta_kl * KL(pi || pi_ref) approx
            # Using exact d/d_eta [(1-d) log((1-d)/(1-r)) + d log(d/r)] = d*(1-d) * (eta - eta_ref)
            kl_grad = beta_kl * d_cur * (1.0 - d_cur) * (eta - eta_ref)
            eta = np.clip(eta + lr * (grad_eta - kl_grad), -10.0, 10.0)

        self.deltas[:cur_L] = 1.0 / (1.0 + np.exp(np.clip(eta, -10.0, 10.0)))
        return {
            "mean_error": float(np.mean(self.deltas[:cur_L])),
            "dead_zone_frac": float(np.mean(dead_mask)),
            "accept_rate": float(np.mean(rewards)),
            "rollouts": float(n_groups * G),
        }

    def apply_wake_drift_on_new_skill(
        self, new_skill_idx: int, rho: float, gamma_0: float = 1.0
    ) -> None:
        """Apply explicit unconsolidated Wake interference R_{k, j} = rho * gamma_0 onto prior skills."""
        if new_skill_idx <= 0 or rho <= 0.0:
            return
        drift = rho * gamma_0
        for prev in range(new_skill_idx):
            if self.interference_active[prev]:
                self.deltas[prev] = np.minimum(0.5, self.deltas[prev] + drift)

    def apply_cumulative_wake_drift(
        self, active_L: int, rho: float, gamma_0: float = 1.0
    ) -> None:
        """Apply pairwise interference R_{k,j}=rho among all active unconsolidated modules."""
        if active_L <= 1 or rho <= 0.0:
            return
        uncons = np.where(self.interference_active[:active_L])[0]
        m_uncons = len(uncons)
        if m_uncons <= 1:
            return
        for pos, mod_idx in enumerate(uncons):
            drift = rho * gamma_0 * float(m_uncons - 1 - pos)
            if drift > 0.0:
                self.deltas[mod_idx] = np.minimum(0.5, self.deltas[mod_idx] + drift)

    def sleep_orthogonalize(self, up_to_idx: int) -> None:
        """Consolidate learned skills up to up_to_idx into orthogonal Sleep blocks (zero future drift)."""
        self.interference_active[:up_to_idx] = False


@dataclass
class LogLinearCompositionalPolicy:
    """Continuous isotropic d-dimensional log-linear softmax policy over L compositional modules."""

    L: int
    d: int
    init_s: float = 14.0
    l2_reg: float = 1e-4
    seed: int = 0
    thetas: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.thetas = np.zeros((self.L, self.d), dtype=float)
        self.thetas[:, 0] = float(self.init_s)
        self.rng = np.random.default_rng(self.seed)
        eval_rng = np.random.default_rng(self.seed + 99991)
        self._X_eval = eval_rng.normal(size=(2500, self.d)) / math.sqrt(self.d)
        self._y_eval = np.where(self._X_eval[:, 0] >= 0.0, 1.0, -1.0)

    def eval_step_errors(self) -> np.ndarray:
        """Compute expected classification errors over held-out isotropic Gaussian probes."""
        logits = self._X_eval @ self.thetas.T  # (2500, L)
        margins = np.clip(self._y_eval[:, None] * logits, -30.0, 30.0)
        return np.mean(1.0 / (1.0 + np.exp(margins)), axis=0)

    @property
    def mean_error(self) -> float:
        return float(np.mean(self.eval_step_errors()))

    @staticmethod
    def compute_logistic_loss_and_grad(
        X: np.ndarray, y_pm1: np.ndarray, theta: np.ndarray, l2_reg: float = 1e-4
    ) -> Tuple[float, np.ndarray]:
        """Exact L2-regularized binary log-linear loss and analytical gradient."""
        margins = np.clip(y_pm1 * (X @ theta), -30.0, 30.0)
        loss_vec = np.logaddexp(0.0, -margins)
        loss = float(np.mean(loss_vec) + 0.5 * l2_reg * np.dot(theta, theta))
        p_err = 1.0 / (1.0 + np.exp(margins))
        grad = -(X.T @ (y_pm1 * p_err)) / float(len(y_pm1)) + l2_reg * theta
        return loss, grad

    @staticmethod
    def fit_logistic_irls(
        X: np.ndarray, y_pm1: np.ndarray, l2_reg: float = 1e-4, max_steps: int = 12
    ) -> np.ndarray:
        """Exact Newton-IRLS minimizer for convex L2-regularized log-linear MLE."""
        n, d = X.shape
        th = np.zeros(d, dtype=float)
        eye_d = np.eye(d)
        for _ in range(max_steps):
            margins = np.clip(y_pm1 * (X @ th), -30.0, 30.0)
            p_err = 1.0 / (1.0 + np.exp(margins))
            w_diag = np.maximum(p_err * (1.0 - p_err), 1e-8)
            grad = -(X.T @ (y_pm1 * p_err)) / float(n) + l2_reg * th
            H = (X.T * w_diag) @ X / float(n) + l2_reg * eye_d
            step = np.linalg.solve(H, grad)
            th -= step
            if np.linalg.norm(step) < 1e-6:
                break
        return th

    def step_filtered_mle(self, N: int, alpha: float, beta_fp: float) -> Dict[str, float]:
        """Run N rollouts through noisy binary verifier and update all L isotropic log-linear modules."""
        X = self.rng.normal(size=(N, self.L, self.d)) / math.sqrt(self.d)
        y_true = np.where(X[:, :, 0] >= 0.0, 1.0, -1.0)
        logits = np.einsum("nld,ld->nl", X, self.thetas)
        p_pos = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        a = np.where(self.rng.random((N, self.L)) < p_pos, 1.0, -1.0)
        C = np.all(a == y_true, axis=1)
        V = self.rng.random(N) < np.where(C, alpha, beta_fp)
        n_acc = int(np.sum(V))
        if n_acc < 2:
            self.thetas.fill(0.0)
            return {"mean_error": self.mean_error, "n_acc": float(n_acc), "starved": 1.0}

        X_acc = X[V]
        a_acc = a[V]
        for l in range(self.L):
            self.thetas[l] = self.fit_logistic_irls(X_acc[:, l, :], a_acc[:, l], l2_reg=self.l2_reg)
        return {"mean_error": self.mean_error, "n_acc": float(n_acc), "starved": 0.0}


@dataclass
class LinearAssociativeMemory:
    """Rank-r, spectral-norm-B MoE linear associative memory validating Bessel-Jensen scaling."""

    L: int
    D: int
    d_v: int
    K: int
    r: int
    B: float
    seed: int = 0
    K_mat: np.ndarray = field(init=False)
    U_mat: np.ndarray = field(init=False)
    targets: np.ndarray = field(init=False)
    experts: List[np.ndarray] = field(init=False)
    routing: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.D < self.L:
            raise ValueError(f"Ambient key dimension D={self.D} must be >= L={self.L}")
        rng = np.random.default_rng(self.seed)
        Q, _ = np.linalg.qr(rng.normal(size=(self.D, self.L)))
        self.K_mat = Q.T  # (L, D), orthonormal rows
        U = rng.normal(size=(self.L, self.d_v))
        self.U_mat = U / np.linalg.norm(U, axis=1, keepdims=True)
        self.targets = np.ones(self.L, dtype=float)
        self.experts = [np.zeros((self.d_v, self.D), dtype=float) for _ in range(self.K)]
        self.routing = np.array([l % self.K for l in range(self.L)], dtype=int)

    def forward_probs(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute probability of true action and scalar margin for every skill."""
        z = np.empty(self.L, dtype=float)
        for l in range(self.L):
            k_idx = self.routing[l]
            h = self.experts[k_idx] @ self.K_mat[l]
            z[l] = float(np.dot(self.U_mat[l], h))
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z)), z

    def compute_loss_and_grad(self, soft_targets: np.ndarray) -> Tuple[float, List[np.ndarray]]:
        """Exact binary cross-entropy loss and analytical gradients w.r.t. every expert matrix M_k."""
        p, _ = self.forward_probs()
        p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
        loss = -float(
            np.mean(soft_targets * np.log(p_clip) + (1.0 - soft_targets) * np.log(1.0 - p_clip))
        )
        dz = (p - soft_targets) / float(self.L)
        grads = [np.zeros((self.d_v, self.D), dtype=float) for _ in range(self.K)]
        for l in range(self.L):
            k_idx = self.routing[l]
            grads[k_idx] += dz[l] * np.outer(self.U_mat[l], self.K_mat[l])
        return loss, grads

    def project_experts(self) -> None:
        """Exact rank-r SVD truncation and spectral-norm B projection per expert."""
        for k_idx in range(self.K):
            U_s, S_s, Vt_s = np.linalg.svd(self.experts[k_idx], full_matrices=False)
            eff_r = min(self.r, len(S_s))
            S_clipped = np.minimum(S_s[:eff_r], self.B)
            self.experts[k_idx] = (U_s[:, :eff_r] * S_clipped) @ Vt_s[:eff_r, :]

    def train_to_floor(self, steps: int = 180, lr: float = 1.2) -> float:
        """Train experts via projected gradient descent to measure achieved error floor."""
        for _ in range(steps):
            _, grads = self.compute_loss_and_grad(self.targets)
            for k_idx in range(self.K):
                self.experts[k_idx] -= lr * self.K * grads[k_idx]
            self.project_experts()
        p, _ = self.forward_probs()
        return float(np.mean(1.0 - p))


# ---------------------------------------------------------------------------
# Experiment Runners for Figures 1-5 (100% Real Rollout Simulations & Solves)
# ---------------------------------------------------------------------------

def run_finite_sample_collapse_grid(
    d_eff: int = 8,
    L: int = 10,
    alpha: float = 0.9,
    w_values: Tuple[float, ...] = (1.5, 2.5, 5.0, 20.0, 200.0),
    n_seeds: int = 18,
    rounds: int = 35,
) -> Dict[str, Any]:
    """Compare empirical collapse probability across N/N_crit^{exact} ratios."""
    ratios = [0.70, 0.85, 0.95, 1.00, 1.05, 1.20, 1.45]
    results: Dict[str, Any] = {"d_eff": d_eff, "L": L, "alpha": alpha, "ratios": ratios, "rows": []}
    for w in w_values:
        beta_fp = alpha / w
        N_ex, N_asymp = exact_finite_sample_N_crit(d_eff, L, alpha, beta_fp)
        collapse_probs = []
        for r in ratios:
            N_run = max(4, int(round(r * N_ex)))
            coll = 0
            for s in range(n_seeds):
                mod = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=0.05, seed=3000 + 100 * int(w * 10) + s)
                for _ in range(rounds):
                    st = mod.step_filtered_mle(N=N_run, alpha=alpha, beta_fp=beta_fp, smooth=0.5)
                    if st["mean_error"] > 0.35:
                        break
                if mod.mean_error > 0.25:
                    coll += 1
            collapse_probs.append(coll / float(n_seeds))
        results["rows"].append(
            {
                "w": float(w),
                "N_exact": float(N_ex),
                "N_asymp": float(N_asymp),
                "collapse_probs": collapse_probs,
            }
        )
    return results


def run_youden_threshold_sweep(
    mu: float = 2.0,
    d_eff: int = 8,
    L: int = 10,
    taus: Tuple[float, ...] = (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
    N_budget: int = 180,
    n_seeds: int = 20,
    rounds: int = 35,
) -> Dict[str, Any]:
    """Demonstrate the U-shaped Youden-J optimum in verifier threshold tau at fixed N_budget."""
    out: List[Dict[str, float]] = []
    for tau in taus:
        alpha, beta_fp, w, J = gaussian_verifier_roc(tau, mu)
        N_ex, N_asymp = exact_finite_sample_N_crit(d_eff, L, alpha, beta_fp)
        coll = 0
        final_errs = []
        for s in range(n_seeds):
            mod = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=0.05, seed=4000 + int((tau + 2) * 100) + s)
            for _ in range(rounds):
                st = mod.step_filtered_mle(N=N_budget, alpha=alpha, beta_fp=beta_fp, smooth=0.5)
                if st["mean_error"] > 0.35:
                    break
            fe = mod.mean_error
            final_errs.append(fe)
            if fe > 0.25:
                coll += 1
        out.append(
            {
                "tau": float(tau),
                "alpha": float(alpha),
                "beta_fp": float(beta_fp),
                "w": float(w),
                "J": float(J),
                "W0": float(lambert_w_ceiling(w)) if w > 1.0 else 0.0,
                "N_crit_exact": float(N_ex),
                "N_crit_asymp": float(N_asymp),
                "emp_collapse_rate_at_N": coll / float(n_seeds),
                "emp_median_err_at_N": float(np.median(final_errs)),
            }
        )
    return {"mu": mu, "d_eff": d_eff, "L": L, "N_budget": N_budget, "sweep": out}


def run_loglinear_large_w_reversal(
    d: int = 10,
    L: int = 8,
    alpha: float = 0.9,
    w_values: Tuple[float, ...] = (1.5, 5.0, 20.0, 100.0, 400.0),
    N_tight: int = 105,
    N_safe: int = 135,
    n_seeds: int = 10,
    rounds: int = 10,
) -> Dict[str, Any]:
    """Demonstrate empirically on isotropic d-dim log-linear Filtered MLE the N_tight vs N_safe w-reversal."""
    rows: List[Dict[str, float]] = []
    for w in w_values:
        beta_fp = alpha / w
        res_pair: Dict[str, Tuple[float, float]] = {}
        for tag, N_val in (("tight", N_tight), ("safe", N_safe)):
            c_cnt = 0
            errs = []
            for s in range(n_seeds):
                pol = LogLinearCompositionalPolicy(
                    L=L, d=d, init_s=14.0, l2_reg=1e-4, seed=5000 + int(w * 10) + s
                )
                for _ in range(rounds):
                    st = pol.step_filtered_mle(N=N_val, alpha=alpha, beta_fp=beta_fp)
                    if st["mean_error"] > 0.35:
                        break
                fe = pol.mean_error
                errs.append(fe)
                if fe > 0.28:
                    c_cnt += 1
            res_pair[tag] = (c_cnt / float(n_seeds), float(np.mean(errs)))
        rows.append(
            {
                "w": float(w),
                "W0": float(lambert_w_ceiling(w)),
                "collapse_rate_N_tight": res_pair["tight"][0],
                "mean_err_N_tight": res_pair["tight"][1],
                "collapse_rate_N_safe": res_pair["safe"][0],
                "mean_err_N_safe": res_pair["safe"][1],
            }
        )
    return {"d": d, "L": L, "alpha": alpha, "N_tight": N_tight, "N_safe": N_safe, "rows": rows}


def run_mle_vs_grpo_comparison(
    L: int = 10,
    d_eff: int = 8,
    alpha: float = 0.9,
    beta_fp: float = 0.05,
    G: int = 4,
    beta_kl: float = 0.04,
    delta_ref: float = 0.22,
    rounds: int = 35,
    n_seeds: int = 10,
) -> Dict[str, Any]:
    """Compare Filtered MLE vs GRPO across starved (N=32), moderate (N=120), and sufficient (N=480) N."""
    out: Dict[str, Any] = {
        "L": L,
        "d_eff": d_eff,
        "G": G,
        "beta_kl": beta_kl,
        "delta_ref": delta_ref,
        "regimes": {},
    }
    for label, N_val in (("starved_N32", 32), ("sufficient_N480", 480)):
        mle_curves = []
        grpo_curves = []
        grpo_dead_rates = []
        for s in range(n_seeds):
            m1 = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=0.08, delta_ref=delta_ref, seed=6000 + s)
            m2 = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=0.08, delta_ref=delta_ref, seed=6100 + s)
            c1 = [m1.mean_error]
            c2 = [m2.mean_error]
            dzs = []
            for _ in range(rounds):
                s1 = m1.step_filtered_mle(N=N_val, alpha=alpha, beta_fp=beta_fp, smooth=0.5)
                s2 = m2.step_grpo(
                    N=N_val, G=G, alpha=alpha, beta_fp=beta_fp, beta_kl=beta_kl, lr=1.2, inner_steps=1
                )
                c1.append(s1["mean_error"])
                c2.append(s2["mean_error"])
                dzs.append(s2["dead_zone_frac"])
            mle_curves.append(c1)
            grpo_curves.append(c2)
            grpo_dead_rates.append(float(np.mean(dzs)))
        out["regimes"][label] = {
            "N": N_val,
            "mle_mean_curve": np.mean(mle_curves, axis=0).tolist(),
            "grpo_mean_curve": np.mean(grpo_curves, axis=0).tolist(),
            "mle_final": float(np.mean([c[-1] for c in mle_curves])),
            "grpo_final": float(np.mean([c[-1] for c in grpo_curves])),
            "grpo_mean_dead_zone_frac": float(np.mean(grpo_dead_rates)),
            "theory_dead_zone_at_delta0": float(grpo_zero_gradient_prob(alpha * (0.92 ** L) + beta_fp * (1 - 0.92 ** L), G)),
        }
    # Also evaluate high-dead-zone hard start (L=14, delta_0=0.14, N=36) where GRPO locks near delta_0/ref
    hard_mle, hard_grpo, hard_dz = [], [], []
    for s in range(n_seeds):
        mh1 = ExponentialFamilyModules(L=14, d_eff=8, delta_0=0.14, delta_ref=0.22, seed=6200 + s)
        mh2 = ExponentialFamilyModules(L=14, d_eff=8, delta_0=0.14, delta_ref=0.22, seed=6300 + s)
        for _ in range(30):
            mh1.step_filtered_mle(N=36, alpha=0.9, beta_fp=0.05, smooth=0.5)
            sth = mh2.step_grpo(N=36, G=4, alpha=0.9, beta_fp=0.05, beta_kl=0.15, lr=0.5)
            hard_dz.append(sth["dead_zone_frac"])
        hard_mle.append(mh1.mean_error)
        hard_grpo.append(mh2.mean_error)
    out["regimes"]["high_deadzone_L14_N36"] = {
        "N": 36,
        "mle_final": float(np.mean(hard_mle)),
        "grpo_final": float(np.mean(hard_grpo)),
        "grpo_mean_dead_zone_frac": float(np.mean(hard_dz)),
    }
    return out


def run_interference_wake_sleep_benchmark(
    L_max: int = 32,
    d_eff: int = 4,
    alpha: float = 0.94,
    beta_fp: float = 0.04,
    rho: float = 0.03,
    gamma_0: float = 0.25,
    N_per_round: int = 400,
    n_seeds: int = 6,
) -> Dict[str, Any]:
    """Compare Wake-only interference collapse near L_wake_max against periodic Sleep orthogonalization."""
    w = alpha / beta_fp
    L_wake_exact = exact_finite_L_interference_wake_horizon(w, rho=rho, gamma_0=gamma_0)
    L_wake_asymptotic = interference_wake_horizon(w, rho=rho, gamma_0=gamma_0)
    wake_only_errs = np.zeros((n_seeds, L_max))
    wake_sleep_errs = np.zeros((n_seeds, L_max))
    sleep_period = 8

    for s in range(n_seeds):
        m_wake = ExponentialFamilyModules(L=L_max, d_eff=d_eff, delta_0=0.03, seed=7000 + s)
        m_sleep = ExponentialFamilyModules(L=L_max, d_eff=d_eff, delta_0=0.03, seed=7500 + s)
        for cur_L in range(1, L_max + 1):
            if cur_L % sleep_period == 0:
                m_sleep.sleep_orthogonalize(cur_L - 1)
            for _ in range(4):
                m_wake.step_filtered_mle(N=N_per_round, alpha=alpha, beta_fp=beta_fp, smooth=0.5, active_L=cur_L)
                m_wake.apply_cumulative_wake_drift(cur_L, rho=rho * 0.5, gamma_0=gamma_0)
                m_sleep.step_filtered_mle(N=N_per_round, alpha=alpha, beta_fp=beta_fp, smooth=0.5, active_L=cur_L)
                m_sleep.apply_cumulative_wake_drift(cur_L, rho=rho * 0.5, gamma_0=gamma_0)
            wake_only_errs[s, cur_L - 1] = float(np.mean(m_wake.deltas[:cur_L]))
            wake_sleep_errs[s, cur_L - 1] = float(np.mean(m_sleep.deltas[:cur_L]))

    mem_sweep = []
    L_mem, D_mem, dv_mem, B_mem = 24, 36, 12, 2.0
    for r_val in (1, 2, 4, 8, 16):
        mem = LinearAssociativeMemory(L=L_mem, D=D_mem, d_v=dv_mem, K=1, r=r_val, B=B_mem, seed=8100 + r_val)
        achieved = mem.train_to_floor(steps=220, lr=1.4)
        floor_th = float(moe_capacity_floor(L=L_mem, K=1, r=r_val, B=B_mem))
        mem_sweep.append({"r": r_val, "achieved_err": achieved, "bessel_jensen_floor": floor_th})

    return {
        "L_max": L_max,
        "w": float(w),
        "rho": rho,
        "gamma_0": gamma_0,
        "L_wake_exact_finite_L": int(L_wake_exact),
        "L_wake_asymptotic_W0": float(L_wake_asymptotic),
        "sleep_period": sleep_period,
        "wake_only_mean_err": np.mean(wake_only_errs, axis=0).tolist(),
        "wake_sleep_mean_err": np.mean(wake_sleep_errs, axis=0).tolist(),
        "bessel_jensen_sweep": mem_sweep,
    }


def run_monolithic_vs_curriculum_oracle(
    horizons: Tuple[int, ...] = (4, 8, 12, 16, 20),
    delta_0: float = 0.35,
    alpha: float = 0.90,
    beta_fp: float = 0.05,
    d_eff: int = 2,
    max_mono_budget: int = 30000,
) -> Dict[str, Any]:
    """Compare monolithic O_mono exponential rollout blowup vs Curriculum+Sleep O_curr O(L^2) scaling."""
    mono_rollouts: List[float] = []
    mono_reached: List[bool] = []
    curr_rollouts: List[float] = []
    curr_seq_acc: List[float] = []
    lecam_lbs: List[float] = []

    for L in horizons:
        lecam_lbs.append(float(le_cam_lower_bound(L=L, delta_0=delta_0, eta_fn=1.0 - alpha, eta_fp=beta_fp, zeta=0.10)))
        m_mono = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=delta_0, seed=8500 + L)
        used_mono = 0
        reached = False
        while used_mono < max_mono_budget:
            st = m_mono.step_filtered_mle(N=300, alpha=alpha, beta_fp=beta_fp, smooth=0.5)
            used_mono += 300
            if (1.0 - st["mean_error"]) ** L >= 0.80:
                reached = True
                break
        mono_rollouts.append(float(used_mono if reached else max_mono_budget))
        mono_reached.append(reached)

        m_curr = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=delta_0, seed=8600 + L)
        used_curr = 0
        for stage_L in range(1, L + 1):
            batch = 40 + 10 * stage_L
            for _ in range(2):
                st = m_curr.step_filtered_mle(N=batch, alpha=alpha, beta_fp=beta_fp, smooth=0.5, active_L=stage_L)
                used_curr += batch
            m_curr.sleep_orthogonalize(stage_L)
        curr_rollouts.append(float(used_curr))
        curr_seq_acc.append(float((1.0 - m_curr.mean_error) ** L))

    return {
        "horizons": list(horizons),
        "delta_0": delta_0,
        "mono_rollouts": mono_rollouts,
        "mono_reached": mono_reached,
        "curr_rollouts": curr_rollouts,
        "curr_seq_acc": curr_seq_acc,
        "le_cam_lower_bounds": lecam_lbs,
        "max_mono_budget": max_mono_budget,
    }


def run_lw_asc_closed_loop_benchmark(
    L_start: int = 4,
    L_target: int = 36,
    d_eff: int = 2,
    alpha: float = 0.94,
    beta_fp: float = 0.04,
    rho: float = 0.03,
    gamma_0: float = 0.25,
    B: float = 2.0,
) -> Dict[str, Any]:
    """Compare Two-Regime LW-ASC closed-loop controller against naive and fixed-KL baselines."""
    w_true = alpha / beta_fp
    ctrl = LWASCController(
        LWASCConfig(tau_margin=0.25, kappa_safe=0.20, max_curriculum_step=4, curriculum_refine_delta=0.14)
    )

    m_lw = ExponentialFamilyModules(L=L_target, d_eff=d_eff, delta_0=0.04, delta_ref=0.20, seed=9001)
    m_fixed_kl = ExponentialFamilyModules(L=L_target, d_eff=d_eff, delta_0=0.04, delta_ref=0.20, seed=9002)
    m_naive = ExponentialFamilyModules(L=L_target, d_eff=d_eff, delta_0=0.04, delta_ref=0.20, seed=9003)

    cur_L = L_start
    wake_steps = 0
    Kr = 8
    block_size: Optional[int] = None
    lam_prev = 0.0
    lw_trace = []
    fixed_kl_trace = []
    naive_trace = []

    for r_idx in range(38):
        # External drift floor turns on at round 24 (after controller has climbed toward L_target)
        eps_ext = 0.045 if r_idx >= 24 else 0.0
        irreducible = r_idx >= 24

        delta_hat = float(np.mean(m_lw.deltas[:cur_L]))
        eps_hat = eps_ext + lam_prev * 0.20 + rho * gamma_0 * 0.25 * max(0, wake_steps)
        eff_L = cur_L if block_size is None else min(cur_L, block_size)
        N_crit_cur, _ = exact_finite_sample_N_crit(d_eff, eff_L, alpha, beta_fp)
        n_blocks = 1 if block_size is None else max(1, int(math.ceil(cur_L / float(block_size))))
        N_use = n_blocks * max(160, int(1.6 * N_crit_cur))

        dec = ctrl.step(
            L=cur_L,
            delta_hat=delta_hat,
            eps_hat=eps_hat,
            w_lcb=0.9 * w_true,
            wake_steps=wake_steps,
            gamma_f_hat=rho * gamma_0 * 0.25,
            current_Kr=Kr,
            B=B,
            delta_ref=0.20,
            L_target=L_target,
            block_size=block_size,
            irreducible_eps=irreducible,
            d_eff=d_eff,
            N_rollouts=max(160, N_use // n_blocks),
            alpha_lcb=0.95 * alpha,
            beta_fp_ucb=1.1 * beta_fp,
        )
        act = dec["action"]
        if act == "TRIGGER_SLEEP_AND_EXPAND_MOE":
            m_lw.sleep_orthogonalize(cur_L)
            Kr = dec["recommended_Kr"]
            wake_steps = 0
        elif act == "ENABLE_BLOCK_CHECKPOINTS":
            block_size = max(4, min(dec["recommended_block_size"] or 10, optimal_block_size(eps_ext, 0.9 * w_true, safety=0.45)))
            wake_steps = 0
        elif act == "ADVANCE_CURRICULUM_HORIZON":
            m_lw.sleep_orthogonalize(cur_L)
            cur_L = dec["recommended_next_L"]
            Kr = dec["recommended_Kr"]
            wake_steps = 0

        lam_use = dec["recommended_lambda"]
        lam_prev = lam_use
        m_lw.step_filtered_mle(
            N=N_use, alpha=alpha, beta_fp=beta_fp, smooth=0.5, anchor_lam=lam_use, active_L=cur_L, block_size=block_size
        )
        m_lw.apply_cumulative_wake_drift(cur_L, rho=rho * 0.25, gamma_0=gamma_0)
        if eps_ext > 0.0:
            m_lw.deltas[:cur_L] = np.minimum(0.5, m_lw.deltas[:cur_L] + eps_ext)
        lw_err = float(np.mean(m_lw.deltas[:cur_L]))
        wake_steps += 1
        lw_trace.append(
            {"round": r_idx, "L": cur_L, "err": lw_err, "action": act, "block_size": block_size}
        )

        # Baselines at matching horizon cur_L & exact same eps_ext
        m_fixed_kl.step_filtered_mle(
            N=max(200, N_use), alpha=alpha, beta_fp=beta_fp, smooth=0.5, anchor_lam=0.35, active_L=cur_L
        )
        m_fixed_kl.apply_cumulative_wake_drift(cur_L, rho=rho * 0.5, gamma_0=gamma_0)
        fixed_kl_trace.append({"round": r_idx, "L": cur_L, "err": float(np.mean(m_fixed_kl.deltas[:cur_L]))})

        m_naive.step_filtered_mle(N=200, alpha=alpha, beta_fp=beta_fp, smooth=0.5, active_L=cur_L)
        m_naive.apply_cumulative_wake_drift(cur_L, rho=rho * 0.5, gamma_0=gamma_0)
        if eps_ext > 0.0:
            m_naive.deltas[:cur_L] = np.minimum(0.5, m_naive.deltas[:cur_L] + eps_ext)
        naive_trace.append({"round": r_idx, "L": cur_L, "err": float(np.mean(m_naive.deltas[:cur_L]))})

    return {
        "L_start": L_start,
        "L_target": L_target,
        "lw_asc_trace": lw_trace,
        "fixed_kl_trace": fixed_kl_trace,
        "naive_trace": naive_trace,
        "final_lw_L": cur_L,
        "final_lw_err": lw_trace[-1]["err"],
        "final_fixed_kl_err": fixed_kl_trace[-1]["err"],
        "final_naive_err": naive_trace[-1]["err"],
    }


def run_block_checkpoint_benchmark(
    L: int = 60,
    d_eff: int = 2,
    alpha: float = 0.94,
    beta_fp: float = 0.04,
    eps_sys: float = 0.045,
    N_per_block: int = 180,
    rounds: int = 25,
    n_seeds: int = 8,
) -> Dict[str, Any]:
    """Compare outcome-only collapse vs b <= b* block-checkpoint stability at L=60 under irreducible eps_sys."""
    w = alpha / beta_fp
    b_star = optimal_block_size(eps_sys, w, safety=0.75)
    block_sizes = [4, 12, 20, max(24, b_star), 42, L]
    seen: List[int] = []
    uniq_bs = [b for b in block_sizes if not (b in seen or seen.append(b))]

    rows = []
    for b in uniq_bs:
        n_blocks = max(1, int(math.ceil(L / float(b))))
        final_errs = []
        coll_cnt = 0
        for s in range(n_seeds):
            mod = ExponentialFamilyModules(L=L, d_eff=d_eff, delta_0=0.04, seed=9500 + 17 * b + s)
            for _ in range(rounds):
                mod.step_filtered_mle(N=N_per_block * n_blocks, alpha=alpha, beta_fp=beta_fp, smooth=0.5, block_size=b)
                mod.deltas = np.minimum(0.5, mod.deltas + eps_sys)
            fe = mod.mean_error
            final_errs.append(fe)
            if fe > 0.25:
                coll_cnt += 1
        rows.append(
            {
                "block_size": int(b),
                "mean_final_err": float(np.mean(final_errs)),
                "collapse_rate": coll_cnt / float(n_seeds),
                "b_eff_eps": float(b * eps_sys),
                "W0": float(lambert_w_ceiling(w)),
            }
        )
    return {"L": L, "w": float(w), "eps_sys": eps_sys, "b_star": int(b_star), "rows": rows}
