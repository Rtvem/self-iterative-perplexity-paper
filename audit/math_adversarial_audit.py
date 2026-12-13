"""Reproduce the Papers I-IV proof audit. Run with --publish once in Qualia."""

import argparse
import asyncio
import itertools
import json
import math
import sys
from dataclasses import dataclass
from os.path import abspath, dirname, join
from types import ModuleType, SimpleNamespace

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import lambertw
from scipy.stats import binom, norm

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from compute_optimal_self_iteration.src.compute_optimal_theory import (
    optimal_lifecycle_target_p,
    total_lifecycle_cost,
)
from compute_optimal_self_iteration.src.costar_si_engine import COSTARSIController
from conversational_continual_learning.src.conversational_theory import (
    VilleMDLGate,
    fg_csd_two_stage_update,
)
from sleep_self_improvement.src.lambertw_theory import exact_finite_sample_N_crit

# Import just the audited modules, without the package's eager imports of
# unrelated optional engines. A private namespace preserves relative imports.
audit_toolkit = ModuleType("_audit_toolkit")
audit_toolkit.__path__ = [join(dirname(dirname(abspath(__file__))), "toolkit")]
sys.modules[audit_toolkit.__name__] = audit_toolkit
from _audit_toolkit.extract_activation_rms import RunningRMSAccumulator
from _audit_toolkit.multiskill_posttraining import (
    closed_loop_sequential_hc_fmerge,
    compute_dop_grpo_advantages,
    damped_anchor_schedule,
    goodhart_peak_analysis,
)

SCRIPT = "self-iterative-perplexity-paper-main/audit/math_adversarial_audit.py"
TASK = "T-879c3c5f5679"
FLAW = "FLAW_CONFIRMED"
LIMIT = "LIMITATION_QUANTIFIED"
PASS = "PASS_UNDER_STRESS"


@dataclass
class Ledger:
    row_ids: list
    records: list

    def add(self, key, paper, target, check_type, verdict, name, value, bound, note):
        assert all(math.isfinite(item) for item in (value, bound))
        self.row_ids.append(f"{TASK}:{key}")
        self.records.append(dict(
            agent_track="math_audit", paper=paper, target=target, check_type=check_type,
            verdict=verdict, metric_name=name, metric_value=float(value),
            baseline_or_bound=float(bound), script_path=SCRIPT, summary=note,
        ))


def sos_and_lifecycle(ledger):
    # Each binary stop history is one constant run followed by its complement,
    # or one of the two homogeneous length-G histories. In a four-action softmax
    # with logits log(pi)+theta*s, the conditional class score means differ by 1.
    for cap, p in itertools.product((16, 48), (.001, .01, .5, .99, .999)):
        pi = np.array([p / 2, p / 2, (1-p) / 2, (1-p) / 2])
        scores = np.array([1-p+.7, 1-p-.7, -p+.2, -p-.2])
        scores -= pi @ scores
        mu_pos = (pi[:2] @ scores[:2]) / p
        mu_neg = (pi[2:] @ scores[2:]) / (1-p)
        k = np.arange(1, cap)
        pos_first = (1-p)*p**k
        neg_first = p*(1-p)**k
        mass = float(np.sum(pos_first + neg_first))
        missing = p**cap + (1-p)**cap
        assert abs(mass + missing - 1) < 1e-13
        tau = (k+1) @ (pos_first + neg_first) + cap*missing
        tau_closed = 1 + p*(1-p**(cap-1))/(1-p) + (1-p)*(1-(1-p)**(cap-1))/p
        assert abs(tau - tau_closed) < 1e-11
        joint = mass * (mu_pos-mu_neg)
        assert abs(joint/mass - 1) < 1e-12
        rloo_cap = np.sum((pos_first + neg_first)/(k+1))
        rloo_inf = p/(1-p)*(-math.log(p)-(1-p)) + (1-p)/p*(-math.log1p(-p)-p)
        assert rloo_cap < rloo_inf
        cap_var = (pos_first @ (.49/k+.04) + neg_first @ (.49+.04/k))/mass
        var_inf = .49*(1-p)*(1-math.log1p(-p)) + .04*p*(1-math.log(p))
        assert var_inf <= cap_var <= .53+1e-12
        suffix = f"{cap}-{p:g}"
        ledger.add(f"sos-cond-{suffix}", "IV", "Theorem 2(b)", "history enumeration", PASS,
                   "conditional contrast mean", joint/mass, 1., f"G={cap}, p={p}; four-action softmax.")
        ledger.add(f"sos-zero-{suffix}", "IV", "Theorem 2(b)", "history enumeration", LIMIT,
                   "per-attempt zero-filled mean", joint, 1., f"G={cap}, p={p}; missing pair={missing:.8g}.")
        if p in (.001, .999):
            ledger.add(f"sos-rloo-{suffix}", "IV", "Theorem 2(b)", "history enumeration", LIMIT,
                       "RLOO relative to reward gradient", rloo_cap/(p*(1-p)), rloo_inf/(p*(1-p)),
                       f"G={cap}, p={p}; pair-conditional ratio={rloo_cap/(mass*p*(1-p)):.8g}; conditional variance {cap_var:.8g} vs uncapped {var_inf:.8g}.")
    # At a finite cap with no non-pair update, the numerator and denominator
    # both shrink. Compare true capped and uncapped gain per charged draw.
    p, cap = .01, 16
    mass = 1-p**cap-(1-p)**cap
    tau_cap = 1+sum(p**j+(1-p)**j for j in range(1, cap))
    tau_inf = (1-p+p*p)/(p*(1-p))
    efficiency_ratio = mass*tau_inf/tau_cap
    assert 0 < efficiency_ratio < 1
    ledger.add("sos-efficiency", "IV", "Theorem 2(c)", "finite-cap accounting", LIMIT,
               "capped gain per draw relative to uncapped", efficiency_ratio, 1.,
               "p=.01, G=16, per-attempt zero update on no pair; this is charged-draw arithmetic, not wall clock.")
    u = .25
    correct, proof_value = u*u/(1-u), u*u/(1-2*u)
    assert correct == 1/12 and proof_value != correct
    ledger.add("sos-proof-typo", "IV", "Theorem 2(c)", "algebraic substitution", FLAW,
               "proof's I(1/2) at unit cost and step", proof_value, correct,
               "The displayed p-expression is sound; the proof rewrites denominator as 1-2u instead of 1-u.")
    pair_weights = np.array([1-(.99**16 + .01**16), 1-2*.5**16])
    kept_mean = pair_weights @ [1., 3.] / pair_weights.sum()
    assert kept_mean > 2.5
    ledger.add("sos-prompt", "IV", "Theorem 2(b)", "prompt mixture", LIMIT,
               "kept-prompt mean", kept_mean, 2., "Equal prompt weights before dropping non-pairs; p=.01,.5 and gradients 1,3.")

    class FixedUniforms:
        def random(self, shape):
            assert shape == (48, 1, 1)
            return np.array([.25, .75] + [.25]*46).reshape(shape)

    controller = SimpleNamespace(g_max=48, rng=FixedUniforms(), cumulative_train_compute=0., total_rollouts=0)
    unit = SimpleNamespace(_cached_probs=np.array([[.5, .5]]), step_end=1, step_start=0,
                           y_seq=np.array([0]), unit_cost=1.)
    rollout = COSTARSIController.stop_on_signal_rollout(controller, unit)
    assert rollout["tau"] == 2 and rollout["cost"] == 2
    ledger.add("sos-pregenerate", "IV", "COSTAR-SI SoS", "implementation execution", LIMIT,
               "generated categorical candidates vs charged", controller.g_max, rollout["tau"],
               "Cached one-step policy and mixed first two rewards; vectorized generator processes the full cap; no wall-clock speed claimed.")

    p0, pmax, q, eps = .6, .99, 100, .5
    p_star = optimal_lifecycle_target_p(q, p0, pmax, 1., 1., eps)
    continuous = total_lifecycle_cost(p0, q, p0, 1., 1., eps)/q
    assert p_star > .8 and continuous < 1
    ledger.add("life-cap1", "IV", "Theorem 4", "discrete cost", LIMIT,
               "inference rollouts per query", 1., continuous, "p=.60, reliability=.50; integer cap is one.")
    ledger.add("life-opt", "IV", "Theorem 4", "discrete optimum", LIMIT,
               "optimal base-model success probability", p0, p_star, "All feasible p already meet reliability in one rollout; training strictly increases cost.")

    def discrete_cost(p, cap):
        return total_lifecycle_cost(p, 0, .3, 1., 1., .1) + 10_000*sum((1-p)**i for i in range(cap))

    boundary = 1-math.sqrt(.1)
    left, right = discrete_cost(boundary, 3), discrete_cost(boundary, 2)
    assert math.isclose(left-right, 10_000*.1, abs_tol=1e-10)
    ledger.add("life-jump", "IV", "Theorem 4", "discrete cost", LIMIT,
               "left-limit cost gap at K 3 to 2", left-right, 0., "p=1-sqrt(.1), Q=10000; integer objective has a downward jump.")
    p_small, p_large, relative = .55, .90, 1.1
    smooth_ratio = p_large/(relative*.60)
    int_ratio = 1./relative
    assert int_ratio < 1 < smooth_ratio and p_small >= .5
    ledger.add("life-breakeven", "IV", "Theorem 4(b)", "discrete break-even reversal", LIMIT,
               "asymptotic small to large cost ratio", int_ratio, smooth_ratio,
               "Reliability .5; p0S=.55, pmaxS=.60, pL=.90, cL/cS=1.1; both integer caps are one.")


def fisher_and_closed_loop(ledger):
    u = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    rot = np.array([[1, 1], [1, -1]])/math.sqrt(2)
    rho = .99
    x = u @ np.diag(np.sqrt([1+rho, 1-rho])) @ rot.T
    sigma = x.T @ x / len(x)
    acc = RunningRMSAccumulator()
    acc.update("audit", x)
    rms = acc.rms_array("audit")
    np.testing.assert_allclose(rms, [1, 1], atol=1e-14)
    target = np.diag([1., 2.]) @ rot.T
    diag_fit = np.diag([0., 2.]) @ rot.T
    full_fit = np.diag([1., 0.]) @ rot.T
    distortion = lambda fit: np.mean(np.sum(((fit-target) @ x.T)**2, axis=0))/2
    diag_loss, full_loss = distortion(diag_fit), distortion(full_fit)
    assert math.isclose(diag_loss/full_loss, (1+rho)/(4*(1-rho)))
    assert np.linalg.eigvalsh(target @ sigma @ target.T)[1] > 4*(1-rho)
    ledger.add("fisher-rms", "I", "Theorem 4.3(b)", "rank-one exact fixture", LIMIT,
               "full-metric loss with diagonal RMS", diag_loss, full_loss, "rho=.99; empirical second moments have unit diagonal, different Fisher singular direction.")

    x = np.array([.5, 1.5])
    ref = np.tile(x, (2, 1))
    cl = x.copy()
    ol = x.copy()
    bound = prev_err = 0.
    trail = []
    for delta in [(-4, 0), (2, -4), (-4, 4)]:
        ustar = np.tanh(ref)
        delta = np.array(delta)[:, None]
        ref_next = ref + (2+delta)*ustar
        uc, uo = np.tanh(cl), np.tanh(ol)
        base = cl + 2*uc
        z = ref_next-base
        a_cl = np.sum(uc*z)/(2*(uc@uc))
        a_ol = np.sum(delta*ustar**2)/np.sum(ustar**2)
        d = ref+2*ustar-base

        def perp(t):
            return t - np.sum(t*uc)/(2*(uc@uc))*uc

        rms_norm = lambda t: float(np.sqrt(np.mean(t*t)))
        rho_cl = rms_norm(perp(d))/prev_err if prev_err else 0.
        bound = rho_cl*bound + rms_norm(perp(delta*ustar))
        cl_next, ol_next = base+a_cl*uc, ol+(2+a_ol)*uo
        e_cl, e_ol = rms_norm(ref_next-cl_next), rms_norm(ref_next-ol_next)
        one_step_ol = rms_norm(ref_next-base-a_ol*uc)
        assert e_cl <= one_step_ol+1e-12 and e_cl <= bound+1e-12
        trail.append((a_cl, a_ol, e_cl, e_ol, bound))
        ref, cl, ol, prev_err = ref_next, cl_next, ol_next, e_cl
    assert trail[0][0] == trail[0][1] and trail[1][2] < trail[1][3] and trail[2][2] > trail[2][3]
    ledger.add("cl-global", "I", "Theorem 4.3(e)", "nonlinear rollout", LIMIT,
               "layer-3 RMS error", trail[2][2], trail[2][3], f"CL vs OL; layer-2 errors {trail[1][2]:.8g} vs {trail[1][3]:.8g}; local dominance holds.")
    ledger.add("cl-strict", "I", "Theorem 4.3(e)(i)", "nonlinear rollout", FLAW,
               "first-layer CL RMS error", trail[0][2], trail[0][3], "Same input and objective yield exact equality, refuting literal strict dominance over every competitor.")
    ledger.add("cl-recurrence", "I", "Theorem 4.3(e)(ii)", "nonlinear rollout", PASS,
               "layer-3 error vs computed CL bound", trail[2][2], trail[2][4], "Exact projection with 1-Lipschitz tanh, unequal nonlinear teacher and student features.")

    ref = np.array([.75, 1.25])
    shared = 1.
    for _ in range(5):
        ref *= 3
        shared = float(ref.mean())  # exact CL projection; common scalar feature
    end = np.std(ref)
    assert shared == 3**5 and end == .25*3**5
    ledger.add("cl-expansive", "I", "Theorem 4.3(e)(ii)", "expansive linear rollout", LIMIT,
               "layer-6 error", end, .25, "Five subsequent base residual blocks multiply both branches by 3. Projected upstream disagreement has rho=3; B is exact.")
    x_tiny = np.array([[1e-4]])
    a_ridge, _ = closed_loop_sequential_hc_fmerge([np.zeros((1, 1))], [[np.ones((1, 1))]],
                                                 [x_tiny], activation_fn=lambda x: x)
    shrinkage = 1e-8/(1e-8+1e-6)
    assert math.isclose(a_ridge[0].item(), shrinkage, rel_tol=1e-12)
    ridge_rms = abs(((1-a_ridge[0])*x_tiny).item())
    ledger.add("cl-ridge", "I", "Theorem 4.3(e)(i)", "implementation execution", LIMIT,
               "default-ridge RMS residual", ridge_rms, 0., "One scalar input=1e-4, exact target coefficient=1; ridge=1e-6 shrinks it to 1/101.")


def freeman_band(T, epsilon, sd, drift, alpha=.05, sampler_rare=0., max_rare=0.):
    log_radius = math.log(2/(alpha-T*sampler_rare))
    offset = -math.log1p(-max_rare)
    h = (2*epsilon+offset)*log_radius/(3*T)
    return drift+offset+h+math.sqrt(h*h+2*sd*sd*log_radius/T)


def markov_path_counts(transitions, initial, horizon, crossing=None):
    """Exact Bernoulli-state path DP with state and cumulative plus-count."""
    prob = np.zeros((2, horizon+1))
    prob[0, 0], prob[1, 1] = initial
    hit = 0.
    for t in range(1, horizon+1):
        if crossing is not None:
            crossed = crossing(np.arange(t+1), t)
            hit += prob[:, :t+1][:, crossed].sum()
            prob[:, :t+1][:, crossed] = 0.
        if t < horizon:
            step = transitions(t) if callable(transitions) else transitions
            nxt = np.zeros_like(prob)
            nxt[0, :t+1] = step[:, 0] @ prob[:, :t+1]
            nxt[1, 1:t+2] = step[:, 1] @ prob[:, :t+1]
            prob = nxt
    assert abs(prob.sum()+hit-1) < 1e-13
    return prob.sum(axis=0), hit


def concentration_and_breaker(ledger):
    alpha, T, a = .05, 128, .05
    log_norm = math.log(math.cosh(a))
    band = freeman_band(T, a, a, log_norm)
    indep, _ = markov_path_counts(np.full((2, 2), .5), [.5, .5], T)
    sticky, _ = markov_path_counts(np.array([[.98, .02], [.02, .98]]), [.5, .5], T)
    excluded = abs(a*(2*np.arange(T+1)/T-1)-log_norm) > band
    assert indep[excluded].sum() < alpha < sticky[excluded].sum()
    ledger.add("fr-pool-markov", "I", "Theorem 4.4(a)", "exact Markov-count DP", LIMIT,
               "false masking under pooled marginal calibration", sticky[excluded].sum(), alpha,
               f"Same one-token marginals as IID; IID exclusion {indep[excluded].sum():.8g}; AR correlation .96. Pooled score is not the exact history-conditional ratio.")
    az = .5*a*a + a*math.sqrt(2*math.log(2/alpha)/T)
    near_a = .999*a
    near_az = freeman_band(T, near_a, near_a, math.log(math.cosh(near_a)))
    # Report the strict-inequality case using a conservative core oscillation
    # cap 2*a but actual oscillation 2*near_a and true sd = near_a < a.
    near_fr = freeman_band(T, a, near_a, math.log(math.cosh(near_a)))
    assert min(near_fr, near_az, band) > az
    ledger.add("fr-az", "I", "Theorem 4.4(a)", "exact bound substitution", FLAW,
               "Freedman radius with sd=.999 epsilon", near_fr, az, "Two equiprobable sampler tokens, trainer logit lag +/- .04995, claimed core epsilon=.05, T=128.")

    # Actual autoregressive log ratios: each row of pi is normalized against
    # the corresponding row of mu; marginal log ratios can be autocorrelated.
    t_small = 15
    mu = np.array([[.98, .02], [.05, .95]])
    pi = mu*np.exp([[0., .2], [-.2, 0.]])
    pi /= pi.sum(axis=1, keepdims=True)
    x = np.log(pi/mu)
    means = np.sum(mu*x, axis=1)
    sds = np.sqrt(np.sum(mu*(x-means[:, None])**2, axis=1))
    exact_band = freeman_band(t_small, .1, max(sds), -min(means))
    ids = np.arange(2**(t_small+1), dtype=np.uint32)
    path = (ids[:, None] >> np.arange(t_small+1, dtype=np.uint32)) & 1
    src, dst = path[:, :-1], path[:, 1:]
    init = np.array([5/7, 2/7])
    weights = init[path[:, 0]]*np.prod(mu[src, dst], axis=1)
    true_excl = weights[abs(x[src, dst].mean(axis=1)) > exact_band].sum()
    assert abs(weights.sum()-1) < 1e-13 and true_excl <= alpha
    ledger.add("fr-conditional", "I", "Theorem 4.4(a)", "exact path enumeration", PASS,
               "true log-ratio exclusion probability", true_excl, alpha,
               f"Markov sampler with row-specific normalized trainer probabilities; T={t_small}, radius={exact_band:.8g}.")

    for rare in (1e-4, 1e-3):
        pi_rare = rare*math.exp(-100)
        x_core = math.log1p(-pi_rare)-math.log1p(-rare)
        radius = freeman_band(T, 0., x_core*math.sqrt(rare*(1-rare)), 0.,
                               sampler_rare=rare, max_rare=rare) if T*rare < alpha else .05
        loss = ((T-np.arange(T+1))*x_core -100*np.arange(T+1))/T
        tail = binom.pmf(np.arange(T+1), T, rare)[abs(loss) > radius].sum()
        assert math.isclose(tail, -math.expm1(T*math.log1p(-rare)), rel_tol=1e-13)
        verdict = PASS if T*rare < alpha else LIMIT
        assert (tail < alpha) == (verdict == PASS)
        ledger.add(f"fr-rare-{rare:g}", "I", "Theorem 4.4(a)", "exact binomial tail", verdict,
                   "false masking with a -100 rare log ratio", tail, alpha,
                   f"T=128, sampler rare mass={rare:g}; approved radius when rare budget holds, fixed .05 otherwise.")

    sigma, delta, gamma, n, hold = .015, .025, .5, 64, .35**2

    def gaussian(mu):
        lo, hi = (mu-delta)/sigma, (mu+delta)/sigma
        survival = norm.cdf(hi)-norm.cdf(lo)
        mills = (norm.pdf(lo)-norm.pdf(hi))/survival
        var = 1+(lo*norm.pdf(lo)-hi*norm.pdf(hi))/survival-mills**2
        return survival, gamma*mills, 1-gamma**2*(1-var), lo, hi

    def plug_in(mu):
        s, m, v, _, _ = gaussian(mu)
        return m*m+v/(n*s)

    mu_star = brentq(lambda mu: plug_in(mu)-hold, 0., .04)
    survival, bias, var, lo, hi = gaussian(mu_star)
    k = np.arange(1, n+1)
    prob_k = binom.pmf(k, n, survival)
    inv_mean_count = float(prob_k @ (1/k) / prob_k.sum())
    exact_mse = bias*bias+var*inv_mean_count
    assert exact_mse > hold
    ledger.add("mills-binomial", "I", "Theorem 4.4(b)", "exact binomial survivor mix", FLAW,
               "MSE at nominal breaker, conditional on nonempty batch", exact_mse, hold,
               f"Gaussian centered unit advantage, N={n}, masked fraction={1-survival:.8g}; paper replaces E[1/K|K>0] by 1/E[K].")
    adv = lambda u: gamma*u + math.sqrt(1-gamma**2)*(u*u-1)/math.sqrt(2)
    mean = quad(lambda u: adv(u)*norm.pdf(u), lo, hi)[0]/survival
    assert abs(mean-bias) > .1
    ledger.add("mills-nonlinear", "I", "Theorem 4.4(b)", "deterministic quadrature", FLAW,
               "survivor mean advantage", mean, bias,
               "Same Gaussian marginal drift, unit-variance advantage, correlation .5 and mask fraction; joint normality does not follow.")
    wz = np.array([.1, .3, .6]); z = np.array([-.07, -.035, .01]); keep = abs(z) <= delta
    z_mean = wz@z
    z_sd = math.sqrt(wz@((z-z_mean)**2))
    advantage_mean = gamma*(wz[keep]@z[keep]/wz[keep].sum()-z_mean)/z_sd
    z_lo, z_hi = (-delta-z_mean)/z_sd, (delta-z_mean)/z_sd
    fitted = gamma*(norm.pdf(z_lo)-norm.pdf(z_hi))/(norm.cdf(z_hi)-norm.cdf(z_lo))
    assert abs(advantage_mean-fitted) > .05
    ledger.add("mills-skew", "I", "Theorem 4.4(b)", "exact three-point distribution", LIMIT,
               "survivor advantage with skewed drift", advantage_mean, fitted,
               "Gaussian fit matches unconditional drift mean and variance; exact mask .4, angle fixes a linear conditional advantage mean.")


def reward_projection_and_stopping(ledger):
    v = np.array([1., 1., 0., 0.]); av = (v-v.mean())/v.std()
    s1 = 20*v+np.array([-2., 2., 0., 0.])
    s2 = 20*v+np.array([0., 0., -2., 2.])
    base, _ = compute_dop_grpo_advantages(v, s1, 0.)
    a1, _ = compute_dop_grpo_advantages(v, s1, 4.)
    a2, _ = compute_dop_grpo_advantages(v, s2, 4.)
    combined = a1+a2-base  # sum of individually projected auxiliaries
    assert abs(combined@av-av@av) < 1e-12
    ledger.add("dop-geometry", "I", "Theorem 4.5(c)", "two auxiliary channels", PASS,
               "advantage dot product with primary", combined@av, av@av,
               "Both auxiliary channels have sample correlation above .99 with binary V; the projected sum still preserves the Euclidean identity.")
    score = np.array([2.1, -1.9, 1.9, -2.1])
    p_grad = score@v/4
    primary, dop = score@base/4, score@combined/4
    assert p_grad > 0 and primary > 0 > dop
    ledger.add("dop-grad", "I", "Theorem 4.5(c)", "one-parameter softmax", LIMIT,
               "DOP first-order accuracy response", p_grad*dop, p_grad*primary,
               f"Uniform base; logits theta*score; exact retained group score projection; gradients primary={primary:.8g}, DOP={dop:.8g}.")

    r = np.array([.3, .7, .55, .95, 0.]); p0 = np.array([.1, .1, .05, .025, .725]); valid = np.arange(5)<2
    # Group exponential-polynomial coefficients in the accuracy derivative
    # numerator. The + to - sign change makes the interior peak unique.
    coeff = {}
    for i, j in itertools.product(range(2), range(2, 5)):
        exponent = round(float(r[i]+r[j]), 10)
        coeff[exponent] = coeff.get(exponent, 0.)+p0[i]*p0[j]*(r[i]-r[j])
    signs = [v>0 for _, v in sorted(coeff.items())]
    assert signs == [True, True, False, False, False]

    def tilted(lam, reward=r, prob=p0):
        weights = prob*np.exp(lam*reward)
        return weights/weights.sum()

    def stats(lam):
        p = tilted(lam)
        valid_mean = (p[valid]@r[valid])/p[valid].sum()
        return valid_mean, p@r, p[valid].sum(), p@np.log(p/p0)

    base_mean = stats(0.)[0]
    stop = brentq(lambda lam: stats(lam)[1]-base_mean, 0., 20.)
    peak = brentq(lambda lam: stats(lam)[0]-stats(lam)[1], stop, 20.)
    m_a, m, accuracy, kl = stats(peak)
    log_accuracy = math.log(accuracy/p0[valid].sum())
    class_p = tilted(peak)[valid]; class_p /= class_p.sum()
    class_base = p0[valid]/p0[valid].sum()
    class_kl = class_p@np.log(class_p/class_base)
    assert math.isclose(m_a, m, abs_tol=1e-13) and stop < peak and kl > log_accuracy
    assert math.isclose(kl-log_accuracy, class_kl, abs_tol=1e-12)
    ledger.add("goodhart-early", "I", "Theorem 4.6(c)", "finite-support exponential tilt", LIMIT,
               "accuracy at fixed valid-mean stopping", stats(stop)[2], accuracy,
               f"Both A and H heterogeneous; fixed-mean stop Lambda={stop:.8g}, actual peak Lambda={peak:.8g}.")
    ledger.add("goodhart-kl", "I", "Theorem 4.6(c)(ii)", "finite-support exponential tilt", LIMIT,
               "peak KL with heterogeneous valid class", kl, log_accuracy,
               "Gap is KL between tilted and base valid-class reward distributions; stated equality requires valid-class homogeneity.")

    hom_r = np.array([.35, .35, .55, 1., 0.])
    mean_h = lambda lam: tilted(lam, hom_r)@hom_r
    peak_h = brentq(lambda lam: mean_h(lam)-.35, 0., 20.)
    early_h = brentq(lambda lam: mean_h(lam)-.30, 0., 20.)
    late_h = brentq(lambda lam: mean_h(lam)-.40, 0., 20.)
    actual_acc = lambda lam: tilted(lam, hom_r)[valid].sum()
    assert early_h < peak_h < late_h and actual_acc(late_h) < actual_acc(peak_h)
    ledger.add("goodhart-miscal", "I", "Theorem 4.6(c)", "misspecified mean", LIMIT,
               "stop pressure under +.05 calibration error", late_h, peak_h,
               f"A homogeneous, H heterogeneous; using a .05 lower margin from .40 recovers the true .35 threshold; .30 crosses at {early_h:.8g}.")
    assert math.isclose(tilted(peak_h, hom_r)@np.log(tilted(peak_h, hom_r)/p0),
                        math.log(actual_acc(peak_h)/p0[valid].sum()), abs_tol=1e-12)
    ledger.add("goodhart-hetero-h", "I", "Theorem 4.6(c)", "heterogeneous hacks only", PASS,
               "proxy reward at interior accuracy peak", mean_h(peak_h), .35,
               "Correctly calibrated homogeneous valid class; two distinct hack rewards.")

    # A strictly interior peak exists but the first permitted anchored step,
    # 1/beta, can already lie past it even when alpha_anc=0.
    peak_3class = math.log(p0[4]*.35/(p0[2:4].sum()*.60))/.95
    inv_beta = 1.5*peak_3class
    anchor = goodhart_peak_analysis(.2, .075, .35, .95, 0., beta=1/inv_beta)
    assert anchor.alpha_star == 0. and math.isclose(anchor.b_star, peak_3class)
    one_step = damped_anchor_schedule(1/inv_beta, anchor.alpha_star, 1)[0]
    reward_3class = np.array([.35, .35, .95, .95, 0.])
    anchor_acc = lambda lam: tilted(lam, reward_3class)[valid].sum()
    assert 0 < peak_3class < one_step and anchor_acc(one_step) < anchor_acc(peak_3class)
    ledger.add("goodhart-anchor", "I", "Theorem 4.6(d)", "infeasible anchor constraint", FLAW,
               "first pressure with clipped alpha=0", one_step, peak_3class,
               "Three homogeneous reward classes; beta=1/(1.5*Lambda_peak) makes the exact safe inequality infeasible, though max(0,...) admits alpha=0.")


def exact_jeffreys_mix(n, accepted, accepted_errors):
    k = np.arange(n+1)
    return float(binom.pmf(k, n, accepted) @ ((k*accepted_errors/accepted+.5)/(k+1)))


def filtered_mle_and_wake(ledger):
    alpha, beta, delta, n = .9, .2, .25, 12
    joint = np.array([.5625, .1875, .1875, .0625])  # neither, E1 only, E2 only, both
    error_matrix = np.array([[0.,0.], [1.,0.], [0.,1.], [1.,1.]])
    accepted = joint*np.array([alpha, 7/30, 7/30, 0.])
    acceptance = accepted.sum()
    assert math.isclose(accepted[1:].sum()/joint[1:].sum(), beta)
    actual = (accepted @ error_matrix)[0]/acceptance
    claimed = beta*delta/acceptance
    posterior_claim = exact_jeffreys_mix(n, acceptance, beta*delta)
    posterior_file = exact_jeffreys_mix(n, acceptance, (accepted @ error_matrix)[0])
    assert actual < claimed and posterior_file < posterior_claim
    ledger.add("youden-verifier", "II", "Lemma 1 and Theorem 1(B1)", "exact joint enumeration", FLAW,
               "Jeffreys next-error expectation", posterior_file, posterior_claim,
               f"N={n}, L=2, d=1, equal independent step errors; verifier matches stated class rates but favors single errors. Accepted posterior {actual:.8g} vs {claimed:.8g}.")
    context_success = [.5, .625]; next_errs = []
    for pc in context_success:
        next_errs.append(exact_jeffreys_mix(n, (beta+(alpha-beta)*pc)/2, beta*delta/2))
    by_context = float(np.mean(next_errs))
    claimed_context = exact_jeffreys_mix(n, acceptance/2, beta*delta/2)
    assert by_context > claimed_context
    ledger.add("youden-context", "II", "Theorem 1(B1)", "exact context mixture", FLAW,
               "Jeffreys expectation with unequal context success", by_context, claimed_context,
               "Uniform shared context, fixed verifier class rates, homogeneous per-module error .25 in each context; exact AM-GM equality marginally does not imply context-equal acceptance.")

    for kind, pc, verdict in [("heterogeneous-independent", .95*.55, PASS),
                              ("negative-dependence", .5, PASS), ("perfect-positive-dependence", .75, LIMIT)]:
        qa = beta+(alpha-beta)*pc
        mean_next = exact_jeffreys_mix(n, qa, beta*delta)
        assert (mean_next > posterior_claim) == (verdict == PASS)
        ledger.add(f"youden-{kind}", "II", "Theorem 1(B1)", "exact Jeffreys expectation", verdict,
                   "actual next-error expectation", mean_next, posterior_claim,
                   f"L=2,d=1,N={n}; mean initial error .25, P_C={pc:.6g}; true binary class-conditional verifier channel.")

    alpha, beta, d = .8, .2, 1
    for L in (1, 2, 8, 64, 512):
        threshold, asymp = exact_finite_sample_N_crit(d, L, alpha, beta)
        ledger.add(f"youden-ncrit-{L}", "II", "Theorem 1(B1)", "reference drift search", LIMIT if L<64 else PASS,
                   "reference critical rollout count", threshold, asymp,
                   f"L={L}, d=1; continuous-N grid-root in lambertw_theory.py:331-354; finite, restricted drift domain.")
    d_lo, d_hi = .35, .41
    drift_at = lambda error: exact_jeffreys_mix(1, .8-.6*error, .2*error)-error
    assert math.isclose(drift_at(d_lo), .3-.75*d_lo) and drift_at(d_lo) > 0 > drift_at(d_hi)
    ledger.add("youden-domain", "II", "Theorem 1(B1-B2)", "exact one-rollout enumerator", LIMIT,
               "N=1 drift at error .41", drift_at(d_hi), drift_at(d_lo),
               "L=d=1; drift=.30-.75 delta, root .40; reference grid stops at .35.")

    # Continuous scores on three adjacent unit-length intervals, with each
    # distribution represented by its probability per interval.
    pos, neg = np.array([.2, .5, .3]), np.array([.5, .3, .2])
    ratios = [pos[t:].sum()/neg[t:].sum() for t in (1, 2)]
    assert 1 < ratios[1] < ratios[0]
    ledger.add("youden-roc", "II", "Theorem 1(B3)", "exact piecewise-uniform ROC", FLAW,
               "likelihood ratio at higher threshold", ratios[1], ratios[0],
               "Continuous score; alpha>beta at both thresholds, but upper-tail likelihood ratio decreases.")

    L, w = 2, 4.
    g = lambda error: error*(w-1)*(1-error)**L/(1+(w-1)*(1-error)**L)
    root = brentq(lambda error: 1+(w-1)*(1-error)**L-L*error/(1-error), 0., .99999)
    c_l = L*g(root)
    w0 = float(lambertw((w-1)/math.e).real)
    pressure = (c_l+w0)/2
    errors = [0.]
    while errors[-1] < .5:
        x = errors[-1]
        errors.append(min(1., x-g(x)+pressure/L))
    assert c_l < pressure < w0 and len(errors) < 100
    ledger.add("wake-ceiling", "II", "Theorem 2(T2.1)", "finite-L saddle-node counterexample", FLAW,
               "collapse-inducing wake pressure", pressure, w0,
               f"L=2,w=4, exact c_L={c_l:.8g}; rho*gamma0={pressure:.8g}; the map reaches error .5 in {len(errors)-1} steps despite pressure below Lambert-W.")


def conversational_gate_and_forks(ledger):
    alpha, bet, T = .01, .5, 120

    def crosses(k, t):
        return bet*(2*k-t)-.5*bet**2*t >= math.log(1/alpha)

    stationary_p = .4
    enter_plus = stationary_p*.02/(1-stationary_p)
    sticky = np.array([[1-enter_plus, enter_plus], [.02, .98]])
    init = np.array([1-stationary_p, stationary_p])
    _, hit = markov_path_counts(sticky, init, T, crosses)
    need = math.ceil(math.log(1/alpha)/(bet-.5*bet**2))
    lower = stationary_p*.98**(need-1)
    gate = VilleMDLGate(alpha_sys=alpha, m_bound=1., lam_e=bet)
    first_hits = [gate.update(1.) for _ in range(need)]
    assert not any(first_hits[:-1]) and first_hits[-1] and hit >= lower > alpha
    ledger.add("ville-marginal", "III", "Theorem 2(c)", "exact first-passage DP", LIMIT,
               "false acceptance under stationary marginal-null", hit, alpha,
               f"T={T}, marginal drift=-.2 at every time; first {need} probes positive already has probability {lower:.8g}; conditional drift fails.")

    ok_trans = np.array([[.95, .05], [.5, .5]])
    _, valid_hit = markov_path_counts(ok_trans, np.array([10/11, 1/11]), T, crosses)
    assert max(ok_trans@[-1, 1]) <= 0 and valid_hit <= alpha
    ledger.add("ville-conditional", "III", "Theorem 2(c)", "exact first-passage DP", PASS,
               "false acceptance under dependent conditional-null", valid_hit, alpha,
               "Conditional mean is -.9 after -1 and 0 after +1; T=120, constant predictable bet .5.")
    gate.reset()
    drift = [1.]*need + [-1.]*(T-need)
    triggered = [gate.update(ell) for ell in drift]
    assert any(triggered) and np.mean(drift)<0
    ledger.add("ville-drift", "III", "Theorem 2(c)", "deterministic drift path", LIMIT,
               "false acceptance under horizon-average null", float(any(triggered)), alpha,
               f"T={T}, first {need} positive, final average={np.mean(drift):.8g}; a negative terminal average cannot stand in for the predictable null.")

    fork = fg_csd_two_stage_update([.99,.01], [.01,.99], [[.5,.5],[.5,.5]], [[.95,.05],[.95,.05]],
                                  gate_r=0., gate_a=1., p_ver=1., p_short=0.)
    assert fork["kl_delib_fg"] == 0. and math.isclose(fork["ood_acc_fg"], .0095)
    ledger.add("fg-adaptation", "III", "Theorem 3(c)", "two-stage new-tool task", LIMIT,
               "OOD accuracy with frozen routing", fork["ood_acc_fg"], fork["ood_acc_naive"],
               "Only a newly required tool fork can solve the task; both methods get the same conditional answers, but base routes to that fork with probability .01.")
    ledger.add("fg-invariance", "III", "Theorem 3(c)", "two-stage new-tool task", PASS,
               "frozen fork KL", fork["kl_delib_fg"], 0., "Independently realizable factors preserve fork marginal exactly.")

    # One shared scalar controls both Bernoulli R and Bernoulli A|R. Full
    # support ensures that both fork terms remain present in the loss.
    def binary_kl(p, q):
        return p*math.log(p/q)+(1-p)*math.log((1-p)/(1-q))

    def shared_loss(s):
        return binary_kl(.2, s)+binary_kl(.9, s)

    s = minimize_scalar(shared_loss, bounds=(1e-8, 1-1e-8), method="bounded").x
    assert math.isclose(s, .55, abs_tol=1e-6) and shared_loss(s) < shared_loss(.2)
    ledger.add("fg-shared", "III", "Theorem 3(c)", "shared-parameter optimum", LIMIT,
               "fork KL with coupled parameter", binary_kl(s, .2), 0.,
               "Expressible targets jointly must share one probability; best common fit .55 rather than .2; factorized KL alone cannot guarantee joint realizability.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Write rows to the Qualia workspace table once")
    parser.add_argument("--json", metavar="PATH", help="Optional local record export")
    args = parser.parse_args()
    ledger = Ledger([], [])
    for section in (sos_and_lifecycle, fisher_and_closed_loop, concentration_and_breaker,
                    reward_projection_and_stopping, filtered_mle_and_wake, conversational_gate_and_forks):
        section(ledger)
    assert len(set(ledger.row_ids)) == len(ledger.records)
    for row_id, row in zip(ledger.row_ids, ledger.records):
        print(f"{row_id.split(':', 1)[1]:30s} {row['verdict']:23s} {row['metric_value']:13.8g} vs {row['baseline_or_bound']:13.8g} | {row['summary']}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump(dict(records=ledger.records, row_ids=ledger.row_ids), out, indent=2, allow_nan=False)
    if args.publish:
        import qualia

        receipt = asyncio.run(qualia.table("paper-audit-results").write(ledger.records, row_ids=ledger.row_ids))
        print("Qualia receipt:", receipt)


if __name__ == "__main__":
    main()
