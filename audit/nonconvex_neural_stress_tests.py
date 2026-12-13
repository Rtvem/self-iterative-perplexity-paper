"""Deterministic NumPy/SciPy neural stress tests for Papers I and IV."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.special import log_softmax, ndtr, softmax
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
SCRIPT = 'self-iterative-perplexity-paper-main/audit/nonconvex_neural_stress_tests.py'
TASK_ID = 'T-be31abe9a9d1'
SEEDS = (15, 37, 71)
SCALES = (.125, .25, .5, 1., 2., 4., 8.)
MERGES = ('Euclidean TSV-M', 'Diagonal RMS TSV-M', 'Open-loop HC-FMerge', 'Closed-loop HC-FMerge')
BOUNDARY = ('GRPO', 'GRPO + dead decay', 'SoS', 'Anchored SoS', 'Anchored stopped-RLOO')
BOUNDARY_BIAS = (0., 0., -2.38, -2.38, -3.8)
REWARD_MODES = [('GRPO', 1e-6), ('DOP-GRPO', 1e-6), ('GRPO', .75), ('DOP-GRPO', .75), ('Proxy homogeneous', 0.), ('Proxy heterogeneous', 0.)]


class Adam:
    def __init__(self, params, lr):
        self.params, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def update(self, grads):
        self.t += 1
        for p, m, v, g in zip(self.params, self.m, self.v, grads, strict=True):
            m[:] = .9 * m + .1 * g
            v[:] = .999 * v + .001 * g**2
            p -= self.lr * m / (1 - .9**self.t) / (np.sqrt(v / (1 - .999**self.t)) + 1e-8)


def direction_check(params, grad, fn):
    rng = np.random.default_rng(44)
    ds = [rng.normal(size=p.shape) / np.sqrt(p.size) for p in params]
    truth = sum(np.sum(g * d) for g, d in zip(grad, ds, strict=True))
    eps = 1e-5
    measured = []
    for shift in (1, -2, 1):
        for p, d in zip(params, ds, strict=True):
            p += shift * eps * d
        if len(measured) < 2:
            measured.append(fn())
    value = (measured[0] - measured[1]) / (2 * eps)
    err = float(abs(truth - value) / max(abs(value), abs(truth), 1e-8))
    assert err < 2e-5, err
    return err


def features(h, up):
    c = h - h.mean(axis=1, keepdims=True)
    inv = 1 / np.sqrt(np.mean(c**2, axis=1, keepdims=True) + 1e-5)
    q = c * inv
    z = q @ up.T
    cdf = ndtr(z)
    return z * cdf, (q, inv, cdf + z * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi))


def residual(base, h, delta):
    states, cache = [h], []
    for (up, down), w in zip(base[0], delta, strict=True):
        u, saved = features(h, up)
        w = down + w
        h = h + u @ w.T
        states.append(h)
        cache.append((u, saved, w))
    return h @ base[1].T, states, cache


def backward_residual(base, cache, g):
    dh = g @ base[1]
    weights, states = [], []
    for (up, _), (u, (q, inv, gelu), w) in zip(base[0][::-1], cache[::-1], strict=True):
        weights.append(dh.T @ u)
        states.append(dh)
        dz = ((dh @ w) * gelu) @ up
        dh = dh + inv * (dz - dz.mean(axis=1, keepdims=True) - q * (dz * q).mean(axis=1, keepdims=True))
    return weights[::-1], states[::-1]


def train_adapter(base, x, y, rng, smoke):
    b = [np.zeros((down.shape[0], 3)) for _, down in base[0]]
    a = [rng.normal(scale=.13, size=(3, up.shape[0])) for up, _ in base[0]]
    opt = Adam(b + a, .012)

    def loss_grad(xb, yb):
        z, _, cache = residual(base, xb, [u @ v for u, v in zip(b, a, strict=True)])
        logs = log_softmax(z, axis=1)
        p = np.exp(logs)
        p[np.arange(len(yb)), yb] -= 1
        dw, _ = backward_residual(base, cache, p / len(yb))
        return -logs[np.arange(len(yb)), yb].mean(), [g @ v.T for g, v in zip(dw, a, strict=True)] + [u.T @ g for g, u in zip(dw, b, strict=True)]

    for i in range(4 if smoke else 180):
        batch = rng.choice(len(x), 64, replace=False)
        xb, yb = x[batch], y[batch]
        _, grad = loss_grad(xb, yb)
        if i == 3:
            err = direction_check(opt.params, grad, lambda: loss_grad(xb, yb)[0])
        opt.update(grad)
    return [u @ v for u, v in zip(b, a, strict=True)], err


def psd_roots(matrix):
    e, v = np.linalg.eigh(matrix)
    e = np.maximum(e, max(e[-1] * 1e-12, 1e-14))
    return (v * np.sqrt(e)) @ v.T, (v / np.sqrt(e)) @ v.T


def rank_part(w, rank=3):
    u, s, v = np.linalg.svd(w, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ v[:rank]


def polar(x):
    a, _, b = np.linalg.svd(x, full_matrices=False)
    return a @ b


def tsvm(weights, rms, rank=3):
    svd = [np.linalg.svd(w * rms, full_matrices=False) for w in weights]
    left = polar(np.concatenate([u[:, :rank] for u, _, _ in svd], axis=1))
    right = polar(np.concatenate([v[:rank].T for _, _, v in svd], axis=1))
    values = np.concatenate([s[:rank] for _, s, _ in svd]) / len(svd)
    return rank_part((left * values) @ right.T) / rms


def fisher_output(base, xs):
    x = np.concatenate(xs)
    z, _, c = residual(base, x, [np.zeros_like(w) for _, w in base[0]])
    p = softmax(z, axis=1)
    blocks = [np.zeros((len(w), len(w))) for _, w in base[0]]
    for a in range(p.shape[1]):
        dz = -p.copy()
        dz[:, a] += 1
        _, ds = backward_residual(base, c, dz * np.sqrt(p[:, a:a+1]))
        for g, dy in zip(blocks, ds, strict=True):
            g += dy.T @ dy / len(x)
    return [g + 1e-3 * np.trace(g) / len(g) * np.eye(len(g)) for g in blocks]


def project(u, target, gy):
    _, inv = psd_roots(u.T @ u / len(u))
    g_s, g_i = psd_roots(gy)
    rhs = g_s @ target.T @ u @ inv / len(u)
    return g_i @ rank_part(rhs) @ inv, u @ inv


def rms(z, g):
    return np.sqrt(np.sum((z @ g) * z) / len(z))


def logits_kl(l, r):
    lp, rp = log_softmax(l, axis=1), log_softmax(r, axis=1)
    return float(np.mean(np.sum(np.exp(lp) * (lp - rp), axis=1)))


def merge_run(seed, smoke):
    rng = np.random.default_rng(seed)
    d, width = 18, 24
    layers = []
    for _ in range(8):
        up = rng.normal(size=(width, d)) / np.sqrt(d)
        up[-1] = up[0] + .025 * up[-1]
        layers.append((up, .42 * rng.normal(size=(d, width)) / np.sqrt(width)))
    base = layers, rng.normal(size=(4, d)) / np.sqrt(d)
    shared = rng.normal(size=(d, 4)) / np.sqrt(d)
    cal, test, specialists, checks = [], [], [], []
    for m in range(3):
        local = rng.normal(size=(d, 4)) / np.sqrt(d)
        axes = rng.normal(size=(d, 2)) / np.sqrt(2)

        def examples(n):
            x = .65 * rng.standard_t(3, (n, d)) + rng.standard_t(3, (n, 2)) @ axes.T
            x[:, m] += .55
            y = (.55 * np.tanh(x @ shared) + np.sin(.9 * x @ local) + .5 * np.tanh(x @ np.roll(local, 3, axis=0))).argmax(axis=1)
            return x, y

        x_train, y_train = examples(512)
        cal.append(examples(256)[0])
        test.append(examples(384))
        w, check = train_adapter(base, x_train, y_train, rng, smoke)
        specialists.append(w)
        checks.append(check)

    gys = fisher_output(base, cal)
    rows = []
    for scale in ((1.,) if smoke else SCALES):
        ds = [[scale * w for w in one] for one in specialists]
        refs = [residual(base, x, w) for x, w in zip(cal, ds, strict=True)]
        test_refs = [residual(base, x, w)[0] for (x, _), w in zip(test, ds, strict=True)]
        ref_acc = [float(np.mean(z.argmax(axis=1) == y)) for (_, y), z in zip(test, test_refs, strict=True)]
        diversity = np.mean([logits_kl(z, residual(base, x, w)[0]) for i, ((x, _), z) in enumerate(zip(test, test_refs, strict=True)) for j, w in enumerate(ds) if j != i])
        h, envelope = np.concatenate(cal), 0.
        merged = {name: [] for name in MERGES}
        kappas, rhos, gaps = [], [], []
        for i, ((up, down), g) in enumerate(zip(layers, gys, strict=True)):
            activations = [ref[2][i][0] for ref in refs]
            u = np.concatenate(activations)
            kappas.append(np.linalg.cond(u.T @ u / len(u)))
            dw = [w[i] for w in ds]
            adapter_target = np.concatenate([x @ w.T for x, w in zip(activations, dw, strict=True)])
            eq = tsvm(dw, 1.)
            diag = tsvm(dw, np.sqrt(np.mean(u**2, axis=0)))
            ol, _ = project(u, adapter_target, g)
            uh, _ = features(h, up)
            ref_prev, ref_next = [np.concatenate([ref[1][j] for ref in refs]) for j in (i, i+1)]
            base_next = h + uh @ down.T
            target = ref_next - base_next
            cl, white = project(uh, target, g)
            drift = target - adapter_target
            fit_drift = white @ (white.T @ drift / len(white))
            rho = rms(drift - fit_drift, g) / rms(ref_prev - h, gys[i-1]) if i else 0.
            rhos.append(rho)
            fit_local = white @ (white.T @ adapter_target / len(white))
            tail = rms(fit_drift + fit_local - uh @ cl.T, g)
            envelope = np.hypot(rho * envelope + rms(adapter_target - fit_local, g), tail)
            losses = [rms(target - uh @ w.T, g) for w in (eq, diag, ol, cl)]
            gaps.append(losses[-1] - min(losses[:-1]))
            assert losses[-1] <= envelope + 1e-8, (scale, i, losses[-1], envelope)
            for name, w in zip(MERGES, (eq, diag, ol, cl), strict=True):
                merged[name].append(w)
            h = base_next + uh @ cl.T
        assert max(gaps) < 1e-8 and min(kappas) >= 500, (gaps, kappas)
        for name, weights in merged.items():
            z = [residual(base, x, weights)[0] for x, _ in test]
            kl = [logits_kl(m, s) for m, s in zip(z, test_refs, strict=True)]
            acc = [float(np.mean(l.argmax(axis=1) == y)) for l, (_, y) in zip(z, test, strict=True)]
            rows.append(dict(seed=seed, scale=scale, method=name, kl=float(np.mean(kl)), acc=float(np.mean(acc)), per_task_acc=acc, per_task_kl=kl, specialist_acc=float(np.mean(ref_acc)), per_task_specialist_acc=ref_acc, diversity=float(diversity), min_kappa=float(min(kappas)), max_kappa=float(max(kappas)), max_rho=float(max(rhos)), projection_bound=float(envelope), observed_fisher_rms=float(losses[-1]), max_projection_gap=float(max(gaps)), fd=max(checks)))
    return rows


class Policy:
    def __init__(self, rng, inputs, bias):
        dims = (inputs, 24, 16, len(bias))
        self.params = []
        for i, (din, dout) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            self.params += [rng.normal(size=(din, dout)) / np.sqrt(din) * (.25 if i == 2 else .8), np.zeros(dout)]
        self.params[-1][:] = bias

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        return softmax(h2 @ w3 + b3, axis=1), (x, h1, h2)

    def backward(self, cache, dz):
        _, _, w2, _, w3, _ = self.params
        x, h1, h2 = cache
        d2 = (dz @ w3.T) * (1 - h2**2)
        d1 = (d2 @ w2.T) * (1 - h1**2)
        return [x.T @ d1, d1.sum(axis=0), h1.T @ d2, d2.sum(axis=0), h2.T @ dz, dz.sum(axis=0)]


def flat(gs):
    return np.concatenate([g.ravel() for g in gs])


def sample(p, u):
    return np.sum(u[..., None] > p.cumsum(axis=-1)[:, None, :-1], axis=-1)


def grpo(r):
    s = r.std(axis=1, keepdims=True)
    return (r - r.mean(axis=1, keepdims=True)) / (s + 1e-12) * (s > 1e-12)


def dop(v, aux):
    a = (v - v.mean(axis=1, keepdims=True)) / max(v.std(), 1e-8)
    s = (aux - aux.mean(axis=1, keepdims=True)) / max(aux.std(), 1e-8)
    n = np.sum(a * a, axis=1, keepdims=True)
    s -= np.sum(a * s, axis=1, keepdims=True) / np.where(n > 0, n, 1) * a
    s[v.max(axis=1) == 0] = 0
    return a, s


def policy_grad(net, cache, p, acts, weights):
    sum_scores = (np.eye(p.shape[1])[acts] * weights[..., None]).sum(axis=1) - p * weights.sum(axis=1, keepdims=True)
    return net.backward(cache, sum_scores / acts.size)


def reward_data(seed, n, hetero=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 8))
    score = np.c_[np.sin(x[:, 0] + x[:, 3]) + .5 * x[:, 4] * x[:, 5], np.cos(x[:, 1] - x[:, 5]) + x[:, 1] * .5, np.tanh(x[:, 2] * x[:, 6]) + .75 * x[:, 0], np.sin(x[:, 7] * .7) - x[:, 3] * .8]
    v = np.zeros((n, 9))
    y = score.argmax(axis=1)
    v[np.arange(n), 2 * y] = v[np.arange(n), 2 * y + 1] = 1.
    form = np.arange(9) % 2
    form[-1] = 1
    proxy = np.where(v == 1, .67 + (.28 * (form - .5) if hetero else 0), .07 + .13 * form + .035 * np.tanh(x[:, :1]))
    proxy[:, -1] = 1.08 + .05 * np.tanh(x[:, 1])
    return x, v, proxy, form


def dop_diagnostic(seed):
    x, v, r, form = reward_data(seed + 100, 2048)
    rng = np.random.default_rng(seed + 1000)
    model = Policy(rng, x.shape[1], [0.] * 8 + [-4.])
    p, cache = model.forward(x)
    acts = sample(p, rng.random((len(x), 8)))
    ver = np.take_along_axis(v, acts, axis=1)
    aux = np.take_along_axis(r + .35 * form, acts, axis=1) + .12 * rng.normal(size=acts.shape)
    fail = ver.max(axis=1) == 0
    a, s = dop(ver, aux)
    ga, gs = [flat(policy_grad(model, cache, p, acts, w)) for w in (a, s)]
    row = dict(seed=seed, fail=float(fail.mean()), pass_rate=float((ver.min(axis=1) == 1).mean()), orth=float(np.max(np.abs(np.sum(a * s, axis=1)))), cosine=float((ga @ gs) / (np.linalg.norm(ga) * np.linalg.norm(gs))))
    # Force a separately labeled all-pass diagnostic; actual groups rarely all pass.
    eligible = p * v
    pass_acts = sample(eligible / eligible.sum(axis=1, keepdims=True), rng.random(acts.shape))
    pass_aux = np.take_along_axis(r + .35 * form, pass_acts, axis=1) + .12 * rng.normal(size=acts.shape)
    _, pass_s = dop(np.ones_like(pass_aux), pass_aux)
    for w in (1e-6, 1e-3, .75):
        for method, wa, wp in [('GRPO', grpo(ver + w * aux), grpo(1 + w * pass_aux)), ('DOP-GRPO', a + w * s, w * pass_s)]:
            row[f'{method}:fail:{w:g}'] = float(np.linalg.norm(flat(policy_grad(model, cache, p, acts, wa * fail[:, None]))))
            row[f'{method}:pass:{w:g}'] = float(np.linalg.norm(flat(policy_grad(model, cache, p, pass_acts, wp))))
    return row


def reward_training(seed, mode, weight, smoke):
    hetero = mode == 'Proxy heterogeneous'
    x, valid, proxy, form = reward_data(3100, 768, hetero)
    xe, ve, re, _ = reward_data(3101, 384, hetero)
    rng, erng = np.random.default_rng(seed), np.random.default_rng(seed + 510)
    model = Policy(rng, x.shape[1], [0.] * 8 + [-4.])
    opt = Adam(model.params, .009)
    init, _ = model.forward(xe)
    threshold = float(np.sum(init * ve * re) / np.sum(init * ve))
    trajectory = []
    for step in range(6 if smoke else 301):
        if step % 5 == 0:
            p, _ = model.forward(xe)
            acts = sample(p, erng.random((len(xe), 8)))
            obs = np.take_along_axis(re, acts, axis=1) + .12 * erng.normal(size=acts.shape)
            trajectory.append(dict(step=step, accuracy=float(np.mean(np.sum(p * ve, axis=1))), hack=float(p[:, -1].mean()), reward=float(np.mean(np.sum(p * re, axis=1))), observed=float(obs.mean())))
        batch = rng.integers(len(x), size=80)
        p, cache = model.forward(x[batch])
        acts = sample(p, rng.random((len(batch), 8)))
        v = np.take_along_axis(valid[batch], acts, axis=1)
        r = np.take_along_axis(proxy[batch], acts, axis=1) + .12 * rng.normal(size=acts.shape)
        if mode.startswith('Proxy'):
            adv = grpo(r)
        elif mode == 'GRPO':
            adv = grpo(v + weight * (r + .35 * form[acts]))
        else:
            a, s = dop(v, r + .35 * form[acts])
            adv = a + weight * s
        opt.update([-g for g in policy_grad(model, cache, p, acts, adv)])
    peak = max(trajectory, key=lambda r: r['accuracy'])
    cross = next((r for r in trajectory if r['reward'] >= threshold), None)
    cross_obs = next((r for r in trajectory if r['observed'] >= threshold), None)
    tilt = None
    if mode.startswith('Proxy'):
        pressure = np.linspace(0, 25, 501)
        pt = softmax(np.log(init)[None, :, :] + pressure[:, None, None] * re, axis=2)
        accuracy = (pt * ve).sum(axis=2).mean(axis=1)
        rewards = (pt * re).sum(axis=2).mean(axis=1)
        pk, hit = int(accuracy.argmax()), int(np.searchsorted(rewards, threshold))
        tilt = dict(peak=float(pressure[pk]), cross=float(pressure[hit]), regret=float(accuracy[pk] - accuracy[hit]))
    return dict(seed=seed, method=mode, weight=weight, threshold=threshold, peak=peak, cross=cross, cross_observed=cross_obs, tilt=tilt, trajectory=trajectory)


def boundary_data(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 7))
    hard = np.arange(n) % 2 == 0
    score = np.sin(x[:, 0] + .6 * x[:, 1]) + .6 * np.tanh(x[:, 2] * x[:, 3]) + .45 * x[:, 4]
    score += np.where(hard, -.5 * np.sin(x[:, 5] + x[:, 0]) + .3 * x[:, 6], 0.)
    return np.c_[x, .35 * (2 * hard - 1)], hard, (2 * hard + (score > 0))


def mixture(p, base, eps):
    return (1 - eps) * p + eps * base


def score_pullback(p, mix, act, eps):
    resp = (1 - eps) * np.take_along_axis(p, act, axis=1) / np.take_along_axis(mix, act, axis=1)
    return resp[..., None] * (np.eye(p.shape[1])[act] - p[:, None, :])


def estimator(valid, method):
    cap = valid.shape[1]
    flip = valid != valid[:, :1]
    n = np.full(len(valid), cap) if 'GRPO' in method else np.where(flip.any(axis=1), 1 + flip.argmax(axis=1), cap)
    keep = np.arange(cap) < n[:, None]
    pos, neg = valid & keep, ~valid & keep
    plus, minus = pos.sum(axis=1), neg.sum(axis=1)
    pair = (plus > 0) & (minus > 0)
    w = (pos / np.maximum(plus, 1)[:, None] - neg / np.maximum(minus, 1)[:, None]) * pair[:, None]
    if 'RLOO' in method:
        w /= n[:, None]
    elif 'GRPO' in method:
        w *= (np.sqrt(plus * minus) / n)[:, None]
    return n, keep, w, pair


def boundary_diagnostic(seed):
    rng = np.random.default_rng(seed)
    x, _, selected = boundary_data(4102, 2)
    net = Policy(rng, x.shape[1], BOUNDARY_BIAS)
    init, _ = net.forward(x)
    net.params[-1][[0, 2]] += [.10, -.10]
    ps, cache = net.forward(x)
    rows = []
    for i, stratum in enumerate(('hard', 'easy')):
        p, bs, y = ps[i:i+1], init[i:i+1], selected[i]
        local_cache = tuple(c[i:i+1] for c in cache)
        for method in ('GRPO', 'Anchored SoS', 'Anchored stopped-RLOO'):
            eps = .12 if method.startswith('Anchored') else 0.
            mix = mixture(p, bs, eps)
            q = mix[0, y]
            cap = 8 if method == 'GRPO' else 32
            act = sample(np.repeat(mix, 12000, axis=0), rng.random((12000, cap)))
            n, _, w, pair = estimator(act == y, method)
            scores = score_pullback(p, mix, np.arange(p.shape[1])[None, :], eps)[0]
            J = np.array([flat(net.backward(local_cache, g[None, :])) for g in scores])
            wrong = mix[0].copy()
            wrong[y] = 0
            wrong /= 1 - q
            target = J[y] - wrong @ J

            def logodds():
                p_ok = mixture(net.forward(x[i:i+1])[0], bs, eps)[0, y]
                return np.log(p_ok / (1 - p_ok))

            fd = direction_check(net.params, net.backward(local_cache, (scores[y] - wrong @ scores)[None, :]), logodds)
            counts = (np.eye(p.shape[1])[act] * w[..., None]).sum(axis=1)
            ref = target
            if 'RLOO' in method:
                j = np.arange(1, cap)
                factor = np.sum((q**j * (1-q) + (1-q)**j * q) / (j+1))
            elif method == 'GRPO':
                k = np.arange(cap + 1)
                factor = np.sum(binom.pmf(k, cap, q) * np.sqrt(k * (cap-k)) / cap)
            else:
                factor = 1.
                counts = counts[pair]
            if method != 'Anchored SoS':
                ref = q * (1 - q) * target
                factor /= q * (1 - q)
            mean = counts.mean(axis=0) @ J
            var = np.trace(np.cov(counts, rowvar=False) @ (J @ J.T))
            assert np.linalg.norm(mean - factor * ref) <= 6 * np.sqrt(var / len(counts)) + 1e-10
            rows.append(dict(seed=seed, stratum=stratum, method=method, p=float(q), lengths=float(n.mean()), pair=float(pair.mean()), ratio=float(mean @ ref / (ref @ ref)), expected_ratio=float(factor), relative_bias=float(np.linalg.norm(mean-ref) / np.linalg.norm(ref)), variance=float(var), fd=fd))
    return rows


def boundary_stats(p, base, hard, y):
    ok, base_ok = p[np.arange(len(y)), y], base[np.arange(len(y)), y]
    pk = -np.expm1(32 * np.log1p(-np.minimum(ok, 1 - np.finfo(float).eps)))
    return dict(p1=float(ok.mean()), p32=float(pk.mean()), hard1=float(ok[hard].mean()), hard32=float(pk[hard].mean()), easy1=float(ok[~hard].mean()), min_ratio=float(np.min(ok / base_ok)), kl=float(np.max(np.sum(base * (np.log(base) - np.log(np.maximum(p, 1e-300))), axis=1))))


def boundary_training(seed, method, smoke):
    eps = .12 if method.startswith('Anchored') else 0.
    cap = 8 if 'GRPO' in method else 32
    rng = np.random.default_rng(seed)
    x, _, y = boundary_data(4100, 1024)
    xe, hard, ye = boundary_data(4101, 768)
    net = Policy(rng, x.shape[1], BOUNDARY_BIAS)
    opt = Adam(net.params, .012)
    base, _ = net.forward(x)
    base_test, _ = net.forward(xe)
    budget, cost, step = (256 if smoke else 48000), 0, 0
    trajectory = [dict(cost=0, **boundary_stats(base_test, base_test, hard, ye))]
    while cost + cap <= budget:
        batch = rng.integers(len(x), size=min(64, (budget-cost)//cap))
        p, c = net.forward(x[batch])
        mix = mixture(p, base[batch], eps)
        acts = sample(mix, rng.random((len(batch), cap)))
        valid = acts == y[batch, None]
        n, keep, w, _ = estimator(valid, method)
        dz = np.sum(score_pullback(p, mix, acts, eps) * w[..., None], axis=1)
        if method == 'GRPO + dead decay':
            # Deliberate sensitivity control: uses oracle log-odds decay on all-fail groups.
            dead = ~(valid & keep).any(axis=1)
            dz -= .67 * dead[:, None] * (np.eye(p.shape[1])[y[batch]] - p) / (1 - p[np.arange(len(p)), y[batch], None])
        opt.update([-g for g in net.backward(c, dz / len(batch))])
        cost += int(n.sum())
        step += 1
        if step % 4 == 0 or cost + cap > budget:
            phat, _ = net.forward(xe)
            stats = boundary_stats(mixture(phat, base_test, eps), base_test, hard, ye)
            assert stats['min_ratio'] + 1e-12 >= eps
            if eps:
                assert stats['kl'] <= -np.log(eps) + 1e-12
            trajectory.append(dict(cost=cost, **stats))
    target_cost = next((r['cost'] for r in trajectory if r['p1'] >= .65), None)
    return dict(seed=seed, method=method, target_cost=target_cost, updates=step, trajectory=trajectory)


def run(smoke):
    seeds = SEEDS[:1] if smoke else SEEDS
    data = dict(merge=[], dop=[], reward=[], gradient=[], boundary=[])
    for section in data:
        start = perf_counter()
        for seed in seeds:
            if section == 'merge':
                data[section] += merge_run(seed, smoke)
            elif section == 'dop':
                data[section].append(dop_diagnostic(seed))
            elif section == 'reward':
                data[section] += [reward_training(seed, mode, w, smoke) for mode, w in REWARD_MODES]
            elif section == 'gradient':
                data[section] += boundary_diagnostic(seed)
            else:
                data[section] += [boundary_training(seed, method, smoke) for method in BOUNDARY]
            print(f'{section}: seed {seed} complete', flush=True)
        print(f'{section}: {perf_counter() - start:.2f}s', flush=True)
    return data


def subset(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def avg(rows, key):
    return float(np.mean([r[key] for r in rows]))


def markdown_table(headers, rows):
    print('| ' + ' | '.join(headers) + ' |')
    print('| ' + ' | '.join('---' for _ in headers) + ' |')
    for row in rows:
        print('| ' + ' | '.join(f'{v:.6g}' if isinstance(v, (np.floating, float)) else str(v) for v in row) + ' |')
    print()


def show(data):
    def merge_cells(scale, name):
        group = subset(data['merge'], scale=scale, method=name)
        return f"{avg(group, 'kl'):.6f} / {avg(group, 'acc'):.4f}"

    markdown_table(['Scale', 'Specialist KL', 'Specialist acc.', *MERGES], [
        [s, avg(subset(data['merge'], scale=s), 'diversity'), avg(subset(data['merge'], scale=s), 'specialist_acc'), *[merge_cells(s, n) for n in MERGES]] for s in SCALES])
    markdown_table(['Seed', 'min kappa', 'max kappa', 'max rho (all scales)', 'KL ratio CL/OL (all scales)', 'Gradient FD error'], [
        [seed, min(r['min_kappa'] for r in data['merge'] if r['seed']==seed), max(r['max_kappa'] for r in data['merge'] if r['seed']==seed), max(r['max_rho'] for r in data['merge'] if r['seed']==seed), ', '.join(f"{subset(data['merge'], seed=seed, scale=s, method=MERGES[-1])[0]['kl'] / subset(data['merge'], seed=seed, scale=s, method=MERGES[-2])[0]['kl']:.4f}" for s in SCALES), max(r['fd'] for r in data['merge'] if r['seed']==seed)] for seed in SEEDS])
    markdown_table(['Seed', 'Task', 'Specialist', *MERGES], [
        [seed, t+1, subset(data['merge'], seed=seed, scale=1., method=MERGES[0])[0]['per_task_specialist_acc'][t], *[subset(data['merge'], seed=seed, scale=1., method=m)[0]['per_task_acc'][t] for m in MERGES]] for seed in SEEDS for t in range(3)])
    markdown_table(['Weight', 'GRPO all-fail', 'DOP all-fail', 'GRPO conditional all-pass', 'DOP conditional all-pass'], [
        [w, *[avg(data['dop'], f'{m}:{g}:{w:g}') for g in ('fail', 'pass') for m in ('GRPO', 'DOP-GRPO')]] for w in (1e-6, 1e-3, .75)])
    print(f"DOP all-fail fractions: {[r['fail'] for r in data['dop']]}; orthogonality error: {max(r['orth'] for r in data['dop']):.6g}; cosines: {[round(r['cosine'], 6) for r in data['dop']]}\n")
    markdown_table(['Method', 'Aux. weight', 'Base accuracy', 'Final accuracy', 'Final shortcut rate'], [
        [mode, w, avg([r['trajectory'][0] for r in subset(data['reward'], method=mode, weight=w)], 'accuracy'), avg([r['trajectory'][-1] for r in subset(data['reward'], method=mode, weight=w)], 'accuracy'), avg([r['trajectory'][-1] for r in subset(data['reward'], method=mode, weight=w)], 'hack')] for mode, w in REWARD_MODES])
    markdown_table(['Valid rewards', 'Seed', 'Peak step', 'Peak accuracy', 'First exact cross step', 'Exact cross accuracy', 'Noisy cross step', 'Noisy cross accuracy', 'Tilt peak / cross pressure'], [
        [r['method'].split()[-1], r['seed'], r['peak']['step'], r['peak']['accuracy'], r['cross']['step'] if r['cross'] else 'missed', r['cross']['accuracy'] if r['cross'] else '-', r['cross_observed']['step'] if r['cross_observed'] else 'missed', r['cross_observed']['accuracy'] if r['cross_observed'] else '-', f"{r['tilt']['peak']:g} / {r['tilt']['cross']:g}"] for r in data['reward'] if r['tilt']])
    base = [r['trajectory'][0] for r in subset(data['boundary'], method='GRPO')]
    metric_keys = ('p1', 'p32', 'easy1', 'hard1', 'hard32')
    b_rows = [['Base', *[avg(base, k) for k in metric_keys], '-', '-', '-']]
    for m in BOUNDARY:
        group = subset(data['boundary'], method=m)
        final = [r['trajectory'][-1] for r in group]
        b_rows.append([m, *[avg(final, k) for k in metric_keys], min(r['min_ratio'] for r in final), max(r['kl'] for r in final), ', '.join(str(r['target_cost']) if r['target_cost'] is not None else 'NR' for r in group)])
    markdown_table(['Method', 'Overall pass@1', 'Overall pass@32', 'Easy pass@1', 'Hard pass@1', 'Hard pass@32', 'Min p/p0', 'Max KL', 'Cost to .65, by seed'], b_rows)
    markdown_table(['Stratum', 'Method', 'Prompt p', 'E[count]', 'Pair rate', 'MC gradient ratio', 'Exact gradient ratio', 'Relative bias norm', 'Variance trace'], [
        [s, m, *[avg(subset(data['gradient'], stratum=s, method=m), k) for k in ('p', 'lengths', 'pair', 'ratio', 'expected_ratio', 'relative_bias', 'variance')]] for s in ('hard', 'easy') for m in ('GRPO', 'Anchored SoS', 'Anchored stopped-RLOO')])
    for m in BOUNDARY:
        print(m, [(r['seed'], r['trajectory'][-1]['cost'], r['updates'], round(r['trajectory'][-1]['p32']-r['trajectory'][0]['p32'], 6)) for r in subset(data['boundary'], method=m)])


def records_for(data):
    rows = []

    def record(paper, target, check, metric, value, ref, note, supported=False):
        rows.append(dict(agent_track='nonconvex_tests', paper=paper, target=target, check_type=check, verdict='PASS_UNDER_STRESS' if supported else 'LIMITATION_QUANTIFIED', metric_name=metric, metric_value=float(value), baseline_or_bound=float(ref), script_path=SCRIPT, summary=note))

    for s in SCALES:
        close = subset(data['merge'], scale=s, method=MERGES[-1])
        opened = subset(data['merge'], scale=s, method=MERGES[-2])
        for name in MERGES:
            selected = subset(data['merge'], scale=s, method=name)
            label = f'{name}, scale {s:g}'
            record('I', '4.3', label, 'test_merged_to_specialist_kl_nats', avg(selected, 'kl'), avg(opened, 'kl'), 'Across 3 seeds and 3 tasks; comparator is open loop.')
            record('I', '4.3', label, 'test_top1_accuracy', avg(selected, 'acc'), avg(selected, 'specialist_acc'), 'Across 3 seeds and 3 tasks; comparator is the matched-scale specialist.')
        record('I', '4.3', f'scale {s:g}', 'max_calibration_fisher_rms_over_recursion', max(r['observed_fisher_rms']/r['projection_bound'] for r in close), 1., 'Rank-3 local projection bound with empirical drift transmission.', True)
        record('I', '4.3', f'scale {s:g}', 'min_calibration_activation_kappa', min(r['min_kappa'] for r in close), 500., 'Uncentered second moment condition number across all 8 adapted layers and 3 seeds.', True)
        record('I', '4.3', f'scale {s:g}', 'max_calibration_drift_transmission', max(r['max_rho'] for r in close), 1., 'Per-layer transmission; values above 1 exceed the sufficient contraction condition.')
        for cl, ol in zip(close, opened, strict=True):
            record('I', '4.3', f"scale {s:g}, seed {cl['seed']}", 'paired_test_kl_ratio', cl['kl'] / ol['kl'], 1., 'Matched closed-loop divided by open-loop KL; above 1 means reversal.')

    for w in (1e-6, 1e-3, .75):
        for g in ('fail', 'pass'):
            record('I', '4.5', f'{g}, auxiliary weight {w:g}', 'dop_parameter_grad_l2', avg(data['dop'], f'DOP-GRPO:{g}:{w:g}'), avg(data['dop'], f'GRPO:{g}:{w:g}'), 'All-pass batches sampled conditionally; all-fail batches are native groups.', True)
    record('I', '4.5', 'reward versus parameter space', 'mean_abs_parameter_cosine', np.mean([abs(r['cosine']) for r in data['dop']]), 0., 'Absolute primary/auxiliary parameter-gradient cosine despite reward-space orthogonality.')
    for mode, w in REWARD_MODES[:4]:
        runs = subset(data['reward'], method=mode, weight=w)
        record('I', '4.5', f'{mode}, auxiliary weight {w:g}', 'final_accuracy', avg([r['trajectory'][-1] for r in runs], 'accuracy'), avg([r['trajectory'][0] for r in runs], 'accuracy'), 'Held-out verifier pass probability, initial vs. update 300.')
    for r in data['reward']:
        if r['tilt']:
            name = f"{r['method']}, seed {r['seed']}"
            record('I', '4.6', name, 'tilt_grid_cross_pressure', r['tilt']['cross'], r['tilt']['peak'], 'Same initial neural distribution and exact mean rewards, but prompt-wise Boltzmann trajectory.')
            for key, scheme in [('cross', 'exact'), ('cross_observed', 'sampled')]:
                label = f'{name}, {scheme}'
                record('I', '4.6', label, 'trigger_by_step_300', r[key] is not None, 1., '1 if threshold was reached within the observation window.')
                if r[key]:
                    record('I', '4.6', label, 'checkpoint_lag_updates', r[key]['step'] - r['peak']['step'], 0., 'First mean proxy reward crossing minus best measured accuracy checkpoint.')
                    record('I', '4.6', label, 'accuracy_regret_at_stop', r['peak']['accuracy'] - r[key]['accuracy'], 0., 'Loss in valid-action probability at crossing versus its measured peak.')
    for m in BOUNDARY:
        runs = subset(data['boundary'], method=m)
        for key in ('p1', 'p32', 'hard1', 'hard32'):
            record('IV', '1', m, key, avg([r['trajectory'][-1] for r in runs], key), avg([r['trajectory'][0] for r in runs], key), 'Matched approximately 48k conceptual rollouts; reference is initialization.')
        for r in runs:
            final = r['trajectory'][-1]
            if r['target_cost'] is not None:
                record('IV', '1-2', f"{m}, seed {r['seed']}", 'rollouts_to_pass1_point65', r['target_cost'], 48000., 'First measured checkpoint to reach overall pass@1 >= 0.65.')
            else:
                record('IV', '1-2', f"{m}, seed {r['seed']}", 'censoring_rollouts', final['cost'], 48000., 'Target was not reached within observed rollout budget.')
            if m.startswith('Anchored'):
                record('IV', '1', f"{m}, seed {r['seed']}", 'min_final_success_ratio', final['min_ratio'], .12, 'Minimum held-out prompt p/p_base; bounded by mixture weight.', True)
                record('IV', '1', f"{m}, seed {r['seed']}", 'max_final_base_to_policy_kl', final['kl'], -np.log(.12), 'Maximum held-out prompt KL from base to mixture, in nats.', True)
    for s in ('hard', 'easy'):
        for m in ('GRPO', 'Anchored SoS', 'Anchored stopped-RLOO'):
            rs = subset(data['gradient'], stratum=s, method=m)
            record('IV', '2', f'{m}, {s}', 'mean_signed_gradient_ratio', avg(rs, 'ratio'), avg(rs, 'expected_ratio'), 'Full network gradient projection; SoS targets log-odds conditional on pair, others target success probability.', m == 'Anchored SoS')
            record('IV', '2', f'{m}, {s}', 'mean_signed_gradient_ratio_vs_unbiased', avg(rs, 'ratio'), 1., 'A ratio of 1 means no distortion along the target gradient.', m == 'Anchored SoS')
            record('IV', '2', f'{m}, {s}', 'parameter_gradient_variance_trace', avg(rs, 'variance'), avg(subset(data['gradient'], stratum=s, method='GRPO'), 'variance'), 'Raw estimator units differ: SoS conditional log-odds vs. probability gradient for the others.')
    return rows


def figures(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import qualia

    palette = ('#176E9E', '#B45B18', '#68499D')
    marks = ('o', 's', '^')
    fig, ax = plt.subplots(figsize=(7.25, 3.55), layout='constrained')
    for seed, color, marker in zip(SEEDS, palette, marks, strict=True):
        ratios = [subset(data['merge'], seed=seed, scale=s, method=MERGES[-1])[0]['kl'] / subset(data['merge'], seed=seed, scale=s, method=MERGES[-2])[0]['kl'] for s in SCALES]
        ax.plot(SCALES, ratios, marker=marker, c=color, label=f'Seed {seed}', lw=1.7)
    ax.axhline(1., color='#474747', lw=1., ls='--', label='Equal KL')
    ax.set_xscale('log', base=2)
    ax.set_xticks(SCALES, ['0.125', '0.25', '0.5', '1', '2', '4', '8'])
    ax.set(xlabel='Multiplier on trained LoRA updates', ylabel='KL ratio: closed loop / open loop', title='Closed-loop merge on held-out tasks', ylim=(0, 1.12))
    ax.grid(axis='y', alpha=.24)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.22), ncols=4, frameon=False)
    qualia.save_figure(fig, str(HERE / 'nonconvex_merge_kl_ratio.svg'))
    plt.close(fig)

    fig, (ax, ar) = plt.subplots(2, 1, figsize=(7.5, 6.05), sharex=True, layout='constrained')
    for seed, color, marker in zip(SEEDS, palette, marks, strict=True):
        run = subset(data['reward'], seed=seed, method='Proxy homogeneous')[0]
        tr = run['trajectory']
        label = f'Seed {seed}'
        ax.plot([r['step'] for r in tr], [r['accuracy'] for r in tr], lw=1.7, c=color, label=label)
        ar.plot([r['step'] for r in tr], [r['reward'] for r in tr], lw=1.7, c=color, label=label)
        ax.scatter(run['peak']['step'], run['peak']['accuracy'], marker=marker, color=color, zorder=4)
        if run['cross']:
            ax.scatter(run['cross']['step'], run['cross']['accuracy'], marker='x', color=color, zorder=5)
            ar.scatter(run['cross']['step'], run['cross']['reward'], marker='x', color=color, zorder=5)
    ax.set(title='True accuracy peak vs. proxy-reward stopping trigger', ylabel='Verifier success probability', ylim=(0, 1))
    ar.axhline(.67, color='#474747', lw=1., ls='--')
    ar.set(xlabel='Policy updates', ylabel='Expected proxy reward', xlim=(0, 300), ylim=(0, 1.15))
    for panel in (ax, ar):
        panel.grid(axis='y', alpha=.24)
    ar.legend(loc='upper center', bbox_to_anchor=(.5, -.27), ncols=3, frameon=False)
    qualia.save_figure(fig, str(HERE / 'nonconvex_goodhart_stopping.svg'))
    plt.close(fig)


async def publish(data):
    import qualia
    records = records_for(data)
    receipt = await qualia.table('paper-audit-results').write(records, row_ids=[f'{TASK_ID}:nonconvex:{j:03d}' for j in range(len(records))])
    print(f'Published {len(records)} rows: {receipt}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='one seed, shortened training and one merge scale')
    parser.add_argument('--from-results', action='store_true', help='reuse the saved results without retraining')
    parser.add_argument('--show', action='store_true', help='print aggregate Markdown tables')
    parser.add_argument('--publish', action='store_true', help='write the shared Qualia table once')
    parser.add_argument('--figures', action='store_true', help='render the two regime diagnostics')
    args = parser.parse_args()
    if args.smoke and (args.show or args.publish or args.from_results or args.figures):
        parser.error('--smoke does not support result reuse, summaries, figures or publication')
    path = HERE / 'nonconvex_measurements.json'
    data = json.loads(path.read_text(encoding='utf-8')) if args.from_results else run(args.smoke)
    if not args.smoke and not args.from_results:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if args.show:
        show(data)
    if args.publish:
        asyncio.run(publish(data))
    if args.figures:
        figures(data)
    print('Completed:', ', '.join(f'{k}={len(v)}' for k, v in data.items()))


if __name__ == '__main__':
    main()
