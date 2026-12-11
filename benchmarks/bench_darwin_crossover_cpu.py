"""Controlled CPU benchmark: random_choice vs random_mean vs linear vs block_choice LoRA crossover.

Tests three structural regimes across 20 seeds on a non-convex 2-layer MLP with rank-4 LoRA:
1. shared_basis_sparse: fixed orthonormal A (exact geometry of train_qwen4_darwin_math.py),
   two parents with complementary sparse innovations in B on two distinct tasks.
2. unshared_permuted_rank: independently rotated/permuted (A, B) factors across two parents.
3. nonconvex_bimodal_barrier: two valid opposing-sign modes (+u vs -u) where convex averaging
   falls into the zero midpoint barrier (high loss), while discrete choice stays on a valid mode.
"""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
import torch
import torch.nn.functional as F

from darwin_code_evo.crossover import merge_lora

TABLE = "darwin-crossover-cpu-v1"
STRATEGIES = ("random_choice", "random_mean", "linear", "block_choice", "ties_0.5")


def _forward(x, w1, b1, w2, b2, lora=None):
    if lora is not None:
        w1 = w1 + lora["l1.lora_B.weight"] @ lora["l1.lora_A.weight"]
        w2 = w2 + lora["l2.lora_B.weight"] @ lora["l2.lora_A.weight"]
    h = F.silu(x @ w1.T + b1)
    return h @ w2.T + b2


def _eval_loss(x, y, w1, b1, w2, b2, lora=None, bimodal_target=None):
    with torch.no_grad():
        pred = _forward(x, w1, b1, w2, b2, lora)
        if bimodal_target is not None:
            # Non-convex symmetric barrier: each output neuron must commit to +target or -target; midpoint 0 fails
            return float((pred.abs() - bimodal_target).pow(2).mean().item())
        return float(F.mse_loss(pred, y).item())


def _eval_kl_proxy(x_anchor, base_out, w1, b1, w2, b2, lora):
    with torch.no_grad():
        cur = _forward(x_anchor, w1, b1, w2, b2, lora)
        return float((cur - base_out).pow(2).mean().item())


def _var_ratio(child, pa, pb):
    num = sum(float(child[k].pow(2).mean()) for k in child if "lora_B" in k)
    den = 0.5 * sum(float(pa[k].pow(2).mean() + pb[k].pow(2).mean()) for k in pa if "lora_B" in k)
    return num / max(den, 1e-12)


def run_benchmark(n_seeds: int = 20):
    d_in, d_hid, d_out, rank = 32, 64, 16, 4
    rows = []
    for regime in ("shared_basis_sparse", "unshared_permuted_rank", "nonconvex_bimodal_barrier"):
        agg = {s: {"loss": [], "gain_pct": [], "var_ratio": [], "anchor_drift": []} for s in STRATEGIES}
        for seed in range(n_seeds):
            gen = torch.Generator().manual_seed(1000 + seed)
            w1 = 0.25 * torch.randn((d_hid, d_in), generator=gen)
            b1 = torch.zeros(d_hid)
            w2 = 0.25 * torch.randn((d_out, d_hid), generator=gen)
            b2 = torch.zeros(d_out)

            x_eval = torch.randn((256, d_in), generator=gen)
            x_anc = torch.randn((128, d_in), generator=gen)
            base_anc = _forward(x_anc, w1, b1, w2, b2)
            bimodal_target = None

            if regime == "shared_basis_sparse":
                a1 = torch.linalg.qr(torch.randn((d_in, rank), generator=gen))[0].T.contiguous()
                a2 = torch.linalg.qr(torch.randn((d_hid, rank), generator=gen))[0].T.contiguous()
                b1_a = torch.zeros((d_hid, rank))
                b1_b = torch.zeros((d_hid, rank))
                b1_a[: d_hid // 2] = 0.35 * torch.randn((d_hid // 2, rank), generator=gen)
                b1_b[d_hid // 2 :] = 0.35 * torch.randn((d_hid // 2, rank), generator=gen)
                b2_a = torch.zeros((d_out, rank))
                b2_b = torch.zeros((d_out, rank))
                b2_a[: d_out // 2] = 0.35 * torch.randn((d_out // 2, rank), generator=gen)
                b2_b[d_out // 2 :] = 0.35 * torch.randn((d_out // 2, rank), generator=gen)
                pa = {"l1.lora_A.weight": a1, "l1.lora_B.weight": b1_a, "l2.lora_A.weight": a2, "l2.lora_B.weight": b2_a}
                pb = {"l1.lora_A.weight": a1, "l1.lora_B.weight": b1_b, "l2.lora_A.weight": a2, "l2.lora_B.weight": b2_b}
                p_union = {
                    "l1.lora_A.weight": a1, "l1.lora_B.weight": b1_a + b1_b,
                    "l2.lora_A.weight": a2, "l2.lora_B.weight": b2_a + b2_b,
                }
            elif regime == "nonconvex_bimodal_barrier":
                # Shared orthonormal A; Parent A uses +B, Parent B uses -B (two valid symmetric basins, zero midpoint fails)
                a1 = torch.linalg.qr(torch.randn((d_in, rank), generator=gen))[0].T.contiguous()
                a2 = torch.linalg.qr(torch.randn((d_hid, rank), generator=gen))[0].T.contiguous()
                b1_p = 0.40 * torch.randn((d_hid, rank), generator=gen)
                b2_p = 0.40 * torch.randn((d_out, rank), generator=gen)
                pa = {"l1.lora_A.weight": a1, "l1.lora_B.weight": b1_p, "l2.lora_A.weight": a2, "l2.lora_B.weight": b2_p}
                pb = {"l1.lora_A.weight": a1, "l1.lora_B.weight": -b1_p, "l2.lora_A.weight": a2, "l2.lora_B.weight": -b2_p}
                p_union = pa
                bimodal_target = _forward(x_eval, w1, b1, w2, b2, pa).abs()
            else:
                a1_true = 0.35 * torch.randn((rank, d_in), generator=gen)
                b1_true = 0.35 * torch.randn((d_hid, rank), generator=gen)
                a2_true = 0.35 * torch.randn((rank, d_hid), generator=gen)
                b2_true = 0.35 * torch.randn((d_out, rank), generator=gen)
                p_union = {"l1.lora_A.weight": a1_true, "l1.lora_B.weight": b1_true,
                           "l2.lora_A.weight": a2_true, "l2.lora_B.weight": b2_true}
                pa = {
                    "l1.lora_A.weight": torch.cat([a1_true[:2], 0.02 * torch.randn((2, d_in), generator=gen)], dim=0),
                    "l1.lora_B.weight": torch.cat([b1_true[:, :2], 0.02 * torch.randn((d_hid, 2), generator=gen)], dim=1),
                    "l2.lora_A.weight": torch.cat([a2_true[:2], 0.02 * torch.randn((2, d_hid), generator=gen)], dim=0),
                    "l2.lora_B.weight": torch.cat([b2_true[:, :2], 0.02 * torch.randn((d_out, 2), generator=gen)], dim=1),
                }
                pb = {
                    "l1.lora_A.weight": torch.cat([0.02 * torch.randn((2, d_in), generator=gen), a1_true[2:]], dim=0),
                    "l1.lora_B.weight": torch.cat([0.02 * torch.randn((d_hid, 2), generator=gen), b1_true[:, 2:]], dim=1),
                    "l2.lora_A.weight": torch.cat([0.02 * torch.randn((2, d_hid), generator=gen), a2_true[2:]], dim=0),
                    "l2.lora_B.weight": torch.cat([0.02 * torch.randn((d_out, 2), generator=gen), b2_true[:, 2:]], dim=1),
                }

            y_eval = _forward(x_eval, w1, b1, w2, b2, p_union)
            base_loss = _eval_loss(x_eval, y_eval, w1, b1, w2, b2, None, bimodal_target=bimodal_target)

            for s in STRATEGIES:
                best_l = float("inf")
                best_child = None
                for c_idx in range(4):
                    child = merge_lora(s, pa, pb, 1.0, 1.0, seed=50000 + seed * 10 + c_idx)
                    loss = _eval_loss(x_eval, y_eval, w1, b1, w2, b2, child, bimodal_target=bimodal_target)
                    if loss < best_l:
                        best_l = loss
                        best_child = child
                gain = 100.0 * (base_loss - best_l) / max(base_loss, 1e-12)
                agg[s]["loss"].append(best_l)
                agg[s]["gain_pct"].append(gain)
                agg[s]["var_ratio"].append(_var_ratio(best_child, pa, pb))
                agg[s]["anchor_drift"].append(_eval_kl_proxy(x_anc, base_anc, w1, b1, w2, b2, best_child))

        for s in STRATEGIES:
            rows.append({
                "regime": regime,
                "strategy": s,
                "n_seeds": n_seeds,
                "mean_eval_mse": round(mean(agg[s]["loss"]), 6),
                "mean_gain_over_base_pct": round(mean(agg[s]["gain_pct"]), 2),
                "mean_var_ratio": round(mean(agg[s]["var_ratio"]), 4),
                "mean_anchor_mse": round(mean(agg[s]["anchor_drift"]), 6),
            })
    return rows


async def main(args):
    rows = run_benchmark(args.seeds)
    for r in rows:
        print(json.dumps(r, sort_keys=True))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    if args.capture:
        import qualia
        table = qualia.table(TABLE, title="Controlled CPU LoRA crossover benchmark")
        row_ids = [f'{r["regime"]}:{r["strategy"]}' for r in rows]
        print(await table.write(rows, row_ids=row_ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--output", type=Path)
    p.add_argument("--capture", action="store_true")
    asyncio.run(main(p.parse_args()))
