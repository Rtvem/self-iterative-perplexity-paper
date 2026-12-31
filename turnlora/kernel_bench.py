"""Time INT4 and FP32 CPU kernels at Qwen2.5-7B shapes with random weights. No download."""

import argparse
import asyncio
import statistics
import time

import torch
from torch import nn
from .quantized import Packed

SHAPES = {
    "attention q": (3584, 3584),
    "attention k": (512, 3584),
    "mlp up": (18944, 3584),
    "mlp down": (3584, 18944),
}
PER_LAYER = {"attention q": 2, "attention k": 2, "mlp up": 2, "mlp down": 1}


def ms(fn, repeats=3):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


class Int4(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        assert self.in_features % 128 == 0 and self.out_features % 32 == 0
        chunks = []
        scales = []
        for block in weight.split(512):
            g = block.float().reshape(block.size(0), -1, 128)
            s = g.abs().amax(-1).clamp_min(1e-8) / 7
            q = (g / s[..., None]).round().add(8).int().reshape_as(block).contiguous()
            chunks.append(torch._convert_weight_to_int4pack_for_cpu(q, 1))
            scales.append(torch.stack([s, s * 0], dim=-1).transpose(0, 1).contiguous())
        self.register_buffer("packed", torch.cat(chunks, dim=0))
        self.register_buffer("scales", torch.cat(scales, dim=1).contiguous())
        self.register_buffer("bias", bias)

    def forward(self, x):
        y = torch._weight_int4pack_mm_for_cpu(
            x.reshape(-1, self.in_features).float().contiguous(),
            self.packed,
            128,
            self.scales,
        )
        if self.bias is not None:
            y = y + self.bias
        return y.view(*x.shape[:-1], self.out_features)


@torch.inference_mode()
def main(threads, tokens):
    torch.set_num_threads(threads)
    print(
        "threads", threads, torch.__version__, torch.backends.cpu.get_cpu_capability()
    )
    totals = {}
    for name, (out, inp) in SHAPES.items():
        w = torch.randn(out, inp) * 0.02
        int4, int8 = Int4(w, None), Packed(w, None)
        for t in tokens:
            x = torch.randn(1, t, inp)
            q, e = ms(lambda: int4(x)), ms(lambda: int8(x))
            f = ms(lambda: torch.nn.functional.linear(x, w))
            for kind, value in (("int4", q), ("int8", e), ("fp32", f)):
                key = (t, kind)
                totals[key] = totals.get(key, 0) + 28 * PER_LAYER[name] * value / 1000
            print(
                f"{name:12s} T={t:3d} int4 {q:.1f} int8 {e:.1f} fp32 {f:.1f} ms",
                flush=True,
            )
    rows = [
        dict(tokens=t, kernel=k, threads=threads, seconds_28_layers=round(v, 3))
        for (t, k), v in totals.items()
    ]
    print(rows)
    return rows


async def capture(rows):
    import qualia

    table = qualia.table(
        "turnlora-kernels-v1",
        title="Temps CPU des projections de Qwen2.5-7B par noyau, poids aléatoires",
    )
    ids = [f"{r['kernel']}-{r['tokens']}-{r['threads']}" for r in rows]
    print((await table.write(rows, row_ids=ids))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 48])
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    result = main(a.threads, a.tokens)
    if a.capture:
        asyncio.run(capture(result))
