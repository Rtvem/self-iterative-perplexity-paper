"""CPU-only Qwen2.5-7B test. PyTorch 2.15 CPU kernels, INT8 body and FP32 head."""

import argparse, asyncio, json, tempfile
from pathlib import Path
from contextlib import contextmanager
from safetensors import safe_open
from tqdm import tqdm
import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
from .benchmark import load_cases
from .engine import Connector
from .scale import trial


class Packed(nn.Module):
    """Per-channel INT8 weights with FBGEMM.

    ``sequence`` scales inputs from the whole call, as stock dynamic INT8 does, so a
    prefix state depends on later tokens. ``token`` scales every token by itself: two
    sentinel rows pin the shared quantizer to [-1, 1], which keeps states causal.
    """

    per_token = True

    def __init__(self, weight, bias):
        super().__init__()
        torch.backends.quantized.engine = "fbgemm"
        self.out_features, self.in_features = weight.shape
        w = weight.float()
        scale = (w.abs().amax(1).clamp_min(1e-8) / 127).double()
        zero = torch.zeros(self.out_features, dtype=torch.long)
        q = torch.quantize_per_channel(w, scale, zero, 0, torch.qint8)
        self.params = torch.ops.quantized.linear_prepack(q, None)
        self.bias = bias

    def forward(self, x):
        flat = x.reshape(-1, self.in_features).float()
        if Packed.per_token:
            size = flat.abs().amax(-1, keepdim=True).clamp_min(1e-12)
            ends = flat.new_ones(2, self.in_features)
            ends[1] = -1
            rows = torch.cat([flat / size, ends])
            y = torch.ops.quantized.linear_dynamic(rows, self.params, True)[:-2] * size
        else:
            y = torch.ops.quantized.linear_dynamic(flat, self.params, True)
        if self.bias is not None:
            y = y + self.bias
        return y.view(*x.shape[:-1], self.out_features)


class HalfEmbedding(nn.Module):
    """BF16 storage, FP32 output."""

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, ids):
        return nn.functional.embedding(ids, self.weight).float()


@torch.inference_mode()
def load_quantized(root):
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    if cfg.model_type != "qwen2" or cfg.tie_word_embeddings:
        raise ValueError("requires untied Qwen2")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            cfg, attn_implementation="sdpa", dtype=torch.float32
        )
    model.model.rotary_emb = Qwen2RotaryEmbedding(cfg, device="cpu")
    model.generation_config = GenerationConfig.from_pretrained(
        root, local_files_only=True
    )
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert set(index) == set(dict(model.named_parameters()))

    @contextmanager
    def tensor(name):
        path = (root / index[name]).resolve()
        assert path.parent == root.resolve()
        with safe_open(str(path), framework="pt") as f:
            yield f.get_tensor(name)

    for name in tqdm(sorted(index), desc="Packing attention and MLP"):
        if name.endswith(".bias"):
            continue
        module = name.removesuffix(".weight")
        parent, _, attr = module.rpartition(".")
        old = model.get_submodule(module)
        with tensor(name) as weight:
            assert weight.shape == old.weight.shape
            if isinstance(old, nn.Linear) and module != "lm_head":
                bias = None
                if old.bias is not None:
                    with tensor(module + ".bias") as b:
                        bias = b.float().clone()
                layer = Packed(weight, bias)
                if module == "model.layers.0.self_attn.q_proj":
                    x = torch.randn(3, weight.size(1))
                    ref = nn.functional.linear(x, weight.float(), bias)
                    error = ((layer(x) - ref).norm() / ref.norm()).item()
                    assert error < 0.05, error
                setattr(model.get_submodule(parent), attr, layer)
            elif module == "model.embed_tokens":
                model.model.embed_tokens = HalfEmbedding(weight.clone())
            else:
                old.weight = nn.Parameter(weight.float(), requires_grad=False)
        del weight
    assert not any(t.is_meta for t in [*model.parameters(), *model.buffers()])
    print(
        "packed layers",
        sum(isinstance(m, Packed) for m in model.modules()),
        "head",
        model.lm_head,
        flush=True,
    )
    return model.train(False)


@torch.inference_mode()
def state_drift(model, root, items):
    """Teacher-forced states versus cached incremental states for the same prefixes."""
    c = Connector(model, AutoTokenizer.from_pretrained(root, local_files_only=True))
    rel = []
    for key, value in items:
        ids = c.prompt("Stored value of " + key + "?")
        toks = torch.tensor([c.tok.encode(value, add_special_tokens=False)])
        full = c._body(torch.cat([ids, toks], 1), use_cache=False).last_hidden_state[
            0, ids.size(1) - 1 :
        ]
        out = c._body(ids)
        steps = [out.last_hidden_state[0, -1]]
        for t in toks[0]:
            out = c._body(t.view(1, 1), out.past_key_values)
            steps.append(out.last_hidden_state[0, -1])
        inc = torch.stack(steps)
        rel += ((full - inc).norm(dim=-1) / full.norm(dim=-1)).tolist()
    rel = torch.tensor(rel)
    return dict(
        states=len(rel),
        median_relative_l2=rel.median().item(),
        max_relative_l2=rel.max().item(),
    )


@torch.inference_mode()
def repeatability(model, root, key, repeats=20):
    """Unpatched repeated forwards: does the base alone return identical logits?"""
    c = Connector(model, AutoTokenizer.from_pretrained(root, local_files_only=True))
    ids = c.prompt("Stored value of " + key + "?")
    runs = [model(input_ids=ids, use_cache=False).logits[0, -1] for _ in range(repeats)]
    gaps = [(r - runs[0]).abs().max().item() for r in runs[1:]]
    return dict(
        repeats=repeats,
        differing=sum(g > 0 for g in gaps),
        max_logit_gap=max(gaps),
        same_argmax=all(r.argmax() == runs[0].argmax() for r in runs),
    )


async def capture(rows):
    import qualia

    t = qualia.table(
        "turnlora-int8-v2",
        title="Rappel natif de Qwen2.5-7B INT8 selon la compilation, sans pénalité",
    )
    print((await t.write(rows, row_ids=[r["model"] for r in rows]))["table_id"])


async def capture_repeatability(rows):
    import qualia

    t = qualia.table(
        "turnlora-int8-repeat-v2",
        title="Répétabilité des logits de Qwen2.5-7B INT8 sans adaptateur",
    )
    print((await t.write(rows, row_ids=[r["scope"] for r in rows]))["table_id"])


async def capture_drift(rows):
    import qualia

    t = qualia.table(
        "turnlora-int8-drift-v2",
        title="Écart des états de Qwen2.5-7B INT8 entre compilation et génération",
    )
    print((await t.write(rows, row_ids=[r["scope"] for r in rows]))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--stepwise", action="store_true")
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    items = [
        (x["question_id"], x["answer"])
        for x in load_cases(a.root)
        if not x["question_id"].endswith("_abs")
    ]
    held_out, items = items[8:], items[:8]
    model = load_quantized(a.weights)
    if a.confirm:
        controls = []
        for scope in ("sequence", "token"):
            Packed.per_token = scope == "token"
            controls.append(
                dict(scope=scope, **repeatability(model, a.weights, items[0][0]))
            )
            print(controls[-1], flush=True)
        Packed.per_token = False
        with tempfile.TemporaryDirectory() as d:
            row = trial(
                a.weights,
                "Qwen2.5-7B-INT8-sequence-stepwise-confirm",
                Path(d) / "user.sqlite",
                held_out,
                True,
                model,
                True,
            )
        print(row, flush=True)
        Path("audit/turnlora/int8-confirm.json").write_text(
            json.dumps(dict(result=row, repeatability=controls), indent=2) + "\n"
        )
        if a.capture:
            asyncio.run(capture([row]))
            asyncio.run(capture_repeatability(controls))
        raise SystemExit
    rows, drifts = [], []
    for scope in ("sequence", "token"):
        Packed.per_token = scope == "token"
        if not a.stepwise:
            drifts.append(dict(scope=scope, **state_drift(model, a.weights, items)))
            print(drifts[-1], flush=True)
        with tempfile.TemporaryDirectory() as d:
            name = f"Qwen2.5-7B-INT8-{scope}" + "-stepwise" * a.stepwise
            db = Path(d) / "user.sqlite"
            rows.append(trial(a.weights, name, db, items, True, model, a.stepwise))
        print(rows[-1], flush=True)
    dest = Path("audit/turnlora")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"int8{'-stepwise' * a.stepwise}.json").write_text(
        json.dumps(dict(results=rows, state_drift=drifts), indent=2) + "\n"
    )
    if a.capture:
        asyncio.run(capture(rows))
        if drifts:
            asyncio.run(capture_drift(drifts))
