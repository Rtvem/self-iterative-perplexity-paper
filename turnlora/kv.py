"""Single-owner SmolLM2 prefix cache. Low rank on KV activations, NOT weight LoRA.

Keep entries private like the source text; discard on edit, erase, or model change.
Compression saves resident payload only. Replay reconstructs dense V and K.
"""

from dataclasses import dataclass
import torch
from transformers import DynamicCache


def common(a, b):
    n = min(a.size(1), b.size(1))
    mismatch = (a[0, :n] != b[0, :n]).nonzero()
    return mismatch[0].item() if mismatch.numel() else n


@dataclass(frozen=True)
class Prefix:
    ids: torch.Tensor
    layers: tuple

    @classmethod
    @torch.inference_mode()
    def compile(cls, c, note):
        # Two distinct first letters expose any BPE merge across the boundary.
        # Drop one additional token; neither the probes nor a real query is cached.
        a, b = c.prompt("A", note), c.prompt("Z", note)
        n = common(a, b) - 1
        if n < 1 or n >= min(a.size(1), b.size(1)) - 1:
            raise ValueError("unsupported template boundary")
        ids = a[:, :n].clone()
        cache = c._body(ids).past_key_values
        layers = tuple(
            (layer.keys.contiguous(), layer.values.contiguous())
            for layer in cache.layers
        )
        return cls(ids, layers)

    @torch.inference_mode()
    def compress(self, rank=8):
        if rank < 1:
            raise ValueError("positive rank required")
        layers = []
        for key, value in self.layers:
            # Batched over heads. Absorb singular values into the left factor.
            u, s, vh = torch.linalg.svd(value, full_matrices=False)
            left = (u[..., :rank] * s[..., None, :rank]).contiguous()
            right = vh[..., :rank, :].clone(memory_format=torch.contiguous_format)
            layers.append((key, left, right))
        return Prefix(self.ids, tuple(layers))

    @property
    def nbytes(self):
        return self.ids.nbytes + sum(t.nbytes for layer in self.layers for t in layer)

    def replay(self, ids):
        # ids must come from the same Connector.prompt(question, note). Only reuse
        # matching positions; a different tokenizer boundary leaves a longer suffix.
        n = min(common(self.ids, ids), ids.size(1) - 1)
        if n < 1:
            return ids, None
        cache = DynamicCache()
        for i, (key, left, *right) in enumerate(self.layers):
            v = left[..., :n, :]
            value = v @ right[0] if right else v.clone()
            cache.update(key[..., :n, :].clone(), value, i)
        return ids[:, n:], cache


@torch.inference_mode()
def greedy(c, question, note, prefix=None, limit=12):
    """Return greedy token IDs including the stop token, if produced."""
    ids = c.prompt(question, note)
    suffix, cache = prefix.replay(ids) if prefix is not None else (ids, None)
    tokens = []
    for _ in range(limit):
        out = c._body(suffix, cache)
        logits = c.head(out.last_hidden_state[:, -1, :]).float()
        if not torch.isfinite(logits).all():
            raise ArithmeticError("invalid logits")
        suffix = logits.argmax(-1, keepdim=True)
        tokens.append(suffix.item())
        if tokens[-1] in c.stops:
            break
        cache = out.past_key_values
    return tokens
