"""Native Transformers generation with a request-local lm_head, no global hooks."""

from copy import copy
import torch


class AdaptedHead(torch.nn.Module):
    def __init__(self, base, patch):
        super().__init__()
        self.base = base
        self.patch = patch

    @property
    def weight(self):
        return self.base.weight

    def forward(self, h):
        return self.patch.project(self.base, h)


@torch.inference_mode()
def generate_slot(session, key, repetition_penalty=1.0):
    """Greedy HF generate on a canonical key. No fallback; returns None on a miss.

    Checkpoint defaults such as a repetition penalty change logits after the adapter
    and void its guarantee, so the penalty is disabled unless requested.

    Session is serialized by the caller. Never expose the adapted view to another request.
    """
    from .store import canonical

    key = canonical(key)
    record = session.c.memory.record(session.owner, key)
    if not record:
        return None
    pair, _ = session._compile(key, record)
    if pair is None:
        raise ValueError("record not representable under the configured cap")
    ids, patch = pair
    base = session.c.model
    if base._modules.get("lm_head") is not session.c.head:
        raise TypeError("requires a top-level lm_head in this backend")
    # Only the module mapping is copied. No replacement of parameters on the base model.
    view = copy(base)
    view._modules = base._modules.copy()
    view._modules["lm_head"] = AdaptedHead(session.c.head, patch)
    out = view.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=session.c.max_literal,
        do_sample=False,
        num_beams=1,
        repetition_penalty=repetition_penalty,
        pad_token_id=session.c.tok.eos_token_id,
        eos_token_id=session.c.tok.eos_token_id,
        return_dict_in_generate=False,
    )
    return session.c.tok.decode(
        out[0, ids.size(1) :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
