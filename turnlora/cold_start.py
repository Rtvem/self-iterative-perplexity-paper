"""Is the first INT8 forward of a process different, with no adapter ever compiled?"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from .engine import Connector
from .native import generate_slot
from .quantized import Packed, load_quantized
from .session import Session


def digest(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().contiguous().view(-1).view(torch.uint8).numpy())
    for name, m in sorted(model.named_modules()):
        if isinstance(m, Packed):
            q, _ = torch.ops.quantized.linear_unpack(m.params)
            h.update(name.encode())
            h.update(q.int_repr().contiguous().numpy())
    return h.hexdigest()


@torch.inference_mode()
def main(root, capture):
    torch.set_num_threads(4)
    Packed.per_token = False
    model = load_quantized(root)
    before = digest(model)
    c = Connector(
        model, AutoTokenizer.from_pretrained(root, local_files_only=True), stepwise=True
    )
    ids = c.prompt("Stored value of project?")

    def logits():
        return model(input_ids=ids, use_cache=False).logits[0, -1].clone()

    base = [logits() for _ in range(6)]
    first_gap = (base[0] - base[-1]).abs().max().item()
    later_gap = max((b - base[-1]).abs().max().item() for b in base[1:])
    s = Session(c, "owner", eager=False)
    s.turn("/remember project = Blue Lantern")
    recalled = generate_slot(s, "project") == "Blue Lantern"
    after_gap = (logits() - base[-1]).abs().max().item()
    row = dict(
        first_vs_last_gap=first_gap,
        later_vs_last_gap=later_gap,
        after_patch_vs_last_gap=after_gap,
        recalled=recalled,
        weights_unchanged=digest(model) == before,
        weights_sha256=before,
    )
    print(row)
    Path("audit/turnlora/int8-cold-start.json").write_text(
        json.dumps(row, indent=2) + "\n"
    )
    if capture:
        import qualia

        t = qualia.table(
            "turnlora-int8-cold-v1",
            title="Premier passage et poids de Qwen2.5-7B INT8 avant et après un rappel",
        )
        print(asyncio.run(t.write([row], row_ids=["run-1"]))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    main(a.weights, a.capture)
