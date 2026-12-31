"""Native generate on all 64 stored strings, with and without a checkpoint's penalty."""

import argparse
import asyncio
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from .benchmark import load_cases
from .engine import Connector, Memory
from .native import generate_slot
from .session import Session


def run(root):
    items = [
        (x["question_id"], x["answer"])
        for x in load_cases(root)
        if not x["question_id"].endswith("_abs")
    ]
    rows = []
    for name in ("smol", "qwen"):
        model = AutoModelForCausalLM.from_pretrained(root / name, dtype=torch.float32)
        tok = AutoTokenizer.from_pretrained(root / name)
        default = model.generation_config.repetition_penalty or 1.0
        s = Session(Connector(model, tok, Memory()), "owner", eager=False)
        for key, value in items:
            s.c.memory.put("owner", "slot", key, value)
        for label, penalty in (("checkpoint default", default), ("disabled", 1.0)):
            hits = sum(
                generate_slot(s, k, penalty) == v for k, v in tqdm(items, desc=name)
            )
            rows.append(
                dict(
                    model=name, setting=label, penalty=penalty, n=len(items), exact=hits
                )
            )
            print(rows[-1], flush=True)
    return rows


async def capture(rows):
    import qualia

    t = qualia.table(
        "turnlora-native-v1",
        title="Rappel par generate avec et sans la pénalité de répétition du modèle",
    )
    ids = [r["model"] + "-" + r["setting"].replace(" ", "-") for r in rows]
    print((await t.write(rows, row_ids=ids))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    result = run(a.root)
    Path("audit/turnlora/native.json").write_text(json.dumps(result, indent=2) + "\n")
    if a.capture:
        asyncio.run(capture(result))
