"""Control: return the lexical span itself, without running the model or applying a patch."""

import argparse
import asyncio
import json
from statistics import median
from pathlib import Path
from time import perf_counter
from transformers import AutoTokenizer
from .store import Memory
from .quote import _span
from .benchmark import contains, norm, load_cases


def direct(root):
    tok = AutoTokenizer.from_pretrained(root / "smol", local_files_only=True)
    bank = Memory(episodes=True)
    records = []
    for item in load_cases(root):
        key = item["question_id"]
        q = item["question"]
        for s in item["haystack_sessions"]:
            for turn in s:
                if turn["role"] == "user":
                    bank.episode(key, turn["content"])
        start = perf_counter()
        notes = bank.retrieve(key, q)
        value = (_span(tok, q, notes[0]) if notes else None) or ""
        ms = 1000 * (perf_counter() - start)
        records.append(
            dict(
                qid=key,
                hit=contains(value, item["answer"]),
                exact=norm(value) == norm(item["answer"]),
                active=bool(value),
                ms=ms,
            )
        )
    bank.close()
    pos = [x for x in records if not x["qid"].endswith("_abs")]
    neg = [x for x in records if x["qid"].endswith("_abs")]
    return dict(
        method="direct",
        model="smol",
        n=len(pos),
        hits=sum(x["hit"] for x in pos),
        exact=sum(x["exact"] for x in pos),
        active=sum(x["active"] for x in pos),
        false_routes=sum(x["active"] for x in neg),
        negative_n=len(neg),
        median_ms=median(x["ms"] for x in pos),
        median_bytes=0.0,
    )


async def publish(row):
    import qualia

    table = qualia.table(
        "turnlora-grounded-v1",
        title="Grounded quote and matched open recall on SmolLM2",
    )
    receipt = await table.write([row], row_ids=["direct"])
    rows = (await table.read())["rows"]
    print(receipt["table_id"], rows)
    path = Path("audit/turnlora")
    path.mkdir(exist_ok=True, parents=True)
    (path / "quotes.json").write_text(json.dumps(rows, indent=2) + "\n")
    kv = (await qualia.table("turnlora-kv-pilot-v1").read())["rows"]
    (path / "kv.json").write_text(json.dumps(kv, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    r = direct(a.directory)
    print(r)
    if a.capture:
        asyncio.run(publish(r))
