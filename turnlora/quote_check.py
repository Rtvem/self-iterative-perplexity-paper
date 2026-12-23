"""One-thread SmolLM2 extractive diagnostic. Add --capture once to record it."""

import argparse
import asyncio
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from tqdm import tqdm

from .benchmark import connector, contains, load_cases, norm
from .quote import quote


def evaluate(root):
    torch.set_num_threads(1)
    cases = load_cases(root)
    c = connector(root, "smol")
    for case in cases:
        for session in case["haystack_sessions"]:
            for turn in session:
                if turn["role"] == "user":
                    c.memory.episode(case["question_id"], turn["content"])
    c.answer("warmup", cases[0]["question"], mode="base", limit=2)
    responses = []
    for case in tqdm(cases, desc="SmolLM2 quote"):
        owner, q = case["question_id"], case["question"]
        start = perf_counter()
        reply = quote(c, owner, q)
        elapsed = 1000 * (perf_counter() - start)
        if reply.mode == "quote-lora":
            assert reply.rank == 2 and reply.text in c.memory.retrieve(owner, q)[0]
            assert 1 <= len(c.tok.encode(reply.text, add_special_tokens=False)) <= 12
        else:
            assert reply.mode == "abstain" and not reply.text and not reply.bytes
        responses.append((case, reply, elapsed))
    c.memory.close()
    positives = [r for r in responses if not r[0]["question_id"].endswith("_abs")]
    negatives = [r for r in responses if r[0]["question_id"].endswith("_abs")]
    assert (len(positives), len(negatives)) == (64, 6)
    return dict(
        method="quote",
        model="smol",
        n=len(positives),
        hits=sum(contains(r.text, x["answer"]) for x, r, _ in positives),
        exact=sum(norm(r.text) == norm(x["answer"]) for x, r, _ in positives),
        active=sum(r.rank > 0 for _, r, _ in positives),
        false_routes=sum(r.rank > 0 for _, r, _ in negatives),
        negative_n=len(negatives),
        median_ms=median(t for _, _, t in positives),
        median_bytes=float(median(r.bytes for _, r, _ in positives)),
    )


async def capture(row):
    import qualia

    table = qualia.table(
        "turnlora-grounded-v1",
        title="Grounded quote and matched open recall on SmolLM2",
    )
    receipt = await table.write([row], row_ids=["quote"])
    print(receipt["table_id"], (await table.read())["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.directory)
    print(result, flush=True)
    if args.capture:
        asyncio.run(capture(result))
