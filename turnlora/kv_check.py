"""From publication-specialisee: python -B -m turnlora.kv_check /tmp/turn-memory"""

import argparse
import asyncio
from pathlib import Path
import torch
from tqdm import tqdm
from .benchmark import connector, contains, load_cases
from .kv import Prefix, greedy


@torch.inference_mode()
def check(root, smoke=False):
    torch.set_num_threads(1)
    c = connector(root, "smol")
    cases = [x for x in load_cases(root) if not x["question_id"].endswith("_abs")][:8]
    rows = [
        dict(method=m, n=0, hits=0, teacher_equal=0, cache_bytes=0)
        for m in ("full", "rank8")
    ]
    for i, case in enumerate(tqdm(cases[:1] if smoke else cases, desc="SmolLM2 KV")):
        owner, q = case["question_id"], case["question"]
        for session in case["haystack_sessions"]:
            for turn in session:
                if turn["role"] == "user":
                    c.memory.episode(owner, turn["content"])
        docs = c.memory.retrieve(owner, q)
        note = docs[0] if docs else None
        ids = c.prompt(q, note)
        native = c.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=12,
            eos_token_id=sorted(c.stops),
            pad_token_id=c.tok.eos_token_id,
        )[0, ids.size(1) :].tolist()
        full = Prefix.compile(c, note) if docs else None
        compressed = full.compress(8) if docs else None
        for row, entry in zip(rows, (full, compressed)):
            seq = greedy(c, q, note, entry)
            if entry is full:
                assert seq == native, owner
            if entry is not None:
                suffix, _ = entry.replay(ids)
                assert torch.equal(torch.cat((entry.ids, suffix), 1), ids)
                if i == 0:
                    other = cases[1]["question"]
                    replay = greedy(c, other, note, entry)
                    if entry is full:
                        assert replay == greedy(c, other, note)
                    assert greedy(c, q, note, entry) == seq
            text = c.tok.decode(
                seq, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            row["n"] += 1
            row["teacher_equal"] += int(seq == native)
            row["hits"] += int(contains(text, case["answer"]))
            row["cache_bytes"] += entry.nbytes if entry else 0
        print(owner, "prefix tokens:", full.ids.size(1) if full else 0, flush=True)
    c.memory.close()
    return rows


async def capture(rows):
    import qualia

    table = qualia.table(
        "turnlora-kv-pilot-v1", title="Value-cache pilot on eight SmolLM2 questions"
    )
    receipt = await table.write(rows, row_ids=[r["method"] for r in rows])
    print(receipt["table_id"], (await table.read())["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    result = check(args.root, args.smoke)
    print(result, flush=True)
    if args.capture:
        asyncio.run(capture(result))
