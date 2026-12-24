"""Replay real two-session histories through the application, then vary the final read only."""

import argparse, asyncio, json, statistics, time
from pathlib import Path
import torch
from tqdm import tqdm
from .benchmark import connector, contains, norm
from .session import Session
from .store import Memory


def replay(root):
    all_rows = [
        x
        for x in json.loads((root / "oracle.json").read_text())
        if x["question_type"] == "knowledge-update"
    ]
    positive = [x for x in all_rows if not x["question_id"].endswith("_abs")][:16]
    negative = [x for x in all_rows if x["question_id"].endswith("_abs")]
    assert len(positive) == 16 and len(negative) == 6
    c = connector(root, "smol")
    rows = []
    modes = ["auto", "text", "lora", "direct", "quote"]
    turns = 0
    distractors = 0
    writes = 0
    for i, x in enumerate(tqdm(positive + negative, desc="Two-session replay")):
        uid = x["question_id"]
        s = Session(c, uid)
        assert len(x["haystack_sessions"]) == 2 and x["haystack_dates"] == sorted(
            x["haystack_dates"]
        )
        for history in x["haystack_sessions"]:
            for t in history:
                if t["role"] != "user":
                    continue
                # Consume the same historical inputs for all final-read variants, no assistant writes.
                reply = s.turn(t["content"], limit=1)
                turns += 1
                distractors += int(not t.get("has_answer", False))
                writes += reply.mode.startswith("write")
        order = modes[i % len(modes) :] + modes[: i % len(modes)]
        for mode in order:
            # Clone the actual pre-query SQLite snapshot, including any earlier corrections.
            user_bank = c.memory
            clone = Memory(episodes=True)
            user_bank.db.backup(clone.db)
            c.memory = clone
            reader = Session(c, uid, free_mode=mode)
            start = time.perf_counter()
            reply = reader.turn(x["question"], limit=12)
            ms = (time.perf_counter() - start) * 1000
            denied = reply.mode in ("abstain", "absent", "private", "invalid")
            rows.append(
                dict(
                    qid=uid,
                    method=mode,
                    route=reply.mode,
                    negative=uid.endswith("_abs"),
                    abstain=denied,
                    hit=not denied and contains(reply.text, x["answer"]),
                    exact=not denied and norm(reply.text) == norm(x["answer"]),
                    ms=ms,
                )
            )
            c.memory = user_bank
            clone.close()
    c.memory.close()
    report = []
    for mode in modes:
        pos = [r for r in rows if r["method"] == mode and not r["negative"]]
        neg = [r for r in rows if r["method"] == mode and r["negative"]]
        report.append(
            dict(
                method=mode,
                n=len(pos),
                hits=sum(r["hit"] for r in pos),
                exact=sum(r["exact"] for r in pos),
                missed_by_abstention=sum(r["abstain"] for r in pos),
                negative_n=len(neg),
                negative_abstentions=sum(r["abstain"] for r in neg),
                median_read_ms=round(statistics.median(r["ms"] for r in pos), 2),
                user_turns=turns,
                unmarked_turns=distractors,
                structured_writes=writes,
            )
        )
    return dict(report=report, detail=rows)


async def capture(rows):
    import qualia

    t = qualia.table(
        "turnlora-updates-v1",
        title="Rappel et abstention après deux sessions LongMemEval sur SmolLM2",
    )
    receipt = await t.write(rows, row_ids=[r["method"] for r in rows])
    print(receipt["table_id"], (await t.read())["rows"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    data = replay(a.directory)
    dest = Path("audit/turnlora")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "updates.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data["report"])
    if a.capture:
        asyncio.run(capture(data["report"]))
