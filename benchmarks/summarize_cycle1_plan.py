"""Summarize the CPU dry runs of the first-cycle arms. No model is trained."""

import argparse
import asyncio
import json
from pathlib import Path

ARMS = ("reference", "vote", "unchecked", "random")


async def capture(rows):
    import qualia

    t = qualia.table("cycle1-plan-v1", title="Plan simulé du cycle 1 par bras, sans entraînement")
    print((await t.write(rows, row_ids=[r["arm"] for r in rows]))["table_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("audit/cycle1-arms"))
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    plans = {x: json.loads((a.root / f"plan_{x}/dry_run_plan.json").read_text()) for x in ARMS}
    rows = []
    for arm, plan in plans.items():
        ids = [i for batch in plan["batch_problem_ids"] for i in batch]
        rows.append(
            dict(
                arm=arm,
                traces=plan["input_sft_count"],
                retained=plan["retained_sft_count"],
                updates=plan["optimizer_updates"],
                examples=plan["planned_examples"],
                distinct_problems=len(set(ids)),
                supervised_tokens=plan["planned_supervised_tokens_incl_eos"],
                tokenizer=plan["tokenizer_source"],
            )
        )
        print(rows[-1])
    same = plans["vote"]["batch_problem_ids"] == plans["random"]["batch_problem_ids"]
    print("vote and random draw the same problems in the same order:", same)
    assert same
    if a.capture:
        asyncio.run(capture(rows))
