"""Greedy, single-user-turn retrieval diagnostic, not the official LongMemEval judge."""

import argparse
import asyncio
import json
import re
import statistics as stats
import time
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from .engine import Connector, Memory
from .fetch import MODELS


def norm(s):
    return " ".join(re.findall(r"\w+", str(s).casefold()))


def contains(text, gold):
    return bool(norm(gold)) and " " + norm(gold) + " " in " " + norm(text) + " "


def load_cases(root):
    cases = [
        x
        for x in json.loads((root / "oracle.json").read_text())
        if x["question_type"] == "single-session-user"
    ]
    assert len({x["question_id"] for x in cases}) == len(cases) == 70
    return cases


def connector(root, key):
    path = root / key
    return Connector(
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, local_files_only=True
        ),
        AutoTokenizer.from_pretrained(path, local_files_only=True),
        Memory(episodes=True),
    )


def run(c, case, mode):
    owner = case["question_id"]
    q = case["question"]
    start = time.perf_counter()
    if mode == "slot":
        # Separate known-value diagnostic: NEVER feed the label into the conversational bank.
        ans = c.recall("literal-test", owner)
    else:
        ans = c.answer(owner, q, mode=mode, limit=12)
    dt = (time.perf_counter() - start) * 1000
    return dict(
        qid=owner,
        method=mode,
        route=ans.mode,
        first=ans.first_id,
        ms=dt,
        compile_ms=ans.compile_ms,
        nbytes=ans.bytes,
        rank=ans.rank,
        match=contains(ans.text, case["answer"]),
        exact=norm(ans.text) == norm(case["answer"]),
        verbatim=ans.text == str(case["answer"]),
    )


def evaluate(root, key):
    cases = load_cases(root)
    c = connector(root, key)
    m = c.memory
    positives = []
    negatives = []
    evidence = {}
    for x in cases:
        owner = x["question_id"]
        turns = [t for s in x["haystack_sessions"] for t in s if t["role"] == "user"]
        for t in turns:
            m.episode(owner, t["content"])
        docs = m.retrieve(owner, x["question"])
        chosen = docs[0] if docs else None
        evidence[owner] = any(
            t.get("has_answer") and t["content"].strip()[:1600] == chosen for t in turns
        )
        if owner.endswith("_abs"):
            negatives.append(bool(docs))
        else:
            positives.append(x)
    assert len(positives) == 64 and len(negatives) == 6
    # Warm the decoder before timing. The first case was inspected during development.
    c.answer("warmup", positives[0]["question"], mode="base", limit=2)
    rows = []
    for i, case in enumerate(tqdm(positives, desc=key + " open recall")):
        methods = ["base", "text", "lora"]
        methods = methods[i % 3 :] + methods[: i % 3]
        batch = {method: run(c, case, method) for method in methods}
        for row in batch.values():
            row["evidence"] = evidence[row["qid"]]
            row["agrees_text"] = row["first"] == batch["text"]["first"]
            rows.append(row)
    for x in tqdm(positives, desc=key + " literal"):
        assert m.put("literal-test", "slot", x["question_id"], str(x["answer"]))
        row = run(c, x, "slot")
        row["evidence"] = False
        row["agrees_text"] = False
        rows.append(row)
    report = []
    for method in ["base", "text", "lora", "slot"]:
        sub = [r for r in rows if r["method"] == method]
        n = len(sub)
        assert n == 64

        def count(k):
            return sum(r[k] for r in sub)

        def med(k):
            return round(float(stats.median(r[k] for r in sub)), 3)

        active = [r for r in sub if r["rank"] > 0]
        report.append(
            dict(
                model=key,
                method=method,
                n=n,
                active=len(active),
                hits=sum(
                    r["match"] and (method != "slot" or r["rank"] > 0) for r in sub
                ),
                exact=sum(
                    r["exact"] and (method != "slot" or r["rank"] > 0) for r in sub
                ),
                literal_ok=sum(r["verbatim"] and r["rank"] == 2 for r in sub)
                if method == "slot"
                else -1,
                first_agree=count("agrees_text") if method == "lora" else -1,
                retrieved=count("evidence") if method in ("lora", "text") else -1,
                false_routes=sum(negatives) if method in ("lora", "text") else -1,
                negative_n=len(negatives) if method in ("lora", "text") else -1,
                median_ms=med("ms"),
                compile_ms=med("compile_ms"),
                median_bytes=med("nbytes"),
            )
        )
    m.close()
    return report, rows


async def capture(report):
    import qualia

    table = qualia.table(
        "turnlora-oracle-user-202612-v1",
        title="Rappel conversationnel et restitution de valeurs connues sur CPU",
    )
    rec = await table.write(
        report, row_ids=[x["model"] + "-" + x["method"] for x in report]
    )
    print(rec["table_id"], flush=True)
    print((await table.read())["rows"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--out", type=Path, default=Path("audit/turnlora"))
    args = p.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    for key in MODELS:
        agg, detail = evaluate(args.directory, key)
        report.extend(agg)
        print(agg, flush=True)
        (args.out / (key + ".json")).write_text(json.dumps(detail, indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.capture:
        asyncio.run(capture(report))
