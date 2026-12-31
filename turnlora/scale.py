"""Native transfer of an unchanged bank from SmolLM2 to Qwen2.5-1.5B. Linux CPU."""

import argparse, asyncio, gc, json, resource, statistics, tempfile, time
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from .benchmark import load_cases
from .engine import Connector, Memory
from .native import generate_slot
from .session import Session


@torch.inference_mode()
def trial(folder, model_name, db, items, write=False, model=None, stepwise=False):
    bank = Memory(db)
    c = Connector(
        model
        if model is not None
        else AutoModelForCausalLM.from_pretrained(
            folder, dtype=torch.float32, local_files_only=True
        ),
        AutoTokenizer.from_pretrained(folder, local_files_only=True),
        bank,
        stepwise=stepwise,
    )
    s = Session(c, "shared", eager=False)
    if write:
        for k, v in items:
            assert bank.put(s.owner, "slot", k, v)
    assert len(bank.list_keys(s.owner)) == len(items)
    ids = c.prompt("Stored value of " + items[0][0] + "?")
    initial = c.model(input_ids=ids, use_cache=False).logits[:, -1].clone()
    nbytes = []
    compile_ms = []
    read_ms = []
    ok = 0
    for key, value in tqdm(items, desc=model_name):
        pair, dt = s._compile(key, bank.record(s.owner, key))
        compile_ms.append(dt)
        if pair is None:
            continue
        nbytes.append(pair[1].nbytes)
        start = time.perf_counter()
        answer = generate_slot(s, key)
        read_ms.append(1000 * (time.perf_counter() - start))
        ok += int(answer == value)
    key = items[0][0]
    new = items[1][1]
    assert new != items[0][1]
    s.turn("/remember " + key + " = " + new)
    edited = generate_slot(s, key) == new
    s.forget(key)
    deleted = generate_slot(s, key) is None
    bank.put(s.owner, "slot", key, items[0][1])
    s.clear_cache()
    restored = torch.equal(
        initial, c.model(input_ids=ids, use_cache=False).logits[:, -1]
    )
    assert all(bank.get(s.owner, k) == v for k, v in items)
    bank.close()
    return dict(
        model=model_name,
        hidden=int(c.head.in_features),
        n=len(items),
        verbatim=ok,
        compile_median_ms=round(statistics.median(compile_ms), 2),
        generate_median_ms=round(statistics.median(read_ms), 2),
        median_factor_bytes=float(statistics.median(nbytes)),
        cached_factor_bytes=sum(nbytes),
        process_high_water_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        bitwise_restored=restored,
        edit_delete=edited and deleted,
    )


async def capture(rows):
    import qualia

    t = qualia.table(
        "turnlora-scale-v1",
        title="Transfert du registre SQLite entre SmolLM2 et Qwen2.5-1.5B",
    )
    r = await t.write(rows, row_ids=[x["model"] for x in rows])
    print(r["table_id"], (await t.read())["rows"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("large", type=Path)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    items = [
        (x["question_id"], x["answer"])
        for x in load_cases(a.root)
        if not x["question_id"].endswith("_abs")
    ][:8]
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "user.sqlite"
        rows = [trial(a.root / "smol", "SmolLM2-135M", db, items, True)]
        print(rows[0])
        gc.collect()
        rows.append(trial(a.large, "Qwen2.5-1.5B", db, items))
        print(rows[1])
    out = Path("audit/turnlora")
    out.mkdir(exist_ok=True, parents=True)
    (out / "scale.json").write_text(json.dumps(rows, indent=2) + "\n")
    if a.capture:
        asyncio.run(capture(rows))
