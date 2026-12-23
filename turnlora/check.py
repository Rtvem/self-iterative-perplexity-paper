"""End-to-end model integration checks. No gold from the free-recall task is used here."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
import torch
from .benchmark import connector, load_cases
from .engine import Memory, transfer
from .native import generate_slot
from .session import Session
from .store import parse


def state(c, ids):
    return c.model(input_ids=ids, use_cache=False).logits[0, -1].detach().clone()


@torch.inference_mode()
def verify(root, db, key, words):
    c = connector(root, key)
    c.memory.close()
    c.memory = Memory(db)
    a, b = Session(c, "a"), Session(c, "b")
    owner = "a"
    facts = c.memory
    assert parse("Quel est mon nom ?").key == "name"
    assert parse("Ma ville est Lyon.").key == "ville"
    assert parse("Je préfère le français.").key == "preference"
    assert parse("My degree is a question?").action == "chat"
    assert facts.observe(owner, "/clear", role="assistant").action == "ignored"
    assert facts.observe(owner, "/remember password = do not store").action == "private"
    assert not facts.get(owner, "password")
    ids = c.prompt("Stored value of degree?")
    initial = state(c, ids)
    original = c.head
    assert torch.equal(
        initial, c.head(c._body(ids, use_cache=False).last_hidden_state)[0, -1].float()
    )
    if key == "smol":
        write = a.turn("My degree is " + words[0] + ".")
        assert write.mode == "write-lora"
    else:
        assert not a._patches and facts.get(owner, "degree") == words[0]
    assert b.turn("/get degree").mode == "absent"
    assert generate_slot(a, "degree") == words[0]
    reply = a.turn("What is my degree?")
    assert (
        reply.text == words[0]
        and reply.mode == "literal-lora"
        and reply.compile_ms == 0
    )
    _, anchor, patch = a._patches["degree"]
    assert torch.equal(anchor, ids) and patch.A.shape[0] == 2
    h = c._body(ids, use_cache=False).last_hidden_state[:, -1]
    teacher = c._body(
        c.prompt("Stored value of degree?", words[0]), use_cache=False
    ).last_hidden_state[:, -1]
    rank1 = transfer(h, teacher)
    errors = []
    for adapter in (rank1, patch):
        B, A = adapter.factors(c.head)
        explicit = c.head(h).float() + ((h.float() @ A.T) @ B.T)
        actual = adapter.project(c.head, h)
        torch.testing.assert_close(actual, explicit, atol=2e-4, rtol=1e-4)
        errors.append(float((actual - explicit).abs().max()))
    torch.testing.assert_close(
        rank1.project(c.head, h), c.head(teacher).float(), atol=2e-4, rtol=1e-4
    )
    # A second handle changes the record and invalidates the local cache by revision.
    other = Memory(db)
    other.observe(owner, "/remember degree = " + words[1])
    other.close()
    assert generate_slot(a, "degree") == words[1]
    assert b.turn("/remember degree = " + words[0]).mode == "write-lora"
    assert generate_slot(b, "degree") == words[0]
    assert generate_slot(a, "degree") == words[1]
    a.turn("/forget degree")
    assert a.turn("/get degree").mode == "absent" and not a._patches
    b.turn("/clear")
    assert facts.list_keys("b") == [] and not b._patches
    assert c.model.get_output_embeddings() is original and torch.equal(
        initial, state(c, ids)
    )
    assert not any(p.grad is not None for p in c.model.parameters())
    if key == "smol":
        facts.observe(owner, "/remember degree = " + words[0])
    facts.close()
    return dict(
        model=key,
        hidden=int(h.size(-1)),
        native_generate=True,
        restored_bitwise=True,
        edited=True,
        owner_isolated=True,
        deleted=True,
        rank1_abs_error=errors[0],
        rank2_abs_error=errors[1],
        patch_bytes=patch.nbytes,
        cache_hit_compile_ms=reply.compile_ms,
    )


async def record(rows):
    import qualia

    t = qualia.table(
        "turnlora-native-check-v1",
        title="Contrôles de la projection et du rappel natif sur deux décodeurs",
    )
    receipt = await t.write(rows, row_ids=[x["model"] for x in rows])
    print(receipt["table_id"], (await t.read())["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--capture", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    words = [x["answer"] for x in load_cases(a.directory)[:2]]
    with tempfile.TemporaryDirectory() as d:
        rows = []
        for name in ("smol", "qwen"):
            row = verify(a.directory, Path(d) / "local.sqlite", name, words)
            print(row, flush=True)
            rows.append(row)
    dest = Path("audit/turnlora")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "integration.json").write_text(json.dumps(rows, indent=2) + "\n")
    if a.capture:
        asyncio.run(record(rows))
