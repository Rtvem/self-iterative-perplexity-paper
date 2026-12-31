"""Local single-user chat. Start with python -m turnlora --model PATH."""

import argparse
import os
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from . import Memory, Connector, Session


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Local model directory")
    p.add_argument(
        "--db", type=Path, help="Optional plaintext SQLite file; default: RAM"
    )
    p.add_argument(
        "--episodes",
        action="store_true",
        help="Also save recent unstructured user statements",
    )
    p.add_argument(
        "--free-mode",
        choices=["auto", "quote", "direct", "text", "lora", "base"],
        default="auto",
    )
    p.add_argument(
        "--lazy",
        action="store_true",
        help="Compile structured values at first recall instead of write",
    )
    p.add_argument(
        "--no-secret-filter",
        action="store_true",
        help="Also store text that looks like an API key or access token",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=48)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.db:
        os.umask(0o077)
        if args.db.is_symlink() or (
            args.db.exists() and args.db.stat().st_mode & 0o077
        ):
            p.error("use a private file (mode 600), not a symlink")
    m = Memory(str(args.db) if args.db else ":memory:", episodes=args.episodes)
    if args.no_secret_filter:
        m.sensitive = None
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32
    )
    session = Session(
        Connector(model, tok, m), "local", eager=not args.lazy, free_mode=args.free_mode
    )
    print(
        "Local only. /remember key = value | /get key | /keys | /forget key | /clear | /quit",
        file=sys.stderr,
    )
    try:
        for line in sys.stdin:
            text = line.strip()
            if text == "/quit":
                break
            if not text:
                continue
            reply = session.turn(text, limit=args.limit)
            print(
                f"[{reply.mode} rank={reply.rank} {reply.bytes}B {reply.compile_ms:.1f}ms compile] {reply.text}",
                flush=True,
            )
    finally:
        session.clear_cache()
        m.close()


if __name__ == "__main__":
    main()
