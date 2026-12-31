"""Host-facing interface: a single model-scoped connector, a distinct session per user."""

import time
import re
from collections import OrderedDict
from .engine import Reply
from .store import parse, canonical


class Session:
    """Serial, single-owner session. Never pass owner IDs from untrusted message content."""

    def __init__(
        self, connector, owner, *, cache_size=32, free_mode="auto", eager=True
    ):
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner required")
        if cache_size < 1 or free_mode not in (
            "auto",
            "base",
            "text",
            "lora",
            "quote",
            "direct",
        ):
            raise ValueError("invalid settings")
        self.c = connector
        self.owner = owner
        self.cache_size = cache_size
        self.free_mode = free_mode
        self.eager = eager
        self._patches = OrderedDict()

    def _compile(self, key, record):
        rev, value = record
        if key in self._patches and self._patches[key][0] == rev:
            self._patches.move_to_end(key)
            return self._patches[key][1:], 0.0
        self._patches.pop(key, None)
        start = time.perf_counter()
        try:
            ids, patch = self.c.compile_slot(key, value)
        except ValueError:
            return None, 1000 * (time.perf_counter() - start)
        self._patches[key] = (rev, ids, patch)
        if len(self._patches) > self.cache_size:
            self._patches.popitem(last=False)
        return (ids, patch), 1000 * (time.perf_counter() - start)

    def clear_cache(self):
        self._patches.clear()

    def forget(self, key=None):
        if key is None:
            self.c.memory.observe(self.owner, "/clear")
            self.clear_cache()
        else:
            self.c.memory.remove(self.owner, key)
            self._patches.pop(canonical(key), None)

    def _read(self, key, record):
        pair, dt = self._compile(key, record)
        if pair is None:
            return Reply(record[1], "literal-fallback", compile_ms=dt)
        ids, patch = pair
        reply = self.c.decode(ids, self.c.max_literal, patch=patch, mode="literal-lora")
        reply.compile_ms = dt
        if reply.text != record[1]:
            return Reply(record[1], "literal-fallback", compile_ms=dt)
        return reply

    def turn(self, text, *, limit=48):
        """One entry point for user messages only. Never dispatch from model/tool output."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty message")
        if len(text) > 4096:
            raise ValueError("message too long")
        event = parse(text, self.c.memory.sensitive)
        bank = self.c.memory
        if text.strip().lower() == "/keys":
            return Reply("\n".join(bank.list_keys(self.owner)), "keys")
        if event.action == "erase":
            self.forget()
            return Reply("Cleared.", "erase")
        if event.action == "delete":
            self.forget(event.key)
            return Reply("Removed.", "delete")
        if event.action == "write":
            result = bank.observe(self.owner, text)
            if result.action != "write":
                return Reply("Not stored.", "private")
            self._patches.pop(event.key, None)
            if not self.eager:
                return Reply("Saved.", "write-lazy")
            pair, dt = self._compile(event.key, bank.record(self.owner, event.key))
            if pair is None:
                return Reply("Saved as text.", "write-text", compile_ms=dt)
            return Reply("Saved.", "write-lora", pair[1].A.shape[0], pair[1].nbytes, dt)
        if event.action == "read":
            record = bank.record(self.owner, event.key)
            if record:
                return self._read(event.key, record)
            self._patches.pop(event.key, None)
            if text.strip().lower().startswith(("/get ", "recall ", "rappelle-moi ")):
                return Reply("Unknown.", "absent")
        if event.action == "private":
            return Reply("Not stored.", "private")
        if text.strip().startswith("/"):
            return Reply("Invalid command.", "invalid")
        personal = event.action == "read" or bool(
            re.search(
                r"\b(my|mine|mon|ma|mes|remember|souviens|rappelle|préférences?|did i|ai-je|avais-je)\b",
                text,
                re.I,
            )
        )
        question = text.rstrip().endswith("?") or event.action == "read"
        if question and (
            self.free_mode in ("quote", "direct")
            or (self.free_mode == "auto" and personal)
        ):
            if self.free_mode == "auto" and (
                not bank.episodes or event.action == "read"
            ):
                return Reply("No reliable note.", "abstain")
            from .quote import quote, _span

            if self.free_mode in ("auto", "direct"):
                notes = bank.retrieve(self.owner, text)
                span = _span(self.c.tok, text, notes[0]) if notes else None
                if span:
                    return Reply(span, "unverified-extract")
            else:
                ans = quote(self.c, self.owner, text)
                if ans.mode != "abstain":
                    return ans
            return Reply("No reliable note.", "abstain")
        if self.free_mode in ("auto", "quote", "direct"):
            ids = self.c.tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(self.c.device)
            ans = self.c.decode(ids, limit)
            if not question and bank.episodes:
                bank.episode(self.owner, text)
            return ans
        return self.c.turn(self.owner, text, limit=limit, mode=self.free_mode)
