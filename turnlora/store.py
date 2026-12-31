"""Local, bounded, opt-in user memory. User identifiers must come from the host."""

import math
import re
import sqlite3
import unicodedata
from collections import Counter
from dataclasses import dataclass

STOP = set(
    "a an and are as at be by can could did do does for from had has have how i in is it me my of on or that the this to was were what when where which who with would you your le la les un une de du des au aux ma mon mes est je tu en ai quel quelle que pour sur dans et il moi".split()
)
# Default filter: actual key and token formats only. Pass sensitive=None to disable it,
# or another compiled pattern to replace it.
SENSITIVE = re.compile(
    r"\b(?:sk-|ghp_|gho_|hf_)[\w-]{8,}|\bbearer\s+(?=\S*\d)[\w.~+/=-]{8,}",
    re.I,
)


def clean(x):
    return " ".join(unicodedata.normalize("NFKC", x).casefold().split())


def canonical(x):
    key = clean(x.rstrip("? ."))
    return {"nom": "name", "prénom": "first name", "préférence": "preference"}.get(
        key, key
    )


def words(x):
    return set(re.findall(r"[^\W_]+", clean(x))) - STOP


@dataclass(frozen=True)
class Event:
    action: str
    key: str = ""
    value: str = ""


def parse(text, sensitive=SENSITIVE):
    """Recognize only anchored, single-field writes; questions never become slot assertions."""
    t = text.strip()
    if sensitive and sensitive.search(t):
        return Event("private")
    for action, pattern in [
        ("erase", r"/clear|oublie tout|forget everything"),
        ("delete", r"(?:/forget|forget|oublie) (.{1,60})"),
        ("read", r"(?:/get|rappelle-moi|recall) (.{1,60})"),
        (
            "read",
            r"(?:what is my|what.s my|quel est mon|quelle est ma|c.est quoi mon|c.est quoi ma) (.{1,60}?)\s*\??",
        ),
    ]:
        m = re.fullmatch(pattern, t, re.I)
        if m:
            return Event(action, canonical(m[1]) if m.lastindex else "")
    if "?" not in t and "\n" not in t:
        pref = re.fullmatch(r"(?:je préfère|i prefer) (.{1,120})", t, re.I)
        if pref and pref[1].strip(" ."):
            return Event("write", "preference", pref[1].strip().removesuffix("."))
        name = re.fullmatch(
            r"(?:je m['’]appelle|my name is|mon nom est) (.{1,80})", t, re.I
        )
        if name and name[1].strip(" ."):
            return Event("write", "name", name[1].strip().removesuffix("."))
        for pattern in (
            r"(?:/remember|remember|retiens|mémorise)\s*:?\s+([^:=]{1,60})\s*[:=]\s*(.{1,160})",
            r"(?:my|mon|ma) ([\wÀ-ÿ -]{1,48}?) (?:is|est|s['’]appelle) (.{1,120})",
        ):
            m = re.fullmatch(pattern, t, re.I)
            if m:
                k, v = m.groups()
                if canonical(k) and v.strip(" ."):
                    return Event(
                        "write",
                        canonical(k),
                        v.strip() if t.startswith("/") else v.strip().removesuffix("."),
                    )
    return Event("chat")


class Memory:
    """One local SQLite connection per application thread. No transcript by default."""

    def __init__(self, path=":memory:", *, episodes=False, capacity=128, sensitive=SENSITIVE):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.episodes, self.capacity = episodes, capacity
        self.sensitive = sensitive
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT, kind TEXT, k TEXT, v TEXT, UNIQUE(owner,kind,k))"
        )

    def close(self):
        self.db.close()

    def put(self, owner, kind, key, value):
        if not owner or kind not in ("slot", "episode") or not value:
            raise ValueError("invalid memory")
        if kind == "episode" and not self.episodes:
            return False
        if kind == "slot":
            key = canonical(key)
            if not key or len(key) > 60 or len(value) > 160:
                return False
        if self.sensitive and self.sensitive.search(key + " " + value):
            return False
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO notes(owner,kind,k,v) VALUES(?,?,?,?)",
                (owner, kind, key, value),
            )
            self.db.execute(
                "DELETE FROM notes WHERE id IN (SELECT id FROM notes WHERE owner=? AND kind=? ORDER BY id DESC LIMIT -1 OFFSET ?)",
                (owner, kind, self.capacity),
            )
        return True

    def observe(self, owner, text, *, role="user"):
        if not owner:
            raise ValueError("missing owner")
        if role != "user":
            return Event("ignored")
        event = parse(text, self.sensitive)
        if event.action == "write":
            if not self.put(owner, "slot", event.key, event.value):
                return Event("private")
        elif event.action in ("delete", "erase"):
            with self.db:
                if event.action == "erase":
                    self.db.execute("DELETE FROM notes WHERE owner=?", (owner,))
                else:
                    self.db.execute(
                        "DELETE FROM notes WHERE owner=? AND k=?", (owner, event.key)
                    )
        elif event.action == "chat" and self.episodes and text.strip():
            self.episode(owner, text)
        return event

    def episode(self, owner, text):
        if not self.episodes or not text.strip():
            return False
        if self.sensitive and self.sensitive.search(text):
            return False
        import uuid

        return self.put(owner, "episode", uuid.uuid4().hex, text.strip()[:1600])

    def record(self, owner, key):
        return self.db.execute(
            "SELECT id,v FROM notes WHERE owner=? AND kind='slot' AND k=?",
            (owner, canonical(key)),
        ).fetchone()

    def get(self, owner, key):
        row = self.record(owner, key)
        return row[1] if row else None

    def list_keys(self, owner):
        return [
            row[0]
            for row in self.db.execute(
                "SELECT k FROM notes WHERE owner=? ORDER BY id DESC", (owner,)
            )
        ]

    def remove(self, owner, key):
        with self.db:
            self.db.execute(
                "DELETE FROM notes WHERE owner=? AND k=?", (owner, canonical(key))
            )

    def retrieve(self, owner, query, k=1):
        if not owner or k < 1:
            return []
        rows = self.db.execute(
            "SELECT id,kind,k,v FROM notes WHERE owner=? ORDER BY id DESC", (owner,)
        ).fetchall()
        docs = [
            ((key + ": " if kind == "slot" else "") + v)
            for _, kind, key, v in rows
            if self.episodes or kind == "slot"
        ]
        sets = [words(d) for d in docs]
        freq = Counter(w for d in sets for w in d)
        q = words(query)
        ranked = []
        for d, ws in zip(docs, sets):
            if not (q & ws):
                continue
            score = sum(math.log((len(docs) + 1) / (freq[w] + 0.5)) for w in q & ws) / (
                1 + len(ws) / 50
            )
            ranked.append((score, d))
        return [d for _, d in sorted(ranked, key=lambda pair: -pair[0])[:k]]
