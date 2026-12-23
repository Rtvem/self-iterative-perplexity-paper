"""Compile a query-specific extract from one retrieved note, never a gold label."""

import re
import time

import torch

from .engine import Reply, literal
from .store import words


_WORD = re.compile(r"[^\W_]+(?:['’.-][^\W_]+)*")
_GENERIC = set(
    "s t m ve re d ll just really about some any more tell remember know remind many much number name kind type please there here also been like want need help".split()
)


def _terms(text):
    return words(text) - _GENERIC


def _span(tok, question, note):
    """Rank novel words near question terms, then center a whole-word window."""
    query = _terms(question)
    tokens = list(_WORD.finditer(note))
    terms = [_terms(m[0]) for m in tokens]
    anchors = [i for i, ws in enumerate(terms) if ws & query]
    if not anchors:
        return None
    numeric = re.search(
        r"\b(how (many|much|long|old|often)|when|number|date|price|cost|year)\b",
        question,
        re.I,
    )
    candidates = []
    for i, match in enumerate(tokens):
        if not terms[i] - query:
            continue
        near = {}
        for j in anchors:
            distance = abs(j - i)
            if distance <= 10:
                for w in terms[j] & query:
                    near[w] = max(near.get(w, 0), 1 / (1 + distance / 4))
        if not near:
            continue
        word = match[0]
        number = any(ch.isdigit() for ch in word)
        proper = i > 0 and word[0].isupper()
        marked = note[max(0, match.start() - 1) : match.start()] in ('"', "“", "'")
        if len(near) < 2 and not (number or proper or marked or len(query) == 1):
            continue
        boost = 1 + 0.8 * proper + 0.7 * marked + (2 if numeric else 0.45) * number
        candidates.append((sum(near[w] for w in sorted(near)) * boost, -i))
    if not candidates:
        return None
    pivot = -max(candidates)[1]
    left = right = pivot

    # Grow by whole words. Keep punctuation inside the extract, including units.
    def extract(a, b):
        return note[tokens[a].start() : tokens[b].end()]

    def fits(a, b):
        return len(tok.encode(extract(a, b), add_special_tokens=False)) <= 12

    if not fits(left, right):
        return None
    while True:
        options = []
        if left > 0 and fits(left - 1, right):
            options.append((pivot - left, left - 1, right))
        if right + 1 < len(tokens) and fits(left, right + 1):
            options.append((right - pivot, left, right + 1))
        if not options:
            return extract(left, right)
        _, left, right = min(options)


@torch.inference_mode()
def quote(c, owner, question):
    notes = c.memory.retrieve(owner, question, k=1)
    span = _span(c.tok, question, notes[0]) if notes else None
    if not span:
        return Reply("", "abstain")
    start = time.perf_counter()
    ids = c.prompt(question)
    toks = c.tok.encode(span, add_special_tokens=False)
    if not 1 <= len(toks) <= 12 or set(toks) & (set(c.tok.all_special_ids) | c.stops):
        return Reply("", "abstain")
    target = torch.tensor(toks + [c.tok.eos_token_id], device=c.device)
    inputs = torch.cat([ids, target[None, :-1]], dim=1)
    states = c._body(inputs, use_cache=False).last_hidden_state[0, ids.size(1) - 1 :]
    try:
        patch = literal(c.head, states, target)
    except ValueError:
        return Reply("", "abstain")
    elapsed = (time.perf_counter() - start) * 1000
    reply = c.decode(ids, len(toks) + 1, patch=patch, mode="quote-lora")
    if reply.text != span:
        return Reply("", "abstain", compile_ms=elapsed)
    reply.compile_ms = elapsed
    return reply
