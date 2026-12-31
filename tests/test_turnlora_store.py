"""The secret filter blocks token formats by default, nothing broader, and can be disabled."""

import re

import pytest

from turnlora.store import Memory, parse

TOKENS = ["sk-" + "a1" * 12, "ghp_" + "a1" * 12, "gho_" + "a1" * 12, "hf_" + "a1" * 12]
ORDINARY = [
    "me@example.org",
    "4111111111111111",
    "the secret garden",
    "password reset on Monday",
    "bearer responsibilities",
]


@pytest.mark.parametrize("value", TOKENS + ["Bearer " + "a1" * 12])
def test_tokens_blocked_by_default_and_stored_when_disabled(value):
    m, text = Memory(episodes=True), "/remember note = " + value
    assert m.observe("a", text).action == "private"
    assert m.get("a", "note") is None and not m.episode("a", value)
    m = Memory(episodes=True, sensitive=None)
    assert m.observe("a", text).action == "write"
    assert m.get("a", "note") == value and m.episode("a", value)


@pytest.mark.parametrize("value", ORDINARY)
def test_ordinary_text_is_stored(value):
    m = Memory(episodes=True)
    assert m.observe("a", "/remember note = " + value).action == "write"
    assert m.get("a", "note") == value and m.episode("a", value)


def test_plain_keys_and_custom_pattern():
    m = Memory()
    assert m.observe("a", "/remember password = blue").action == "write"
    custom = re.compile("blue")
    assert parse("my colour is blue", custom).action == "private"
    assert not Memory(sensitive=custom).put("a", "slot", "colour", "blue")
