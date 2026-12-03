"""Shared test doubles. They keep tests offline; the application never uses them."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest


class HashingEmbedder:
    """Deterministic bag-of-words vectors, so tests need no model download."""

    def encode(self, texts):
        out = np.zeros((len(texts), 512), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class ScriptedLLM:
    """Returns queued replies and records the prompts it received."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def embedder():
    return HashingEmbedder()
