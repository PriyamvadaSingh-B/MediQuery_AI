"""Pure metric functions. Each returns None when there is nothing to measure."""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from mediquery.guardrails import normalise
from mediquery.models import RetrievedChunk


def first_relevant_rank(
    retrieved: Sequence[RetrievedChunk], document: str, page: int
) -> int | None:
    for rank, item in enumerate(retrieved, start=1):
        if item.chunk.document == document and item.chunk.page == page:
            return rank
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / rank


def contains_fact(text: str, phrase: str) -> bool:
    """Whole-token match, so that '5 mg' does not match inside '15 mg'."""
    pattern = r"(?<![\w.])" + re.escape(normalise(phrase))
    if phrase[-1].isdigit():
        pattern += r"(?![\w]|\.\d)"
    return re.search(pattern, normalise(text)) is not None


def facts_matched(text: str, groups: Sequence[Sequence[str]]) -> float | None:
    if not groups:
        return None
    hits = sum(any(contains_fact(text, option) for option in group) for group in groups)
    return hits / len(groups)


def mean(values: Iterable[float | bool | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return sum(present) / len(present) if present else None


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(-(-fraction * len(ordered) // 1)) - 1))
    return ordered[index]
