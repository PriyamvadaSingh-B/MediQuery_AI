"""Load and validate the gold question set."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GoldItem:
    id: str
    question: str
    answerable: bool
    document: str = ""
    page: int = 0
    # Every group must be matched; any alternative within a group counts.
    expected_facts: tuple[tuple[str, ...], ...] = ()


def load_gold(path: Path) -> list[GoldItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for raw in data["questions"]:
        item = GoldItem(
            id=raw["id"],
            question=raw["question"],
            answerable=bool(raw["answerable"]),
            document=raw.get("document", ""),
            page=int(raw.get("page", 0)),
            expected_facts=tuple(tuple(group) for group in raw.get("expected_facts", [])),
        )
        if item.answerable and not (item.document and item.page >= 1 and item.expected_facts):
            raise ValueError(f"{item.id}: answerable items need document, page and expected_facts.")
        items.append(item)
    if len({item.id for item in items}) != len(items):
        raise ValueError("Gold question ids must be unique.")
    return items
