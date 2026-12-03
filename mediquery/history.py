"""Conversation memory and transcript export."""
from __future__ import annotations

from dataclasses import dataclass, field

from mediquery.models import Answer


@dataclass
class ConversationHistory:
    turns: list[Answer] = field(default_factory=list)

    def add(self, answer: Answer) -> None:
        self.turns.append(answer)

    def clear(self) -> None:
        self.turns.clear()

    def as_prompt(self, max_turns: int = 4) -> str:
        """Compact text of the most recent turns, for follow-up resolution."""
        if max_turns <= 0 or not self.turns:
            return "(none)"
        lines = []
        for turn in self.turns[-max_turns:]:
            lines.append(f"User: {turn.question}")
            lines.append(f"Assistant: {turn.text[:600]}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        out = ["# MediQuery AI conversation", "", "_Informational only. Not medical advice._", ""]
        for turn in self.turns:
            out += [f"## {turn.question}", "", turn.text, ""]
            if turn.citations:
                out.append("**Sources**")
                out += [
                    f"- [{c.source_id}] {c.document}, page {c.page}: \"{c.quote}\""
                    for c in turn.citations
                ]
                out.append("")
        return "\n".join(out)
