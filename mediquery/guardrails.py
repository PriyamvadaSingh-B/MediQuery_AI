"""Deterministic hallucination mitigation. No model calls happen in this module.

A claim is shown only if (1) it names a source that was actually retrieved, (2) its
quote appears verbatim in that source and (3) every number in the claim appears in
that source. These checks catch invented citations, quotes and figures. They cannot
prove that a genuine quote logically entails the claim.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import replace

from mediquery.models import Claim, RetrievedChunk

MIN_QUOTE_CHARS = 12

_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
_SOURCE_TAG = re.compile(r"\[?\bS\d+\b\]?")
_EMERGENCY = re.compile(
    r"\b(i am|i'm|i have|i've|my|he is|she is|someone is)\b.{0,60}"
    r"\b(chest pain|can't breathe|cannot breathe|overdose|overdosed|unconscious|"
    r"severe bleeding|stroke|anaphylaxis|not breathing|suicid\w*)",
    re.IGNORECASE,
)


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    replacements: dict[str, str | int | None] = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00ad": None,
        "\u2039": "<", "\u203a": ">",
    }
    text = text.translate(str.maketrans(replacements))
    return re.sub(r"\s+", " ", text).strip().lower()


def extract_numbers(text: str) -> set[str]:
    cleaned = _SOURCE_TAG.sub(" ", unicodedata.normalize("NFKC", text))
    numbers = set()
    for match in _NUMBER.findall(cleaned):
        value = match.replace(",", "")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        numbers.add(value)
    return numbers


def quote_in_source(quote: str, source: str) -> bool:
    needle = normalise(quote).strip(" .\"'")
    return len(needle) >= MIN_QUOTE_CHARS and needle in normalise(source)


def parse_json_object(raw: str) -> dict:
    """Extract the first JSON object from a model reply, tolerating code fences."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            value, _ = decoder.raw_decode(raw, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("No JSON object found in the model response.")


def parse_answer(raw: str) -> tuple[bool, list[Claim], str]:
    data = parse_json_object(raw)
    if not isinstance(data.get("answerable"), bool):
        raise ValueError("The 'answerable' field is missing or not a boolean.")
    items = data.get("claims") or []
    if not isinstance(items, list):
        raise ValueError("The 'claims' field is not a list.")
    claims = [
        Claim(
            text=str(item.get("text", "")).strip(),
            source_id=str(item.get("source_id", "")).strip().strip("[]").upper(),
            quote=str(item.get("quote", "")).strip(),
        )
        for item in items
        if isinstance(item, dict) and str(item.get("text", "")).strip()
    ]
    return data["answerable"], claims, str(data.get("missing") or "").strip()


def verify_claims(
    claims: list[Claim], retrieved: list[RetrievedChunk]
) -> tuple[list[Claim], list[Claim]]:
    """Split claims into (supported, rejected)."""
    sources = {f"S{i}": item.chunk.text for i, item in enumerate(retrieved, start=1)}
    supported: list[Claim] = []
    rejected: list[Claim] = []
    for claim in claims:
        source = sources.get(claim.source_id)
        if source is None:
            rejected.append(replace(claim, reason="Cites a source that was not retrieved."))
            continue
        if not quote_in_source(claim.quote, source):
            rejected.append(replace(claim, reason="Quote not found verbatim in the cited source."))
            continue
        unknown = extract_numbers(claim.text) - extract_numbers(source)
        if unknown:
            rejected.append(
                replace(claim, reason=f"Number(s) not in the source: {', '.join(sorted(unknown))}.")
            )
            continue
        supported.append(replace(claim, supported=True))
    return supported, rejected


def looks_like_emergency(question: str) -> bool:
    return bool(_EMERGENCY.search(question))
