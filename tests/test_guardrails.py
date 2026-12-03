import pytest

from mediquery.guardrails import (
    extract_numbers, looks_like_emergency, parse_answer, parse_json_object,
    quote_in_source, verify_claims,
)
from mediquery.models import Chunk, Claim, RetrievedChunk

SOURCE = "The default HbA1c target is below 7.0 percent.\nReview every 3 months."
RETRIEVED = [RetrievedChunk(Chunk("c1", "a.pdf", 1, SOURCE), 0.8)]


def claim(text, source="S1", quote="Review every 3 months"):
    return Claim(text, source, quote)


def test_supported_claim_passes():
    supported, rejected = verify_claims([claim("Reviews happen every 3 months.")], RETRIEVED)
    assert len(supported) == 1 and supported[0].supported and not rejected


@pytest.mark.parametrize(
    "bad, reason",
    [
        (claim("Review every 3 months.", source="S9"), "not retrieved"),
        (claim("Review every 3 months.", quote="Review every week please"), "verbatim"),
        (claim("Review every 6 months."), "Number"),
        (claim("Review every 3 months.", quote="every 3"), "verbatim"),  # quote too short
    ],
)
def test_unsupported_claims_are_rejected(bad, reason):
    supported, rejected = verify_claims([bad], RETRIEVED)
    assert not supported and reason in rejected[0].reason


def test_quote_matching_ignores_case_and_line_breaks():
    assert quote_in_source("7.0 PERCENT. review every", SOURCE)


def test_number_normalisation():
    assert extract_numbers("2,000 units, 7.0 percent [S1], HbA1c") == {"2000", "7"}


def test_parse_json_with_code_fence():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_answer():
    raw = '{"answerable": true, "claims": [{"text": "x", "source_id": "[s1]", "quote": "q"}]}'
    answerable, claims, missing = parse_answer(raw)
    assert answerable and claims[0].source_id == "S1" and missing == ""


@pytest.mark.parametrize("raw", ["not json", '{"claims": []}', '{"answerable": "yes"}'])
def test_parse_answer_rejects_bad_replies(raw):
    with pytest.raises(ValueError):
        parse_answer(raw)


def test_emergency_detection():
    assert looks_like_emergency("I am having chest pain right now")
    assert not looks_like_emergency("What does the policy say about stroke follow-up?")
