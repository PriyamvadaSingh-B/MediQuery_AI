import json

import pytest

from mediquery.config import (
    GOLD_DATASET_PATH, SAMPLE_DOCS_DIR, SAMPLE_QUESTIONS_PATH, Settings, load_settings,
)
from mediquery.evaluation.dataset import load_gold
from mediquery.history import ConversationHistory
from mediquery.ingestion import IngestionError, clean_text, extract_pages
from mediquery.models import Answer, Citation


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(chunk_size=500, chunk_overlap=500)
    with pytest.raises(ValueError):
        Settings(top_k=0)


def test_placeholder_key_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_API_KEY", "your_gemini_api_key_here")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert not load_settings(tmp_path / "missing.env").has_api_key


def test_history_is_bounded_and_exportable():
    history = ConversationHistory()
    assert history.as_prompt() == "(none)"
    for n in range(3):
        history.add(Answer(f"q{n}", f"a{n}", "answered",
                           citations=[Citation("S1", "d.pdf", 2, "quoted text", 0.5)]))
    prompt = history.as_prompt(2)
    assert "q0" not in prompt and "q2" in prompt
    assert "d.pdf, page 2" in history.to_markdown()


def test_gold_dataset_references_existing_documents():
    gold = load_gold(GOLD_DATASET_PATH)
    assert any(not item.answerable for item in gold)
    for item in gold:
        if item.answerable:
            assert (SAMPLE_DOCS_DIR / item.document).is_file()
    assert json.loads(SAMPLE_QUESTIONS_PATH.read_text(encoding="utf-8"))


def test_clean_text_rejoins_hyphenation():
    assert clean_text("medica-\ntion   list\n\n\n\nend") == "medication list\n\nend"


@pytest.mark.parametrize("data", [b"", b"hello, not a pdf"])
def test_invalid_uploads_are_rejected(data):
    with pytest.raises(IngestionError):
        extract_pages(data, "bad.pdf")


def test_size_limit():
    with pytest.raises(IngestionError, match="limit"):
        extract_pages(b"%PDF-" + b"0" * (2 * 1024 * 1024), "big.pdf", max_file_mb=1)
