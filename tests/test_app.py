"""Headless smoke test of the Streamlit app (needs the full installation)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pymupdf")
pytest.importorskip("faiss")
pytest.importorskip("langchain_core")
pytest.importorskip("langchain_text_splitters")

from streamlit.testing.v1 import AppTest  # noqa: E402

import mediquery.embeddings  # noqa: E402
from tests.conftest import HashingEmbedder  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_every_page_renders(monkeypatch):
    monkeypatch.setattr(
        mediquery.embeddings, "SentenceTransformerEmbedder", lambda name: HashingEmbedder()
    )
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    for page in ["Documents", "Evaluation", "How it works", "Assistant"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
