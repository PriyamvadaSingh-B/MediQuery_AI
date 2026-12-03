"""Application settings, loaded from environment variables and an optional .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = ROOT_DIR / "data" / "sample_docs"
SAMPLE_QUESTIONS_PATH = ROOT_DIR / "data" / "sample_questions.json"
GOLD_DATASET_PATH = ROOT_DIR / "data" / "eval" / "gold_questions.json"
EVAL_RESULTS_DIR = ROOT_DIR / "eval_results"

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Settings:
    google_api_key: str = ""
    gemini_model: str = DEFAULT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    # all-MiniLM-L6-v2 truncates input at 256 word pieces, so keep chunks short
    # enough that the whole chunk is represented in its embedding.
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5
    min_similarity: float = 0.25
    max_history_turns: int = 4
    max_file_mb: int = 20
    max_pages_per_file: int = 500

    def __post_init__(self) -> None:
        if self.chunk_size < 100:
            raise ValueError("CHUNK_SIZE must be at least 100 characters.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1.")
        if not -1.0 <= self.min_similarity <= 1.0:
            raise ValueError("MIN_SIMILARITY must be between -1 and 1.")

    @property
    def has_api_key(self) -> bool:
        return bool(self.google_api_key)


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def load_settings(env_file: Path | None = None) -> Settings:
    """Read settings. Real environment variables take priority over the .env file."""
    load_dotenv(env_file or ROOT_DIR / ".env", override=False)
    key = _env("GOOGLE_API_KEY", _env("GEMINI_API_KEY", ""))
    if key.lower().startswith("your"):  # the untouched .env.example value
        key = ""
    return Settings(
        google_api_key=key,
        gemini_model=_env("GEMINI_MODEL", DEFAULT_MODEL),
        embedding_model=_env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        chunk_size=int(_env("CHUNK_SIZE", "800")),
        chunk_overlap=int(_env("CHUNK_OVERLAP", "150")),
        top_k=int(_env("TOP_K", "5")),
        min_similarity=float(_env("MIN_SIMILARITY", "0.25")),
    )
