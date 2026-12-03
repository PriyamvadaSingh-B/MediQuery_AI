"""Verify the installation. Run: python -m scripts.check_setup [--online]"""
from __future__ import annotations

import argparse
import importlib
import sys

MODULES = ["dotenv", "numpy", "pandas", "pymupdf", "faiss", "langchain_core",
           "langchain_text_splitters", "langchain_google_genai", "sentence_transformers",
           "streamlit"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true",
                        help="load the embedding model and send one small Gemini request")
    args = parser.parse_args()
    ok = True

    version_ok = (3, 11) <= sys.version_info[:2] <= (3, 13)
    print(f"{'OK  ' if version_ok else 'WARN'} Python {sys.version.split()[0]} (3.11-3.13 advised)")
    for name in MODULES:
        try:
            module = importlib.import_module(name)
            print(f"OK   {name} {getattr(module, '__version__', '')}")
        except Exception as exc:
            ok = False
            print(f"FAIL {name}: {exc}")
    if not ok:
        print("\nRun: pip install -r requirements.txt")
        return 1

    from mediquery.config import load_settings

    settings = load_settings()
    print(("OK   " if settings.has_api_key else "WARN ") + "Gemini API key "
          + ("found" if settings.has_api_key else "missing (add it to .env)"))

    if args.online:
        from mediquery.embeddings import SentenceTransformerEmbedder
        from mediquery.llm import GeminiLLM, LLMError

        shape = SentenceTransformerEmbedder(settings.embedding_model).encode(["test"]).shape
        print(f"OK   embedding model loaded, vector shape {shape}")
        try:
            llm = GeminiLLM(settings.google_api_key, settings.gemini_model)
            reply = llm.generate([("human", "Reply with the single word: ready")])
            print(f"OK   {settings.gemini_model} replied: {reply[:40]}")
        except LLMError as exc:
            print(f"FAIL {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
