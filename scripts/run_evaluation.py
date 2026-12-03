"""Command-line evaluation.

  python -m scripts.run_evaluation                 # retrieval only, no API key needed
  python -m scripts.run_evaluation --full --judge  # also calls Gemini
"""
from __future__ import annotations

import argparse
import sys

from mediquery.config import EVAL_RESULTS_DIR, GOLD_DATASET_PATH, load_settings
from mediquery.embeddings import SentenceTransformerEmbedder
from mediquery.evaluation.dataset import load_gold
from mediquery.evaluation.runner import build_eval_pipeline, run_evaluation
from mediquery.llm import GeminiLLM, LLMError


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MediQuery AI on the gold question set.")
    parser.add_argument("--full", action="store_true", help="also generate answers with Gemini")
    parser.add_argument("--judge", action="store_true", help="add an LLM faithfulness judge")
    parser.add_argument("--delay", type=float, default=5.0,
                        help="seconds between questions in --full mode (rate limits)")
    args = parser.parse_args()

    settings = load_settings()
    try:
        llm = GeminiLLM(settings.google_api_key, settings.gemini_model) if args.full else None
    except LLMError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    pipeline = build_eval_pipeline(settings, SentenceTransformerEmbedder(settings.embedding_model), llm)
    report = run_evaluation(
        pipeline,
        load_gold(GOLD_DATASET_PATH),
        generate=args.full,
        use_judge=args.judge,
        delay_s=args.delay if args.full else 0.0,
        progress=lambda i, n: print(f"  {i}/{n}", end="\r", flush=True),
    )
    print()
    for name, value in report.summary.items():
        shown = "n/a" if value is None else (f"{value:.3f}" if isinstance(value, float) else value)
        print(f"{name:28s} {shown}")
    print(f"\nSaved: {report.save(EVAL_RESULTS_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
