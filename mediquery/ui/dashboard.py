"""LLM evaluation dashboard. Shows only results measured on this machine."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from mediquery.config import EVAL_RESULTS_DIR, GOLD_DATASET_PATH, Settings
from mediquery.embeddings import Embedder
from mediquery.evaluation.dataset import load_gold
from mediquery.evaluation.runner import (
    EvalReport, build_eval_pipeline, load_report, run_evaluation,
)
from mediquery.llm import LLM, LLMError
from mediquery.ui.components import hero, stat_row

# key -> (label, kind)
METRICS = {
    "hit_rate_at_k": ("Hit rate @ k", "pct"),
    "mrr": ("Mean reciprocal rank", "num"),
    "median_retrieval_ms": ("Median retrieval", "ms"),
    "fact_recall": ("Expected-fact recall", "pct"),
    "citation_accuracy": ("Citation page accuracy", "pct"),
    "correct_abstention_rate": ("Correct abstention", "pct"),
    "false_abstention_rate": ("False abstention (lower is better)", "pct"),
    "claim_verification_rate": ("Claims passing checks", "pct"),
    "judge_faithfulness": ("LLM-judged faithfulness", "pct"),
    "median_latency_s": ("Median latency", "s"),
    "p95_latency_s": ("p95 latency", "s"),
    "errors": ("Failed calls", "int"),
}


def _format(value, kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value:.0%}"
    if kind == "num":
        return f"{value:.3f}"
    if kind == "ms":
        return f"{value:.0f} ms"
    if kind == "s":
        return f"{value:.2f} s"
    return str(value)


def _show(report: EvalReport) -> None:
    meta = report.metadata
    st.caption(
        f"Measured {meta['created_utc']} | mode: {meta['mode']} | questions: "
        f"{report.summary['questions']} | embeddings: {meta['embedding_model']} | "
        f"model: {meta['gemini_model'] or 'not used'} | top-k {meta['top_k']}"
    )
    if report.summary.get("errors"):
        st.warning(f"{report.summary['errors']} question(s) failed at the API and are excluded "
                   "from answer metrics.")
    stat_row([
        (label, _format(report.summary[key], kind))
        for key, (label, kind) in METRICS.items() if key in report.summary
    ])
    frame = pd.DataFrame(report.rows)
    st.markdown("**Top similarity score per question** (use this to tune the relevance threshold)")
    scores = frame.assign(
        group=frame["answerable"].map({True: "answerable", False: "unanswerable"})
    )
    st.bar_chart(scores, x="id", y="top_score", color="group")
    st.markdown("**Per-question results**")
    st.dataframe(frame, hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.download_button("Download JSON", report.to_json(), "evaluation.json", "application/json")
    right.download_button("Download CSV", frame.to_csv(index=False), "evaluation.csv", "text/csv")


def render(settings: Settings, embedder: Embedder, llm: LLM | None) -> None:
    hero("LLM evaluation", "Runs the gold question set against the synthetic documents, live.")
    st.caption("This uses its own index of the sample documents, so your uploads do not "
               "affect the scores. The set is small and hand-written: treat results as a "
               "regression check, not a general accuracy claim.")

    generate = st.toggle("Include answer generation (calls Gemini)", value=False,
                         disabled=llm is None)
    judge = st.checkbox("Add LLM faithfulness judge (extra calls)", disabled=not generate)
    delay = st.slider("Pause between questions (seconds)", 0, 20, 5, disabled=not generate)

    if st.button("Run evaluation", type="primary"):
        bar = st.progress(0.0, text="Evaluating...")
        try:
            pipeline = build_eval_pipeline(settings, embedder, llm if generate else None)
            report = run_evaluation(
                pipeline,
                load_gold(GOLD_DATASET_PATH),
                generate=generate,
                use_judge=judge and generate,
                delay_s=float(delay) if generate else 0.0,
                progress=lambda i, n: bar.progress(i / n, text=f"Question {i} of {n}"),
            )
            report.save(EVAL_RESULTS_DIR)
        except (LLMError, FileNotFoundError, ValueError) as exc:
            st.error(str(exc))
        bar.empty()

    saved = sorted(
        EVAL_RESULTS_DIR.glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not saved:
        st.info("No results yet. Run an evaluation to see measured numbers here.")
        return
    chosen = st.selectbox("Saved run", saved, format_func=lambda p: p.name)
    try:
        _show(load_report(chosen))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        st.error(f"Could not read {chosen.name}: {exc}")
