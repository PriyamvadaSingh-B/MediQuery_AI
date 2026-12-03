"""Run the gold set against a live pipeline and record what actually happened."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from mediquery.config import SAMPLE_DOCS_DIR, Settings
from mediquery.embeddings import Embedder
from mediquery.evaluation import metrics
from mediquery.evaluation.dataset import GoldItem
from mediquery.guardrails import parse_json_object
from mediquery.llm import LLM, LLMError
from mediquery.models import Answer
from mediquery.pipeline import RAGPipeline
from mediquery.prompts import JUDGE_PROMPT, PROMPT_VERSION, format_context


@dataclass
class EvalReport:
    metadata: dict
    summary: dict
    rows: list[dict]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = directory / f"eval_{self.metadata['mode']}_{stamp}.json"
        path.write_text(self.to_json(), encoding="utf-8")
        return path


def load_report(path: Path) -> EvalReport:
    return EvalReport(**json.loads(path.read_text(encoding="utf-8")))


def build_eval_pipeline(
    settings: Settings, embedder: Embedder, llm: LLM | None, docs_dir: Path = SAMPLE_DOCS_DIR
) -> RAGPipeline:
    """A fresh index of the sample documents only, isolated from user uploads."""
    pipeline = RAGPipeline(settings, embedder, llm)
    files = sorted(docs_dir.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"No sample PDFs found in {docs_dir}.")
    for path in files:
        pipeline.add_pdf(path.read_bytes(), path.name)
    return pipeline


def judge_faithfulness(llm: LLM, answer: Answer) -> float | None:
    """Share of displayed claims that a second model call finds entailed by the context."""
    if not answer.claims:
        return None
    claims = "\n".join(f"{i}. {c.text}" for i, c in enumerate(answer.claims, start=1))
    raw = llm.generate(
        JUDGE_PROMPT.format_messages(context=format_context(answer.retrieved), claims=claims)
    )
    verdicts = parse_json_object(raw).get("verdicts")
    if not isinstance(verdicts, list) or len(verdicts) != len(answer.claims):
        return None
    if not all(isinstance(v, bool) for v in verdicts):
        return None
    return sum(verdicts) / len(verdicts)


def _retrieval_row(pipeline: RAGPipeline, item: GoldItem) -> dict:
    started = time.perf_counter()
    retrieved = pipeline.retrieve(item.question)
    elapsed = time.perf_counter() - started
    rank = (
        metrics.first_relevant_rank(retrieved, item.document, item.page)
        if item.answerable else None
    )
    return {
        "id": item.id,
        "question": item.question,
        "answerable": item.answerable,
        "retrieval_hit": (rank is not None) if item.answerable else None,
        "reciprocal_rank": metrics.reciprocal_rank(rank) if item.answerable else None,
        "top_score": round(retrieved[0].score, 4) if retrieved else None,
        "retrieval_ms": round(elapsed * 1000, 2),
    }


def _generation_fields(
    pipeline: RAGPipeline, item: GoldItem, use_judge: bool
) -> dict:
    answer = pipeline.ask(item.question)  # no history: each question is independent
    total_claims = len(answer.claims) + len(answer.rejected_claims)
    cited_gold = any(
        c.document == item.document and c.page == item.page for c in answer.citations
    )
    row = {
        "status": answer.status,
        "answer": answer.text,
        "abstention_correct": answer.abstained == (not item.answerable),
        "fact_recall": None,
        "citation_correct": None,
        "claims_verified": (len(answer.claims) / total_claims) if total_claims else None,
        "judge_faithfulness": None,
        "latency_s": round(answer.latency_s, 3),
        "error": "",
    }
    if item.answerable:
        # An abstention on an answerable question scores zero rather than being skipped.
        row["fact_recall"] = (
            0.0 if answer.abstained else metrics.facts_matched(answer.text, item.expected_facts)
        )
        row["citation_correct"] = cited_gold
    if use_judge and not answer.abstained and pipeline.llm is not None:
        try:
            row["judge_faithfulness"] = judge_faithfulness(pipeline.llm, answer)
        except (LLMError, ValueError) as exc:
            row["error"] = f"judge: {exc}"
    return row


def summarise(rows: list[dict], mode: str) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {
        "questions": len(rows),
        "hit_rate_at_k": metrics.mean(r["retrieval_hit"] for r in answerable),
        "mrr": metrics.mean(r["reciprocal_rank"] for r in answerable),
        "median_retrieval_ms": metrics.percentile([r["retrieval_ms"] for r in rows], 0.5),
    }
    if mode == "full":
        done = [r for r in rows if r.get("status")]
        latencies = [r["latency_s"] for r in done]
        summary.update(
            {
                "completed": len(done),
                "errors": len(rows) - len(done),
                "fact_recall": metrics.mean(r.get("fact_recall") for r in answerable),
                "citation_accuracy": metrics.mean(r.get("citation_correct") for r in answerable),
                "correct_abstention_rate": metrics.mean(
                    r.get("abstention_correct") for r in unanswerable
                ),
                "false_abstention_rate": metrics.mean(
                    (r["status"] == "abstained") for r in done if r["answerable"]
                ),
                "claim_verification_rate": metrics.mean(r.get("claims_verified") for r in done),
                "judge_faithfulness": metrics.mean(r.get("judge_faithfulness") for r in done),
                "median_latency_s": metrics.percentile(latencies, 0.5),
                "p95_latency_s": metrics.percentile(latencies, 0.95),
            }
        )
    return summary


def run_evaluation(
    pipeline: RAGPipeline,
    gold: list[GoldItem],
    generate: bool = False,
    use_judge: bool = False,
    delay_s: float = 0.0,
    progress: Callable[[int, int], None] | None = None,
) -> EvalReport:
    if generate and pipeline.llm is None:
        raise LLMError("A Gemini API key is required for answer evaluation.")
    rows = []
    for index, item in enumerate(gold, start=1):
        row = _retrieval_row(pipeline, item)
        if generate:
            try:
                row.update(_generation_fields(pipeline, item, use_judge))
            except LLMError as exc:  # recorded and excluded, never counted as a result
                row.update({"status": "", "error": str(exc)})
            if delay_s and index < len(gold):
                time.sleep(delay_s)
        rows.append(row)
        if progress:
            progress(index, len(gold))

    settings = pipeline.settings
    mode = "full" if generate else "retrieval"
    metadata = {
        "mode": mode,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": settings.embedding_model,
        "gemini_model": settings.gemini_model if generate else None,
        "prompt_version": PROMPT_VERSION if generate else None,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "min_similarity": settings.min_similarity,
        "indexed_chunks": len(pipeline.store),
        "judge": bool(generate and use_judge),
    }
    return EvalReport(metadata, summarise(rows, mode), rows)
