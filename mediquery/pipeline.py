"""The RAG pipeline: ingest, retrieve, gate, generate, verify, cite."""
from __future__ import annotations

import time
from dataclasses import dataclass

from mediquery.chunking import chunk_pages
from mediquery.config import Settings
from mediquery.embeddings import Embedder
from mediquery.guardrails import parse_answer, verify_claims
from mediquery.history import ConversationHistory
from mediquery.ingestion import IngestionError, extract_pages, file_digest
from mediquery.llm import LLM, LLMError
from mediquery.models import Answer, Citation, Claim, RetrievedChunk
from mediquery.prompts import ANSWER_PROMPT, CONDENSE_PROMPT, format_context
from mediquery.vector_store import VectorStore

ABSTAIN_TEXT = "I could not find enough evidence in the indexed documents to answer that."


@dataclass(frozen=True)
class DocumentInfo:
    name: str
    pages: int
    pages_with_text: int
    chunks: int
    digest: str


class RAGPipeline:
    def __init__(self, settings: Settings, embedder: Embedder, llm: LLM | None = None) -> None:
        self.settings = settings
        self.store = VectorStore(embedder)
        self.llm = llm
        self.documents: dict[str, DocumentInfo] = {}

    # ---- indexing -----------------------------------------------------------
    def add_pdf(self, data: bytes, filename: str) -> DocumentInfo:
        digest = file_digest(data)
        for info in self.documents.values():
            if info.digest == digest:
                raise IngestionError(f"{filename}: already indexed as {info.name}.")
        if filename in self.documents:
            raise IngestionError(
                f"{filename}: a different file with this name is indexed. Remove it first."
            )
        pages = extract_pages(
            data, filename, self.settings.max_file_mb, self.settings.max_pages_per_file
        )
        chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        self.store.add(chunks)
        info = DocumentInfo(filename, pages[0].total_pages, len(pages), len(chunks), digest)
        self.documents[filename] = info
        return info

    def remove_document(self, name: str) -> None:
        self.store.remove_document(name)
        self.documents.pop(name, None)

    def clear(self) -> None:
        self.store.clear()
        self.documents.clear()

    # ---- question answering -------------------------------------------------
    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.store.search(query, top_k or self.settings.top_k)

    def _search_query(self, question: str, history_text: str) -> str:
        if history_text == "(none)" or self.llm is None:
            return question
        try:
            rewritten = self.llm.generate(
                CONDENSE_PROMPT.format_messages(history=history_text, question=question)
            )
        except LLMError:
            return question
        return rewritten.strip().strip('"') or question

    def ask(self, question: str, history: ConversationHistory | None = None) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")
        if not len(self.store):
            raise ValueError("Index at least one document before asking a question.")
        if self.llm is None:
            raise LLMError("Add a Gemini API key to generate answers.")

        started = time.perf_counter()
        history_text = (
            history.as_prompt(self.settings.max_history_turns) if history else "(none)"
        )
        query = self._search_query(question, history_text)

        retrieval_start = time.perf_counter()
        retrieved = self.retrieve(query)
        retrieval_s = time.perf_counter() - retrieval_start

        def finish(answer: Answer) -> Answer:
            answer.search_query = query
            answer.retrieved = retrieved
            answer.retrieval_s = retrieval_s
            answer.latency_s = time.perf_counter() - started
            return answer

        relevant = [r for r in retrieved if r.score >= self.settings.min_similarity]
        if not relevant:  # gate: do not let the model improvise from unrelated text
            return finish(self._abstain(question, "No passage passed the relevance threshold."))

        messages = ANSWER_PROMPT.format_messages(
            history=history_text, context=format_context(relevant), question=question
        )
        parsed = None
        for _ in range(2):  # one retry if the reply is not valid JSON
            raw = self.llm.generate(messages)
            try:
                parsed = parse_answer(raw)
                break
            except ValueError:
                continue
        if parsed is None:
            return finish(self._abstain(question, "The model reply could not be validated."))

        answerable, claims, missing = parsed
        if not answerable or not claims:
            reason = missing or "The model found no supporting evidence in the passages."
            return finish(self._abstain(question, reason))

        supported, rejected = verify_claims(claims, relevant)
        if not supported:
            answer = self._abstain(question, "Every generated claim failed verification.")
            answer.rejected_claims = rejected
            return finish(answer)
        return finish(self._compose(question, supported, rejected, relevant, missing))

    @staticmethod
    def _abstain(question: str, reason: str) -> Answer:
        return Answer(question=question, text=ABSTAIN_TEXT, status="abstained",
                      abstain_reason=reason)

    @staticmethod
    def _compose(
        question: str,
        supported: list[Claim],
        rejected: list[Claim],
        relevant: list[RetrievedChunk],
        missing: str,
    ) -> Answer:
        text = "\n".join(f"- {c.text} [{c.source_id}]" for c in supported)
        # "missing" is free model text without evidence, so it is not displayed verbatim.
        partial = bool(rejected or missing)
        citations: list[Citation] = []
        seen: set[tuple[str, str]] = set()
        for claim in supported:
            if (claim.source_id, claim.quote) in seen:
                continue
            seen.add((claim.source_id, claim.quote))
            item = relevant[int(claim.source_id[1:]) - 1]
            citations.append(
                Citation(claim.source_id, item.chunk.document, item.chunk.page,
                         claim.quote, item.score)
            )
        return Answer(
            question=question,
            text=text,
            status="partial" if partial else "answered",
            claims=supported,
            rejected_claims=rejected,
            citations=citations,
        )
