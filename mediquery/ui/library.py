"""Document management and semantic search page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from mediquery.config import SAMPLE_DOCS_DIR
from mediquery.ingestion import IngestionError, file_digest
from mediquery.pipeline import RAGPipeline
from mediquery.ui.components import hero, stat_row


def _index(pipeline: RAGPipeline, files: list[tuple[str, bytes]]) -> None:
    known = {info.digest for info in pipeline.documents.values()}
    bar = st.progress(0.0, text="Extracting, chunking and embedding...")
    messages = []
    for number, (name, data) in enumerate(files, start=1):
        if file_digest(data) in known:
            messages.append(("info", f"{name}: already indexed."))
        else:
            try:
                info = pipeline.add_pdf(data, name)
                known.add(info.digest)
                note = f"{name}: {info.pages} page(s), {info.chunks} chunks indexed."
                skipped = info.pages - info.pages_with_text
                if skipped:
                    note += f" {skipped} page(s) had no extractable text and were skipped."
                messages.append(("success", note))
            except IngestionError as exc:
                messages.append(("error", str(exc)))
        bar.progress(number / len(files))
    st.session_state["flash"] = messages
    st.rerun()


def render(pipeline: RAGPipeline) -> None:
    hero("Knowledge library", "Upload PDFs. Text is extracted, chunked and embedded on this machine.")
    for level, message in st.session_state.pop("flash", []):
        getattr(st, level)(message)

    st.warning("Do not upload real patient data. Retrieved passages are sent to the Gemini API "
               "when you ask a question.")
    uploads = st.file_uploader("PDF documents", type=["pdf"], accept_multiple_files=True)
    left, right = st.columns(2)
    if left.button("Index uploaded files", type="primary", disabled=not uploads, width="stretch"):
        _index(pipeline, [(f.name, f.getvalue()) for f in uploads])
    if right.button("Load synthetic sample documents", width="stretch"):
        _index(pipeline, [(p.name, p.read_bytes()) for p in sorted(SAMPLE_DOCS_DIR.glob("*.pdf"))])

    documents = list(pipeline.documents.values())
    stat_row([
        ("Documents", str(len(documents))),
        ("Pages", str(sum(d.pages for d in documents))),
        ("Searchable chunks", str(len(pipeline.store))),
        ("Top-k", str(pipeline.settings.top_k)),
    ])
    if not documents:
        return

    st.dataframe(
        pd.DataFrame(
            [{"Document": d.name, "Pages": d.pages, "Chunks": d.chunks} for d in documents]
        ),
        hide_index=True,
        width="stretch",
    )
    name = st.selectbox("Remove a document", [d.name for d in documents])
    if st.button("Remove selected"):
        pipeline.remove_document(name)
        st.rerun()

    st.subheader("Semantic search")
    query = st.text_input("Search by meaning (no LLM call)")
    if query:
        for item in pipeline.retrieve(query):
            with st.expander(f"{item.score:.3f}  |  {item.chunk.document}, page {item.chunk.page}"):
                st.text(item.chunk.text)
