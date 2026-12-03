"""Chat page."""
from __future__ import annotations

import json

import streamlit as st

from mediquery.config import SAMPLE_QUESTIONS_PATH
from mediquery.guardrails import looks_like_emergency
from mediquery.history import ConversationHistory
from mediquery.llm import LLMError
from mediquery.pipeline import RAGPipeline
from mediquery.ui.components import hero, render_answer


EMERGENCY_NOTICE = (
    "If this is happening to you or someone near you, contact local emergency services now. "
    "This tool only searches documents and cannot help with urgent medical situations."
)


def render(pipeline: RAGPipeline, history: ConversationHistory) -> None:
    hero("Ask your healthcare documents",
         "Answers come only from indexed pages, with every claim checked against its source.")

    ready = bool(pipeline.documents)
    if not ready:
        st.info("Start in **Documents**: upload PDFs or load the synthetic samples.")
    if pipeline.llm is None:
        st.warning("Add a Gemini API key in `.env` or the sidebar to generate answers.")

    for turn in history.turns:
        with st.chat_message("user"):
            st.text(turn.question)
        with st.chat_message("assistant"):
            if looks_like_emergency(turn.question):
                st.error(EMERGENCY_NOTICE)
            render_answer(turn)

    selected = None
    if ready and not history.turns:
        st.markdown("**Sample questions** (for the synthetic documents)")
        samples = json.loads(SAMPLE_QUESTIONS_PATH.read_text(encoding="utf-8"))
        columns = st.columns(2)
        for index, sample in enumerate(samples):
            if columns[index % 2].button(sample, key=f"sample_{index}", width="stretch"):
                selected = sample

    typed = st.chat_input(
        "Ask a question about the indexed documents",
        disabled=not ready or pipeline.llm is None,
        max_chars=1000,
    )
    question = typed or selected
    if not question:
        return
    try:
        with st.spinner("Searching the documents and verifying the answer..."):
            answer = pipeline.ask(question, history)
    except (LLMError, ValueError) as exc:
        st.error(str(exc))
        return
    history.add(answer)
    st.rerun()
