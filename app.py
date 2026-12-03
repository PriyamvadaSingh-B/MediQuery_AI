"""MediQuery AI entry point. Run: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="MediQuery AI", page_icon="\u2695\ufe0f", layout="wide")

from mediquery.config import load_settings  # noqa: E402
from mediquery.embeddings import SentenceTransformerEmbedder  # noqa: E402
from mediquery.history import ConversationHistory  # noqa: E402
from mediquery.llm import GeminiLLM, LLMError  # noqa: E402
from mediquery.pipeline import RAGPipeline  # noqa: E402
from mediquery.ui import about, assistant, dashboard, library  # noqa: E402
from mediquery.ui.theme import apply_theme  # noqa: E402


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads it)...")
def load_embedder(model_name: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name)


def main() -> None:
    apply_theme()
    try:
        settings = load_settings()
    except ValueError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    with st.sidebar:
        st.title("\u2695\ufe0f MediQuery AI")
        st.caption("Healthcare knowledge intelligence")
        page = st.radio("Navigate", ["Assistant", "Documents", "Evaluation", "How it works"])
        st.divider()
        api_key = settings.google_api_key
        if api_key:
            st.success("Gemini key loaded from environment")
        else:
            api_key = st.text_input(
                "Gemini API key", type="password",
                help="Kept in memory for this session only. Prefer the .env file.",
            ).strip()
        st.caption(f"Model: {settings.gemini_model}")

    try:
        embedder = load_embedder(settings.embedding_model)
    except Exception as exc:
        st.error(f"Could not load the embedding model. Check your internet connection on the "
                 f"first run.\n\n{exc}")
        st.stop()

    state = st.session_state
    if "pipeline" not in state:
        state.pipeline = RAGPipeline(settings, embedder)
        state.history = ConversationHistory()
        state.llm_key = None
    if state.llm_key != (api_key, settings.gemini_model):
        try:
            state.pipeline.llm = (
                GeminiLLM(api_key, settings.gemini_model) if api_key else None
            )
            state.llm_key = (api_key, settings.gemini_model)
        except Exception as exc:
            state.pipeline.llm = None
            st.sidebar.error(str(exc) if isinstance(exc, LLMError)
                             else "Could not initialise the Gemini client.")

    with st.sidebar:
        if state.history.turns:
            st.download_button("Export conversation", state.history.to_markdown(),
                               "mediquery_conversation.md", "text/markdown", width="stretch")
            if st.button("Clear conversation", width="stretch"):
                state.history.clear()
                st.rerun()
        st.divider()
        st.caption("Informational prototype. Not medical advice.")

    if page == "Assistant":
        assistant.render(state.pipeline, state.history)
    elif page == "Documents":
        library.render(state.pipeline)
    elif page == "Evaluation":
        dashboard.render(settings, embedder, state.pipeline.llm)
    else:
        about.render()


main()
