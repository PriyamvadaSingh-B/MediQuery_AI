"""Architecture and safety page."""
import streamlit as st

from mediquery.ui.components import hero

FLOW = """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#e0f2f1",
color="#0b6e72", fontname="Helvetica"];
PDF -> "PyMuPDF\\nextraction" -> "LangChain\\nchunking" -> "Sentence\\nTransformers" -> FAISS;
Question -> "Query\\nrewrite" -> FAISS -> "Relevance\\ngate" -> "Gemini\\n(JSON claims)" ->
"Quote and number\\nverification" -> "Cited answer"; }"""


def render() -> None:
    hero("How it works", "A transparent retrieval-augmented generation pipeline.")
    st.graphviz_chart(FLOW)
    st.markdown(
        """
**Layers of hallucination mitigation**
1. A relevance gate refuses to answer when no passage is similar enough.
2. The prompt restricts the model to the supplied sources and permits "not answerable".
3. Every claim must name a retrieved source and quote it verbatim.
4. Every number in a claim must appear in the cited passage.
5. Claims that fail are withheld and shown separately.

**Limits.** A genuine quote can still be misread by the model. Scanned PDFs need OCR first.
This is a portfolio prototype, not a medical device. It is not for diagnosis or treatment.
"""
    )
