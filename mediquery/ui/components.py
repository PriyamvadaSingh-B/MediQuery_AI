"""Reusable view pieces. All dynamic text is HTML-escaped before rendering."""
from __future__ import annotations

from html import escape

import streamlit as st

from mediquery.models import Answer

STATUS_LABELS = {
    "answered": "Verified answer",
    "partial": "Partial answer",
    "abstained": "Insufficient evidence",
}


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="mq-hero"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def stat_row(stats: list[tuple[str, str]], per_row: int = 4) -> None:
    for start in range(0, len(stats), per_row):
        columns = st.columns(per_row)
        for column, (label, value) in zip(columns, stats[start:start + per_row], strict=False):
            column.markdown(
                f'<div class="mq-card"><div class="mq-label">{escape(label)}</div>'
                f'<div class="mq-stat">{escape(value)}</div></div>',
                unsafe_allow_html=True,
            )


def render_answer(answer: Answer) -> None:
    badge = f'<span class="mq-badge mq-{answer.status}">{STATUS_LABELS[answer.status]}</span>'
    if answer.abstained:
        body = f'<div class="mq-claim">{escape(answer.text)}</div>'
    else:
        body = "".join(
            f'<div class="mq-claim">{escape(c.text)}<span class="mq-chip">'
            f"{escape(c.source_id)}</span></div>"
            for c in answer.claims
        )
    # st.html, not st.markdown: model and document text must never be read as Markdown,
    # which would let it create links or remote images.
    st.html(f'<div class="mq-card">{badge}{body}</div>')

    if answer.abstained and answer.abstain_reason:
        st.text(f"Reason: {answer.abstain_reason}")
    elif answer.status == "partial":
        st.caption("Some of the question may not be covered. Check the sources before relying on it.")

    if answer.citations:
        pages = sorted({(c.document, c.page) for c in answer.citations})
        with st.expander(f"Sources and evidence ({len(pages)} page(s))"):
            for citation in answer.citations:
                st.html(
                    f'<div class="mq-card"><b>[{escape(citation.source_id)}] '
                    f"{escape(citation.document)}, page {citation.page}</b> "
                    f'<span class="mq-label">similarity {citation.score:.2f}</span>'
                    f'<div class="mq-quote">{escape(citation.quote)}</div></div>'
                )
    if answer.rejected_claims:
        with st.expander(f"Withheld by verification ({len(answer.rejected_claims)})"):
            st.caption("These statements failed a grounding check. Do not rely on them.")
            for claim in answer.rejected_claims:
                st.text(f"{claim.text}\n  -> {claim.reason}")
    if answer.retrieved:
        with st.expander("Retrieval trace"):
            st.text(f"Search query: {answer.search_query}")
            st.caption(
                f"Retrieval {answer.retrieval_s * 1000:.0f} ms, total {answer.latency_s:.2f} s"
            )
            for item in answer.retrieved:
                st.text(
                    f"{item.score:.3f}  {item.chunk.document} p.{item.chunk.page}\n"
                    f"{item.chunk.text[:260]}"
                )
