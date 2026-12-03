"""Visual design. Styles target our own class names, not Streamlit internals."""
import streamlit as st

CSS = """
<style>
.mq-hero{background:linear-gradient(120deg,#06343d 0%,#0b6e72 60%,#12998c 100%);color:#fff;
  padding:26px 30px;border-radius:18px;margin-bottom:18px;box-shadow:0 10px 30px rgba(6,52,61,.18)}
.mq-hero h1{color:#fff;margin:0;padding:0;font-size:1.75rem;letter-spacing:-.02em}
.mq-hero p{margin:6px 0 0;opacity:.88}
.mq-card{background:#fff;color:#102a33;border:1px solid #dce8ea;border-radius:14px;
  padding:16px 18px;margin-bottom:10px;box-shadow:0 2px 10px rgba(16,42,51,.05)}
.mq-stat{font-size:1.65rem;font-weight:700;color:#0b6e72;line-height:1.2}
.mq-label{font-size:.76rem;text-transform:uppercase;letter-spacing:.07em;color:#57727a}
.mq-badge{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.76rem;font-weight:600}
.mq-answered{background:#dcfae6;color:#05603a}
.mq-partial{background:#fef0c7;color:#93370d}
.mq-abstained{background:#eaecf0;color:#344054}
.mq-claim{margin:9px 0;line-height:1.55}
.mq-chip{display:inline-block;background:#e0f2f1;color:#06545a;border-radius:6px;
  padding:0 7px;margin-left:5px;font-size:.78rem;font-weight:600}
.mq-quote{border-left:3px solid #12998c;padding:4px 12px;margin:8px 0 0;color:#3d565e;font-size:.9rem}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
