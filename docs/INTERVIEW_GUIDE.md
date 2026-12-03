# Demo and interview guide

## Before you present
Run the app and a full evaluation on your machine. Quote only numbers from your own run.
Read `pipeline.py` and `guardrails.py` until you can explain every branch.

## Five-minute demo
1. Load the synthetic documents and show the chunk count.
2. Ask about the Veltazine dose for older adults; open the cited page and quote.
3. Ask a follow-up and show the rewritten search query in the retrieval trace.
4. Ask for the children's dose and show the system declining.
5. Open the Evaluation page and explain one metric that is not perfect, and why.

## Questions to prepare for
- Why chunk within pages? What does it cost?
- What can quote verification not catch? (Entailment: a real quote, wrongly interpreted.)
- Why FAISS flat rather than an approximate index?
- Why can a similarity threshold not detect every unanswerable question?
- How would you scale this, and handle protected health information?
- How would you make the evaluation trustworthy? (Larger, independently labelled, held out.)

## Resume bullet drafts (edit to match what you actually did)
- Built a healthcare RAG assistant (Python, LangChain, Gemini, FAISS, Sentence Transformers,
  Streamlit) with page-level citations over multiple PDFs.
- Designed grounding checks that withhold claims whose quote or figures are absent from the
  cited source.
- Created an evaluation harness for retrieval, citation accuracy and abstention
  (add your measured results here).
