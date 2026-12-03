# MediQuery AI

**Healthcare Knowledge Intelligence Assistant using RAG and LLMs**

Upload healthcare PDFs, ask questions in plain language, and get answers with page-level
citations. Each statement is checked against its source before it is shown.

> Portfolio prototype. Not a medical device and not medical advice. Do not upload real patient data.

## Features

- Multiple PDF upload with validation, duplicate detection and per-document removal
- Page-aware text extraction (PyMuPDF) and chunking (LangChain)
- Local embeddings (Sentence Transformers) and cosine search (FAISS)
- Grounded answers from Gemini, returned as structured claims
- Hallucination mitigation: relevance gate, quote verification, number verification, abstention
- Page-level citations with the supporting quote, plus a retrieval trace
- Conversation history with follow-up question rewriting and Markdown export
- Evaluation dashboard that measures retrieval and answer quality on your machine
- Four synthetic healthcare PDFs, sample questions and an 18-question gold set

## Architecture

```mermaid
flowchart LR
  subgraph Indexing
    A[PDF uploads] --> B[PyMuPDF<br/>page text] --> C[LangChain splitter<br/>per page] --> D[Sentence<br/>Transformers] --> E[(FAISS)]
  end
  subgraph Answering
    Q[Question + history] --> R[Standalone query] --> E
    E --> G{Similarity >= threshold?}
    G -- no --> X[Abstain]
    G -- yes --> L[Gemini: JSON claims] --> V[Verify source,<br/>quote, numbers]
    V -- none pass --> X
    V -- pass --> O[Answer + page citations]
  end
```

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit entry point and navigation |
| `mediquery/config.py` | Settings and secrets from `.env` |
| `mediquery/ingestion.py` | PDF validation and extraction |
| `mediquery/chunking.py` | Overlapping chunks that never cross pages |
| `mediquery/embeddings.py`, `vector_store.py` | Embeddings and FAISS index |
| `mediquery/prompts.py` | Versioned prompt templates |
| `mediquery/llm.py` | Gemini client and error handling |
| `mediquery/guardrails.py` | Deterministic grounding checks |
| `mediquery/pipeline.py` | Orchestration |
| `mediquery/history.py` | Conversation memory and export |
| `mediquery/evaluation/` | Gold set loading, metrics, runner |
| `mediquery/ui/` | Pages and theme |

### Design decisions

- **Per-page chunking** makes every citation exact. The cost: a passage split over two pages is two chunks.
- **800-character chunks** keep text within the embedding model's 256 word-piece input limit.
- **`IndexFlatIP` on normalised vectors** gives exact cosine search, which is enough at this scale.
- **In-memory index per session.** Uploads are not written to disk by the application.
- **Claims with quotes** instead of free text make grounding checkable without a second model.
- **No sampling parameters** are sent, because Google has deprecated them for recent Gemini models.

## Installation (VS Code)

Requirements: Python 3.11 to 3.13, a Gemini API key from Google AI Studio, and internet access
for the install and the first run (the embedding model is downloaded once).

1. Extract the ZIP and open the `mediquery-ai` folder with **File > Open Folder**.
2. Open a terminal (**Terminal > New Terminal**) and create a virtual environment.

   Windows (PowerShell):
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements-dev.txt
   ```
4. Configure the key: copy `.env.example` to `.env` (`copy` on Windows, `cp` elsewhere) and set
   `GOOGLE_API_KEY`.
5. Select the interpreter: **Ctrl/Cmd+Shift+P > Python: Select Interpreter > .venv**.

## Run

```bash
python -m scripts.check_setup --online   # confirms libraries, key, embeddings and Gemini
pytest                                   # offline tests
streamlit run app.py                     # opens http://localhost:8501
```

You can also press **F5** and choose *Run MediQuery AI*.

In the app: **Documents > Load synthetic sample documents**, then ask questions in **Assistant**.

## Sample questions

- How often are patients above their HbA1c target reviewed?
- When must staff use soap and water instead of alcohol hand rub?
- What must the discharge summary contain?
- What is the starting dose of Veltazine for older adults?
- What is the recommended dose of Veltazine for children? *(not in the documents: should abstain)*

All sample content is invented. "Veltazine" and "Northwind Demo Health" are fictional.

## Evaluation

Use the **Evaluation** page, or:

```bash
python -m scripts.run_evaluation                  # retrieval only, no API calls
python -m scripts.run_evaluation --full --judge   # answers and LLM judge
```

| Metric | Definition |
|---|---|
| Hit rate @ k | Answerable questions whose gold page is in the top k |
| MRR | Mean of 1 / rank of the first chunk from the gold page |
| Expected-fact recall | Share of required facts found in the answer (abstaining scores 0) |
| Citation page accuracy | Answers citing the gold page at least once |
| Correct abstention | Unanswerable questions the system declined |
| False abstention | Answerable questions it declined |
| Claims passing checks | Generated claims that passed the grounding checks |
| LLM-judged faithfulness | Displayed claims a second Gemini call finds entailed (optional) |
| Latency | Median and p95 per question; retrieval also timed alone |

Runs are saved to `eval_results/` with their configuration. **This repository ships with no
scores.** Generate them yourself and quote only those.

Cautions: 18 questions over 4 small documents is a regression check, not a benchmark. With
`top_k=5` on a corpus this small, hit rate will flatter retrieval, so also read MRR. Fact
recall is string matching. The judge is the same model family as the generator. A full run
makes at least one call per question that passes the gate (more with the judge); if you hit
free-tier limits, raise the delay.

**Tuning:** the dashboard charts the top similarity of each question. Set `MIN_SIMILARITY`
between the unanswerable and answerable groups. The default 0.25 is a starting point that has
not been calibrated. Questions that are on-topic but unanswerable usually pass the gate and
rely on the model and claim checks to abstain.

## Testing

`pytest` covers guardrails, metrics, configuration, ingestion limits, the pipeline over the
sample PDFs and a headless render of each page. Tests use a small hashing embedder and a
scripted model, so they need no key. They do **not** measure real model quality.

## Verification status

Checked while building (Python 3.13, with package installation unavailable):

- 26 tests of guardrails, metrics, configuration, history, data files and error handling ran
  against the real code and passed.
- The 15 pipeline tests passed only with temporary substitutes for PyMuPDF, FAISS and LangChain.
  This checks the application logic, **not** compatibility with those libraries.
- `tests/test_app.py` (Streamlit) has **not** been run.
- The app has **not** been run with Streamlit, Sentence Transformers or the Gemini API, and
  the interface has not been viewed in a browser.
- The dependency ranges in `requirements.txt` have not been installed together.

After installing, run `pytest` and `python -m scripts.check_setup --online`, then update this section.

## Privacy and security

- The key is read from `.env` (git-ignored) or typed into a password field held in session memory.
- Embeddings are computed locally. **Retrieved passages, your question and recent history are
  sent to Google's Gemini API.** Check the data terms for your API tier.
- Document text is fenced and treated as untrusted. This reduces prompt injection risk but does
  not remove it.
- The server binds to `localhost`. Add authentication and encryption before any shared deployment.

## Limitations

- A real quote can still be misread or taken out of context; verification checks presence, not logic.
- Numbers written as words are not checked.
- Strict verification can withhold a correct statement, for example a converted unit.
- No OCR; tables and multi-column layouts may extract imperfectly.
- The default embedding model is general-purpose and English-focused.
- The index is lost when the browser session ends.

## Possible extensions

Hybrid BM25 + vector retrieval, cross-encoder re-ranking, NLI entailment checks, OCR,
persistent indexes and a larger clinician-reviewed evaluation set.

## Troubleshooting

| Problem | Fix |
|---|---|
| Model not available (404) | Set `GEMINI_MODEL` in `.env`, e.g. `gemini-3.8-flash` |
| Rate limit (429) | Wait, or increase the evaluation delay |
| Embedding model download fails | Check network or proxy and rerun |
| `faiss-cpu` will not install | Use 64-bit Python 3.11-3.13; upgrade pip |
| Intel Mac: PyTorch will not install | Recent PyTorch has no Intel macOS builds; use another machine |
| Everything abstains | Lower `MIN_SIMILARITY`; inspect the retrieval trace |

Dependencies are given as version ranges. After a successful install, run
`pip freeze > requirements.lock.txt` to record exact versions.

PyMuPDF is licensed under AGPL-3.0 or a commercial licence; review this before redistribution.
