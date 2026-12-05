# ResearchMind

SE423 (Introduction to Agent AI) project: a multi-agent system that finds papers for a research
question and writes a cited, verified literature summary.

Team: Azra Er, Batuhan Yılmaz. Due: 25 December 2026.

## Status

| Step | Status |
|---|---|
| 0: Setup, shared schema, LLM layer | Done |
| 1: Planner -> Search -> Writer pipeline | Done, tested end to end with Gemini (~1 min) |
| 2: Search improvements | Done (OpenAlex, deduplication by title, semantic + keyword ranking, citation bonus, rate-limit handling) |
| 3-4: PDF, RAG, Reader, Comparison | Done, tested with a real LLM |
| 5: Writer + Critic verification loop | Done, tested with a real LLM (example question: 6/9 -> 9/9 supported claims after one revision) |
| 6: Streamlit interface | Done: dark design from the Figma Make prototype, live agent pipeline, tabs, run history, How it works page, Markdown / PDF / BibTeX export |
| 7: Evaluation | Done: `eval/` (6 questions; results in `eval/results/`). The manual search time and manual claim check are to be filled in by the team |
| 8: Report | In progress |

The summary is structured (Overview -> thematic approach sections -> Datasets and evaluation ->
Limitations and open problems) and comes in three lengths: short (~300 words), medium (~600,
default) and long (~1,000). Set it in the app's sidebar or with `SUMMARY_LENGTH` in `.env`.

Finished runs appear under *Recent research* in the sidebar and reopen instantly, without new
LLM calls. Before a demo, run the example questions once so they can be shown from history.

## Setup (Windows)

Python 3.12 is required (`py install 3.12`).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your own keys in `.env`: Gemini (aistudio.google.com) is required, Groq (console.groq.com)
is optional. Never commit the `.env` file.

Gemini 2.5 models are closed to new accounts; the default is `gemini-3.5-flash`, with
`gemini-3.5-flash-lite` as fallback (same key, separate quota). This gives a fallback even
without a Groq key.

## Running

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe main.py "research question"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m eval.run_eval            # evaluation (6 questions, ~15-20 min)
```

The first question takes 1-3 minutes (PDF downloads, embeddings, LLM calls); results are written
under `cache/`, so the same question is much faster the second time. Semantic Scholar without a
key usually hits its rate limit and is skipped, so the candidate papers for the same question can
vary slightly between runs.

## Structure

- `state.py`: the agents' shared data schema (tell each other before changing it)
- `llm.py`: single Gemini/Groq interface, cache and fallback provider
- `rag.py`: embeddings (`transformers`, BGE) + numpy cosine search, disk cache
- `app.py`: Streamlit entry point; `ui/`: pages (`research.py`, `how_it_works.py`), HTML components and styles;
  `.streamlit/config.toml`: dark theme
- `report.py`: numbered citations, Markdown / PDF report and BibTeX export
- `history.py`: finished runs saved under `cache/history/`, reopened from the sidebar without LLM calls
- `graph.py`: LangGraph workflow (Planner -> Search -> Ingest -> Reader -> Comparison -> Writer <-> Critic)
- `agents/`: the agents
- `tools/`: OpenAlex, Semantic Scholar and arXiv clients; `pdf_parser.py` downloads, sections
  and chunks PDFs
- `tests/`: tests that need no network or keys

## Known limitations

- Windows Application Control can block some native files: `chromadb`, `faiss-cpu`, `arxiv`
  and `sentence-transformers` are not used. Vector search is done with numpy and embeddings
  directly with `transformers` (CPU torch:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`). The model is
  downloaded on the first run; if it cannot be loaded, a word-based hashing fallback is used.
- GROBID is not used because it needs a Java server; section headings are found with rules on
  the PyMuPDF text.
- During development the arXiv search API returned 403 and keyless Semantic Scholar returned 429.
  OpenAlex is the main search source.
- Not every paper has a downloadable PDF; in that case the abstract is used.
- The PDF report uses Arial (Windows) or DejaVu Sans (Linux) for full Unicode; without either it
  falls back to Helvetica, which only covers Latin-1.

## Workflow

Do not push to `main` directly. Work on your own branch (`azra/...`, `batuhan/...`) and merge
through a pull request.
