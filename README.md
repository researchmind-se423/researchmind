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
| 6: Web interface | Done: React app (the separate `researchmind-web` repository) built from the Figma Make design on a FastAPI layer (`api.py`); Streamlit version kept as a fallback. Dark design, Claude-style sidebar with past research, live agent pipeline, model choice, follow-up chat, your own sources, How it works page, Markdown / PDF / BibTeX export |
| 7: Evaluation | Done: `eval/` (6 questions; results in `eval/results/`). The manual search time and manual claim check are to be filled in by the team |
| 8: Report | In progress |

The summary is structured (Overview -> thematic approach sections -> Datasets and evaluation ->
Limitations and open problems) and comes in three lengths: short (~300 words), medium (~600,
default) and long (~1,000). Set it in the app's sidebar or with `SUMMARY_LENGTH` in `.env`.

Finished runs appear in the sidebar, grouped by date (search, rename and delete them there), and
reopen instantly without new LLM calls. Before a demo, run the example questions once so they can
be shown from history.

- **Model choice:** Gemini 3.5 Flash (default), Gemini 3.5 Flash-Lite or GPT-OSS 120B via Groq
  (needs `GROQ_API_KEY`). The others stay as automatic fallbacks. The "requests left today" counter
  is an estimate kept by the app (`cache/usage.json`); the limits can be set in `.env`
  (`LIMIT_GEMINI_FLASH`, `LIMIT_GEMINI_LITE`, `LIMIT_GROQ`).
- **Follow-up chat:** questions about a finished run are answered only from its passages and checked
  by the Critic (two LLM calls); unsupported claims are dropped, and the answer says so when the
  papers do not contain the evidence. The conversation is saved with the run.
- **Your own sources:** "+ Add source" takes PDFs or links (arXiv link or id, DOI, direct PDF URL).
  In a new research they are always kept next to the search results, or reviewed alone with
  "Use only my sources". Added to a finished run, they are read and the summary is rewritten and
  verified again.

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

The web interface lives in the separate `researchmind-web` repository; clone it next to this one
and build it once (`npm install`, `npm run build`). Then the API serves it at http://localhost:8000:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --port 8000
.\.venv\Scripts\python.exe -m streamlit run app.py      # older Streamlit interface
.\.venv\Scripts\python.exe main.py "research question"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m eval.run_eval            # evaluation (6 questions, ~15-20 min)
```

The first question takes 1-3 minutes (PDF downloads, embeddings, LLM calls); results are written
under `cache/`, so the same question is much faster the second time. Semantic Scholar without a
key (`SEMANTIC_SCHOLAR_API_KEY`, free) usually hits its rate limit and is skipped, so the candidate papers for the same question can
vary slightly between runs.

## Structure

- `state.py`: the agents' shared data schema (tell each other before changing it)
- `llm.py`: single Gemini/Groq interface, cache and fallback provider
- `rag.py`: embeddings (`transformers`, BGE) + numpy cosine search, disk cache
- `api.py`: FastAPI layer for the React app (runs, jobs, follow-up, sources, exports); `runner.py`: runs the graph
  and tracks per-agent progress
- `app.py`: Streamlit entry point (older interface); `ui/`: pages (`research.py`, `how_it_works.py`), the sidebar, HTML components and styles;
  `.streamlit/config.toml`: dark theme
- `report.py`: numbered citations, Markdown / PDF report and BibTeX export
- `history.py`: finished runs saved under `cache/history/`, reopened from the sidebar without LLM calls
- `graph.py`: LangGraph workflow (Planner -> Search -> Ingest -> Reader -> Comparison -> Writer <-> Critic)
- `agents/`: the agents; `agents/followup.py` answers follow-up questions
- `tools/user_sources.py`: uploaded PDFs and links as papers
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
- The web interface loads its fonts (Google Sans Flex, Figtree) from Google Fonts; offline it
  uses the system font instead.

## Security

ResearchMind is meant to run on your own computer. uvicorn listens on `127.0.0.1` only, and the
API has no login, so do not start it with `--host 0.0.0.0` on a shared network. Uploaded PDFs and
PDF links are limited to 30 MB, and a pasted link is only downloaded from a public website (never
from this machine or the local network, also not through a redirect). API keys stay in `.env`,
which git ignores.

## Workflow

Do not push to `main` directly. Work on your own branch (`azra/...`, `batuhan/...`) and merge
through a pull request.
