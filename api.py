"""ResearchMind web API (FastAPI) for the React interface (researchmind-web repository).

Run:   .\\.venv\\Scripts\\python.exe -m uvicorn api:app --port 8000
If the web app is built (researchmind-web/dist next to this repository, or RESEARCHMIND_WEB_DIST),
it is served at http://localhost:8000 as well, so the demo needs a single command.

The agents are unchanged; this layer starts runs in a background thread, reports the pipeline's
progress, and turns a saved run into the view models the interface shows. One run (or follow-up)
is processed at a time, because the settings live in the shared `config` module.
"""
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import graph
import history
import llm
import report
import runner
from agents import followup
from agents.writer import all_chunks, paper_of
from state import Paper, ResearchState
from tools import user_sources

app = FastAPI(title="ResearchMind API")
_LOCK = threading.Lock()          # one job at a time
_START = threading.Lock()         # makes "is a job running?" + starting one atomic
_JOBS: dict[str, dict] = {}
BUSY = "Another research is still running. Wait for it to finish, then try again."
_SOURCES_DIR = config.CACHE_DIR / "user_sources"   # sources the user added, kept across restarts
SOURCES_GONE = "Some of your sources are no longer available. Please add them again."


def _keep_source(paper: Paper) -> None:
    _SOURCES_DIR.mkdir(exist_ok=True)
    (_SOURCES_DIR / f"{paper.paper_id.replace(':', '_')}.json").write_text(paper.model_dump_json(), encoding="utf-8")


def _sources(ids: list[str]) -> list[Paper]:
    """The user's sources by id. An unknown id is an error, never silently left out of a research."""
    papers = []
    for i in ids:
        file = _SOURCES_DIR / f"{i.replace(':', '_')}.json"
        if not user_sources.is_user(i) or "/" in i or "\\" in i or not file.exists():
            raise HTTPException(400, SOURCES_GONE)
        papers.append(Paper.model_validate_json(file.read_text(encoding="utf-8")))
    return papers

AGENT_NAMES = {"planner": "Planner", "search": "Search", "ingest": "Ingest", "reader": "Reader",
               "comparison": "Comparison", "writer": "Writer", "critic": "Critic"}
SOURCE_NAMES = {"openalex": "OpenAlex", "semantic_scholar": "Semantic Scholar", "arxiv": "arXiv",
                user_sources.SOURCE: "Your source"}
_PREFIX = re.compile(r"^[A-Za-z]+(?: \([^)]*\))?:\s*")


# ---------------------------------------------------------------- view models (pure functions)

def fmt_seconds(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}" if s >= 60 else f"{s}s"


def note(line: str) -> str:
    """'Search: 63 results -> 8 papers selected' -> '63 results → 8 papers selected'."""
    return _PREFIX.sub("", line).replace("->", "→")


def agent_of(line: str, current: str) -> str:
    if line.startswith("Planner"):
        return "planner"
    if line.startswith("Search"):
        return "search"
    if line.startswith(("Reader: full text", "Reader: no papers", "Sources")):
        return "ingest"
    if line.startswith("Reader"):
        return "reader"
    for node in ("comparison", "writer", "critic"):
        if line.lower().startswith(node):
            return node
    return current  # warnings stay with the agent that logged before them


def agents_view(agents: dict, log: list[str] | None = None) -> list[dict]:
    """The pipeline: one entry per agent with status, detail, warning and time."""
    if not agents and log:  # older runs saved without per-agent data
        agents, node = runner.new_agents(), "planner"
        for line in log:
            node = agent_of(line, node)
            agents[node]["lines"].append(line)
            agents[node]["status"] = "done"
    out = []
    for node in runner.ORDER:
        a = (agents or {}).get(node) or {"status": "waiting", "seconds": 0, "lines": []}
        notes = [l for l in a["lines"] if not l.startswith("Warning")]
        warns = [l for l in a["lines"] if l.startswith("Warning")]
        out.append({"id": node, "name": AGENT_NAMES[node], "status": a["status"],
                    "detail": note(notes[-1]) if notes else "",
                    "warning": note(warns[-1]) if warns else "",
                    "time": fmt_seconds(a["seconds"]) if a["status"] == "done" and a["seconds"] else ""})
    return out


def authors_short(p: Paper) -> str:
    if not p.authors:
        return "Added by you" if user_sources.is_user(p.paper_id) else ""
    return p.authors[0] + (" et al." if len(p.authors) > 1 else "")


def cite(text: str, papers: list[Paper]) -> str:
    return report.numbered_citations(text, papers, links=False)


def summary_view(state: ResearchState) -> list[dict]:
    """The summary as sections of paragraphs, with [n] citations."""
    sections, current = [], {"title": "", "paragraphs": []}
    for block in re.split(r"\n\s*\n", cite(state.final_summary, state.papers).strip()):
        block = block.strip()
        if block.startswith("### "):
            if current["title"] or current["paragraphs"]:
                sections.append(current)
            current = {"title": block[4:].strip(), "paragraphs": []}
        elif block:
            current["paragraphs"].append(block)
    if current["title"] or current["paragraphs"]:
        sections.append(current)
    return sections


def comparison_view(state: ResearchState) -> dict:
    """The comparison table (header, rows) and the observations, with [n] citations."""
    header, rows, observations = [], [], []
    for line in cite(state.comparison_table, state.papers).splitlines():
        line = line.strip()
        if line.startswith("|") and not re.fullmatch(r"\|[\s|:-]+\|", line):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not header:
                header = cells
            else:
                rows.append(cells)
        elif line.startswith("- "):
            observations.append(line[2:])
    return {"header": header, "rows": rows, "observations": observations}


def papers_view(state: ResearchState) -> list[dict]:
    best = max((p.relevance for p in state.papers), default=0) or 1
    out = []
    for n, p in enumerate(state.papers, 1):
        mine = user_sources.is_user(p.paper_id)
        ratio = p.relevance / best
        score = "Your source" if mine else "High relevance" if ratio >= 0.8 else \
            "Medium relevance" if ratio >= 0.6 else "Related"
        out.append({"n": n, "id": p.paper_id, "title": p.title, "authors": authors_short(p), "year": p.year,
                    "citations": p.citation_count, "source": SOURCE_NAMES.get(p.source, p.source),
                    "url": report.paper_url(p.paper_id) or p.pdf_url, "pdf": p.pdf_url, "abstract": p.abstract,
                    "score": score, "mine": mine})
    return out


def verification_view(state: ResearchState) -> dict:
    texts = {ch.chunk_id: ch for ch in all_chunks(state)}
    nums = report.numbering(state.papers)
    verdicts = {v.claim_id: v for v in state.verdicts}
    groups: list[dict] = []
    for claim in state.claims:
        v = verdicts.get(claim.claim_id)
        if v is None:
            continue
        title = claim.section or "Summary"
        if not groups or groups[-1]["section"] != title:
            groups.append({"section": title, "claims": []})
        groups[-1]["claims"].append({
            "id": claim.claim_id, "text": claim.text, "label": v.label, "reason": v.reason,
            "sources": sorted({nums[paper_of(c)] for c in claim.chunk_ids if paper_of(c) in nums}),
            "passages": [{"id": c, "section": texts[c].section, "text": texts[c].text}
                         for c in claim.chunk_ids if c in texts]})
    for g in groups:
        cited = sum(bool(c["passages"]) for c in g["claims"])
        g["coverage"] = f"{cited} of {len(g['claims'])} cite passages"
    with_evidence = sum(any(c in texts for c in cl.chunk_ids) for cl in state.claims)
    return {"counts": report.verification_counts(state), "groups": groups,
            "coverage": f"{with_evidence} of {len(state.claims)} claims cite source passages"}


def log_view(state: ResearchState, agents: dict) -> list[dict]:
    """Log lines with the agent and the run time at which that agent finished."""
    ends, total = {}, 0.0
    for node in runner.ORDER:
        total += (agents or {}).get(node, {}).get("seconds", 0)
        ends[node] = total
    rows, node = [], "planner"
    for line in state.log:
        node = agent_of(line, node)
        warn = line.startswith("Warning")
        rows.append({"time": fmt_seconds(ends.get(node, 0)), "agent": "Warning" if warn else AGENT_NAMES[node],
                     "text": note(line)})
    return rows


def metrics_view(state: ResearchState, elapsed: float, max_revisions: int | None = None) -> dict:
    """max_revisions is the run's own limit (None for runs saved before it was recorded)."""
    counts = report.verification_counts(state)
    total = sum(counts.values())
    found = next((l for l in state.log if l.startswith("Search:")), "")
    m = re.search(r"(\d+) results", found)
    full_text = {ch.paper_id for ch in state.chunks if ch.section != "abstract"}
    return {"found": int(m.group(1)) if m else len(state.papers), "selected": len(state.papers),
            "full_text": len(full_text), "passages": len(state.chunks),
            "supported": counts["supported"], "claims": total,
            "supported_pct": round(100 * counts["supported"] / total) if total else 0,
            "revisions": state.revision_count, "max_revisions": max_revisions,
            "time": fmt_seconds(elapsed), "words": len(state.final_summary.split()),
            "mine": sum(user_sources.is_user(p.paper_id) for p in state.papers)}


def run_view(record: dict) -> dict:
    state: ResearchState = record["state"]
    model = record.get("model") or ""
    return {
        "id": record["id"], "question": record.get("title") or state.question, "created": record["created"],
        "model": model, "model_name": config.MODELS.get(model, {}).get("name", ""),
        "updated": bool(record.get("updated")), "elapsed": fmt_seconds(record["elapsed"]),
        "example": bool(record.get("example")), "featured": bool(record.get("featured") or record.get("example")),
        "incomplete": "incomplete" in (record.get("note") or ""),
        "agents": agents_view(record.get("agents") or {}, state.log),
        "metrics": metrics_view(state, record["elapsed"], (record.get("settings") or {}).get("max_revisions")), "summary": summary_view(state),
        "papers": papers_view(state), "comparison": comparison_view(state),
        "verification": verification_view(state),
        "reader": [{"title": next((p.title for p in state.papers if p.paper_id == i.paper_id), i.paper_id),
                    "authors": next((authors_short(p) for p in state.papers if p.paper_id == i.paper_id), ""),
                    "year": next((p.year for p in state.papers if p.paper_id == i.paper_id), None),
                    "problem": i.problem, "method": i.method, "dataset": i.dataset, "metrics": i.metrics,
                    "findings": i.key_findings} for i in state.infos],
        "log": log_view(state, record.get("agents") or {}),
        "conversation": [{**m, "text": cite(m.get("text", ""), state.papers)} for m in record.get("conversation", [])],
    }


def source_view(p: Paper) -> dict:
    return {"id": p.paper_id, "title": p.title, "kind": "Link" if p.pdf_url else "PDF", "status": "ready"}


# ---------------------------------------------------------------- background jobs

# The server's own settings, as .env set them: a run's choices never change these.
_DEFAULTS = {"LLM_PROVIDER": config.LLM_PROVIDER, "SUMMARY_LENGTH": config.SUMMARY_LENGTH,
             "MAX_PAPERS": config.MAX_PAPERS, "MAX_REVISIONS": config.MAX_REVISIONS}


@contextmanager
def _settings(s: "Settings"):
    """Applies one run's choices for as long as it runs, then puts the defaults back. The agents read
    config, and only one job runs at a time, so this cannot leak into another run."""
    try:
        if s.model in config.MODELS:
            llm.set_model(s.model)
        if s.length in config.SUMMARY_LENGTHS:
            config.SUMMARY_LENGTH = s.length
        if s.max_papers:
            config.MAX_PAPERS = max(3, min(12, s.max_papers))
        if s.max_revisions is not None:
            config.MAX_REVISIONS = max(0, min(3, s.max_revisions))
        llm.FRESH = s.fresh
        yield {"length": config.SUMMARY_LENGTH, "max_papers": config.MAX_PAPERS,
               "max_revisions": config.MAX_REVISIONS}
    finally:
        for key, value in _DEFAULTS.items():
            setattr(config, key, value)
        llm.FRESH = False


def _active_job() -> dict | None:
    return next((j for j in reversed(list(_JOBS.values())) if j["status"] == "running"), None)


def _start_job(kind: str, work, question: str = "", target: str | None = None) -> str:
    """Starts `work` in a background thread. Only one job runs at a time: a second one gets 409,
    so the interface never shows progress for a job that is only waiting for the first."""
    with _START:
        if _active_job() is not None:
            raise HTTPException(409, BUSY)
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "kind": kind, "status": "running", "agents": agents_view(runner.new_agents()),
               "elapsed": "0s", "run_id": None, "error": "", "notice": "", "question": question,
               "target": target, "started": time.time()}
        _JOBS[job_id] = job

    def target():
        with _LOCK:
            llm.reset_served()
            try:
                job["run_id"] = work(job)  # sets job["notice"] while the run's model choice still applies
                job["status"] = "done"
            except Exception as e:  # LLM quota, network error etc.: shown in the interface
                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"

    threading.Thread(target=target, daemon=True).start()
    return job_id


def _progress(job: dict):
    def on_update(agents: dict, elapsed: float):
        job["agents"], job["elapsed"] = agents_view(agents), fmt_seconds(elapsed)
    return on_update


# ---------------------------------------------------------------- endpoints

class Settings(BaseModel):
    model: str = ""
    length: str = ""
    max_papers: int = 0
    max_revisions: int | None = None
    fresh: bool = False  # ask the models again instead of reusing cached answers


class ResearchRequest(Settings):
    question: str
    title: str = ""  # a name the user gave the research before it started
    source_ids: list[str] = []
    only_mine: bool = False


class AskRequest(BaseModel):
    text: str
    model: str = ""


class SourcesRequest(Settings):
    source_ids: list[str]


class LinkRequest(BaseModel):
    link: str


class RenameRequest(BaseModel):
    title: str


def _record(run_id: str) -> dict:
    record = history.load(run_id)
    if record is None:
        raise HTTPException(404, "Research not found")
    return record


@app.get("/api/models")
def models():
    return {"current": config.PROVIDER_TO_MODEL.get(_DEFAULTS["LLM_PROVIDER"], "gemini-flash"),
            "settings": {"length": _DEFAULTS["SUMMARY_LENGTH"], "max_papers": _DEFAULTS["MAX_PAPERS"],
                         "max_revisions": _DEFAULTS["MAX_REVISIONS"]},
            "models": [{"id": mid, "name": m["name"], "short": m["short"], "about": m["about"], "limit": m["limit"],
                        "remaining": llm.remaining(mid), "has_key": llm.has_key(mid)}
                       for mid, m in config.MODELS.items()]}


@app.get("/api/runs")
def runs():
    from datetime import datetime
    out = []
    for r in history.list_runs(limit=200):
        group = history.group_of(r["created"])
        t = datetime.fromisoformat(r["created"])
        when = t.strftime("%H:%M") if group in ("Today", "Yesterday") else \
            t.strftime("%A") if group == "Previous 7 days" else t.strftime("%d %b")
        out.append({**r, "group": group, "date": when,
                    "model_short": config.MODELS.get(r.get("model") or "", {}).get("short", "")})
    return out


class FeatureRequest(BaseModel):
    featured: bool


EXAMPLE_READ_ONLY = "Example research cannot be changed. Start a new research to make your own."


def _own(run_id: str) -> dict:
    """A run of the user's own: examples are read-only."""
    record = _record(run_id)
    if record.get("example"):
        raise HTTPException(403, EXAMPLE_READ_ONLY)
    return record


@app.get("/api/featured")
def featured():
    """Featured research: the runs the user pinned, then the examples that come with the project."""
    pinned = [r for r in history.list_runs(limit=500) if r["featured"]]
    return pinned + history.examples()


@app.post("/api/runs/{run_id}/feature")
def feature(run_id: str, body: FeatureRequest):
    _own(run_id)
    history.update(run_id, featured=body.featured)
    return {"ok": True}


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    return run_view(_record(run_id))


@app.post("/api/runs/{run_id}/rename")
def rename(run_id: str, body: RenameRequest):
    _own(run_id)
    if not body.title.strip() or not history.rename(run_id, body.title):
        raise HTTPException(400, "Could not rename")
    return {"ok": True}


@app.delete("/api/runs/{run_id}")
def delete(run_id: str):
    if history.is_example(run_id):
        raise HTTPException(403, EXAMPLE_READ_ONLY)
    history.delete(run_id)
    return {"ok": True}


@app.get("/api/runs/{run_id}/export/{kind}")
def export(run_id: str, kind: str):
    record = _record(run_id)
    title = record.get("title") or record["state"].question
    state = record["state"].model_copy(update={"question": title})  # a renamed run exports under its new title
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    name = (slug if len(slug) <= 60 else slug[:61].rsplit("-", 1)[0]) or "researchmind-report"  # whole words

    def attachment(ext: str) -> dict:
        return {"Content-Disposition": f'attachment; filename="{name}.{ext}"'}

    if kind == "md":
        return Response(report.to_markdown(state), media_type="text/markdown", headers=attachment("md"))
    if kind == "pdf":
        return Response(report.to_pdf(state), media_type="application/pdf", headers=attachment("pdf"))
    if kind == "bib":
        return Response(report.to_bibtex(state.papers), media_type="application/x-bibtex",
                        headers={"Content-Disposition": f'attachment; filename="{name}-references.bib"'})
    raise HTTPException(404, "Unknown format")


@app.post("/api/research")
def research(body: ResearchRequest):
    if not body.question.strip():
        raise HTTPException(400, "Please enter a research question.")
    mine = _sources(body.source_ids)

    def work(job):
        with _settings(body) as chosen:
            state = ResearchState(question=body.question.strip(), user_papers=mine)
            start = "planner"
            if body.only_mine and mine:
                state, start = state.model_copy(update={"papers": mine}), "ingest"
            result, elapsed, agents = runner.run(state, start, _progress(job))
            job["notice"] = llm.fallback_note()
            run_id = history.save(result, elapsed, agents, model=llm.current_model(), note=job["notice"],
                                  settings=chosen)
            if body.title.strip():
                history.rename(run_id, body.title.strip())
            return run_id

    return {"job_id": _start_job("research", work, question=body.question.strip())}


@app.get("/api/jobs/active")
def active_job():
    """The job that is running now, if any: lets the interface pick it up again after a reload."""
    return {"job": _active_job()}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in _JOBS:
        raise HTTPException(404, "Job not found")
    return _JOBS[job_id]


@app.post("/api/runs/{run_id}/ask")
def ask(run_id: str, body: AskRequest):
    record = _record(run_id)
    if not body.text.strip():
        raise HTTPException(400, "Empty question")
    if _active_job() is not None or not _LOCK.acquire(blocking=False):  # never wait silently behind a run
        raise HTTPException(409, BUSY)
    try:
        if body.model in config.MODELS:
            llm.set_model(body.model)
        llm.reset_served()
        try:
            answer = followup.answer(record["state"], body.text.strip(), record.get("conversation") or [])
        except RuntimeError as e:
            raise HTTPException(503, f"The follow-up could not be answered: {e}")
        history.add_messages(run_id, {"role": "user", "text": body.text.strip()}, answer)
        notice = llm.fallback_note()
    finally:
        config.LLM_PROVIDER = _DEFAULTS["LLM_PROVIDER"]
        _LOCK.release()
    return {"run": run_view(_record(run_id)), "notice": notice}


@app.post("/api/runs/{run_id}/sources")
def add_sources(run_id: str, body: SourcesRequest):
    record = _own(run_id)
    papers = _sources(body.source_ids)
    if not papers:
        raise HTTPException(400, "No ready sources")

    def work(job):
        with _settings(body) as chosen:
            state = graph.add_sources(record["state"], papers)
            if state is not record["state"]:
                state = ResearchState(**graph.build_graph("comparison").invoke(state))
                history.update(run_id, state=state, updated=True, settings=chosen)
            job["notice"] = llm.fallback_note()
        return run_id

    return {"job_id": _start_job("sources", work, question=record["state"].question, target=run_id)}


@app.post("/api/sources/upload")
async def upload(file: UploadFile = File(...)):
    try:
        # read one byte past the limit: enough to refuse a huge file without holding all of it
        data = await file.read(user_sources.pdf_parser.MAX_PDF_BYTES + 1)
        paper = user_sources.from_upload(file.filename or "paper.pdf", data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _keep_source(paper)
    return source_view(paper)


@app.post("/api/sources/link")
def link(body: LinkRequest):
    try:
        paper = user_sources.from_link(body.link)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _keep_source(paper)
    return source_view(paper)


# ---------------------------------------------------------------- the built web app (optional)

_DIST = Path(os.getenv("RESEARCHMIND_WEB_DIST", str(config.ROOT.parent / "researchmind-web" / "dist")))
if (_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def web(path: str):
        file = (_DIST / path).resolve()
        if path and file.is_file() and _DIST.resolve() in file.parents:
            return FileResponse(file)
        return FileResponse(_DIST / "index.html")
