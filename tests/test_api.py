"""Web API: view models of a saved run and the endpoints that need no LLM."""
from fastapi.testclient import TestClient

import api
import history
from state import Chunk, Claim, Paper, PaperInfo, ResearchState, Verdict


def _state():
    papers = [Paper(paper_id="arxiv:1", title="A", authors=["Chaitanya, K.", "B"], year=2020, relevance=2.0,
                    source="arxiv"),
              Paper(paper_id="user:ab", title="Mine", source="your source", pdf_url="https://x.org/a.pdf")]
    chunks = [Chunk(chunk_id="arxiv:1#method-0", paper_id="arxiv:1", section="method", text="Local loss.")]
    return ResearchState(
        question="Q?", papers=papers, chunks=chunks,
        infos=[PaperInfo(paper_id="arxiv:1", method="Local loss")],
        comparison_table="| Paper | Year |\n|---|---|\n| A [arxiv:1] | 2020 |\n\n**Observations**\n\n- Shared data [arxiv:1] [user:ab]",
        claims=[Claim(claim_id=1, text="A uses a local loss.", chunk_ids=["arxiv:1#method-0"], section="Overview")],
        verdicts=[Verdict(claim_id=1, label="supported")],
        final_summary="### Overview\n\nA uses a local loss [arxiv:1].\n\nSecond paragraph [user:ab].",
        log=["Planner: 4 sub-queries", "Search: 63 results -> 8 papers selected", "Warning: s2 failed",
             "Writer (first draft): 1 claims", "Critic: 1 supported"])


def test_run_view(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    run_id = history.save(_state(), 77, {"planner": {"status": "done", "seconds": 2, "lines": ["Planner: 4 sub-queries"]}},
                          model="gemini-lite")
    view = api.run_view(history.load(run_id))
    assert view["summary"] == [{"title": "Overview", "paragraphs": ["A uses a local loss [1].", "Second paragraph [2]."]}]
    assert view["comparison"] == {"header": ["Paper", "Year"], "rows": [["A [1]", "2020"]],
                                  "observations": ["Shared data [1] [2]"]}
    assert view["papers"][0]["authors"] == "Chaitanya, K. et al." and view["papers"][0]["source"] == "arXiv"
    assert view["papers"][1]["score"] == "Your source" and view["papers"][1]["url"] == "https://x.org/a.pdf"
    g = view["verification"]["groups"][0]
    assert g["section"] == "Overview" and g["claims"][0]["sources"] == [1] and g["coverage"] == "1 of 1 cite passages"
    assert view["metrics"]["found"] == 63 and view["metrics"]["mine"] == 1 and view["elapsed"] == "1:17"
    assert view["agents"][0]["detail"] == "4 sub-queries" and view["agents"][0]["time"] == "2s"
    assert [r["agent"] for r in view["log"]] == ["Planner", "Search", "Warning", "Writer", "Critic"]
    assert view["model_name"].startswith("Gemini")


def test_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    run_id = history.save(_state(), 10)
    client = TestClient(api.app)
    assert client.get("/api/runs").json()[0]["id"] == run_id
    assert client.get(f"/api/runs/{run_id}").json()["question"] == "Q?"
    assert client.post(f"/api/runs/{run_id}/rename", json={"title": "New"}).status_code == 200
    assert client.get("/api/runs").json()[0]["question"] == "New"
    assert client.get(f"/api/runs/{run_id}/export/bib").text.startswith("@article")
    md = client.get(f"/api/runs/{run_id}/export/md")
    assert md.status_code == 200 and 'filename="new.md"' in md.headers["content-disposition"]
    assert "**Question:** New" in md.text  # the renamed title heads the export
    assert 'filename="new-references.bib"' in client.get(f"/api/runs/{run_id}/export/bib").headers["content-disposition"]
    assert client.get("/api/runs/missing").status_code == 404
    assert client.post("/api/sources/upload", files={"file": ("x.pdf", b"<html>")}).status_code == 400
    assert {m["id"] for m in client.get("/api/models").json()["models"]} == {"gemini-flash", "gemini-lite", "gpt-oss"}
    assert client.post("/api/research", json={"question": " "}).status_code == 400
    client.delete(f"/api/runs/{run_id}")
    assert client.get("/api/runs").json() == []


def test_agents_view_from_log_only():
    agents = api.agents_view({}, ["Planner: 4 sub-queries", "Reader: full text for 7/8 papers, 363 chunks",
                                  "Warning: PDF not available"])
    ingest = next(a for a in agents if a["id"] == "ingest")
    assert ingest["status"] == "done" and ingest["warning"] == "PDF not available"


def test_one_job_at_a_time_and_active_job(tmp_path, monkeypatch):
    """A second research, sources job or follow-up while a job runs gets 409 instead of waiting
    silently; the running job can be found again (e.g. after the page was reloaded)."""
    import threading
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(api, "_JOBS", {})
    run_id = history.save(_state(), 10)
    release = threading.Event()

    def slow_run(state, start, on_update):
        release.wait(5)
        return state, 1.0, {}

    monkeypatch.setattr(api.runner, "run", slow_run)
    client = TestClient(api.app)
    assert client.get("/api/jobs/active").json() == {"job": None}

    job_id = client.post("/api/research", json={"question": "First?"}).json()["job_id"]
    active = client.get("/api/jobs/active").json()["job"]
    assert active["id"] == job_id and active["question"] == "First?" and active["started"] > 0

    second = client.post("/api/research", json={"question": "Second?"})
    assert second.status_code == 409 and "still running" in second.json()["detail"]
    assert client.post(f"/api/runs/{run_id}/ask", json={"text": "Why?"}).status_code == 409

    release.set()
    for _ in range(100):
        if client.get(f"/api/jobs/{job_id}").json()["status"] != "running":
            break
        threading.Event().wait(0.05)
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"
    assert client.get("/api/jobs/active").json() == {"job": None}


def test_run_settings_stay_with_the_run(tmp_path, monkeypatch):
    """A run's choices (model, length, papers, revisions) apply only while it runs: the server's
    defaults stay as they were, and the report shows the run's own revision limit."""
    import config
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(api, "_JOBS", {})
    seen = {}

    def fake_run(state, start, on_update):
        seen.update(papers=config.MAX_PAPERS, revisions=config.MAX_REVISIONS, length=config.SUMMARY_LENGTH,
                    provider=config.LLM_PROVIDER, fresh=api.llm.FRESH)
        api.llm.SERVED.add("groq")  # the chosen model answered: no fallback notice
        return state, 1.0, {}

    monkeypatch.setattr(api.runner, "run", fake_run)
    client = TestClient(api.app)
    before = client.get("/api/models").json()
    job_id = client.post("/api/research", json={"question": "Q?", "model": "gpt-oss", "length": "short",
                                                "max_papers": 3, "max_revisions": 0,
                                                "fresh": True, "title": " My run "}).json()["job_id"]
    for _ in range(100):
        if client.get(f"/api/jobs/{job_id}").json()["status"] != "running":
            break
        threading_wait(0.05)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done" and job["notice"] == ""
    assert seen == {"papers": 3, "revisions": 0, "length": "short", "provider": "groq", "fresh": True}
    assert api.llm.FRESH is False
    assert client.get("/api/models").json()["settings"] == before["settings"]
    assert client.get("/api/models").json()["current"] == before["current"]
    assert config.MAX_REVISIONS == api._DEFAULTS["MAX_REVISIONS"]
    run = client.get(f"/api/runs/{job['run_id']}").json()
    assert run["metrics"]["max_revisions"] == 0
    assert run["question"] == "My run"  # the name given before the start


def test_old_runs_have_no_revision_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    run_id = history.save(_state(), 10)
    assert api.run_view(history.load(run_id))["metrics"]["max_revisions"] is None


def threading_wait(seconds):
    import threading
    threading.Event().wait(seconds)


def test_user_sources_survive_a_restart_and_unknown_ones_are_refused(tmp_path, monkeypatch):
    from state import Paper
    monkeypatch.setattr(api, "_SOURCES_DIR", tmp_path / "src")
    paper = Paper(paper_id="user:abc123", title="Mine", abstract="x", source="your source")
    api._keep_source(paper)  # what an upload or a link does
    assert api._sources(["user:abc123"])[0].title == "Mine"  # read back from disk, as after a restart
    client = TestClient(api.app)
    for ids in (["user:gone"], ["../../x"], ["arxiv:1"]):
        r = client.post("/api/research", json={"question": "Q?", "source_ids": ids})
        assert r.status_code == 400 and "add them again" in r.json()["detail"]


def test_featured_examples_are_read_only_and_runs_can_be_pinned(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(history, "FEATURED_DIR", tmp_path / "featured")
    monkeypatch.setattr(history, "EXAMPLE_CHATS_DIR", tmp_path / "chats")
    (tmp_path / "featured").mkdir()
    own = history.save(_state(), 10)
    example = {"id": "example-q", "created": "2026-12-06T10:00:00", "elapsed": 5, "title": "", "conversation": [],
               "state": _state().model_dump()}
    (tmp_path / "featured" / "example-q.json").write_text(json.dumps(example), encoding="utf-8")
    client = TestClient(api.app)

    feat = client.get("/api/featured").json()
    assert [(r["id"], r["example"]) for r in feat] == [("example-q", True)]
    assert client.get("/api/runs/example-q").json()["example"] is True
    assert [r["id"] for r in client.get("/api/runs").json()] == [own]  # examples are not the user's runs

    for r in (client.post("/api/runs/example-q/rename", json={"title": "x"}), client.delete("/api/runs/example-q"),
              client.post("/api/runs/example-q/feature", json={"featured": True})):
        assert r.status_code == 403
    assert (tmp_path / "featured" / "example-q.json").exists()

    history.add_messages("example-q", {"role": "user", "text": "Why?"})  # what the chat does
    assert history.load("example-q")["conversation"][0]["text"] == "Why?"
    assert json.loads((tmp_path / "featured" / "example-q.json").read_text(encoding="utf-8"))["conversation"] == []

    assert client.post(f"/api/runs/{own}/feature", json={"featured": True}).status_code == 200
    assert [r["id"] for r in client.get("/api/featured").json()] == [own, "example-q"]
    assert client.get(f"/api/runs/{own}").json()["featured"] is True
    client.post(f"/api/runs/{own}/feature", json={"featured": False})
    assert [r["id"] for r in client.get("/api/featured").json()] == ["example-q"]


def test_the_bundled_examples_load(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "EXAMPLE_CHATS_DIR", tmp_path)  # not the chats asked on this computer
    examples = history.examples()
    assert len(examples) >= 3
    for e in examples:
        record = history.load(e["id"])
        assert record["example"] and record["state"].final_summary and record["conversation"] == []
