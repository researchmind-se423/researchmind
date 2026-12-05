"""Run history: saved on disk, listed newest first, reopened without LLM calls."""
import history
from state import Paper, ResearchState


def test_save_list_load_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    s1 = ResearchState(question="First question?", papers=[Paper(paper_id="arxiv:1", title="A")],
                       final_summary="X [arxiv:1].")
    id1 = history.save(s1, 12.5, {"planner": {"seconds": 1.0, "lines": ["Planner: 3 sub-queries"]}})
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    runs = history.list_runs()
    assert [r["id"] for r in runs] == [id1] and runs[0]["papers"] == 1
    rec = history.load(id1)
    assert rec["state"].final_summary == "X [arxiv:1]." and rec["elapsed"] == 12.5
    assert rec["agents"]["planner"]["lines"] == ["Planner: 3 sub-queries"]
    assert history.load("../../etc/passwd") is None and history.load("missing") is None
    history.delete(id1)
    assert history.list_runs() == []
