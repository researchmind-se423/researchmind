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
    assert runs[0]["claims"] == 0 and runs[0]["supported"] == 0
    rec = history.load(id1)
    assert rec["state"].final_summary == "X [arxiv:1]." and rec["elapsed"] == 12.5
    assert rec["agents"]["planner"]["lines"] == ["Planner: 3 sub-queries"]
    assert history.load("../../etc/passwd") is None and history.load("missing") is None
    history.delete(id1)
    assert history.list_runs() == []


def test_rename_messages_and_groups(tmp_path, monkeypatch):
    from datetime import datetime
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    run_id = history.save(ResearchState(question="Q?"), 1.0, model="gemini-lite")
    assert history.rename(run_id, "  My title ")
    assert history.list_runs()[0]["question"] == "My title" and history.list_runs()[0]["model"] == "gemini-lite"
    history.add_messages(run_id, {"role": "user", "text": "a"}, {"role": "assistant", "text": "b"})
    history.add_messages(run_id, {"role": "user", "text": "c"})
    assert [m["text"] for m in history.load(run_id)["conversation"]] == ["a", "b", "c"]
    assert history.update(run_id, state=ResearchState(question="Q?", final_summary="new"))
    assert history.load(run_id)["state"].final_summary == "new"
    assert not history.rename("missing", "x")
    now = datetime(2026, 12, 5, 12)
    assert history.group_of("2026-12-05T09:00:00", now) == "Today"
    assert history.group_of("2026-12-04T23:00:00", now) == "Yesterday"
    assert history.group_of("2026-11-30T10:00:00", now) == "Previous 7 days"
    assert history.group_of("2026-10-01T10:00:00", now) == "Older"
    assert history.group_of("garbage", now) == "Older"
