"""Past research runs, kept on disk so they can be reopened instantly (no LLM calls).

Each run is one JSON file under cache/history/: the final state plus the run time and the
per-agent timings and log lines shown in the pipeline view.
"""
import json
import re
from datetime import datetime
from pathlib import Path

import config
from state import ResearchState

HISTORY_DIR = config.CACHE_DIR / "history"


def _dir() -> Path:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return HISTORY_DIR


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "run"


def save(state: ResearchState, elapsed: float, agents: dict | None = None, model: str = "",
         note: str = "", settings: dict | None = None) -> str:
    """Saves a finished run and returns its id."""
    created = datetime.now()
    run_id = f"{created:%Y%m%d-%H%M%S}-{_slug(state.question)}"
    record = {
        "id": run_id,
        "created": created.isoformat(timespec="seconds"),
        "elapsed": elapsed,
        "summary_length": config.SUMMARY_LENGTH,
        "agents": agents or {},
        "model": model,
        "settings": settings or {},
        "note": note,
        "title": "",
        "conversation": [],
        "state": state.model_dump(),
    }
    (_dir() / f"{run_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return run_id


def load(run_id: str) -> dict | None:
    """The saved record (state as a ResearchState), or None if it is missing or unreadable."""
    path = _dir() / f"{Path(run_id).name}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        record["state"] = ResearchState(**record["state"])
        return record
    except (OSError, ValueError, KeyError, TypeError):
        return None


def list_runs(limit: int = 20) -> list[dict]:
    """The latest runs first: id, question, created, paper count. Unreadable files are skipped."""
    runs = []
    for path in sorted(_dir().glob("*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            verdicts = record["state"].get("verdicts") or []
            runs.append({"id": record["id"], "question": record.get("title") or record["state"]["question"],
                         "created": record["created"], "papers": len(record["state"].get("papers", [])),
                         "model": record.get("model", ""), "claims": len(verdicts),
                         "supported": sum(v.get("label") == "supported" for v in verdicts)})
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if len(runs) >= limit:
            break
    return runs


def delete(run_id: str) -> None:
    (_dir() / f"{Path(run_id).name}.json").unlink(missing_ok=True)


def update(run_id: str, **fields) -> bool:
    """Changes fields of a saved run (a ResearchState is stored as a dict). False if it is missing."""
    path = _dir() / f"{Path(run_id).name}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for key, value in fields.items():
        record[key] = value.model_dump() if isinstance(value, ResearchState) else value
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return True


def rename(run_id: str, title: str) -> bool:
    return update(run_id, title=title.strip())


def add_messages(run_id: str, *messages: dict) -> bool:
    record = load(run_id)
    if record is None:
        return False
    return update(run_id, conversation=record.get("conversation", []) + list(messages))


def group_of(created: str, today: datetime | None = None) -> str:
    """Sidebar group of a run: Today, Yesterday, Previous 7 days or Older."""
    today = (today or datetime.now()).date()
    try:
        days = (today - datetime.fromisoformat(created).date()).days
    except ValueError:
        return "Older"
    return "Today" if days <= 0 else "Yesterday" if days == 1 else "Previous 7 days" if days <= 7 else "Older"
