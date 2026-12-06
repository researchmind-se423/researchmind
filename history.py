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
# Example runs that come with the project: shown as featured research, read-only. Questions asked
# about them in the chat are kept apart (EXAMPLE_CHATS_DIR) so the example files never change.
FEATURED_DIR = config.ROOT / "featured"
EXAMPLE_CHATS_DIR = config.CACHE_DIR / "example_chats"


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


def is_example(run_id: str) -> bool:
    name = Path(run_id).name
    return not (_dir() / f"{name}.json").exists() and (FEATURED_DIR / f"{name}.json").exists()


def load(run_id: str) -> dict | None:
    """The saved record (state as a ResearchState), or None if it is missing or unreadable.
    Example runs are found too; they carry "example": True."""
    name = Path(run_id).name
    example = is_example(name)
    path = (FEATURED_DIR if example else _dir()) / f"{name}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        record["state"] = ResearchState(**record["state"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if example:
        record["example"] = True
        chat = EXAMPLE_CHATS_DIR / f"{name}.json"
        record["conversation"] = json.loads(chat.read_text(encoding="utf-8")) if chat.exists() else []
    return record


def _summary(record: dict) -> dict:
    verdicts = record["state"].get("verdicts") or []
    return {"id": record["id"], "question": record.get("title") or record["state"]["question"],
            "created": record["created"], "papers": len(record["state"].get("papers", [])),
            "model": record.get("model", ""), "claims": len(verdicts),
            "supported": sum(v.get("label") == "supported" for v in verdicts),
            "featured": bool(record.get("featured")), "example": False}


def list_runs(limit: int = 20) -> list[dict]:
    """The latest runs first: id, question, created, paper count. Unreadable files are skipped."""
    runs = []
    for path in sorted(_dir().glob("*.json"), reverse=True):
        try:
            runs.append(_summary(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if len(runs) >= limit:
            break
    return runs


def examples() -> list[dict]:
    """The example runs that come with the project, as list entries."""
    out = []
    for path in sorted(FEATURED_DIR.glob("*.json")) if FEATURED_DIR.exists() else []:
        try:
            out.append({**_summary(json.loads(path.read_text(encoding="utf-8"))), "featured": True, "example": True})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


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
    conversation = record.get("conversation", []) + list(messages)
    if record.get("example"):
        EXAMPLE_CHATS_DIR.mkdir(parents=True, exist_ok=True)
        (EXAMPLE_CHATS_DIR / f"{Path(run_id).name}.json").write_text(json.dumps(conversation, ensure_ascii=False),
                                                                     encoding="utf-8")
        return True
    return update(run_id, conversation=conversation)


def group_of(created: str, today: datetime | None = None) -> str:
    """Sidebar group of a run: Today, Yesterday, Previous 7 days or Older."""
    today = (today or datetime.now()).date()
    try:
        days = (today - datetime.fromisoformat(created).date()).days
    except ValueError:
        return "Older"
    return "Today" if days <= 0 else "Yesterday" if days == 1 else "Previous 7 days" if days <= 7 else "Older"
