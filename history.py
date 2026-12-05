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


def save(state: ResearchState, elapsed: float, agents: dict | None = None) -> str:
    """Saves a finished run and returns its id."""
    created = datetime.now()
    run_id = f"{created:%Y%m%d-%H%M%S}-{_slug(state.question)}"
    record = {
        "id": run_id,
        "created": created.isoformat(timespec="seconds"),
        "elapsed": elapsed,
        "summary_length": config.SUMMARY_LENGTH,
        "agents": agents or {},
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
            runs.append({"id": record["id"], "question": record["state"]["question"],
                         "created": record["created"], "papers": len(record["state"].get("papers", []))})
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if len(runs) >= limit:
            break
    return runs


def delete(run_id: str) -> None:
    (_dir() / f"{Path(run_id).name}.json").unlink(missing_ok=True)
