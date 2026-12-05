"""ResearchMind evaluation.

Run:  .\\.venv\\Scripts\\python.exe -m eval.run_eval [--limit N] [--questions file.json]

The three criteria from the proposal:
1. Citation accuracy
   - The Critic's results in every round (first draft -> final): the effect of the revision loop
   - Independent judge: the claims of the final summary are re-verified with a DIFFERENT model than
     the Writer/Critic (to reduce the bias of a model approving itself)
   - Baseline: the same question is asked to a plain LLM without RAG; we check whether the
     references it gives really exist on OpenAlex (fabricated reference rate)
2. Paper relevance: the judge model scores each paper 0-2 against the question. On the same
   candidate pool, semantic + keyword ranking is compared with keyword-only ranking (ablation).
3. Time: system time per question. The manual search time is measured by the team and added to the report.

Outputs go to eval/results/<date>/: results.json, summary.md and, for manual checks,
claims_for_manual_check.csv and papers_for_manual_check.csv.
"""
import argparse
import csv
import difflib
import json
import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import requests

import config
import graph
import llm
import rag
from agents import critic, search
from agents.writer import all_chunks, paper_of
from state import Paper, ResearchState
from tools import arxiv_api, openalex, semantic_scholar

ROOT = Path(__file__).parent
JUDGE_MODEL = "gemini-3.6-flash"  # the Writer/Critic use gemini-3.5-flash
TITLE_MATCH = 0.85

RELEVANCE_SYSTEM = (
    "You judge search results for a literature review. Rate each paper's relevance to the "
    "research question from its title and abstract: 2 = directly addresses the question, "
    "1 = related but only partially or indirectly, 0 = not relevant."
)
BASELINE_SYSTEM = "You are a helpful research assistant."


@contextmanager
def using_model(model: str):
    """Temporarily switches the Gemini model for judge calls (the cache key includes the model)."""
    old = config.GEMINI_MODEL
    config.GEMINI_MODEL = model
    try:
        yield
    finally:
        config.GEMINI_MODEL = old


# ------------------------------------------------------------------ helpers (tested)
def label_counts(verdicts) -> dict[str, int]:
    out = {"supported": 0, "partial": 0, "unsupported": 0}
    for v in verdicts:
        label = v.label if hasattr(v, "label") else v["label"]
        out[label] += 1
    return out


def support_rate(counts: dict[str, int]) -> float | None:
    total = sum(counts.values())
    return round(counts["supported"] / total, 3) if total else None


def norm_title(t: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def best_title_match(title: str, candidates: list[str]) -> float:
    a = norm_title(title)
    return max((difflib.SequenceMatcher(None, a, norm_title(c)).ratio() for c in candidates), default=0.0)


def relevance_stats(scores: list[int]) -> dict:
    if not scores:
        return {"mean": None, "relevant_at_k": None, "highly_relevant_at_k": None}
    return {
        "mean": round(sum(scores) / len(scores), 3),
        "relevant_at_k": round(sum(s >= 1 for s in scores) / len(scores), 3),
        "highly_relevant_at_k": round(sum(s == 2 for s in scores) / len(scores), 3),
    }


# ------------------------------------------------------------------ measurements
def run_system(question: str) -> tuple[ResearchState, float, list[dict]]:
    """Runs the pipeline and records the Critic's label counts in every round."""
    rounds, values = [], None
    start = time.time()
    for mode, chunk in graph.build_graph().stream(ResearchState(question=question),
                                                  stream_mode=["updates", "values"]):
        if mode == "values":
            values = chunk
        elif "critic" in chunk and (chunk["critic"] or {}).get("verdicts"):
            rounds.append(label_counts(chunk["critic"]["verdicts"]))
    return ResearchState(**values), round(time.time() - start, 1), rounds


def judge_relevance(question: str, papers: list[Paper]) -> dict[str, int]:
    if not papers:
        return {}
    listing = "\n\n".join(f"[{p.paper_id}] {p.title}\n{p.abstract[:1200]}" for p in papers)
    prompt = (f"Research question: {question}\n\nPapers:\n{listing}\n\n"
              'Return JSON: {"ratings": [{"paper_id": "...", "score": 0}]}')
    with using_model(JUDGE_MODEL):
        data = llm.generate_json(prompt, RELEVANCE_SYSTEM)
    out = {}
    for r in (data.get("ratings") if isinstance(data, dict) else []) or []:
        if isinstance(r, dict) and r.get("paper_id") in {p.paper_id for p in papers}:
            try:
                out[r["paper_id"]] = max(0, min(2, int(r.get("score", 0))))
            except (TypeError, ValueError):
                pass
    return out


def ranking_ablation(state: ResearchState) -> tuple[list[Paper], list[Paper]]:
    """Ranks the same candidate pool (from the cache) two ways: keyword-only and semantic + keyword."""
    pools = []
    for q in state.sub_queries:
        for fn, n in ((openalex.search, 10), (semantic_scholar.search, 10), (arxiv_api.search, 8)):
            try:
                pools.append(fn(q, n))
            except Exception:
                pools.append([])
    k = len(state.papers) or config.MAX_PAPERS
    lexical = search.rank([[p.model_copy() for p in r] for r in pools], state.keywords, k)
    semantic = search.rank([[p.model_copy() for p in r] for r in pools], state.keywords, k,
                           state.question, rag.get_embedder())
    return lexical, semantic


def independent_verification(state: ResearchState) -> dict:
    """Re-verifies the final summary's claims (except the ones removed as unsupported) with another model."""
    dropped = {v.claim_id for v in state.verdicts if v.label == "unsupported"}
    final_claims = [c for c in state.claims if c.claim_id not in dropped]
    texts = {c.chunk_id: c.text for c in all_chunks(state)}
    with using_model(JUDGE_MODEL):
        verdicts, undecided = critic.verify(final_claims, texts)
    return {"counts": label_counts(verdicts), "undecided": len(undecided),
            "verdicts": [v.model_dump() for v in verdicts]}


def openalex_titles(title: str) -> list[str]:
    """OpenAlex title search, including records without an abstract (our client drops those; here they must count)."""
    resp = requests.get(openalex.API_URL, params={"search": title, "per-page": 5, "select": "title"},
                        headers={"User-Agent": "ResearchMind-course-project"}, timeout=30)
    resp.raise_for_status()
    return [w.get("title") or "" for w in resp.json().get("results", [])]


def baseline_no_rag(question: str) -> dict:
    """Plain LLM without RAG: gives references from memory; we check whether they exist on OpenAlex."""
    prompt = (f"Write a short literature summary (about 200 words) answering: {question}\n"
              "Cite 5 real academic papers. Return JSON: "
              '{"summary": "...", "references": [{"title": "...", "year": 2020}]}')
    data = llm.generate_json(prompt, BASELINE_SYSTEM)
    refs = [r for r in (data.get("references") if isinstance(data, dict) else []) or []
            if isinstance(r, dict) and isinstance(r.get("title"), str)]
    checked = []
    for r in refs:
        try:
            found = openalex_titles(r["title"])
        except Exception:
            found = None
        score = best_title_match(r["title"], found) if found is not None else None
        checked.append({"title": r["title"], "year": r.get("year"), "match": round(score, 3) if score is not None else None,
                        "exists": None if score is None else score >= TITLE_MATCH})
    known = [c for c in checked if c["exists"] is not None]
    return {
        "references": checked,
        "exist_rate": round(sum(c["exists"] for c in known) / len(known), 3) if known else None,
    }


def evaluate(question: str) -> tuple[dict, ResearchState]:
    state, elapsed, rounds = run_system(question)
    lexical, semantic = ranking_ablation(state)
    pool = {p.paper_id: p for p in state.papers + lexical + semantic}
    try:
        scores = judge_relevance(question, list(pool.values()))
    except (ValueError, RuntimeError):
        scores = {}
    try:
        independent = independent_verification(state)
    except (ValueError, RuntimeError) as e:
        independent = {"error": type(e).__name__}
    try:
        baseline = baseline_no_rag(question)
    except (ValueError, RuntimeError) as e:
        baseline = {"error": type(e).__name__}

    full_text = {c.paper_id for c in state.chunks if c.section != "abstract"}
    result = {
        "question": question,
        "seconds": elapsed,
        "papers": len(state.papers),
        "full_text": len(full_text),
        "revisions": state.revision_count,
        "critic_rounds": rounds,
        "first_draft_support": support_rate(rounds[0]) if rounds else None,
        "final_support": support_rate(label_counts(state.verdicts)) if state.verdicts else None,
        "dropped_claims": sum(v.label == "unsupported" for v in state.verdicts),
        "final_claims": len(state.claims) - sum(v.label == "unsupported" for v in state.verdicts),
        "independent": independent,
        "independent_support": support_rate(independent["counts"]) if "counts" in independent else None,
        "relevance": {
            "system": relevance_stats([scores[p.paper_id] for p in state.papers if p.paper_id in scores]),
            "lexical_only": relevance_stats([scores[p.paper_id] for p in lexical if p.paper_id in scores]),
            "semantic": relevance_stats([scores[p.paper_id] for p in semantic if p.paper_id in scores]),
        },
        "relevance_scores": scores,
        "baseline": baseline,
        "log": state.log,
    }
    return result, state


# ------------------------------------------------------------------ outputs
def _avg(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def _pct(v):
    return "-" if v is None else f"{v * 100:.0f}%"


def summary_markdown(results: list[dict]) -> str:
    lines = ["# ResearchMind evaluation results", "",
             f"Date: {datetime.now():%Y-%m-%d %H:%M} · Questions: {len(results)} · "
             f"System model: {config.GEMINI_MODEL} · Judge model: {JUDGE_MODEL}", ""]

    lines += ["## 1. Citation accuracy", "",
              "| Question | First draft supported | Final supported (Critic) | Independent judge | Revisions | Removed claims | Baseline: real references |",
              "|---|---|---|---|---|---|---|"]
    for r in results:
        base = r["baseline"].get("exist_rate") if isinstance(r["baseline"], dict) else None
        lines.append(f"| {r['question'][:60]} | {_pct(r['first_draft_support'])} | {_pct(r['final_support'])} | "
                     f"{_pct(r['independent_support'])} | {r['revisions']} | {r['dropped_claims']} | {_pct(base)} |")
    lines.append(f"| **Average** | {_pct(_avg([r['first_draft_support'] for r in results]))} | "
                 f"{_pct(_avg([r['final_support'] for r in results]))} | "
                 f"{_pct(_avg([r['independent_support'] for r in results]))} | "
                 f"{_avg([r['revisions'] for r in results])} | "
                 f"{_avg([r['dropped_claims'] for r in results])} | "
                 f"{_pct(_avg([r['baseline'].get('exist_rate') for r in results if isinstance(r['baseline'], dict)]))} |")
    lines += ["",
              "- *Supported*: the passages a claim cites state the claim fully. All of the system's sources come "
              "from the search APIs, so the papers it cites are real by construction; the baseline column is the "
              "share of references given by a plain LLM without RAG that can be found on OpenAlex (title "
              f"similarity ≥ {TITLE_MATCH}).", ""]

    lines += ["## 2. Paper relevance (judge score 0-2)", "",
              "| Question | System mean | System relevant@k | System highly relevant@k | Lexical-only highly relevant@k | Semantic highly relevant@k |",
              "|---|---|---|---|---|---|"]
    for r in results:
        s, lx, se = r["relevance"]["system"], r["relevance"]["lexical_only"], r["relevance"]["semantic"]
        lines.append(f"| {r['question'][:60]} | {s['mean'] if s['mean'] is not None else '-'} | {_pct(s['relevant_at_k'])} | "
                     f"{_pct(s['highly_relevant_at_k'])} | {_pct(lx['highly_relevant_at_k'])} | {_pct(se['highly_relevant_at_k'])} |")
    lines.append(f"| **Average** | {_avg([r['relevance']['system']['mean'] for r in results])} | "
                 f"{_pct(_avg([r['relevance']['system']['relevant_at_k'] for r in results]))} | "
                 f"{_pct(_avg([r['relevance']['system']['highly_relevant_at_k'] for r in results]))} | "
                 f"{_pct(_avg([r['relevance']['lexical_only']['highly_relevant_at_k'] for r in results]))} | "
                 f"{_pct(_avg([r['relevance']['semantic']['highly_relevant_at_k'] for r in results]))} |")
    lines += ["", "- *relevant@k*: share of papers scored ≥1; *highly relevant@k*: share scored 2 (k = number of selected papers).",
              "- The last two columns are an ablation: the same candidate pool ranked by keyword overlap only and by "
              "semantic + keyword ranking. The system column comes from the pool at run time; it can differ from the "
              "semantic column because Semantic Scholar may or may not have answered during that run.", ""]

    lines += ["## 3. Time", "",
              "| Question | System time | Papers | Full text | Manual search time |", "|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['question'][:60]} | {r['seconds']:.0f} s | {r['papers']} | {r['full_text']} | _to be measured_ |")
    lines += ["", f"Mean system time: {_avg([r['seconds'] for r in results])} s. Questions that were run before are "
              "faster because search, PDF and LLM results come from the cache; use the longest values as the "
              "uncached time. The manual search time is to be measured by the team for the same questions.", ""]
    lines += ["## Notes", "",
              "- Support rates rely on LLM judgement; sample claims should be checked by hand with "
              "`claims_for_manual_check.csv` to confirm them.",
              "- Semantic Scholar is used without a key, so it hits its rate limit and is skipped in most runs; the "
              "candidate pool can vary slightly between runs.", ""]
    return "\n".join(lines)


def write_manual_check(out: Path, results: list[dict], states: list[ResearchState]):
    with open(out / "claims_for_manual_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question", "claim", "cited_passages", "critic_label", "judge_label", "manual_label (supported/partial/unsupported)"])
        for r, s in zip(results, states):
            texts = {c.chunk_id: c.text for c in all_chunks(s)}
            critic_l = {v.claim_id: v.label for v in s.verdicts}
            judge_l = {v["claim_id"]: v["label"] for v in r["independent"].get("verdicts", [])}
            for c in s.claims:
                passages = "\n---\n".join(f"[{cid}] {texts.get(cid, '')}" for cid in c.chunk_ids)
                w.writerow([s.question, c.text, passages, critic_l.get(c.claim_id, ""), judge_l.get(c.claim_id, ""), ""])
    with open(out / "papers_for_manual_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question", "rank", "paper_id", "title", "judge_score (0-2)", "manual_score (0-2)"])
        for r, s in zip(results, states):
            for i, p in enumerate(s.papers, 1):
                w.writerow([s.question, i, p.paper_id, p.title, r["relevance_scores"].get(p.paper_id, ""), ""])


def rebuild_summary(results_dir: Path):
    """Rebuilds summary.md from a saved results.json (no LLM calls)."""
    results = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    (results_dir / "summary.md").write_text(summary_markdown(results), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "questions.json"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--rebuild", help="rebuild summary.md of the given results folder")
    args = ap.parse_args()
    if args.rebuild:
        rebuild_summary(Path(args.rebuild))
        return
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]

    out = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M")
    out.mkdir(parents=True, exist_ok=True)
    results, states = [], []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q}", flush=True)
        try:
            r, s = evaluate(q)
        except Exception as e:  # keep going if one question fails
            print(f"   ERROR: {type(e).__name__}: {e}", flush=True)
            continue
        results.append(r)
        states.append(s)
        print(f"   {r['seconds']:.0f} s · first draft {_pct(r['first_draft_support'])} -> final {_pct(r['final_support'])} "
              f"· judge {_pct(r['independent_support'])} · baseline real references "
              f"{_pct(r['baseline'].get('exist_rate') if isinstance(r['baseline'], dict) else None)}", flush=True)
        (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    (out / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    write_manual_check(out, results, states)
    print(f"\nResults: {out}")


if __name__ == "__main__":
    main()
