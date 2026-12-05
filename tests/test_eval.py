"""Helper functions of the evaluation script and the baseline check (no network)."""
from eval import run_eval as ev
from state import Paper, Verdict


def test_label_counts_and_support_rate():
    vs = [Verdict(claim_id=1, label="supported"), {"label": "partial"}, Verdict(claim_id=3, label="supported")]
    c = ev.label_counts(vs)
    assert c == {"supported": 2, "partial": 1, "unsupported": 0}
    assert ev.support_rate(c) == 0.667
    assert ev.support_rate({"supported": 0, "partial": 0, "unsupported": 0}) is None


def test_title_matching():
    assert ev.best_title_match("Attention Is All You Need", ["Attention is all you need.", "Other"]) == 1.0
    assert ev.best_title_match("A Made Up Paper About Cats", ["Attention is all you need"]) < ev.TITLE_MATCH
    assert ev.best_title_match("x", []) == 0.0


def test_relevance_stats():
    assert ev.relevance_stats([2, 1, 0, 2]) == {"mean": 1.25, "relevant_at_k": 0.75, "highly_relevant_at_k": 0.5}
    assert ev.relevance_stats([])["mean"] is None


def test_baseline_detects_invented_reference(monkeypatch):
    monkeypatch.setattr(ev.llm, "generate_json", lambda p, s="": {"summary": "s", "references": [
        {"title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "year": 2020},
        {"title": "Quantum Hallucination Suppression via Banana Graphs", "year": 2021},
    ]})

    def fake_titles(title):
        if "Knowledge-Intensive" in title:
            return ["Retrieval-augmented generation for knowledge-intensive NLP tasks"]
        return ["Graph neural networks for hallucination detection"]

    monkeypatch.setattr(ev, "openalex_titles", fake_titles)
    out = ev.baseline_no_rag("q")
    assert [r["exists"] for r in out["references"]] == [True, False]
    assert out["exist_rate"] == 0.5


def test_judge_relevance_clamps_and_filters(monkeypatch):
    papers = [Paper(paper_id="a", title="A"), Paper(paper_id="b", title="B")]
    seen = {}

    def fake(prompt, system=""):
        seen["model"] = ev.config.GEMINI_MODEL
        return {"ratings": [{"paper_id": "a", "score": 5}, {"paper_id": "b", "score": "1"},
                            {"paper_id": "zzz", "score": 2}]}

    monkeypatch.setattr(ev.llm, "generate_json", fake)
    assert ev.judge_relevance("q", papers) == {"a": 2, "b": 1}
    assert seen["model"] == ev.JUDGE_MODEL and ev.config.GEMINI_MODEL != ev.JUDGE_MODEL


def test_summary_markdown_renders():
    r = {"question": "q", "seconds": 60.0, "papers": 6, "full_text": 4, "revisions": 1,
         "first_draft_support": 0.6, "final_support": 1.0, "independent_support": 0.9, "dropped_claims": 0,
         "baseline": {"exist_rate": 0.4},
         "relevance": {k: {"mean": 1.5, "relevant_at_k": 1.0, "highly_relevant_at_k": 0.5}
                       for k in ("system", "lexical_only", "semantic")}}
    md = ev.summary_markdown([r])
    assert "| 60% | 100% | 90% | 1 | 0 | 40% |" in md and "_to be measured_" in md
