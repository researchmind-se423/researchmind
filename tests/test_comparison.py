"""Comparison agent tests: no network or API key needed."""
from agents import comparison
from state import Paper, PaperInfo, ResearchState

PAPERS = [
    Paper(paper_id="arxiv:1", title="Contrastive Pretraining | for Segmentation", year=2021),
    Paper(paper_id="oa:W2", title="Pseudo-label Guided Learning", year=2023),
]
INFOS = [
    PaperInfo(paper_id="arxiv:1", method="Local and global contrastive loss on MRI volumes",
              dataset="ACDC, Prostate", metrics="Dice", key_findings="Within 8% of full supervision"),
    PaperInfo(paper_id="oa:W2", method="Patch contrastive learning with pseudo-labels",
              dataset="Three public datasets"),
]


def test_build_table_without_llm_uses_raw_fields():
    table = comparison.build_table(PAPERS, INFOS)
    lines = table.splitlines()
    assert lines[0].startswith("| Paper | Year | Approach | Dataset | Metrics | Results |")
    assert len(lines) == 4
    assert r"\|" in lines[2]                       # the | in the title is escaped
    assert lines[3].count("| - |") >= 1             # not stated -> '-'
    assert "[oa:W2]" in lines[3] and "2023" in lines[3]


def test_build_table_llm_cannot_fill_unstated_field():
    cells = {"oa:W2": {"approach": "Patch CL", "metrics": "Dice 0.9 (invented)"}}
    row = comparison.build_table(PAPERS, INFOS, cells).splitlines()[3]
    assert "Patch CL" in row and "invented" not in row


def test_long_cells_are_clipped():
    info = PaperInfo(paper_id="arxiv:1", method="word " * 200)
    row = comparison.build_table(PAPERS[:1], [info]).splitlines()[2]
    assert "…" in row and len(row) < 400


def test_node_filters_invented_ids_and_observations(monkeypatch):
    fake = {
        "rows": {"arxiv:1": {"approach": "Global+local CL", "dataset": "ACDC", "metrics": "Dice",
                             "results": "~8% gap"},
                 "arxiv:999": {"approach": "ghost paper"}},
        "observations": [
            {"text": "Both papers use contrastive learning.", "paper_ids": ["arxiv:1", "oa:W2"]},
            {"text": "Unsupported claim.", "paper_ids": ["arxiv:999"]},
            {"text": "No source at all.", "paper_ids": []},
        ],
    }
    monkeypatch.setattr(comparison.llm, "generate_json", lambda p, s="": fake)
    out = comparison.comparison_node(ResearchState(question="q", papers=PAPERS, infos=INFOS))
    t = out["comparison_table"]
    assert "Global+local CL" in t and "ghost" not in t
    assert "Both papers use contrastive learning. [arxiv:1] [oa:W2]" in t
    assert "Unsupported claim" not in t and "No source" not in t
    assert "1 observations (shortened by the LLM)" in out["log"][-1]


def test_node_falls_back_when_llm_fails(monkeypatch):
    def broken(p, s=""):
        raise RuntimeError("quota")

    monkeypatch.setattr(comparison.llm, "generate_json", broken)
    out = comparison.comparison_node(ResearchState(question="q", papers=PAPERS, infos=INFOS))
    assert "ACDC, Prostate" in out["comparison_table"]
    assert "raw fields" in out["log"][-1]


def test_node_without_infos():
    out = comparison.comparison_node(ResearchState(question="q", papers=PAPERS))
    assert out["comparison_table"] == ""


def test_inline_ids_are_validated_and_not_duplicated(monkeypatch):
    fake = {"rows": {}, "observations": [
        {"text": "ACDC is shared by [arxiv:1, oa:W2].", "paper_ids": ["arxiv:1", "oa:W2"]},
        {"text": "A ghost paper [arxiv:999] wins.", "paper_ids": ["arxiv:1"]},
    ]}
    monkeypatch.setattr(comparison.llm, "generate_json", lambda p, s="": fake)
    t = comparison.comparison_node(ResearchState(question="q", papers=PAPERS, infos=INFOS))["comparison_table"]
    assert "- ACDC is shared by [arxiv:1] [oa:W2]." in t
    assert t.count("[oa:W2]") == 2 and "ghost" not in t  # once in the table row, once in the observation


def test_bracket_ids():
    assert comparison._bracket_ids("arxiv:1 and oa:W2 use ACDC.") == "[arxiv:1] and [oa:W2] use ACDC."
    assert comparison._bracket_ids("Shared by [arxiv:1, oa:W2].") == "Shared by [arxiv:1] [oa:W2]."
    assert comparison._bracket_ids("Kept [arxiv:1] and [see Table 2].") == "Kept [arxiv:1] and [see Table 2]."
