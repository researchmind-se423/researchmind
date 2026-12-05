"""Rapor yardımcıları testleri."""
import report
from state import Claim, Paper, ResearchState, Verdict

PAPERS = [
    Paper(paper_id="arxiv:2006.10511", title="Global and local CL", year=2020, authors=["A", "B", "C", "D"]),
    Paper(paper_id="oa:W43", title="Pseudo-label CL", year=2023),
    Paper(paper_id="s2:abc", title="Third", year=None),
]


def test_paper_url():
    assert report.paper_url("arxiv:2006.10511") == "https://arxiv.org/abs/2006.10511"
    assert report.paper_url("oa:W43") == "https://openalex.org/W43"
    assert report.paper_url("s2:abc") == "https://www.semanticscholar.org/paper/abc"
    assert report.paper_url("x:1") is None


def test_numbered_citations_links_and_unknown_ids():
    text = "A [arxiv:2006.10511]. B [oa:W43] [s2:abc]. C [arxiv:9999]."
    assert report.numbered_citations(text, PAPERS, links=False) == "A [1]. B [2] [3]. C [arxiv:9999]."
    linked = report.numbered_citations(text, PAPERS)
    assert "[[1]](https://arxiv.org/abs/2006.10511)" in linked and "[arxiv:9999]" in linked


def test_reference_format():
    assert report.reference(PAPERS[0], 1) == \
        "[1] A, B, C et al. Global and local CL (2020). https://arxiv.org/abs/2006.10511"
    assert report.reference(PAPERS[1], 2) == "[2] Pseudo-label CL (2023). https://openalex.org/W43"
    assert report.reference(PAPERS[2], 3).startswith("[3] Third (n.d.).")


def test_to_markdown_contains_sections():
    state = ResearchState(
        question="q", papers=PAPERS, final_summary="X holds [oa:W43].",
        comparison_table="| Paper |\n|---|\n| P [arxiv:2006.10511] |",
        claims=[Claim(claim_id=1, text="X holds", chunk_ids=["oa:W43#abstract-0"])],
        verdicts=[Verdict(claim_id=1, label="supported")], revision_count=1,
    )
    md = report.to_markdown(state)
    assert "X holds [2]." in md and "| P [1] |" in md
    assert "1 iddianın 1 tanesi kaynakla tam destekli" in md and "1 revizyon" in md
    assert "## Kaynaklar" in md and "[3] Third" in md
