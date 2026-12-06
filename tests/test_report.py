"""Report helper tests."""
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
    assert "1 of 1 claims are fully supported" in md and "1 revision(s)" in md
    assert "## References" in md and "[3] Third" in md


def test_to_pdf_renders_sections_and_unicode():
    state = ResearchState(
        question="q", papers=PAPERS + [Paper(paper_id="arxiv:1", title="Ünïcode – “quoted” ≥ title")],
        final_summary="### Overview\n\nX holds [oa:W43].\n\n### Datasets and evaluation\n\nY ≥ 0.8 [arxiv:1].",
        comparison_table="| Paper | Year | Approach | Dataset | Metrics | Results |\n|---|---|---|---|---|---|\n"
                         r"| P [arxiv:2006.10511] | 2020 | a \| b | c | d | e |",
    )
    pdf = report.to_pdf(state)
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000


def test_to_pdf_without_unicode_font(monkeypatch):
    monkeypatch.setattr(report, "_FONT_CANDIDATES", ())
    state = ResearchState(question="q", papers=PAPERS[:1], final_summary="Ünïcode – “x” ≥ 1 漢字 [arxiv:2006.10511].")
    assert report.to_pdf(state).startswith(b"%PDF")


def test_to_bibtex_entries_and_unique_keys():
    papers = [
        Paper(paper_id="arxiv:2006.10511", title="Contrastive learning of global & local features",
              authors=["Krishna Chaitanya", "Ertunc Erdil"], year=2020),
        Paper(paper_id="oa:W43", title="Contrastive {tricks} 50% better", authors=["Kai Chaitanya"], year=2020),
        Paper(paper_id="s2:abc", title="The untitled", year=None),
    ]
    bib = report.to_bibtex(papers)
    assert "@article{chaitanya2020contrastive," in bib and "@article{chaitanya2020contrastivea," in bib
    assert "author = {Krishna Chaitanya and Ertunc Erdil}" in bib
    assert "eprint = {2006.10511}" in bib and "archivePrefix = {arXiv}" in bib
    assert r"global \& local" in bib and r"\{tricks\} 50\% better" in bib
    assert "@article{paperuntitled," in bib and "year" not in bib.split("@article{paperuntitled,")[1]
    assert report.to_bibtex([]) == ""
