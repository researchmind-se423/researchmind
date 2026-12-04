"""Adım 1 testleri: ağ ve API anahtarı gerektirmez."""
from agents import planner, search, writer
from state import Paper, ResearchState
from tools import arxiv_api

SAMPLE = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
 <entry>
  <id>http://arxiv.org/abs/2301.00001v2</id>
  <published>2023-01-02T00:00:00Z</published>
  <title>Self-Supervised
   Learning for Medical Images</title>
  <summary>We study self-supervised pretraining.</summary>
  <author><name>A. Author</name></author>
  <link title="pdf" href="http://arxiv.org/pdf/2301.00001v2" rel="related"/>
 </entry>
</feed>"""


def test_parse_feed():
    p = arxiv_api.parse_feed(SAMPLE)[0]
    assert p.paper_id == "arxiv:2301.00001"
    assert p.title == "Self-Supervised Learning for Medical Images"
    assert p.year == 2023 and p.authors == ["A. Author"]
    assert p.pdf_url.endswith("2301.00001v2")


def test_rank_dedup_and_order():
    a = Paper(paper_id="arxiv:1", title="medical image segmentation", abstract="deep learning", year=2022)
    b = Paper(paper_id="arxiv:2", title="cooking recipes", abstract="food", year=2022)
    out = search.rank([[a, b], [a]], ["medical image", "segmentation"], top_k=2)
    assert [p.paper_id for p in out] == ["arxiv:1", "arxiv:2"]
    assert out[0].relevance > out[1].relevance


def test_planner_fallback(monkeypatch):
    monkeypatch.setattr(planner.llm, "generate_json", lambda p, s="": {"sub_queries": [], "keywords": []})
    out = planner.planner_node(ResearchState(question="soru?"))
    assert out["sub_queries"] == ["soru?"]


def test_writer_no_papers():
    out = writer.writer_node(ResearchState(question="x"))
    assert "bulunamadı" in out["final_summary"]


def test_graph_end_to_end_mocked(monkeypatch):
    import graph

    monkeypatch.setattr(planner.llm, "generate_json", lambda p, s="": {"sub_queries": ["q1"], "keywords": ["medical"]})
    paper = Paper(paper_id="arxiv:9", title="medical x", abstract="medical", year=2024)

    def blocked(q, n=8):
        raise RuntimeError("403")

    monkeypatch.setattr(search.arxiv_api, "search", blocked)  # arXiv engelli olsa da akış sürmeli
    monkeypatch.setattr(search.semantic_scholar, "search", lambda q, limit=10: [paper])
    monkeypatch.setattr(search.openalex, "search", lambda q, limit=10: [paper])
    monkeypatch.setattr(writer.llm, "generate", lambda p, s="": "Özet [arxiv:9]")
    state = graph.run("test sorusu")
    assert state.final_summary == "Özet [arxiv:9]"
    assert len(state.papers) == 1
    assert any("arxiv_api başarısız" in line for line in state.log)


def test_openalex_to_paper():
    from tools import openalex

    w = {"id": "https://openalex.org/W123", "title": "T", "publication_year": 2023, "cited_by_count": 7,
         "abstract_inverted_index": {"hello": [0], "world": [1]},
         "authorships": [{"author": {"display_name": "Y"}}],
         "locations": [{"landing_page_url": "https://arxiv.org/abs/2301.00001v3", "pdf_url": None}],
         "best_oa_location": None}
    p = openalex.to_paper(w)
    assert p.abstract == "hello world"
    assert p.paper_id == "arxiv:2301.00001" and p.pdf_url == "https://arxiv.org/pdf/2301.00001"
    w["locations"], w["best_oa_location"] = [], {"pdf_url": "http://x/a.pdf"}
    q = openalex.to_paper(w)
    assert q.paper_id == "oa:W123" and q.pdf_url == "http://x/a.pdf"
    assert openalex.to_paper({**w, "abstract_inverted_index": None}) is None  # özetsiz makale elenir


def test_s2_to_paper():
    from tools import semantic_scholar as s2

    p = s2.to_paper({"paperId": "abc", "title": "T", "year": 2024, "abstract": "A",
                     "externalIds": {"ArXiv": "2501.11755"}, "authors": [{"name": "X"}], "citationCount": 5})
    assert p.paper_id == "arxiv:2501.11755" and p.pdf_url == "https://arxiv.org/pdf/2501.11755"
    q = s2.to_paper({"paperId": "abc", "title": "T", "abstract": "A", "openAccessPdf": {"url": "http://x/y.pdf"}})
    assert q.paper_id == "s2:abc" and q.pdf_url == "http://x/y.pdf"
