"""Step 2-3 tests: deduplication, PDF sectioning, chunking and vector search.
No network, API key or embedding model needed."""
import pymupdf as fitz
import pytest

import rag
from agents import reader, search
from state import Chunk, Paper
from tools import pdf_parser


def test_rank_merges_same_title_from_different_sources():
    oa = Paper(paper_id="oa:W1", title="Graph Neural Networks: A Survey", abstract="gnn survey",
               year=2021, citation_count=50, source="openalex")
    s2 = Paper(paper_id="s2:abc", title="Graph neural networks - a survey.", abstract="gnn",
               year=2021, pdf_url="http://x/a.pdf", source="semantic_scholar")
    out = search.rank([[oa], [s2]], ["graph neural"], top_k=5)
    assert len(out) == 1
    assert out[0].pdf_url == "http://x/a.pdf" and out[0].citation_count == 50


def test_rank_prefers_arxiv_copy():
    a = Paper(paper_id="oa:W2", title="Attention Is All You Need", abstract="transformer")
    b = Paper(paper_id="arxiv:1706.03762", title="Attention is all you need", abstract="transformer")
    out = search.rank([[a, b]], ["transformer"], top_k=5)
    assert [p.paper_id for p in out] == ["arxiv:1706.03762"]


def test_search_skips_failed_source_on_later_queries(monkeypatch):
    calls = []

    def limited(q, n=10):
        calls.append(q)
        raise RuntimeError("429")

    monkeypatch.setattr(search.semantic_scholar, "search", limited)
    monkeypatch.setattr(search.openalex, "search", lambda q, limit=10: [])
    monkeypatch.setattr(search.arxiv_api, "search", lambda q, n=8: [])
    from state import ResearchState
    out = search.search_node(ResearchState(question="x", sub_queries=["a", "b", "c"]))
    assert calls == ["a"]
    assert sum("semantic_scholar failed" in line for line in out["log"]) == 1


@pytest.mark.parametrize("line,expected", [
    ("1 Introduction", "introduction"),
    ("2. Related Work", "related work"),
    ("III. METHODOLOGY", "methodology"),  # Roman numeral, upper-case heading
    ("Conclusion", "conclusion"),
    ("References", "references"),
    ("3 Our Proposed Framework", "our proposed framework"),
    ("We propose a new method.", None),
    ("Some Random Title Line", None),     # unnumbered and unknown -> not a heading
    ("2 MRI images and the annotations include the same", None),  # wrapped line
    ("4.1 Datasets and metrics", None),   # subsection: stays part of its parent section
])
def test_is_heading(line, expected):
    assert pdf_parser._is_heading(line) == expected


def test_split_text_sizes_and_overlap():
    text = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(200))
    parts = pdf_parser.split_text(text, size=300, overlap=60)
    assert len(parts) > 5
    assert all(len(p) <= 450 for p in parts)
    assert parts[1].split()[0] in parts[0]  # there is overlap


def _make_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    body = "Deep models are studied here in detail. " * 12
    y = 50
    for heading, text in [("1 Introduction", body), ("2 Method", "We use contrastive learning. " * 15),
                          ("References", "[1] Some cited paper. " * 10)]:
        page.insert_text((50, y), heading)
        y += 15
        for i in range(0, len(text), 90):
            page.insert_text((50, y), text[i:i + 90])
            y += 12
        y += 10
    doc.save(path)


def test_extract_sections_from_pdf(tmp_path):
    pdf = tmp_path / "p.pdf"
    _make_pdf(pdf)
    secs = dict(pdf_parser.extract_sections(pdf))
    assert "introduction" in secs and "method" in secs
    assert "references" not in secs and "Some cited paper" not in " ".join(secs.values())


def test_chunk_paper_uses_pdf_and_unique_ids(tmp_path, monkeypatch):
    pdf = tmp_path / "p.pdf"
    _make_pdf(pdf)
    monkeypatch.setattr(pdf_parser, "download", lambda paper: pdf)
    p = Paper(paper_id="arxiv:1", title="T", abstract="An abstract.", pdf_url="http://x")
    chunks, kind = pdf_parser.chunk_paper(p)
    assert kind == "pdf"
    assert chunks[0].chunk_id == "arxiv:1#abstract-0"
    assert any(c.section == "method" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_paper_falls_back_to_abstract():
    p = Paper(paper_id="oa:W9", title="T", abstract="Only abstract.", pdf_url=None)
    chunks, kind = pdf_parser.chunk_paper(p)
    assert kind == "abstract" and [c.chunk_id for c in chunks] == ["oa:W9#abstract-0"]


def test_ingest_node_logs_abstract_only(monkeypatch):
    from state import ResearchState
    p = Paper(paper_id="oa:W9", title="T", abstract="Only abstract.")
    out = reader.ingest_node(ResearchState(question="q", papers=[p]))
    assert len(out["chunks"]) == 1
    assert any("abstract only" in line for line in out["log"])


def test_vector_store_finds_relevant_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "_CACHE", tmp_path)
    emb = rag.Embedder(use_model=False)
    chunks = [
        Chunk(chunk_id="a#0", paper_id="a", text="Contrastive learning for medical image segmentation."),
        Chunk(chunk_id="b#0", paper_id="b", text="Reinforcement learning agents play board games."),
        Chunk(chunk_id="a#1", paper_id="a", text="We report Dice score on a CT dataset."),
    ]
    store = rag.VectorStore(chunks, emb)
    top = store.search("medical image segmentation", k=1)
    assert top[0][0].chunk_id == "a#0"
    only_b = store.search("medical image segmentation", k=3, paper_id="b")
    assert [c.chunk_id for c, _ in only_b] == ["b#0"]
    # 3 chunks + 1 query; searching the same query again writes no new file (cache)
    assert len(list(emb._dir.glob("*.npy"))) == 4


def _paper_chunks():
    return [
        Chunk(chunk_id="arxiv:1#abstract-0", paper_id="arxiv:1", section="abstract",
              text="We tackle medical image segmentation with little labeled data."),
        Chunk(chunk_id="arxiv:1#method-0", paper_id="arxiv:1", section="method",
              text="Our proposed method uses a contrastive pretraining approach and a U-Net model architecture."),
        Chunk(chunk_id="arxiv:1#experiments-0", paper_id="arxiv:1", section="experiments",
              text="Experiments use the BraTS dataset and the Dice score evaluation metric."),
        Chunk(chunk_id="arxiv:2#abstract-0", paper_id="arxiv:2", section="abstract",
              text="An unrelated paper about board games."),
    ]


def test_select_passages_stays_within_paper():
    store = rag.VectorStore(_paper_chunks())
    got = reader.select_passages(store, "arxiv:1")
    assert got[0].chunk_id == "arxiv:1#abstract-0"
    assert {c.paper_id for c in got} == {"arxiv:1"} and len(got) == 3


def test_extract_info_filters_invented_ids(monkeypatch):
    fake = {"problem": "Segmentation with few labels", "problem_ids": ["arxiv:1#abstract-0"],
            "method": "Contrastive pretraining + U-Net", "method_ids": ["arxiv:1#method-0", "arxiv:99#x-0"],
            "dataset": "BraTS", "dataset_ids": ["arxiv:1#experiments-0"],
            "metrics": "not stated", "metrics_ids": [],
            "key_findings": ""}
    monkeypatch.setattr(reader.llm, "generate_json", lambda p, s="": fake)
    info = reader.extract_info("arxiv:1", "T", _paper_chunks()[:3])
    assert info.method.startswith("Contrastive") and info.dataset == "BraTS"
    assert info.metrics == reader.NOT_STATED and info.key_findings == reader.NOT_STATED
    assert "arxiv:99#x-0" not in info.evidence_chunk_ids
    assert info.evidence_chunk_ids == ["arxiv:1#abstract-0", "arxiv:1#method-0", "arxiv:1#experiments-0"]


def test_extract_info_survives_bad_llm_output(monkeypatch):
    def broken(p, s=""):
        raise ValueError("bad json")

    monkeypatch.setattr(reader.llm, "generate_json", broken)
    info = reader.extract_info("arxiv:1", "T", _paper_chunks()[:1])
    assert info.problem == reader.NOT_STATED and info.evidence_chunk_ids == []


def test_reader_node_one_info_per_paper(monkeypatch):
    from state import ResearchState
    monkeypatch.setattr(reader.llm, "generate_json", lambda p, s="": {"problem": "x", "problem_ids": []})
    papers = [Paper(paper_id="arxiv:1", title="A"), Paper(paper_id="arxiv:2", title="B")]
    out = reader.reader_node(ResearchState(question="q", papers=papers, chunks=_paper_chunks()))
    assert [i.paper_id for i in out["infos"]] == ["arxiv:1", "arxiv:2"]
    assert "hashing" in out["log"][-1]


def test_rank_semantic_similarity_breaks_lexical_tie():
    # Both papers contain the keyword; the one closer in meaning to the question must rank first.
    on = Paper(paper_id="a", title="Contrastive learning for medical image segmentation",
               abstract="Segmentation of organs with contrastive pretraining and few labels.")
    off = Paper(paper_id="b", title="A distance metric for comparing medical image datasets",
                abstract="We propose a radiomic distance to compare image distributions.")
    q = "contrastive learning for segmentation with few labels"
    out = search.rank([[off, on]], ["medical image"], top_k=2, question=q, embedder=rag.get_embedder())
    assert [p.paper_id for p in out] == ["a", "b"]


def test_openalex_retries_on_429(tmp_path, monkeypatch):
    from tools import openalex

    class R:
        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.status_code)

        def json(self):
            return {"results": []}

    codes = iter([429, 200])
    monkeypatch.setattr(openalex, "_CACHE", tmp_path)
    monkeypatch.setattr(openalex.time, "sleep", lambda s: None)
    monkeypatch.setattr(openalex.requests, "get", lambda *a, **k: R(next(codes)))
    assert openalex.search("q") == []


def test_reader_node_reads_papers_in_parallel_and_keeps_order(monkeypatch):
    import threading
    import time
    from state import ResearchState
    active, peak, lock = [0], [0], threading.Lock()

    def slow(prompt, s=""):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05 if "Paper: A" in prompt else 0.01)  # the first paper finishes last
        with lock:
            active[0] -= 1
        return {"problem": prompt.split("\n")[0], "problem_ids": []}

    monkeypatch.setattr(reader.llm, "generate_json", slow)
    monkeypatch.setattr(reader.config, "READER_WORKERS", 3)
    papers = [Paper(paper_id="arxiv:1", title="A"), Paper(paper_id="arxiv:2", title="B")]
    out = reader.reader_node(ResearchState(question="q", papers=papers, chunks=_paper_chunks()))
    assert [i.paper_id for i in out["infos"]] == ["arxiv:1", "arxiv:2"]
    assert out["infos"][0].problem == "Paper: A" and peak[0] == 2


def test_search_runs_sources_at_the_same_time_and_keeps_order(monkeypatch):
    import threading
    import time as _time
    from state import Paper, ResearchState
    running, peak, lock = [0], [0], threading.Lock()
    seen = []

    def source(tag):
        def fn(q, n=10):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            _time.sleep(0.05)
            with lock:
                running[0] -= 1
                seen.append((tag, q))
            return [Paper(paper_id=f"{tag}:{q}", title=f"{tag} {q}", abstract="x")]
        return fn

    monkeypatch.setattr(search.openalex, "search", source("oa"))
    monkeypatch.setattr(search.semantic_scholar, "search", source("s2"))
    monkeypatch.setattr(search.arxiv_api, "search", source("ax"))
    monkeypatch.setattr(search.rag, "get_embedder", lambda: (_ for _ in ()).throw(RuntimeError("off")))
    captured = {}
    monkeypatch.setattr(search, "rank", lambda results, *a, **k: captured.setdefault("r", results) and [])
    search.search_node(ResearchState(question="x", sub_queries=["a", "b"]))
    assert peak[0] == 3  # the three sources overlap
    assert [r[0].paper_id for r in captured["r"]] == ["oa:a", "s2:a", "ax:a", "oa:b", "s2:b", "ax:b"]
    assert [q for t, q in seen if t == "ax"] == ["a", "b"]  # each source keeps its own order


def test_openalex_sends_mailto_only_when_set(tmp_path, monkeypatch):
    from tools import openalex
    sent = []

    class Resp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"results": []}

    monkeypatch.setattr(openalex, "_CACHE", tmp_path)
    monkeypatch.setattr(openalex.requests, "get", lambda url, params, **kw: sent.append(params) or Resp())
    monkeypatch.setattr(openalex.config, "OPENALEX_MAILTO", "")
    openalex.search("q1")
    monkeypatch.setattr(openalex.config, "OPENALEX_MAILTO", "me@example.org")
    openalex.search("q2")
    assert "mailto" not in sent[0] and sent[1]["mailto"] == "me@example.org"
