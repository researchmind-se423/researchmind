"""Follow-up answers: from the run's passages only, verified, unsupported claims dropped."""
import llm
from agents import followup
from state import Chunk, Paper, ResearchState


def _state():
    papers = [Paper(paper_id="arxiv:1", title="A", year=2020), Paper(paper_id="oa:W2", title="B", year=2021)]
    chunks = [Chunk(chunk_id="arxiv:1#method-0", paper_id="arxiv:1", section="method", text="Local contrastive loss."),
              Chunk(chunk_id="oa:W2#results-0", paper_id="oa:W2", section="results", text="Dice improved by 5 points.")]
    return ResearchState(question="Q?", papers=papers, chunks=chunks)


def _fake(answer, verdicts):
    def gen(prompt, system=""):
        return verdicts if "verifier" in system else answer
    return gen


def test_answer_drops_unsupported_and_cites(monkeypatch):
    answer = {"claims": [{"text": "A uses a local loss.", "chunk_ids": ["arxiv:1#method-0"]},
                         {"text": "B invented MRI.", "chunk_ids": ["oa:W2#results-0", "made-up"]}]}
    verdicts = {"verdicts": [{"claim_id": 1, "label": "supported"}, {"claim_id": 2, "label": "unsupported"}]}
    monkeypatch.setattr(llm, "generate_json", _fake(answer, verdicts))
    msg = followup.answer(_state(), "What loss?", [{"role": "user", "text": "earlier"}])
    assert not msg["insufficient"] and msg["text"] == "A uses a local loss [arxiv:1]."
    assert msg["counts"] == {"supported": 1, "partial": 0, "unsupported": 1}


def test_answer_insufficient(monkeypatch):
    monkeypatch.setattr(llm, "generate_json", _fake({"insufficient": True, "claims": []}, {}))
    assert followup.answer(_state(), "Weather?")["insufficient"]
    monkeypatch.setattr(llm, "generate_json", _fake({"claims": [{"text": "x", "chunk_ids": ["arxiv:1#method-0"]}]},
                                                    {"verdicts": [{"claim_id": 1, "label": "unsupported"}]}))
    assert followup.answer(_state(), "x?")["insufficient"]
    assert followup.answer(ResearchState(question="Q"), "x?")["insufficient"]


def test_partial_graphs_have_the_right_nodes():
    import graph
    assert set(graph.build_graph().get_graph().nodes) >= {"planner", "critic"}
    nodes = set(graph.build_graph("ingest").get_graph().nodes)
    assert "ingest" in nodes and "planner" not in nodes and "search" not in nodes
    nodes = set(graph.build_graph("comparison").get_graph().nodes)
    assert "reader" not in nodes and {"comparison", "writer", "critic"} <= nodes


def test_add_sources_reads_only_new_papers(monkeypatch):
    import graph
    from state import PaperInfo
    calls = []
    monkeypatch.setattr(graph, "ingest_node", lambda s: calls.append([p.paper_id for p in s.papers]) or
                        {"chunks": [Chunk(chunk_id="user:abc#body-0", paper_id="user:abc", text="t")], "log": ["Reader: full text for 1/1 papers, 1 chunks"]})
    monkeypatch.setattr(graph, "reader_node", lambda s: {"infos": [PaperInfo(paper_id="user:abc")], "log": ["Reader: extracted"]})
    st = _state().model_copy(update={"final_summary": "old", "revision_count": 2})
    new = [Paper(paper_id="user:abc", title="Mine", source="your source"), st.papers[0]]
    out = graph.add_sources(st, new)
    assert calls == [["user:abc"]]
    assert [p.paper_id for p in out.papers] == ["arxiv:1", "oa:W2", "user:abc"]
    assert [p.paper_id for p in out.user_papers] == ["user:abc"]
    assert out.final_summary == "" and out.revision_count == 0 and len(out.chunks) == 3
    assert graph.add_sources(st, [st.papers[0]]) is st
