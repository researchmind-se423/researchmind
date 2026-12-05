"""HTML components of the interface (no Streamlit needed)."""
from state import Paper
from ui import components as c


def test_agent_note_strips_prefix():
    assert c.agent_note("Search: 63 results -> 8 papers selected") == "63 results → 8 papers selected"
    assert c.agent_note("Writer (revision 1): 16 claims from 36 passages") == "16 claims from 36 passages"


def test_pipeline_html_states_and_escaping():
    agents = c.new_agents()
    agents["planner"].update(status="done", seconds=2.4, lines=["Planner: 4 sub-queries, 7 keywords"])
    agents["search"].update(status="running", lines=["Warning: semantic_scholar failed: <Err>"])
    html = c.pipeline_html(agents, 75, finished=False)
    assert "1 of 7 agents complete" in html and "4 sub-queries, 7 keywords" in html and "2s" in html
    assert "running…" in html and "&lt;Err&gt;" in html and "<Err>" not in html
    assert "1:15" in html and "RUNNING" in html
    assert "DONE" in c.pipeline_html(agents, 75, finished=True)


def test_relevance_label_is_relative():
    papers = [Paper(paper_id="a", title="A", relevance=2.0), Paper(paper_id="b", title="B", relevance=1.3),
              Paper(paper_id="c", title="C", relevance=0.5)]
    assert [c.relevance_label(p, papers)[1] for p in papers] == ["High relevance", "Medium relevance", "Related"]


def test_metrics_and_badges_escape_text():
    html = c.metrics_html([("✓", "#3DD68C", "Claims <b>", "16/16", "all")])
    assert "Claims &lt;b&gt;" in html
    assert "removed from summary" in c.badge("unsupported")


def test_agents_from_log():
    log = ["Planner: 4 sub-queries, 7 keywords", "Search: 63 results -> 8 papers selected",
           "Warning: semantic_scholar failed: RuntimeError", "Reader: full text for 7/8 papers, 363 chunks",
           "Warning: PDF not available, using the abstract only: oa:W1",
           "Reader: extracted information from 8 papers", "Comparison: table of 8 papers",
           "Writer (first draft): 18 claims", "Critic: 15 supported -> sent back", "Writer (revision 1): 16 claims",
           "Critic: 16 supported"]
    agents = c.agents_from_log(log)
    assert all(a["status"] == "done" for a in agents.values())
    assert agents["search"]["lines"][-1].startswith("Warning: semantic")
    assert agents["ingest"]["lines"] == log[3:5] and len(agents["writer"]["lines"]) == 2
    html = c.pipeline_html(agents, 65, True)
    assert "7 of 7 agents complete" in html and "16 claims" in html
