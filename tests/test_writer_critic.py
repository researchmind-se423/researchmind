"""Writer + Critic + revision loop tests: no network or API key needed."""
import config
from agents import critic, writer
from state import Chunk, Claim, Paper, PaperInfo, ResearchState, Verdict

CHUNKS = [
    Chunk(chunk_id="arxiv:1#abstract-0", paper_id="arxiv:1", section="abstract",
          text="We pretrain a U-Net with contrastive learning on cardiac MRI."),
    Chunk(chunk_id="arxiv:1#results-0", paper_id="arxiv:1", section="results",
          text="With two labeled volumes the method reaches 0.80 Dice on ACDC."),
    Chunk(chunk_id="oa:W2#abstract-0", paper_id="oa:W2", section="abstract",
          text="Pseudo-labels guide patch contrastive learning."),
]
PAPERS = [Paper(paper_id="arxiv:1", title="A", year=2020), Paper(paper_id="oa:W2", title="B", year=2023)]


def _state(**kw):
    return ResearchState(question="contrastive learning segmentation", papers=PAPERS, chunks=CHUNKS, **kw)


def test_parse_claims_drops_invented_ids_and_inline_brackets():
    data = {"claims": [
        {"text": "U-Net is pretrained contrastively [arxiv:1].", "chunk_ids": ["arxiv:1#abstract-0", "arxiv:9#x-0"],
         "paragraph": 1},
        {"text": "", "chunk_ids": []},
        {"text": "Pseudo-labels guide sampling.", "chunk_ids": ["oa:W2#abstract-0"], "paragraph": 2},
    ]}
    claims = writer.parse_claims(data, {c.chunk_id for c in CHUNKS})
    assert [c.claim_id for c in claims] == [1, 2]
    assert claims[0].text == "U-Net is pretrained contrastively."
    assert claims[0].chunk_ids == ["arxiv:1#abstract-0"]


def test_render_groups_paragraphs_and_cites_papers():
    claims = [
        Claim(claim_id=1, text="First.", chunk_ids=["arxiv:1#abstract-0", "arxiv:1#results-0"], paragraph=1),
        Claim(claim_id=2, text="Second", chunk_ids=["oa:W2#abstract-0"], paragraph=1),
        Claim(claim_id=3, text="Third.", chunk_ids=["arxiv:1#results-0"], paragraph=2),
    ]
    assert writer.render(claims) == "First [arxiv:1]. Second [oa:W2].\n\nThird [arxiv:1]."
    assert writer.render(claims, exclude={2}) == "First [arxiv:1].\n\nThird [arxiv:1]."


def test_gather_passages_covers_every_paper():
    state = _state(infos=[PaperInfo(paper_id="arxiv:1", evidence_chunk_ids=["arxiv:1#results-0"])])
    ids = [c.chunk_id for c in writer.gather_passages(state)]
    assert ids[0] == "arxiv:1#results-0"
    assert {writer.paper_of(i) for i in ids} == {"arxiv:1", "oa:W2"}


def test_writer_without_chunks_uses_abstracts(monkeypatch):
    papers = [Paper(paper_id="arxiv:1", title="A", abstract="Contrastive pretraining helps.")]
    monkeypatch.setattr(writer.llm, "generate_json", lambda p, s="": {"claims": [
        {"text": "Contrastive pretraining helps", "chunk_ids": ["arxiv:1#abstract-0"]}]})
    out = writer.writer_node(ResearchState(question="q", papers=papers))
    assert out["draft"] == "Contrastive pretraining helps [arxiv:1]."


def test_writer_failure_sets_message(monkeypatch):
    def broken(p, s=""):
        raise RuntimeError("quota")

    monkeypatch.setattr(writer.llm, "generate_json", broken)
    out = writer.writer_node(_state())
    assert out["claims"] == [] and "could not be generated" in out["final_summary"]
    assert "RuntimeError" in out["log"][-1]


def test_writer_no_papers():
    out = writer.writer_node(ResearchState(question="x"))
    assert "No suitable papers" in out["final_summary"]


def test_writer_revision_prompt_contains_feedback(monkeypatch):
    seen = {}

    def fake(p, s=""):
        seen["prompt"] = p
        return {"claims": [{"text": "Fixed.", "chunk_ids": ["arxiv:1#results-0"]}]}

    monkeypatch.setattr(writer.llm, "generate_json", fake)
    state = _state(
        claims=[Claim(claim_id=1, text="It reaches 0.95 Dice.", chunk_ids=["arxiv:1#results-0"])],
        verdicts=[Verdict(claim_id=1, label="unsupported", reason="Passage says 0.80.")],
        revision_count=1,
    )
    out = writer.writer_node(state)
    assert "(UNSUPPORTED) It reaches 0.95 Dice." in seen["prompt"] and "Passage says 0.80." in seen["prompt"]
    assert out["verdicts"] == [] and "revision 1" in out["log"][-1]


def test_verify_uncited_claim_is_unsupported_without_llm(monkeypatch):
    called = []
    monkeypatch.setattr(critic.llm, "generate_json", lambda p, s="": called.append(1) or {"verdicts": []})
    texts = {c.chunk_id: c.text for c in CHUNKS}
    verdicts, undecided = critic.verify([Claim(claim_id=1, text="x", chunk_ids=["arxiv:9#x-0"])], texts)
    assert verdicts[0].label == "unsupported" and not called and undecided == set()


def test_verify_marks_undecided_as_partial(monkeypatch):
    def broken(p, s=""):
        raise ValueError("bad json")

    monkeypatch.setattr(critic.llm, "generate_json", broken)
    texts = {c.chunk_id: c.text for c in CHUNKS}
    verdicts, undecided = critic.verify([Claim(claim_id=1, text="x", chunk_ids=["arxiv:1#abstract-0"])], texts)
    assert verdicts[0].label == "partial" and undecided == {1}


def _claims():
    return [
        Claim(claim_id=1, text="U-Net is pretrained contrastively.", chunk_ids=["arxiv:1#abstract-0"]),
        Claim(claim_id=2, text="It reaches 0.95 Dice.", chunk_ids=["arxiv:1#results-0"]),
    ]


def _critic_says(monkeypatch, label2):
    monkeypatch.setattr(critic.llm, "generate_json", lambda p, s="": {"verdicts": [
        {"claim_id": 1, "label": "supported", "reason": ""},
        {"claim_id": 2, "label": label2, "reason": "Passage says 0.80."},
        {"claim_id": 99, "label": "supported"},          # an unknown claim id is ignored
    ]})


def test_critic_sends_back_when_unsupported_and_budget_left(monkeypatch):
    _critic_says(monkeypatch, "unsupported")
    out = critic.critic_node(_state(claims=_claims(), revision_count=0))
    assert out["revision_count"] == 1 and "final_summary" not in out
    assert critic.route_after_critic(_state(claims=_claims())) == "revise"


def test_critic_finalizes_and_drops_unsupported_when_budget_used(monkeypatch):
    _critic_says(monkeypatch, "unsupported")
    out = critic.critic_node(_state(claims=_claims(), revision_count=config.MAX_REVISIONS))
    assert out["final_summary"] == "U-Net is pretrained contrastively [arxiv:1]."
    assert "1 unsupported claims removed from the summary" in out["log"][-1]


def test_critic_sends_partial_claims_back_for_revision(monkeypatch):
    _critic_says(monkeypatch, "partial")
    out = critic.critic_node(_state(claims=_claims(), revision_count=0))
    assert out["revision_count"] == 1 and "final_summary" not in out


def test_critic_keeps_partial_claims_when_budget_used(monkeypatch):
    _critic_says(monkeypatch, "partial")
    out = critic.critic_node(_state(claims=_claims(), revision_count=config.MAX_REVISIONS))
    assert "0.95 Dice" in out["final_summary"] and "1 partial" in out["log"][-1]


def test_undecided_claims_do_not_trigger_revision(monkeypatch):
    def broken(p, s=""):
        raise RuntimeError("quota")

    monkeypatch.setattr(critic.llm, "generate_json", broken)
    out = critic.critic_node(_state(claims=_claims(), revision_count=0))
    assert "final_summary" in out and "2 claims could not be verified" in out["log"][-1]


def test_graph_end_to_end_with_one_revision(monkeypatch):
    """All agents with a fake LLM: the Critic rejects a claim in the first draft, the Writer fixes it."""
    import graph
    from agents import comparison, planner, reader, search

    paper = Paper(paper_id="arxiv:9", title="medical x", abstract="Contrastive learning for medical images.",
                  year=2024)
    monkeypatch.setattr(search.arxiv_api, "search", lambda q, n=8: (_ for _ in ()).throw(RuntimeError("403")))
    monkeypatch.setattr(search.semantic_scholar, "search", lambda q, limit=10: [paper])
    monkeypatch.setattr(search.openalex, "search", lambda q, limit=10: [paper])
    cid = "arxiv:9#abstract-0"
    critic_calls = []

    def fake(prompt, system=""):
        if system == planner.SYSTEM:
            return {"sub_queries": ["q1"], "keywords": ["medical"]}
        if system == reader.SYSTEM:
            return {"method": "Contrastive learning", "method_ids": [cid]}
        if system == comparison.SYSTEM:
            return {"rows": {}, "observations": []}
        if system == writer.SYSTEM:
            if "previous draft" in prompt:
                return {"claims": [{"text": "Contrastive learning is applied to medical images", "chunk_ids": [cid]}]}
            return {"claims": [{"text": "It beats all baselines by 20%", "chunk_ids": [cid]}]}
        if system == critic.SYSTEM:
            critic_calls.append(prompt)
            label = "unsupported" if "20%" in prompt else "supported"
            return {"verdicts": [{"claim_id": 1, "label": label, "reason": "r"}]}
        raise AssertionError(f"unexpected call: {system[:40]}")

    monkeypatch.setattr(planner.llm, "generate_json", fake)
    state = graph.run("test sorusu")
    assert state.final_summary == "Contrastive learning is applied to medical images [arxiv:9]."
    assert state.revision_count == 1 and len(critic_calls) == 2
    assert [v.label for v in state.verdicts] == ["supported"]
    assert any("arxiv_api failed" in line for line in state.log)
    assert any("sent back to the Writer for revision" in line for line in state.log)


def test_render_groups_sections_in_order():
    claims = [
        Claim(claim_id=1, text="Intro.", chunk_ids=["arxiv:1#abstract-0"], section="Overview"),
        Claim(claim_id=2, text="Data.", chunk_ids=["oa:W2#abstract-0"], section="Datasets and evaluation"),
        Claim(claim_id=3, text="More intro.", chunk_ids=["oa:W2#abstract-0"], section="Overview", paragraph=2),
    ]
    assert writer.render(claims) == (
        "### Overview\n\nIntro [arxiv:1].\n\nMore intro [oa:W2].\n\n"
        "### Datasets and evaluation\n\nData [oa:W2]."
    )
    assert writer.render(claims, exclude={2}).count("###") == 1


def test_parse_claims_keeps_section():
    data = {"claims": [{"text": "A.", "chunk_ids": ["arxiv:1#abstract-0"], "section": " Overview ", "paragraph": 2}]}
    claim = writer.parse_claims(data, {"arxiv:1#abstract-0"})[0]
    assert claim.section == "Overview" and claim.paragraph == 2


def test_gather_passages_respects_budget():
    state = _state(infos=[PaperInfo(paper_id="arxiv:1", evidence_chunk_ids=["arxiv:1#results-0", "arxiv:1#abstract-0"])])
    ids = [c.chunk_id for c in writer.gather_passages(state, budget=2, per_paper=1)]
    assert ids == ["arxiv:1#results-0", "oa:W2#abstract-0"]  # evidence first, then every paper's abstract


def test_writer_prompt_follows_length_setting(monkeypatch):
    seen = {}
    monkeypatch.setattr(config, "SUMMARY_LENGTH", "long")
    monkeypatch.setattr(writer.llm, "generate_json",
                        lambda p, s="": seen.setdefault("prompt", p) and {"claims": [
                            {"text": "A.", "chunk_ids": ["arxiv:1#abstract-0"], "section": "Overview"}]})
    out = writer.writer_node(_state())
    assert config.SUMMARY_LENGTHS["long"]["words"] in seen["prompt"]
    assert "1 to 3 thematic sections" in seen["prompt"] and out["draft"].startswith("### Overview")
    monkeypatch.setattr(config, "SUMMARY_LENGTH", "short")
    seen.clear()
    writer.writer_node(_state())
    assert '"Approaches"' in seen["prompt"]
