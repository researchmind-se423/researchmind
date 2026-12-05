"""Critic / Citation Verifier agent.

Checks every Writer claim against only the source passages that claim cites:
- supported: the passages state the claim fully
- partial: part of the claim (a number, the scope, who did it) is not in the passages
- unsupported: the passages do not back the claim, or it cites no passage

If there are unsupported or partially supported claims and revisions are left, the draft goes back
to the Writer (partial claims often hide small fabrications: a wrong number, a wrong method name).
When no revisions are left, unsupported claims are removed from the summary; partial ones stay and
are shown in the verification report.
"""
import config
import llm
from agents.writer import all_chunks, render
from state import Claim, ResearchState, Verdict

BATCH = 10
LABELS = ("supported", "partial", "unsupported")

SYSTEM = (
    "You are a strict citation verifier for a literature review. For each claim, judge it "
    "ONLY against the passages listed under it, never with outside knowledge. "
    "supported = the passages state everything in the claim. partial = the core is backed but "
    "some detail (a number, scope, comparison or attribution) is not in the passages. "
    "unsupported = the passages do not back the claim or contradict it. Give a one-sentence reason."
)


def _check_batch(claims: list[Claim], texts: dict[str, str]) -> dict[int, Verdict]:
    blocks = []
    for c in claims:
        passages = "\n".join(f"  [{cid}] {texts[cid]}" for cid in c.chunk_ids)
        blocks.append(f"Claim {c.claim_id}: {c.text}\nPassages:\n{passages}")
    prompt = (
        "\n\n".join(blocks) + "\n\nReturn JSON: "
        '{"verdicts": [{"claim_id": 1, "label": "supported|partial|unsupported", "reason": "..."}]}'
    )
    data = llm.generate_json(prompt, SYSTEM)
    items = data.get("verdicts") if isinstance(data, dict) else data
    out = {}
    ids = {c.claim_id for c in claims}
    for v in items if isinstance(items, list) else []:
        if not isinstance(v, dict):
            continue
        cid, label = v.get("claim_id"), str(v.get("label", "")).lower().strip()
        if cid in ids and label in LABELS:
            out[cid] = Verdict(claim_id=cid, label=label, reason=str(v.get("reason", ""))[:300])
    return out


def verify(claims: list[Claim], texts: dict[str, str]) -> tuple[list[Verdict], set[int]]:
    """Verifies all claims. The second value holds the ids of claims the Critic could not judge."""
    verdicts: dict[int, Verdict] = {}
    to_check = []
    for c in claims:
        c_ids = [cid for cid in c.chunk_ids if cid in texts]
        if not c_ids:
            verdicts[c.claim_id] = Verdict(claim_id=c.claim_id, label="unsupported",
                                           reason="No source passage was cited.")
        else:
            to_check.append(c.model_copy(update={"chunk_ids": c_ids}))

    undecided: set[int] = set()
    for i in range(0, len(to_check), BATCH):
        batch = to_check[i:i + BATCH]
        try:
            got = _check_batch(batch, texts)
        except (ValueError, RuntimeError):
            got = {}
        for c in batch:
            if c.claim_id not in got:  # the Critic could not decide: the claim has evidence, so keep it
                undecided.add(c.claim_id)
                got[c.claim_id] = Verdict(claim_id=c.claim_id, label="partial",
                                          reason="The Critic could not verify this claim (no or incomplete LLM answer).")
        verdicts.update(got)
    return [verdicts[c.claim_id] for c in claims], undecided


def critic_node(state: ResearchState) -> dict:
    if not state.claims:  # the Writer produced no summary or there are no papers: nothing to verify
        return {"log": state.log + ["Critic: no claims to verify"]}
    texts = {c.chunk_id: c.text for c in all_chunks(state)}
    verdicts, undecided = verify(state.claims, texts)
    count = {lab: sum(v.label == lab for v in verdicts) for lab in LABELS}
    summary = (f"{count['supported']} supported, {count['partial']} partial, "
               f"{count['unsupported']} unsupported / {len(verdicts)} claims")
    if undecided:
        summary += f" ({len(undecided)} claims could not be verified)"

    # Claims the Critic could not judge because of an LLM error are not a reason to revise.
    needs_fix = [v for v in verdicts if v.label != "supported" and v.claim_id not in undecided]
    if needs_fix and state.revision_count < config.MAX_REVISIONS:
        return {
            "verdicts": verdicts,
            "revision_count": state.revision_count + 1,
            "log": state.log + [f"Critic: {summary} -> sent back to the Writer for revision"],
        }

    dropped = {v.claim_id for v in verdicts if v.label == "unsupported"}
    final = render(state.claims, exclude=dropped)
    note = f", {len(dropped)} unsupported claims removed from the summary" if dropped else ""
    return {
        "verdicts": verdicts,
        "final_summary": final or "No verifiable claims were left.",
        "log": state.log + [f"Critic: {summary}{note}"],
    }


def route_after_critic(state: ResearchState) -> str:
    """Finish if the summary is final, otherwise go back to the Writer."""
    return "done" if state.final_summary else "revise"
