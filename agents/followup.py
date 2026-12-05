"""Follow-up questions on a finished research run.

The answer is written only from the passages of the papers already in the run (no new search),
in the same claim format as the Writer, and every claim is checked by the Critic. Unsupported
claims are dropped; if nothing is left, the answer says the papers do not contain enough evidence.
Cost: two LLM calls (answer + verification).
"""
import llm
import rag
from agents.critic import verify
from agents.writer import all_chunks, parse_claims, render
from state import ResearchState

K = 12            # passages retrieved for one follow-up question
HISTORY_TURNS = 3  # earlier question/answer pairs given as context

SYSTEM = (
    "You answer follow-up questions about a set of research papers. Use ONLY the given passages; "
    "no outside knowledge. Answer as a short list of claims: each claim is one factual sentence "
    "fully supported by the 1-3 passages it cites. Do not put IDs or brackets inside the claim "
    "text. If the passages do not contain the answer, set insufficient to true and return no claims."
)

INSUFFICIENT = ("There is not enough evidence in the papers of this research to answer that confidently. "
                "Start a new research to search for papers on it.")


def _history(messages: list[dict]) -> str:
    pairs = [m for m in messages if m.get("role") in ("user", "assistant")][-2 * HISTORY_TURNS:]
    if not pairs:
        return ""
    lines = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m.get('text', '')}" for m in pairs]
    return "Earlier in this conversation:\n" + "\n".join(lines) + "\n\n"


def answer(state: ResearchState, question: str, messages: list[dict] | None = None) -> dict:
    """Returns an assistant message: text (with [paper id] citations), verdict counts, insufficient flag."""
    chunks = all_chunks(state)
    if not chunks:
        return {"role": "assistant", "text": INSUFFICIENT, "insufficient": True, "counts": {}}
    passages = [c for c, _ in rag.VectorStore(chunks).search(question, k=K)]
    titles = {p.paper_id: f"{p.title} ({p.year or 'n.d.'})" for p in state.papers}
    context = "\n\n".join(f"[{c.chunk_id}] {titles.get(c.paper_id, '')} / {c.section}\n{c.text}" for c in passages)
    prompt = (
        f"Original research question: {state.question}\n\n{_history(messages or [])}"
        f"Passages:\n{context}\n\nFollow-up question: {question}\n\n"
        "Answer in 2-5 claims. Return JSON: "
        '{"insufficient": false, "claims": [{"text": "one sentence", "chunk_ids": ["passage id", ...]}]}'
    )
    try:  # a RuntimeError (no LLM available) goes up to the UI, which shows it
        data = llm.generate_json(prompt, SYSTEM)
    except ValueError:  # unreadable JSON
        data = {}
    claims = [] if isinstance(data, dict) and data.get("insufficient") is True else \
        parse_claims(data, {c.chunk_id for c in passages})
    if not claims:
        return {"role": "assistant", "text": INSUFFICIENT, "insufficient": True, "counts": {}}

    texts = {c.chunk_id: c.text for c in passages}
    verdicts, _ = verify(claims, texts)
    counts = {lab: sum(v.label == lab for v in verdicts) for lab in ("supported", "partial", "unsupported")}
    dropped = {v.claim_id for v in verdicts if v.label == "unsupported"}
    text = render(claims, exclude=dropped)
    if not text:
        return {"role": "assistant", "text": INSUFFICIENT, "insufficient": True, "counts": counts}
    return {"role": "assistant", "text": text, "insufficient": False, "counts": counts}
