"""Writer ajanı: kaynak pasajlardan (chunk) iddia iddia literatür özeti yazar.

Çıktı serbest metin değil, `Claim` listesidir: her iddia tek bir cümle ve dayandığı chunk
kimlikleri. Böylece Critic her iddiayı kendi pasajlarıyla tek tek doğrulayabilir. Okunacak
özet bu iddialardan üretilir; atıflar chunk kimliğinden makale kimliğine çevrilir.

Critic desteklenmeyen iddia bulursa Writer geri bildirimle tekrar çağrılır (revizyon).
"""
import re

import llm
import rag
from state import Chunk, Claim, ResearchState
from tools.pdf_parser import abstract_chunk

EVIDENCE_PER_PAPER = 4   # Reader'ın kanıt chunk'larından makale başına alınan
QUERY_K = 12             # soruya göre RAG ile eklenen
MAX_PASSAGES = 24
_BRACKET_ID = re.compile(r"\s*\[(?:arxiv|oa|s2):[^\]]*\]")

SYSTEM = (
    "You are an academic writing assistant writing a literature summary. Use ONLY the given "
    "passages; no outside knowledge. Write the summary as a list of claims. Each claim is one "
    "factual sentence that is fully supported by the 1-3 passages it cites. Do not put IDs or "
    "brackets inside the claim text. Never cite a passage that does not state the claim."
)


def paper_of(chunk_id: str) -> str:
    """'arxiv:2301.00001#method-3' -> 'arxiv:2301.00001'"""
    return chunk_id.split("#", 1)[0]


def all_chunks(state: ResearchState) -> list[Chunk]:
    """Ingest çalışmadıysa (chunk yok) makale özetleri chunk olarak kullanılır."""
    return state.chunks or [c for p in state.papers for c in abstract_chunk(p)]


def gather_passages(state: ResearchState) -> list[Chunk]:
    """Reader'ın kanıt chunk'ları + soruya en yakın chunk'lar; her makaleden en az özet."""
    chunks = all_chunks(state)
    by_id = {c.chunk_id: c for c in chunks}
    picked: dict[str, Chunk] = {}
    for info in state.infos:
        for cid in info.evidence_chunk_ids[:EVIDENCE_PER_PAPER]:
            if cid in by_id:
                picked.setdefault(cid, by_id[cid])
    for c, _ in rag.VectorStore(chunks).search(state.question, k=QUERY_K):
        picked.setdefault(c.chunk_id, c)
    for p in state.papers:  # hiç pasajı seçilmemiş makale kalmasın
        if not any(paper_of(cid) == p.paper_id for cid in picked):
            for c in abstract_chunk(p):
                picked.setdefault(c.chunk_id, c)
    return list(picked.values())[:MAX_PASSAGES]


def render(claims: list[Claim], exclude: set[int] = frozenset()) -> str:
    """İddiaları paragraf paragraf metne çevirir; atıf olarak makale kimlikleri eklenir."""
    paragraphs: dict[int, list[str]] = {}
    for c in claims:
        if c.claim_id in exclude:
            continue
        papers = list(dict.fromkeys(paper_of(cid) for cid in c.chunk_ids))
        cite = " " + " ".join(f"[{p}]" for p in papers) if papers else ""
        text = c.text.rstrip()
        end = text[-1] if text and text[-1] in ".!?" else "."
        paragraphs.setdefault(c.paragraph, []).append(f"{text.rstrip('.!?')}{cite}{end}")
    return "\n\n".join(" ".join(paragraphs[k]) for k in sorted(paragraphs))


def _feedback(state: ResearchState) -> str:
    """Önceki taslağın Critic sonuçları: neyin neden düzeltilmesi gerektiği."""
    labels = {v.claim_id: v for v in state.verdicts}
    lines = []
    for c in state.claims:
        v = labels.get(c.claim_id)
        if v is None:
            continue
        mark = v.label.upper()
        reason = f" Reason: {v.reason}" if v.label != "supported" and v.reason else ""
        lines.append(f"- ({mark}) {c.text} cited={c.chunk_ids}{reason}")
    return (
        "\n\nYour previous draft was checked against the passages:\n" + "\n".join(lines) + "\n"
        "Rewrite the full claim list. Keep SUPPORTED claims. Fix UNSUPPORTED and PARTIAL claims "
        "by narrowing them to what the passages actually say or citing the right passage; drop "
        "them if no passage supports them."
    )


def parse_claims(data, valid_ids: set[str]) -> list[Claim]:
    items = data.get("claims") if isinstance(data, dict) else data
    claims = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        text = _BRACKET_ID.sub("", item["text"]).strip()
        if not text:
            continue
        ids = [cid for cid in item.get("chunk_ids") or [] if cid in valid_ids]  # uydurma kimlik atılır
        para = item.get("paragraph")
        claims.append(Claim(claim_id=len(claims) + 1, text=text, chunk_ids=list(dict.fromkeys(ids)),
                            paragraph=para if isinstance(para, int) and para > 0 else 1))
    return claims


def writer_node(state: ResearchState) -> dict:
    if not state.papers:
        return {"final_summary": "Uygun makale bulunamadı.", "log": state.log + ["Writer: makale yok"]}
    passages = gather_passages(state)
    titles = {p.paper_id: f"{p.title} ({p.year or 'n.d.'})" for p in state.papers}
    context = "\n\n".join(
        f"[{c.chunk_id}] {titles.get(paper_of(c.chunk_id), '')} / {c.section}\n{c.text}" for c in passages
    )
    table = f"\n\nComparison table (for structure only, do not cite it):\n{state.comparison_table}" \
        if state.comparison_table else ""
    revising = bool(state.verdicts)
    prompt = (
        f"Research question: {state.question}{table}\n\nPassages:\n{context}"
        + (_feedback(state) if revising else "")
        + "\n\nWrite a literature summary of about 200-300 words in 2-4 paragraphs that answers the "
        "question and compares the approaches. Return JSON: "
        '{"claims": [{"text": "one sentence", "chunk_ids": ["passage id", ...], "paragraph": 1}]}'
    )
    claims, err = [], ""
    try:
        claims = parse_claims(llm.generate_json(prompt, SYSTEM), {c.chunk_id for c in passages})
    except (ValueError, RuntimeError) as e:
        err = f" ({type(e).__name__})"
    if not claims:
        return {"final_summary": "Özet üretilemedi (LLM geçerli iddia döndürmedi).", "claims": [],
                "log": state.log + [f"Writer: iddia üretilemedi{err}"]}
    stage = f"revizyon {state.revision_count}" if revising else "ilk taslak"
    return {
        "claims": claims,
        "draft": render(claims),
        "verdicts": [],
        "log": state.log + [f"Writer ({stage}): {len(claims)} iddia, {len(passages)} pasajdan"],
    }
