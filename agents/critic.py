"""Critic / Citation Verifier ajanı.

Writer'ın her iddiasını, yalnızca o iddianın gösterdiği kaynak pasajlarla karşılaştırır:
- supported: pasajlar iddiayı tam olarak söylüyor
- partial: iddianın bir kısmı (sayı, kapsam, kime ait olduğu) pasajlarda yok
- unsupported: pasajlar iddiayı desteklemiyor ya da kaynak gösterilmemiş

Desteksiz ya da kısmen desteklenen iddia varsa ve revizyon hakkı kaldıysa taslak Writer'a geri
gönderilir (kısmen desteklenenler çoğu zaman küçük uydurmalar içerir: yanlış sayı, yanlış yöntem
adı). Hak bitince desteksiz iddialar özetten çıkarılır; kısmen desteklenenler kalır ve doğrulama
raporunda gösterilir.
"""
import config
import llm
from agents.writer import all_chunks, render
from state import Claim, ResearchState, Verdict

BATCH = 8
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
    """Tüm iddiaları doğrular. İkinci değer Critic'in karar veremediği iddiaların kimlikleri."""
    verdicts: dict[int, Verdict] = {}
    to_check = []
    for c in claims:
        c_ids = [cid for cid in c.chunk_ids if cid in texts]
        if not c_ids:
            verdicts[c.claim_id] = Verdict(claim_id=c.claim_id, label="unsupported",
                                           reason="Kaynak pasaj gösterilmemiş.")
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
            if c.claim_id not in got:  # Critic karar veremedi: kanıtı olduğu için çıkarmıyoruz
                undecided.add(c.claim_id)
                got[c.claim_id] = Verdict(claim_id=c.claim_id, label="partial",
                                          reason="Critic doğrulayamadı (LLM yanıtı yok/eksik).")
        verdicts.update(got)
    return [verdicts[c.claim_id] for c in claims], undecided


def critic_node(state: ResearchState) -> dict:
    if not state.claims:  # Writer özet üretemedi ya da makale yok: doğrulanacak bir şey yok
        return {"log": state.log + ["Critic: doğrulanacak iddia yok"]}
    texts = {c.chunk_id: c.text for c in all_chunks(state)}
    verdicts, undecided = verify(state.claims, texts)
    count = {lab: sum(v.label == lab for v in verdicts) for lab in LABELS}
    summary = (f"{count['supported']} destekli, {count['partial']} kısmen, "
               f"{count['unsupported']} desteksiz / {len(verdicts)} iddia")
    if undecided:
        summary += f" ({len(undecided)} iddia doğrulanamadı)"

    # Critic'in LLM hatası yüzünden karar veremediği iddialar revizyon sebebi sayılmaz.
    needs_fix = [v for v in verdicts if v.label != "supported" and v.claim_id not in undecided]
    if needs_fix and state.revision_count < config.MAX_REVISIONS:
        return {
            "verdicts": verdicts,
            "revision_count": state.revision_count + 1,
            "log": state.log + [f"Critic: {summary} -> Writer'a revizyona gönderildi"],
        }

    dropped = {v.claim_id for v in verdicts if v.label == "unsupported"}
    final = render(state.claims, exclude=dropped)
    note = f", {len(dropped)} desteksiz iddia özetten çıkarıldı" if dropped else ""
    return {
        "verdicts": verdicts,
        "final_summary": final or "Doğrulanabilen iddia kalmadı.",
        "log": state.log + [f"Critic: {summary}{note}"],
    }


def route_after_critic(state: ResearchState) -> str:
    """Özet kesinleştiyse bitir, değilse Writer'a dön."""
    return "done" if state.final_summary else "revise"
