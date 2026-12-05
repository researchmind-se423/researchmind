"""Writer (Adım 1 sürümü): makale özetlerinden atıflı literatür özeti yazar.

Sonraki adımlarda chunk düzeyinde atıf ve Critic geri bildirimi eklenecek.
"""
import llm
from state import ResearchState

SYSTEM = (
    "You are an academic writing assistant. Write ONLY from the provided paper abstracts. "
    "Every factual sentence must end with a citation that copies a paper ID exactly as it "
    "appears in square brackets in the source list, e.g. [arxiv:2301.00001] or [oa:W123]. "
    "Do not use outside knowledge and do not invent papers or IDs."
)


def writer_node(state: ResearchState) -> dict:
    if not state.papers:
        return {"final_summary": "Uygun makale bulunamadı.", "log": state.log + ["Writer: makale yok"]}
    sources = "\n\n".join(
        f"[{p.paper_id}] {p.title} ({p.year})\n{p.abstract}" for p in state.papers
    )
    prompt = (
        f"Research question: {state.question}\n\nPapers:\n{sources}\n\n"
        "Write a concise literature summary (about 200-300 words) answering the question."
    )
    text = llm.generate(prompt, SYSTEM)
    return {"final_summary": text, "draft": text, "log": state.log + ["Writer: özet yazıldı"]}
