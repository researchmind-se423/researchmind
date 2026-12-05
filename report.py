"""Sonuçları okunur hale getiren yardımcılar: makale bağlantıları, numaralı atıflar ve
Markdown rapor dışa aktarımı. Arayüz (app.py) ve komut satırı bunları ortak kullanır."""
import re

from state import Paper, ResearchState

_CITE = re.compile(r"\[((?:arxiv|oa|s2):[^\]]+)\]")


def paper_url(paper_id: str) -> str | None:
    kind, _, ident = paper_id.partition(":")
    return {
        "arxiv": f"https://arxiv.org/abs/{ident}",
        "oa": f"https://openalex.org/{ident}",
        "s2": f"https://www.semanticscholar.org/paper/{ident}",
    }.get(kind)


def numbering(papers: list[Paper]) -> dict[str, int]:
    """Makale kimliği -> kaynakçadaki sıra numarası (1'den başlar)."""
    return {p.paper_id: i for i, p in enumerate(papers, 1)}


def numbered_citations(text: str, papers: list[Paper], links: bool = True) -> str:
    """'[arxiv:1234]' atıflarını '[1]' biçimine çevirir; links=True ise makaleye bağlanır.
    Kaynakçada olmayan bir kimlik görülürse olduğu gibi bırakılır (gizlenmez)."""
    nums = numbering(papers)

    def repl(m: re.Match) -> str:
        pid = m.group(1)
        if pid not in nums:
            return m.group(0)
        url = paper_url(pid)
        return f"[[{nums[pid]}]]({url})" if links and url else f"[{nums[pid]}]"

    return _CITE.sub(repl, text)


def reference(p: Paper, n: int) -> str:
    authors = ", ".join(a for a in p.authors[:3] if a)
    if len(p.authors) > 3:
        authors += " et al."
    url = paper_url(p.paper_id)
    tail = f" {url}" if url else f" ({p.paper_id})"
    prefix = (authors if authors.endswith(".") else authors + ".") + " " if authors else ""
    return f"[{n}] {prefix}{p.title} ({p.year or 'n.d.'}).{tail}"


def verification_counts(state: ResearchState) -> dict[str, int]:
    counts = {"supported": 0, "partial": 0, "unsupported": 0}
    for v in state.verdicts:
        counts[v.label] = counts.get(v.label, 0) + 1
    return counts


def to_markdown(state: ResearchState) -> str:
    """Tüm sonucu tek bir Markdown raporu olarak döndürür (indirme için)."""
    c = verification_counts(state)
    total = sum(c.values())
    parts = [f"# ResearchMind raporu\n\n**Soru:** {state.question}\n"]
    parts.append("## Literatür özeti\n\n" + numbered_citations(state.final_summary, state.papers, links=False))
    if total:
        parts.append(f"_Doğrulama: {total} iddianın {c['supported']} tanesi kaynakla tam destekli, "
                     f"{c['partial']} kısmen destekli; {state.revision_count} revizyon yapıldı._")
    if state.comparison_table:
        table = numbered_citations(state.comparison_table, state.papers, links=False)
        parts.append("## Yöntem karşılaştırması\n\n" + table)
    if state.papers:
        refs = "\n".join(f"- {reference(p, n)}" for n, p in enumerate(state.papers, 1))
        parts.append("## Kaynaklar\n\n" + refs)
    return "\n\n".join(parts) + "\n"
