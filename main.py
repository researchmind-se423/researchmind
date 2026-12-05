"""Komut satırı: python main.py "araştırma sorusu" """
import sys

import graph


def main():
    if len(sys.argv) < 2:
        print('Kullanım: python main.py "araştırma sorusu"')
        return
    state = graph.run(" ".join(sys.argv[1:]))
    print("\n== Log ==")
    print("\n".join(state.log))
    print("\n== Makaleler ==")
    for i, p in enumerate(state.papers, 1):
        print(f"{i}. [{p.relevance}] {p.title} ({p.year}) {p.paper_id}")
    print("\n== Makale bilgileri (Reader) ==")
    for info in state.infos:
        print(f"- {info.paper_id}")
        for field in ("problem", "method", "dataset", "metrics", "key_findings"):
            print(f"    {field}: {getattr(info, field)}")
        print(f"    kanıt: {', '.join(info.evidence_chunk_ids) or '-'}")
    print("\n== Karşılaştırma tablosu ==")
    print(state.comparison_table or "(yok)")
    print("\n== Özet ==")
    print(state.final_summary)
    if state.verdicts:
        print("\n== Doğrulama (Critic) ==")
        labels = {v.claim_id: v for v in state.verdicts}
        for c in state.claims:
            v = labels.get(c.claim_id)
            if v:
                reason = f" ({v.reason})" if v.label != "supported" else ""
                print(f"  [{v.label}] {c.text}{reason}")


if __name__ == "__main__":
    main()
