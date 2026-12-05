"""Command line: python main.py "research question" """
import sys

import graph


def main():
    if len(sys.argv) < 2:
        print('Usage: python main.py "research question"')
        return
    state = graph.run(" ".join(sys.argv[1:]))
    print("\n== Log ==")
    print("\n".join(state.log))
    print("\n== Papers ==")
    for i, p in enumerate(state.papers, 1):
        print(f"{i}. [{p.relevance}] {p.title} ({p.year}) {p.paper_id}")
    print("\n== Paper details (Reader) ==")
    for info in state.infos:
        print(f"- {info.paper_id}")
        for field in ("problem", "method", "dataset", "metrics", "key_findings"):
            print(f"    {field}: {getattr(info, field)}")
        print(f"    evidence: {', '.join(info.evidence_chunk_ids) or '-'}")
    print("\n== Comparison table ==")
    print(state.comparison_table or "(none)")
    print("\n== Summary ==")
    print(state.final_summary)
    if state.verdicts:
        print("\n== Verification (Critic) ==")
        labels = {v.claim_id: v for v in state.verdicts}
        for c in state.claims:
            v = labels.get(c.claim_id)
            if v:
                reason = f" ({v.reason})" if v.label != "supported" else ""
                print(f"  [{v.label}] {c.text}{reason}")


if __name__ == "__main__":
    main()
