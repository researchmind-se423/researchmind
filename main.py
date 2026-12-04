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
    print("\n== Özet ==")
    print(state.final_summary)


if __name__ == "__main__":
    main()
