"""Helpers that make the results readable: paper links, numbered citations and report export
(Markdown and PDF). The web interface (app.py) and the command line share them."""
import re
from pathlib import Path

from state import Paper, ResearchState

_CITE = re.compile(r"\[((?:arxiv|oa|s2|user):[^\]]+)\]")


def paper_url(paper_id: str) -> str | None:
    kind, _, ident = paper_id.partition(":")
    return {
        "arxiv": f"https://arxiv.org/abs/{ident}",
        "oa": f"https://openalex.org/{ident}",
        "s2": f"https://www.semanticscholar.org/paper/{ident}",
    }.get(kind)


def numbering(papers: list[Paper]) -> dict[str, int]:
    """Paper id -> its number in the reference list (starting at 1)."""
    return {p.paper_id: i for i, p in enumerate(papers, 1)}


def numbered_citations(text: str, papers: list[Paper], links: bool = True) -> str:
    """Turns '[arxiv:1234]' citations into '[1]'; with links=True they link to the paper.
    An id that is not in the reference list is left as it is (not hidden)."""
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


def verification_note(state: ResearchState) -> str:
    c = verification_counts(state)
    total = sum(c.values())
    if not total:
        return ""
    return (f"Verification: {c['supported']} of {total} claims are fully supported by their sources, "
            f"{c['partial']} partially; {state.revision_count} revision(s) were made.")


def to_markdown(state: ResearchState) -> str:
    """The whole result as one Markdown report (for download)."""
    parts = [f"# ResearchMind report\n\n**Question:** {state.question}\n"]
    summary = numbered_citations(state.final_summary, state.papers, links=False)
    parts.append("## Literature summary\n\n" + summary)
    note = verification_note(state)
    if note:
        parts.append(f"_{note}_")
    if state.comparison_table:
        table = numbered_citations(state.comparison_table, state.papers, links=False)
        parts.append("## Method comparison\n\n" + table)
    if state.papers:
        refs = "\n".join(f"- {reference(p, n)}" for n, p in enumerate(state.papers, 1))
        parts.append("## References\n\n" + refs)
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------- PDF

# TrueType fonts with wide Unicode coverage; the first one found is used. Without one, the PDF
# falls back to the built-in Helvetica, which only covers Latin-1.
_FONT_CANDIDATES = (
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf",
     "C:/Windows/Fonts/arialbi.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
    ("/Library/Fonts/Arial Unicode.ttf",) * 4,
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
     "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
     "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
)
_LATIN1 = str.maketrans({"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "…": "...",
                         "≥": ">=", "≤": "<=", "→": "->", "×": "x", "−": "-", "•": "-"})

# Characters models like to write that common fonts (Arial too) have no glyph for: shown as boxes.
_NO_GLYPH = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2009": " ", "\u202f": " ", "\u00a0": " ",
                           "\u200b": None, "\u2060": None})


def _setup_font(pdf) -> tuple[str, bool]:
    """Registers a Unicode font if one is installed. Returns (font family, unicode?)."""
    for regular, bold, italic, bold_italic in _FONT_CANDIDATES:
        if not Path(regular).exists():
            continue
        for style, path in (("", regular), ("B", bold), ("I", italic), ("BI", bold_italic)):
            pdf.add_font("body", style, path if Path(path).exists() else regular)
        return "body", True
    return "helvetica", False


_COL_WIDTHS = (24, 7, 18, 17, 16, 18)  # Paper, Year, Approach, Dataset, Metrics, Results (%)
_ACCENT = (31, 58, 96)  # dark blue headings


def _html(state: ResearchState) -> str:
    from markdown_it import MarkdownIt

    html = MarkdownIt("commonmark").enable("table").render(to_markdown(state))
    html = re.sub(r"(?<![\"'>])(https?://[^\s<]+)", r'<a href="\1">\1</a>', html)  # clickable URLs
    # Comparison table: narrow year column, wider paper column, left-aligned cells.
    widths = iter(_COL_WIDTHS)
    html = re.sub(r"<th>", lambda m: f'<th width="{next(widths, 16)}%">', html)
    return html.replace("<td>", '<td align="left">')


def to_pdf(state: ResearchState) -> bytes:
    """The same report as to_markdown, laid out as a PDF."""
    from fpdf import FPDF
    from fpdf.fonts import TextStyle

    pdf = FPDF(format="A4")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(True, margin=18)
    family, unicode_ok = _setup_font(pdf)
    pdf.add_page()
    pdf.set_font(family, size=10)
    html = _html(state).translate(_NO_GLYPH)
    if not unicode_ok:
        html = html.translate(_LATIN1).encode("latin-1", "replace").decode("latin-1")
    styles = {tag: TextStyle(font_family=family, color=_ACCENT, font_size_pt=size, t_margin=top, b_margin=0.4)
              for tag, size, top in (("h1", 20, 0), ("h2", 15, 5.5), ("h3", 12, 5))}
    pdf.write_html(html, font_family=family, tag_styles=styles, table_line_separators=True,
                   li_prefix_color=_ACCENT)
    return bytes(pdf.output())


# ---------------------------------------------------------------- BibTeX

def _bib_escape(text: str) -> str:
    """Escapes characters with a special meaning in BibTeX/LaTeX values."""
    text = re.sub(r"\s+", " ", text).strip()
    for ch in "&%$#_":
        text = text.replace(ch, "\\" + ch)
    return text.replace("{", r"\{").replace("}", r"\}")


def bibtex_key(p: Paper, used: set[str]) -> str:
    """'chaitanya2020contrastive'-style key, made unique within the export."""
    last = re.sub(r"[^a-z]", "", (p.authors[0].split()[-1] if p.authors and p.authors[0].split() else "").lower())
    words = [w for w in re.findall(r"[a-z]+", p.title.lower()) if w not in {"a", "an", "the", "on", "of", "for"}]
    base = f"{last or 'paper'}{p.year or ''}{words[0] if words else ''}"
    key, n = base, 1
    while key in used:
        n += 1
        key = f"{base}{chr(ord('a') + n - 2)}" if n <= 27 else f"{base}{n}"
    used.add(key)
    return key


def to_bibtex(papers: list[Paper]) -> str:
    """The selected papers as BibTeX entries, in reference-list order."""
    entries, used = [], set()
    for p in papers:
        kind, _, ident = p.paper_id.partition(":")
        fields = [("title", "{" + _bib_escape(p.title) + "}")]
        if p.authors:
            fields.append(("author", " and ".join(_bib_escape(a) for a in p.authors if a)))
        if p.year:
            fields.append(("year", str(p.year)))
        if kind == "arxiv":
            fields += [("eprint", ident), ("archivePrefix", "arXiv")]
        url = paper_url(p.paper_id)
        if url:
            fields.append(("url", url))
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields)
        entries.append(f"@article{{{bibtex_key(p, used)},\n{body}\n}}")
    return "\n\n".join(entries) + ("\n" if entries else "")
