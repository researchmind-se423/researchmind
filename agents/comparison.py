"""Comparison ajanı: Reader'ın çıkardığı PaperInfo'lardan yöntem karşılaştırma tablosu üretir.

Tablo deterministik olarak PaperInfo alanlarından kurulur; LLM yalnızca hücreleri kısaltır ve
makaleler arası gözlemler yazar. LLM başarısız olursa ham alanlar kırpılarak kullanılır, yani
tablo her durumda üretilir ve içindeki bilgi Reader'ın kanıtlı çıktısının dışına çıkmaz.
"""
import re

import llm
from state import Paper, PaperInfo, ResearchState

COLUMNS = (  # (tablo başlığı, PaperInfo alanı)
    ("Approach", "method"),
    ("Dataset", "dataset"),
    ("Metrics", "metrics"),
    ("Results", "key_findings"),
)
NOT_STATED = "belirtilmemiş"
MAX_CELL = 160
MAX_TITLE = 60
_ID_RE = re.compile(r"\b(?:arxiv|oa|s2):[^\s,;\[\]]*[^\s,;\[\].]")  # metindeki makale kimlikleri

SYSTEM = (
    "You compare scientific papers. Use ONLY the extracted fields you are given; never add "
    "facts. Shorten each field to a compact table cell (at most ~20 words, keep dataset names "
    "and numbers). If a field is \"belirtilmemiş\", keep it as \"-\". Then write 2-4 short "
    "observations that compare the papers (shared datasets, differing approaches, best "
    "results), each listing the paper IDs it is based on."
)


def _clip(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def _cell(text: str) -> str:
    """Markdown tablo hücresi: boru karakteri kaçırılır, boş/belirtilmemiş '-' olur."""
    if not text or text.strip() in (NOT_STATED, "-"):
        return "-"
    return _clip(text, MAX_CELL).replace("|", "\\|")


def build_table(papers: list[Paper], infos: list[PaperInfo], cells: dict[str, dict] | None = None) -> str:
    """Her makale için bir satır. `cells` LLM'in kısalttığı hücreler; yoksa ham alanlar kırpılır."""
    by_id = {i.paper_id: i for i in infos}
    cells = cells or {}
    header = "| Paper | Year | " + " | ".join(c for c, _ in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 2)
    rows = [header, sep]
    for p in papers:
        info = by_id.get(p.paper_id)
        if info is None:
            continue
        short = cells.get(p.paper_id, {})
        values = []
        for col, field in COLUMNS:
            raw = getattr(info, field)
            v = short.get(col.lower()) if raw != NOT_STATED else None  # LLM 'belirtilmemiş'i dolduramaz
            values.append(_cell(v if isinstance(v, str) and v.strip() else raw))
        title = _clip(p.title, MAX_TITLE).replace("|", "\\|")
        rows.append(f"| {title} [{p.paper_id}] | {p.year or '-'} | " + " | ".join(values) + " |")
    return "\n".join(rows) if len(rows) > 2 else ""


def _ask_llm(question: str, papers: list[Paper], infos: list[PaperInfo]) -> tuple[dict, list[str]]:
    """LLM'den kısaltılmış hücreler ve kaynaklı gözlemler ister. Hata olursa boş döner."""
    titles = {p.paper_id: p.title for p in papers}
    blocks = []
    for i in infos:
        fields = "\n".join(f"  {col.lower()}: {getattr(i, f)}" for col, f in COLUMNS)
        blocks.append(f"[{i.paper_id}] {titles.get(i.paper_id, '')}\n{fields}")
    prompt = (
        f"Research question: {question}\n\nPapers:\n" + "\n\n".join(blocks) + "\n\n"
        'Return JSON: {"rows": {"<paper id>": {"approach": "...", "dataset": "...", '
        '"metrics": "...", "results": "..."}}, '
        '"observations": [{"text": "...", "paper_ids": ["<paper id>", ...]}]}'
    )
    try:
        data = llm.generate_json(prompt, SYSTEM)
    except (ValueError, RuntimeError):
        return {}, []
    if not isinstance(data, dict):
        return {}, []

    valid = set(titles)
    rows = data.get("rows") if isinstance(data.get("rows"), dict) else {}
    cells = {pid: r for pid, r in rows.items() if pid in valid and isinstance(r, dict)}

    observations = []
    for o in data.get("observations") or []:
        if not isinstance(o, dict) or not isinstance(o.get("text"), str):
            continue
        text = o["text"].strip()
        inline = _ID_RE.findall(text)
        if any(pid not in valid for pid in inline):  # metinde uydurma kimlik var
            continue
        if inline:  # model kaynakları metnin içine yazmış: tekrar ekleme
            observations.append(text)
            continue
        ids = [pid for pid in o.get("paper_ids") or [] if pid in valid]
        if ids:  # kaynağı olmayan gözlemler atılır
            observations.append(f"{text} " + " ".join(f"[{pid}]" for pid in ids))
    return cells, observations


def comparison_node(state: ResearchState) -> dict:
    infos = [i for i in state.infos if i.paper_id in {p.paper_id for p in state.papers}]
    if not infos:
        return {"comparison_table": "", "log": state.log + ["Comparison: karşılaştırılacak bilgi yok"]}
    cells, observations = _ask_llm(state.question, state.papers, infos)
    table = build_table(state.papers, infos, cells)
    if observations:
        table += "\n\n**Observations**\n\n" + "\n".join(f"- {o}" for o in observations)
    mode = "LLM ile kısaltıldı" if cells else "ham alanlar (LLM kullanılamadı)"
    log = f"Comparison: {len(infos)} makalelik tablo, {len(observations)} gözlem ({mode})"
    return {"comparison_table": table, "log": state.log + [log]}
