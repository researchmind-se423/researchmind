"""Reader agent, two nodes:

1. `ingest_node`: downloads the PDFs of the selected papers, splits them into sections and chunks.
2. `reader_node`: for each paper, finds the relevant passages with RAG and has the LLM extract
   structured information (problem, method, dataset, metrics, findings). Each field is stored
   with the chunk ids it is based on; Comparison and the Critic use them.
"""
from concurrent.futures import ThreadPoolExecutor

import config
import llm
import rag
from state import NOT_STATED, Chunk, PaperInfo, ResearchState
from tools import pdf_parser

FIELDS = ("problem", "method", "dataset", "metrics", "key_findings")
# One in-paper search query per field; the results are merged and given to the LLM.
FIELD_QUERIES = {
    "problem": "research problem motivation and goal of the paper",
    "method": "proposed method approach model architecture",
    "dataset": "datasets benchmarks used in experiments",
    "metrics": "evaluation metrics accuracy F1 BLEU score",
    "key_findings": "main results findings improvement over baselines conclusion",
}
PER_FIELD_K = 2
MAX_PASSAGES = 8

SYSTEM = (
    "You extract structured information from scientific paper passages. Use ONLY the given "
    "passages. If a field is not stated in them, write exactly \"not stated\". Keep each field "
    "short (one or two sentences). For each field, list the passage IDs that support it."
)


def ingest_node(state: ResearchState) -> dict:
    if not state.papers:
        return {"log": state.log + ["Reader: no papers to process"]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pdf_parser.chunk_paper, state.papers))

    chunks, n_pdf, abstract_only = [], 0, []
    for paper, (paper_chunks, kind) in zip(state.papers, results):
        chunks.extend(paper_chunks)
        if kind == "pdf":
            n_pdf += 1
        else:
            abstract_only.append(paper.paper_id)
    log = [f"Reader: full text for {n_pdf}/{len(state.papers)} papers, {len(chunks)} chunks"]
    if abstract_only:
        log.append(f"Warning: PDF not available, using the abstract only: {', '.join(abstract_only)}")
    return {"chunks": chunks, "log": state.log + log}


def select_passages(store: rag.VectorStore, paper_id: str) -> list[Chunk]:
    """Takes the most relevant passages for each field; the abstract chunk is always included."""
    picked: dict[str, Chunk] = {}
    for c in store.chunks:
        if c.paper_id == paper_id and c.section == "abstract":
            picked[c.chunk_id] = c
    for query in FIELD_QUERIES.values():
        for c, _ in store.search(query, k=PER_FIELD_K, paper_id=paper_id):
            picked.setdefault(c.chunk_id, c)
    return list(picked.values())[:MAX_PASSAGES]


def extract_info(paper_id: str, title: str, passages: list[Chunk]) -> PaperInfo:
    if not passages:
        return PaperInfo(paper_id=paper_id)
    context = "\n\n".join(f"[{c.chunk_id}] ({c.section}) {c.text}" for c in passages)
    schema = ", ".join(f'"{f}": "...", "{f}_ids": ["passage id", ...]' for f in FIELDS)
    prompt = f"Paper: {title}\n\nPassages:\n{context}\n\nReturn JSON: {{{schema}}}"
    try:
        data = llm.generate_json(prompt, SYSTEM)
    except (ValueError, RuntimeError):
        data = {}
    if not isinstance(data, dict):
        data = {}

    valid = {c.chunk_id for c in passages}
    values, evidence = {}, []
    for f in FIELDS:
        v = data.get(f)
        v = v.strip() if isinstance(v, str) else ""
        values[f] = NOT_STATED if not v or v.lower().startswith("not stated") else v
        ids = data.get(f"{f}_ids") or []
        for cid in ids if isinstance(ids, list) else []:
            if cid in valid and cid not in evidence:  # drop invented ids
                evidence.append(cid)
    return PaperInfo(paper_id=paper_id, evidence_chunk_ids=evidence, **values)


def reader_node(state: ResearchState) -> dict:
    if not state.chunks:
        return {"infos": [], "log": state.log + ["Reader: no chunks, nothing extracted"]}
    store = rag.VectorStore(state.chunks)
    # Passages are picked one paper at a time (the embedder is shared), then the LLM requests run
    # in parallel; pool.map keeps the papers in their original order.
    work = [(p.paper_id, p.title, select_passages(store, p.paper_id)) for p in state.papers]
    with ThreadPoolExecutor(max_workers=max(1, config.READER_WORKERS)) as pool:
        infos = list(pool.map(lambda w: extract_info(*w), work))
    filled = sum(sum(getattr(i, f) != NOT_STATED for f in FIELDS) for i in infos)
    log = (f"Reader: extracted information from {len(infos)} papers "
           f"({filled}/{len(infos) * len(FIELDS)} fields filled, embedding: {store.embedder.backend})")
    return {"infos": infos, "log": state.log + [log]}
