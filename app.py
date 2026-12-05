"""ResearchMind web arayüzü (Streamlit).

Çalıştırma:  .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""
import time

import streamlit as st

import config
import graph
import report
from agents.writer import all_chunks, paper_of
from state import ResearchState

st.set_page_config(page_title="ResearchMind", page_icon="📚", layout="wide")

STEPS = {  # düğüm -> (bitince gösterilen ad, sıradaki adımın açıklaması)
    "planner": ("Planner", "Makaleler aranıyor…"),
    "search": ("Search", "PDF'ler indirilip bölümlere ayrılıyor…"),
    "ingest": ("Ingest", "Makalelerden bilgi çıkarılıyor…"),
    "reader": ("Reader", "Yöntemler karşılaştırılıyor…"),
    "comparison": ("Comparison", "Özet yazılıyor…"),
    "writer": ("Writer", "İddialar kaynaklarla doğrulanıyor…"),
    "critic": ("Critic", "Özet revize ediliyor…"),
}
LABEL_UI = {"supported": ("✅", "Destekli"), "partial": ("⚠️", "Kısmen destekli"),
            "unsupported": ("❌", "Desteksiz (özetten çıkarıldı)")}
EXAMPLES = [
    "How is contrastive learning used for medical image segmentation with limited labels?",
    "What retrieval-augmented generation methods reduce hallucination in LLMs?",
    "How are graph neural networks applied to traffic forecasting?",
]


@st.cache_resource(show_spinner="Embedding modeli yükleniyor…")
def cached_embedder():
    import rag
    return rag.Embedder()


def compiled_graph():
    """Graf her çalıştırmada yeniden kurulur (ucuz). Önbelleğe alınırsa Streamlit kod değişince
    modülleri yeniden yüklediğinde eski sınıflarla kalır ve state doğrulaması bozulur.
    Pahalı olan embedding modeli ise bir kez yüklenip yeni rag modülüne verilir."""
    import rag
    rag._EMBEDDER = cached_embedder()
    return graph.build_graph()


def run_pipeline(question: str) -> tuple[ResearchState, float]:
    start = time.time()
    values, seen_log = None, 0
    with st.status("Soru alt sorgulara bölünüyor…", expanded=True) as status:
        for mode, chunk in compiled_graph().stream(ResearchState(question=question),
                                                   stream_mode=["updates", "values"]):
            if mode == "values":
                values = chunk
                continue
            for node, update in chunk.items():
                log = (update or {}).get("log") or []
                for line in log[seen_log:]:
                    status.write(("⚠️ " if line.startswith("Uyarı") else "✔️ ") + line)
                seen_log = max(seen_log, len(log))
                if node in STEPS:
                    status.update(label=STEPS[node][1])
        elapsed = time.time() - start
        status.update(label=f"Tamamlandı ({elapsed:.0f} sn)", state="complete", expanded=False)
    return ResearchState(**values), elapsed


def show_summary(state: ResearchState, elapsed: float):
    counts = report.verification_counts(state)
    total = sum(counts.values())
    full_text = {c.paper_id for c in state.chunks if c.section != "abstract"}
    cols = st.columns(5)
    cols[0].metric("Makale", len(state.papers))
    cols[1].metric("Tam metin", f"{len(full_text)}/{len(state.papers)}")
    cols[2].metric("Destekli iddia", f"{counts['supported']}/{total}" if total else "-")
    cols[3].metric("Revizyon", state.revision_count)
    cols[4].metric("Süre", f"{elapsed:.0f} sn")

    st.markdown(report.numbered_citations(state.final_summary, state.papers))
    if counts["partial"]:
        st.caption(f"⚠️ {counts['partial']} iddia kısmen destekli; ayrıntılar Doğrulama sekmesinde.")
    st.download_button("Raporu indir (.md)", report.to_markdown(state),
                       file_name="researchmind_rapor.md", mime="text/markdown")


def show_papers(state: ResearchState):
    for n, p in enumerate(state.papers, 1):
        url = report.paper_url(p.paper_id)
        title = f"[{p.title}]({url})" if url else p.title
        st.markdown(f"**[{n}] {title}**")
        meta = [str(p.year or "n.d."), ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")]
        if p.citation_count is not None:
            meta.append(f"{p.citation_count} atıf")
        meta.append(f"ilgi skoru {p.relevance:.2f}")
        meta.append(f"kaynak: {p.source}")
        st.caption(" · ".join(m for m in meta if m))
        if p.pdf_url:
            st.markdown(f"[PDF]({p.pdf_url})")
        with st.expander("Özet"):
            st.write(p.abstract or "Özet yok.")


def show_comparison(state: ResearchState):
    if not state.comparison_table:
        st.info("Karşılaştırma tablosu üretilemedi.")
        return
    st.markdown(report.numbered_citations(state.comparison_table, state.papers))


def show_verification(state: ResearchState):
    if not state.verdicts:
        st.info("Doğrulama yapılmadı.")
        return
    st.caption("Her iddia yalnızca kendi gösterdiği pasajlarla karşılaştırıldı.")
    texts = {c.chunk_id: c for c in all_chunks(state)}
    verdicts = {v.claim_id: v for v in state.verdicts}
    for claim in state.claims:
        v = verdicts.get(claim.claim_id)
        if v is None:
            continue
        icon, name = LABEL_UI[v.label]
        cites = " ".join(f"[{pid}]" for pid in dict.fromkeys(paper_of(cid) for cid in claim.chunk_ids))
        st.markdown(f"{icon} **{name}** — {report.numbered_citations(f'{claim.text} {cites}'.strip(), state.papers)}")
        if v.label != "supported" and v.reason:
            st.caption(f"Gerekçe: {v.reason}")
        with st.expander(f"Kaynak pasajlar ({len(claim.chunk_ids)})"):
            for cid in claim.chunk_ids:
                c = texts.get(cid)
                st.markdown(f"`{cid}`" + (f" · {c.section}" if c else ""))
                st.write(c.text if c else "Pasaj bulunamadı.")


def show_infos(state: ResearchState):
    titles = {p.paper_id: p.title for p in state.papers}
    for info in state.infos:
        with st.expander(titles.get(info.paper_id, info.paper_id)):
            for field, label in (("problem", "Problem"), ("method", "Yöntem"), ("dataset", "Veri seti"),
                                 ("metrics", "Metrikler"), ("key_findings", "Bulgular")):
                st.markdown(f"**{label}:** {getattr(info, field)}")
            st.caption("Kanıt: " + (", ".join(info.evidence_chunk_ids) or "-"))


# ---------------------------------------------------------------- sayfa
with st.sidebar:
    st.header("Ayarlar")
    config.MAX_PAPERS = st.slider("Makale sayısı", 3, 10, config.MAX_PAPERS)
    config.MAX_REVISIONS = st.slider("En fazla revizyon", 0, 3, config.MAX_REVISIONS)
    st.caption(f"LLM: {config.LLM_PROVIDER} ({config.GEMINI_MODEL if config.LLM_PROVIDER == 'gemini' else config.GROQ_MODEL})")
    st.caption("Sonuçlar diske cache'lenir; aynı soru ikinci kez çok daha hızlı çalışır.")

st.title("📚 ResearchMind")
st.write("Bir araştırma sorusu yazın: ajanlar makaleleri bulur, okur, karşılaştırır ve her iddiası "
         "kaynakla doğrulanmış bir literatür özeti yazar.")

if not (config.GEMINI_API_KEY or config.GROQ_API_KEY):
    st.error("LLM anahtarı bulunamadı. `.env` dosyasına `GEMINI_API_KEY` ekleyip uygulamayı yeniden başlatın.")
    st.stop()

example = st.selectbox("Örnek sorular", [""] + EXAMPLES, format_func=lambda s: s or "— seçin ya da kendiniz yazın —")
with st.form("ask"):
    question = st.text_area("Araştırma sorusu (İngilizce önerilir)", value=example, height=80)
    submitted = st.form_submit_button("Araştır", type="primary")

if submitted:
    if not question.strip():
        st.warning("Lütfen bir soru yazın.")
    else:
        try:
            state, elapsed = run_pipeline(question.strip())
            st.session_state["result"] = (state.model_dump(), elapsed)
        except Exception as e:  # LLM kotası, ağ hatası vb.
            st.error(f"Çalıştırma başarısız: {type(e).__name__}: {e}")

if "result" in st.session_state:
    data, elapsed = st.session_state["result"]
    state = ResearchState(**data)
    tabs = st.tabs(["Özet", "Makaleler", "Karşılaştırma", "Doğrulama", "Makale bilgileri", "Log"])
    with tabs[0]:
        show_summary(state, elapsed)
    with tabs[1]:
        show_papers(state)
    with tabs[2]:
        show_comparison(state)
    with tabs[3]:
        show_verification(state)
    with tabs[4]:
        show_infos(state)
    with tabs[5]:
        st.code("\n".join(state.log), language=None)
