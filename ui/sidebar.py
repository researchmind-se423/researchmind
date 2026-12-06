"""The sidebar shared by every page: new research, search, past runs by date, How it works and the
current model with its estimated requests left today."""
from html import escape

import streamlit as st

import config
import history
import llm
from ui import components as c


def new_research():
    for key in ("run_id", "pending_run", "notice"):
        st.session_state.pop(key, None)
    st.session_state["question"] = ""
    st.session_state["sources"] = {}


def _open(run_id: str):
    st.session_state["run_id"] = run_id
    st.session_state.pop("notice", None)


def _run_row(r: dict, group: str, research_page):
    rid = r["id"]
    if rid == st.session_state.get("run_id"):
        st.markdown(f"<style>.st-key-runrow_{rid} {{ background:#242734; box-shadow: inset 2px 0 0 #8b82ff; }}"
                    f".st-key-runrow_{rid} button p {{ color:#f1f2f7; }}</style>", unsafe_allow_html=True)
    model = config.MODELS.get(r.get("model") or "", {}).get("short", "")
    meta = " · ".join(x for x in (f"{r['papers']} papers", c.run_time_label(r["created"], group), model) if x)
    title = r["question"].replace("\n", " ")
    with st.container(horizontal=True, key=f"runrow_{rid}", gap=None, vertical_alignment="center", wrap=False):
        if st.button(f"{title}\n\n{meta}", key=f"run_{rid}", width="stretch"):
            _open(rid)
            st.switch_page(research_page)
        with st.popover("⋯", key=f"runmenu_{rid}"):
            name = st.text_input("Rename research", value=r["question"], key=f"rename_{rid}")
            if st.button("Save name", key=f"save_{rid}", width="stretch"):
                history.rename(rid, name or r["question"])
                st.rerun()
            if st.button("Delete research", key=f"del_{rid}", width="stretch", icon=":material/delete:"):
                history.delete(rid)
                if st.session_state.get("run_id") == rid:
                    new_research()
                st.rerun()


def render(research_page, how_page):
    with st.sidebar:
        st.markdown('<div class="rm-brand"><div class="rm-logo">✦</div><span>Research<span>Mind</span></span>'
                    '<span class="rm-beta">BETA</span></div>', unsafe_allow_html=True)
        if st.button("New research", key="new_research", icon=":material/add_box:", width="stretch"):
            new_research()
            st.switch_page(research_page)
        query = st.text_input("Search past research", key="run_search", placeholder="Search past research",
                              label_visibility="collapsed", icon=":material/search:")
        runs = history.list_runs(limit=200)
        groups = c.group_runs(runs, query)
        if not runs:
            st.caption("Finished research appears here and reopens instantly, without new LLM calls.")
        elif not groups:
            st.caption("No research found.")
        for group, items in groups.items():
            st.markdown(f'<div class="rm-group">{group}</div>', unsafe_allow_html=True)
            for r in items:
                _run_row(r, group, research_page)

        with st.container(key="sidebar_footer"):
            st.page_link(how_page, label="How it works", icon=":material/menu_book:", width="stretch")
            model = st.session_state.get("model", llm.current_model())
            m = config.MODELS[model]
            left = llm.remaining(model)
            ok = llm.has_key(model) and left > 0
            status = f"{left} of {m['limit']} requests left today" if llm.has_key(model) else "No API key in .env"
            st.markdown(f'<div class="rm-model-label"><span class="rm-dot{"" if ok else " off"}"></span>'
                        f'<div><b>{escape(m["short"])}</b><small>{status}</small></div></div>', unsafe_allow_html=True)
