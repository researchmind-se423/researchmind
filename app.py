r"""ResearchMind web interface (Streamlit).

Run:  .\.venv\Scripts\python.exe -m streamlit run app.py
"""
import streamlit as st

from ui import how_it_works, research, sidebar, styles

st.set_page_config(page_title="ResearchMind", page_icon="✦", layout="wide", initial_sidebar_state="expanded")
styles.apply()

research_page = st.Page(research.page, title="Research", icon="🔎", url_path="research", default=True)
how_page = st.Page(how_it_works.page, title="How it works", icon="🧭", url_path="how-it-works")
how_it_works.RESEARCH_PAGE = research_page
page = st.navigation([research_page, how_page], position="hidden")
sidebar.render(research_page, how_page)
page.run()
