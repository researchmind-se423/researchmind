"""ResearchMind web interface (Streamlit).

Run:  .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""
import streamlit as st

from ui import how_it_works, research, styles

st.set_page_config(page_title="ResearchMind", page_icon="✦", layout="wide")
styles.apply()

pages = st.navigation([
    st.Page(research.page, title="Research", icon="🔎", url_path="research", default=True),
    st.Page(how_it_works.page, title="How it works", icon="🧭", url_path="how-it-works"),
])
pages.run()
