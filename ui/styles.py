"""Custom CSS on top of the dark Streamlit theme (.streamlit/config.toml)."""
import streamlit as st

ACCENT = "#7C6CF2"

CSS = """
<style>
:root {
  --rm-accent: #7C6CF2;
  --rm-card: #161A26;
  --rm-card-2: #1C2131;
  --rm-border: #262C3D;
  --rm-muted: #8A91A6;
  --rm-green: #3DD68C;
  --rm-amber: #F5B544;
  --rm-red: #F26B6B;
}
.block-container { max-width: 1100px; padding-top: 2.2rem; }
.rm-eyebrow { color: var(--rm-muted); font-size: .72rem; font-weight: 600; letter-spacing: .12em;
  text-transform: uppercase; margin-bottom: .25rem; }
.rm-title { font-size: 2rem; font-weight: 700; line-height: 1.2; margin: 0 0 .4rem 0; }
.rm-subtitle { color: var(--rm-muted); margin-bottom: 1.2rem; }
.rm-brand { display: flex; align-items: center; gap: .6rem; font-size: 1.25rem; font-weight: 700;
  margin-bottom: 1.4rem; }
.rm-logo { width: 34px; height: 34px; border-radius: 9px; display: grid; place-items: center;
  background: linear-gradient(135deg, #8B7CF6, #5B4BD8); font-size: 1.05rem; }
.rm-beta { font-size: .62rem; font-weight: 700; letter-spacing: .08em; padding: .12rem .45rem;
  border-radius: 6px; background: rgba(124,108,242,.18); color: #B7ADFF; }

.rm-card { background: var(--rm-card); border: 1px solid var(--rm-border); border-radius: 14px;
  padding: 1.1rem 1.2rem; margin-bottom: 1rem; }

/* pipeline */
.rm-pipe-head { display: flex; justify-content: space-between; align-items: flex-start; }
.rm-pipe-title { font-size: 1.05rem; font-weight: 600; margin-top: .1rem; }
.rm-progress { height: 6px; border-radius: 99px; background: var(--rm-border); margin: .9rem 0 .35rem; overflow: hidden; }
.rm-progress > div { height: 100%; border-radius: 99px; background: var(--rm-accent); transition: width .4s; }
.rm-pipe-count { text-align: right; color: var(--rm-muted); font-size: .72rem; margin-bottom: .8rem; }
.rm-agents { display: grid; grid-template-columns: 1fr 1fr; gap: .85rem 1.6rem; }
@media (max-width: 720px) { .rm-agents { grid-template-columns: 1fr; } }
.rm-agent { display: flex; gap: .7rem; align-items: flex-start; }
.rm-agent-icon { flex: 0 0 30px; height: 30px; border-radius: 8px; display: grid; place-items: center;
  font-size: .85rem; background: var(--rm-card-2); color: var(--rm-muted); }
.rm-agent.done .rm-agent-icon { background: rgba(124,108,242,.18); color: #B7ADFF; }
.rm-agent.running .rm-agent-icon { background: rgba(245,181,68,.15); color: var(--rm-amber); }
.rm-agent-body { flex: 1; min-width: 0; }
.rm-agent-name { font-weight: 600; font-size: .9rem; display: flex; justify-content: space-between; gap: .5rem; }
.rm-agent-time { color: var(--rm-muted); font-weight: 400; font-size: .75rem; }
.rm-agent-note { color: var(--rm-muted); font-size: .76rem; line-height: 1.35; }
.rm-agent-warn { color: var(--rm-amber); font-size: .72rem; }
.rm-agent.waiting { opacity: .55; }
.rm-pipe-foot { border-top: 1px solid var(--rm-border); margin-top: 1rem; padding-top: .7rem;
  display: flex; justify-content: space-between; color: var(--rm-muted); font-size: .82rem; }
.rm-pipe-foot b { color: #E6E8F0; }
@keyframes rm-spin { to { transform: rotate(360deg); } }
.rm-spin { display: inline-block; animation: rm-spin 1s linear infinite; }

/* badges */
.rm-badge { display: inline-flex; align-items: center; gap: .3rem; font-size: .72rem; font-weight: 600;
  padding: .16rem .55rem; border-radius: 99px; white-space: nowrap; }
.rm-badge.green { background: rgba(61,214,140,.13); color: var(--rm-green); }
.rm-badge.amber { background: rgba(245,181,68,.13); color: var(--rm-amber); }
.rm-badge.red { background: rgba(242,107,107,.13); color: var(--rm-red); }
.rm-badge.violet { background: rgba(124,108,242,.16); color: #B7ADFF; }
.rm-badge.gray { background: var(--rm-card-2); color: var(--rm-muted); }

/* metrics */
.rm-metrics { display: grid; grid-template-columns: repeat(5, 1fr); gap: .7rem; margin: .4rem 0 1.1rem; }
@media (max-width: 900px) { .rm-metrics { grid-template-columns: repeat(2, 1fr); } }
.rm-metric { background: var(--rm-card); border: 1px solid var(--rm-border); border-radius: 12px;
  padding: .75rem .85rem; display: flex; gap: .7rem; align-items: center; }
.rm-metric-icon { flex: 0 0 36px; height: 36px; border-radius: 9px; display: grid; place-items: center; font-size: 1rem; }
.rm-metric-label { color: var(--rm-muted); font-size: .7rem; }
.rm-metric-value { font-size: 1.25rem; font-weight: 700; line-height: 1.2; }
.rm-metric-sub { color: var(--rm-muted); font-size: .68rem; }

/* papers, claims */
.rm-paper-num, .rm-claim-num { flex: 0 0 30px; height: 30px; border-radius: 8px; display: grid; place-items: center;
  font-size: .78rem; font-weight: 600; background: rgba(124,108,242,.16); color: #B7ADFF; }
.rm-row { display: flex; gap: .8rem; align-items: flex-start; }
.rm-paper-title { font-weight: 600; line-height: 1.35; }
.rm-paper-title a { color: #E6E8F0; text-decoration: none; }
.rm-paper-title a:hover { color: #B7ADFF; }
.rm-meta { color: var(--rm-muted); font-size: .76rem; margin: .3rem 0; }
.rm-meta a { color: #B7ADFF; text-decoration: none; margin-right: .7rem; }
.rm-coverage { background: rgba(61,214,140,.08); border: 1px solid rgba(61,214,140,.2); color: var(--rm-green);
  border-radius: 10px; text-align: center; font-size: .78rem; padding: .5rem; margin: .6rem 0 1rem; }
.rm-section-label { color: var(--rm-muted); font-size: .72rem; font-weight: 600; letter-spacing: .1em;
  text-transform: uppercase; margin: 1.1rem 0 .4rem; }
.rm-reason { color: var(--rm-muted); font-size: .76rem; margin-top: .3rem; }

/* sidebar history buttons: left-aligned, compact */
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; text-align: left; }
section[data-testid="stSidebar"] .stButton button p { font-size: .8rem; }
section[data-testid="stSidebar"] .stButton button div { justify-content: flex-start; }

/* summary text */
.rm-summary h3 { font-size: 1.15rem; margin-top: 1.4rem; }
div[data-testid="stMarkdownContainer"] table { font-size: .82rem; }

/* how it works */
.rm-steps { display: grid; grid-template-columns: repeat(2, 1fr); gap: .8rem; }
@media (max-width: 720px) { .rm-steps { grid-template-columns: 1fr; } }
.rm-step { background: var(--rm-card); border: 1px solid var(--rm-border); border-radius: 12px; padding: .85rem 1rem; }
.rm-step b { display: block; margin-bottom: .2rem; }
.rm-step span { color: var(--rm-muted); font-size: .84rem; }
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
