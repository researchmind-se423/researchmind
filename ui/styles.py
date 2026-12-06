"""Custom CSS on top of the dark Streamlit theme (.streamlit/config.toml), following the Figma Make
prototype. Streamlit containers are targeted through their keys (class "st-key-<key>")."""
import streamlit as st

CSS = """
<style>
:root {
  --ink: #eef0f8; --muted: #939ab0; --faint: #686f82; --line: #2b3042; --card: #191c27; --card-2: #171a24;
  --panel: #151720; --purple: #8b82ff; --purple-2: #7168e9; --purple-soft: #2b2850; --lilac: #aaa4ff;
  --green: #5ac58f; --green-soft: #1b372b; --amber: #e0a24b; --amber-soft: #3a2d1c; --red: #ef818b; --red-soft: #402126;
}
header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stMainBlockContainer"] { max-width: 1320px; padding: 2.2rem 2.4rem 3rem; }
h1, h2, h3, h4 { font-family: "Manrope", sans-serif !important; letter-spacing: -.3px; }

/* ------------------------------------------------------------ shared pieces */
.rm-eyebrow { color: #777f94; font-size: .66rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
  margin-bottom: .3rem; }
.rm-badge { display: inline-flex; align-items: center; gap: .3rem; font-size: .7rem; font-weight: 600;
  padding: .18rem .55rem; border-radius: 99px; white-space: nowrap; }
.rm-badge.green { background: var(--green-soft); color: var(--green); }
.rm-badge.amber { background: var(--amber-soft); color: var(--amber); }
.rm-badge.red { background: var(--red-soft); color: var(--red); }
.rm-badge.violet { background: var(--purple-soft); color: var(--lilac); }
.rm-badge.gray { background: #252936; color: var(--muted); }
.rm-cite { color: var(--purple); font-weight: 700; font-size: .82em; padding: 0 1px; }
.rm-notice { display: flex; gap: .6rem; align-items: center; padding: .6rem .8rem; margin: 0 0 1rem;
  border: 1px solid #504a83; border-radius: 9px; background: #24213c; color: #c8c4f7; font-size: .82rem; }

/* ------------------------------------------------------------ sidebar */
section[data-testid="stSidebar"] { width: 290px !important; border-right: 1px solid #292d3b; }
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: .2rem; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1rem .9rem 1rem; }
.rm-brand { display: flex; align-items: center; gap: .6rem; font: 700 1.15rem "Manrope"; letter-spacing: -.4px;
  padding: 0 .4rem 1.1rem; }
.rm-brand > span > span { color: var(--purple); }
.rm-logo { width: 32px; height: 32px; border-radius: 9px; display: grid; place-items: center; color: #fff;
  background: linear-gradient(145deg, #7168ec, #4f47c6); box-shadow: 0 5px 18px #7168ec33; font-size: 1rem; }
.rm-beta { font: 700 .55rem "DM Sans"; letter-spacing: .08em; padding: .2rem .35rem; border-radius: 5px;
  background: var(--purple-soft); color: var(--purple); }
.st-key-new_research button { justify-content: flex-start; height: 42px; background: #222532; border-color: #3b3f53;
  font-weight: 600; font-size: .85rem; }
.st-key-new_research button:hover { background: #292d3b; border-color: #4b5066; color: var(--ink); }
.st-key-run_search input { font-size: .8rem; }
.rm-group { color: var(--faint); font-size: .62rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
  margin: .9rem .5rem .2rem; }
[class*="st-key-runrow_"] { gap: 0 !important; border-radius: 8px; overflow: hidden !important; }
[class*="st-key-runrow_"]:hover { background: #242734; }
[class*="st-key-runrow_"] [data-testid="stColumn"] { min-width: 0; }
[class*="st-key-run_"] button { justify-content: flex-start; text-align: left; border: 0; background: transparent;
  padding: .45rem .6rem; min-height: 0; color: #aeb4c5; width: 100%; }
[class*="st-key-run_"] button:hover { color: var(--ink); background: transparent; }
[class*="st-key-run_"] button p { font-size: .8rem; line-height: 1.35; text-align: left; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
[class*="st-key-run_"] button div { justify-content: flex-start; width: 100%; overflow: hidden; }
[class*="st-key-run_"] { min-width: 0; flex: 1 1 auto; }
[class*="st-key-run_"] [data-testid="stMarkdownContainer"] { display: block; white-space: normal; max-width: 100%; }
[class*="st-key-run_"] button p + p, [class*="st-key-run_"] button p:last-child:not(:first-child) {
  color: #656d81; font-size: .68rem; margin-top: .15rem; }
.rm-selected-run { background: #242734; box-shadow: inset 2px 0 0 var(--purple); }
[class*="st-key-runmenu_"] button { border: 0; background: transparent; color: #737b90; padding: .3rem .2rem; min-height: 0; }
[class*="st-key-runmenu_"] button:hover { background: #303443; color: #d1d5df; }
[class*="st-key-runmenu_"] [data-testid="stPopoverButton"] [aria-hidden="true"] { display: none; }
[class*="st-key-runrow_"] [class*="st-key-runmenu_"] { opacity: 0; transition: opacity .15s; }
[class*="st-key-runrow_"]:hover [class*="st-key-runmenu_"], [class*="st-key-runmenu_"]:focus-within { opacity: 1; }
.st-key-sidebar_footer { position: sticky; bottom: 0; background: #151720; border-top: 1px solid #292d3b;
  padding-top: .6rem; margin-top: 1rem; }
.st-key-sidebar_footer [data-testid="stPageLink"] a { border-radius: 8px; padding: .45rem .5rem; }
.st-key-sidebar_footer [data-testid="stPageLink"] a:hover { background: #242734; }
.rm-model-label { display: flex; align-items: center; gap: .6rem; padding: .5rem .55rem; color: #adb3c2; }
.rm-model-label b, .rm-model-label small { display: block; }
.rm-model-label b { font-size: .78rem; } .rm-model-label small { color: #666e82; font-size: .68rem; }
.rm-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); box-shadow: 0 0 0 4px var(--green-soft);
  flex: 0 0 auto; margin: 0 .3rem; }
.rm-dot.off { background: var(--red); box-shadow: 0 0 0 4px var(--red-soft); }

/* ------------------------------------------------------------ new research screen */
.rm-intro { text-align: center; max-width: 680px; margin: 6vh auto 1.8rem; }
.rm-intro-mark { width: 52px; height: 52px; margin: 0 auto 1.2rem; display: grid; place-items: center; color: #fff;
  border-radius: 15px; font-size: 1.4rem; background: linear-gradient(145deg, #7168ec, #5048c5);
  box-shadow: 0 12px 34px #635bdb35; }
.rm-intro h1 { font: 700 2.1rem "Manrope"; letter-spacing: -1px; margin: .3rem 0 .5rem; padding: 0; }
.rm-intro p { color: #858da1; font-size: .92rem; line-height: 1.6; margin: 0; }
.st-key-new_screen { max-width: 780px; margin: 0 auto; }
.st-key-composer { background: var(--card); border: 1px solid #3a3f54 !important; border-radius: 15px;
  padding: .8rem .9rem .55rem; box-shadow: 0 18px 48px rgba(0,0,0,.26); }
.st-key-composer:focus-within { border-color: #665fb2 !important; box-shadow: 0 18px 55px rgba(0,0,0,.3), 0 0 0 3px #7168e912; }
.st-key-composer textarea { background: transparent; font-size: .95rem; line-height: 1.55; padding: .2rem .1rem; }
.st-key-composer [data-testid="stTextArea"] > div > div, .st-key-composer [data-baseweb="textarea"],
.st-key-composer [data-baseweb="base-input"] { background: transparent !important; border: 0 !important; box-shadow: none !important; }
[class*="st-key-actions"] { border-top: 1px solid #292d3b; padding-top: .45rem; align-items: center; }
[class*="st-key-actions"] [data-testid="stPopoverButton"], [class*="st-key-actions"] button {
  border: 0; background: transparent; color: #8d94a7; min-height: 0; height: 32px; padding: 0 .55rem; font-size: .8rem; }
[class*="st-key-actions"] [data-testid="stPopoverButton"]:hover, [class*="st-key-actions"] button:hover {
  background: #292d3b; color: #d0d3dc; }
[class*="st-key-send"] button, [class*="st-key-actions"] [class*="st-key-send"] button {
  background: var(--purple-2) !important; color: #fff !important; width: 34px; height: 34px; padding: 0; border-radius: 9px;
  font-size: 1rem; }
[class*="st-key-send"] button:disabled { background: #303442 !important; color: #656d80 !important; }
.rm-chips { display: flex; gap: .4rem; flex-wrap: wrap; padding-bottom: .4rem; }
.rm-chip { display: inline-flex; align-items: center; gap: .35rem; max-width: 280px; padding: .25rem .5rem;
  border: 1px solid #3b3a5c; border-radius: 7px; background: #25233b; color: var(--lilac); font-size: .72rem; }
.rm-chip b { color: #c7c9d4; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rm-chip small { color: var(--green); font-size: .58rem; text-transform: uppercase; }
.rm-examples-title { color: var(--faint); text-align: center; font-size: .75rem; margin: 1.6rem 0 .6rem; }
[class*="st-key-example_"] button { min-height: 72px; height: 100%; justify-content: flex-start; text-align: left;
  border: 1px solid #292d3b; background: var(--card-2); color: #9fa6b7; padding: .6rem .75rem; border-radius: 10px; }
[class*="st-key-example_"] button:hover { border-color: #474b67; background: #1c1f2b; color: #d2d5df; }
[class*="st-key-example_"] button p { font-size: .78rem; line-height: 1.4; text-align: left; }

/* model and source menus (popover bodies) */
[data-testid="stPopoverBody"] { border: 1px solid #383d50; background: #1b1e29; border-radius: 12px; }
.rm-menu-head { display: flex; justify-content: space-between; align-items: center; font-size: .8rem;
  padding-bottom: .5rem; border-bottom: 1px solid #2b3040; margin-bottom: .4rem; }
.rm-menu-head span { color: var(--green); font-size: .68rem; }

/* ------------------------------------------------------------ report screen */
.rm-report-head h1 { font: 700 1.55rem/1.35 "Manrope"; letter-spacing: -.5px; margin: 0 0 .35rem; padding: 0; }
.rm-report-meta { display: flex; align-items: center; gap: .45rem; color: #697186; font-size: .75rem; flex-wrap: wrap; }
.rm-report-meta i { width: 3px; height: 3px; border-radius: 50%; background: #50576a; }
.rm-report-meta .rm-model { color: var(--lilac); display: inline-flex; align-items: center; gap: .35rem; }
.rm-report-meta .rm-dot { width: 5px; height: 5px; margin: 0; box-shadow: none; }
.st-key-exports { justify-content: flex-end; }
.st-key-exports button { height: 38px; font-size: .8rem; font-weight: 600; }
.st-key-side { position: sticky; top: 1rem; }
.st-key-side [data-testid="stExpander"] details { border-radius: 11px; background: var(--card); }
.st-key-side [data-testid="stExpander"] summary { padding: .8rem .9rem; }
.st-key-side [data-testid="stExpander"] summary p { font: 700 .8rem "Manrope"; color: #d7dae3; }
.st-key-followup { background: var(--card); border: 1px solid var(--line) !important; border-radius: 13px; padding: 0 !important;
  gap: 0 !important; overflow: hidden; }
.rm-follow-head { display: flex; align-items: center; justify-content: space-between; padding: .8rem .9rem;
  border-bottom: 1px solid var(--line); }
.rm-follow-head h3 { margin: 0; padding: 0; font: 700 .95rem "Manrope"; }
.rm-follow-head .rm-eyebrow { margin-bottom: .1rem; }
.st-key-thread { padding: .7rem .7rem .3rem; }
.st-key-followup_input { padding: .55rem; border-top: 1px solid var(--line); background: var(--card-2); }
.st-key-followup_input [data-testid="stChatInput"] { background: var(--card); border-color: #3a3f54; border-radius: 10px; }
.st-key-followup_input [data-testid="stChatInput"] textarea { font-size: .85rem; }
.rm-empty { text-align: center; padding: 3.2rem 1rem; }
.rm-empty span { width: 34px; height: 34px; display: inline-grid; place-items: center; border-radius: 10px;
  background: var(--purple-soft); color: var(--lilac); }
.rm-empty b { display: block; margin-top: .6rem; font-size: .85rem; }
.rm-empty p { color: #747c90; font-size: .75rem; margin: .25rem 0 0; }
.rm-msg { display: flex; gap: .5rem; margin-bottom: .7rem; }
.rm-msg.user { justify-content: flex-end; }
.rm-avatar { width: 26px; height: 26px; flex: 0 0 auto; display: grid; place-items: center; border-radius: 7px;
  background: var(--purple-soft); color: var(--lilac); font-size: .55rem; font-weight: 700; }
.rm-msg.user .rm-avatar { background: #303443; color: #c4c8d3; }
.rm-msg-body { padding: .55rem .7rem; background: #141720; border: 1px solid #292e3e; border-radius: 4px 10px 10px 10px;
  min-width: 0; }
.rm-msg.user .rm-msg-body { background: #28253f; border-color: #3b3761; border-radius: 10px 4px 10px 10px; }
.rm-msg-body p { margin: 0; color: #b9becb; font-size: .82rem; line-height: 1.6; }
.rm-msg-meta { display: flex; align-items: center; gap: .45rem; margin-bottom: .35rem; font-size: .72rem; }
.rm-msg-meta .rm-badge { font-size: .62rem; padding: .1rem .45rem; }

/* metrics */
.rm-metrics { display: grid; grid-template-columns: repeat(5, 1fr); gap: .6rem; margin: 0 0 .8rem; }
@media (max-width: 1100px) { .rm-metrics { grid-template-columns: repeat(3, 1fr); } }
.rm-metric { background: var(--card); border: 1px solid var(--line); border-radius: 11px; padding: .7rem .8rem;
  display: flex; gap: .65rem; align-items: center; min-height: 76px; }
.rm-metric-icon { flex: 0 0 36px; height: 36px; border-radius: 9px; display: grid; place-items: center; font-size: 1rem; }
.rm-metric-label { color: #858b9d; font-size: .68rem; }
.rm-metric-value { font: 700 1.2rem "Manrope"; line-height: 1.25; }
.rm-metric-sub { color: #9ba0ae; font-size: .62rem; }

/* report card with tabs */
.st-key-report_card { background: var(--card); border: 1px solid var(--line) !important; border-radius: 14px;
  padding: .2rem 1.4rem 1.4rem !important; box-shadow: 0 8px 26px rgba(0,0,0,.12); }
.st-key-report_card [data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--line); }
.st-key-report_card button[role="tab"] { padding: .9rem 0 .8rem; }
.st-key-report_card button[role="tab"] p { font-size: .8rem; font-weight: 600; color: #7d8497; }
.st-key-report_card button[role="tab"][aria-selected="true"] p { color: var(--purple); }
.rm-summary h3 { font: 700 1.05rem "Manrope"; margin: 1.5rem 0 .5rem; padding: 0; }
.rm-summary p { color: #b3b9c8; font-size: .9rem; line-height: 1.8; }
.rm-summary a { color: var(--purple); font-weight: 700; text-decoration: none; font-size: .85em; }
.rm-summary-meta { display: flex; justify-content: space-between; align-items: center; padding: 1rem 0 .4rem;
  border-bottom: 1px solid var(--line); margin-bottom: .4rem; }
.rm-summary-meta > div { display: flex; gap: .6rem; align-items: center; color: #9298a8; font-size: .74rem; }

/* pipeline card */
.rm-pipe { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1rem 1rem .9rem; }
.rm-pipe-head { display: flex; justify-content: space-between; align-items: flex-start; }
.rm-pipe-title { font: 700 1rem "Manrope"; margin-top: .1rem; }
.rm-live { animation: rm-blink 1.4s infinite; }
@keyframes rm-blink { 50% { opacity: .55; } }
.rm-progress { height: 5px; border-radius: 99px; background: #262a38; margin: .9rem 0 .35rem; overflow: hidden; }
.rm-progress > div { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #7168e9, #9b93ff); transition: width .4s; }
.rm-pipe-count { text-align: right; color: var(--faint); font-size: .68rem; margin-bottom: .8rem; }
.rm-agents { display: flex; flex-direction: column; gap: .8rem; }
.rm-agent { display: flex; gap: .65rem; align-items: flex-start; }
.rm-agent-icon { flex: 0 0 28px; height: 28px; border-radius: 8px; display: grid; place-items: center; font-size: .75rem;
  font-weight: 700; background: #232634; color: var(--faint); }
.rm-agent.done .rm-agent-icon { background: var(--purple-soft); color: var(--lilac); }
.rm-agent.running .rm-agent-icon { background: var(--purple-soft); }
.rm-pulse { width: 7px; height: 7px; border-radius: 50%; background: var(--purple); animation: rm-blink 1s infinite; }
.rm-agent-body { flex: 1; min-width: 0; }
.rm-agent-name { font-weight: 600; font-size: .85rem; display: flex; justify-content: space-between; gap: .5rem; }
.rm-agent-tag { font-style: normal; font-size: .58rem; font-weight: 700; padding: .05rem .35rem; border-radius: 5px;
  margin-left: .3rem; background: #252936; color: var(--faint); vertical-align: middle; }
.rm-agent-tag.done { background: var(--green-soft); color: var(--green); }
.rm-agent-tag.running { background: var(--purple-soft); color: var(--lilac); }
.rm-agent-time { color: var(--faint); font-weight: 400; font-size: .72rem; }
.rm-agent-note { color: #858ca0; font-size: .74rem; line-height: 1.35; }
.rm-agent-warn { color: var(--amber); background: var(--amber-soft); font-size: .66rem; padding: .15rem .4rem;
  border-radius: 5px; margin-top: .25rem; display: inline-block; }
.rm-agent.waiting { opacity: .55; }
.rm-pipe-foot { border-top: 1px solid var(--line); margin-top: 1rem; padding-top: .7rem; display: flex;
  justify-content: space-between; color: #81889b; font-size: .75rem; }
.rm-pipe-foot b { color: var(--ink); }
.rm-waiting-card { background: var(--card); border: 1px dashed #343a4f; border-radius: 14px; padding: 4rem 2rem;
  text-align: center; color: #858da1; }
.rm-waiting-card b { display: block; color: var(--ink); font: 700 1rem "Manrope"; margin-bottom: .3rem; }

/* papers, claims, comparison */
.rm-row { display: flex; gap: .8rem; align-items: flex-start; }
.rm-paper-num, .rm-claim-num { flex: 0 0 28px; height: 28px; border-radius: 7px; display: grid; place-items: center;
  font-size: .72rem; font-weight: 700; background: var(--purple-soft); color: var(--lilac); }
.rm-paper-title { font-weight: 600; line-height: 1.4; font-size: .92rem; }
.rm-paper-title a { color: var(--ink); text-decoration: none; }
.rm-paper-title a:hover { color: var(--lilac); }
.rm-meta { color: #8a91a4; font-size: .75rem; margin: .3rem 0; }
.rm-meta a { color: var(--lilac); text-decoration: none; margin-right: .7rem; }
.rm-coverage { background: #1b372b55; border: 1px solid #2c5a44; color: var(--green); border-radius: 10px;
  text-align: center; font-size: .76rem; padding: .5rem; margin: .6rem 0 1rem; }
.rm-section-label { color: var(--faint); font-size: .66rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; margin: 1.2rem 0 .45rem; }
.rm-reason { color: #8a91a4; font-size: .75rem; margin-top: .3rem; }
.st-key-report_card [data-testid="stVerticalBlockBorderWrapper"], .st-key-report_card [data-testid="stExpander"] details {
  border-color: var(--line); }
div[data-testid="stMarkdownContainer"] table { font-size: .8rem; }

/* ------------------------------------------------------------ how it works */
.rm-how { max-width: 1080px; margin: 0 auto; }
.rm-how-hero { text-align: center; padding: 3.5rem 0 3rem; }
.rm-how-hero h1 { font: 700 2.6rem/1.15 "Manrope"; letter-spacing: -1.2px; margin: .4rem 0 1rem; padding: 0;
  color: var(--ink); }
.rm-how-hero h1 span { color: var(--purple); }
.rm-how-hero p { max-width: 650px; margin: 0 auto; color: var(--muted); font-size: 1rem; line-height: 1.7; }
.rm-how-section { padding: 3rem 0; border-top: 1px solid var(--line); }
.rm-how-section h2 { font: 700 1.6rem "Manrope"; margin: .2rem 0 .5rem; padding: 0; }
.rm-how-section > p { color: var(--muted); font-size: .9rem; max-width: 640px; }
.rm-flow { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1.6rem; margin-top: 1.4rem; }
.rm-flow-row { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; }
.rm-flow-step { display: flex; align-items: center; gap: .5rem; border: 1px solid #343a4f; background: var(--card-2);
  border-radius: 10px; padding: .5rem .7rem; font-size: .82rem; font-weight: 600; }
.rm-flow-step span { width: 22px; height: 22px; display: grid; place-items: center; border-radius: 6px;
  background: var(--purple-soft); color: var(--lilac); font-size: .7rem; }
.rm-flow-step.end { border-color: #504a83; background: #24213c; }
.rm-flow-arrow { color: #5e6578; }
.rm-flow-loop { margin-top: 1rem; color: var(--amber); font-size: .78rem; }
.rm-flow-notes { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1.4rem; padding-top: 1.2rem;
  border-top: 1px solid var(--line); color: var(--muted); font-size: .8rem; }
.rm-flow-notes b { display: block; color: var(--ink); }
.rm-agent-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin-top: 1.4rem; }
@media (max-width: 1000px) { .rm-agent-grid { grid-template-columns: repeat(2, 1fr); } }
.rm-agent-grid article { position: relative; background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: 1.1rem; min-height: 170px; }
.rm-agent-grid article > span { position: absolute; right: 1rem; top: .9rem; color: #3d4358; font: 700 .8rem "Manrope"; }
.rm-agent-grid h3 { font: 700 1rem "Manrope"; margin: .7rem 0 .35rem; padding: 0; }
.rm-agent-grid p { color: var(--muted); font-size: .8rem; line-height: 1.55; margin: 0; }
.rm-agent-grid .rm-ico { width: 34px; height: 34px; display: grid; place-items: center; border-radius: 9px;
  background: var(--purple-soft); color: var(--lilac); }
.rm-trust { display: grid; grid-template-columns: 1fr 1.3fr; gap: 2.5rem; }
.rm-trust-list > div { display: flex; gap: .8rem; padding: 1rem 0; border-bottom: 1px solid var(--line); }
.rm-trust-list b { display: block; margin-bottom: .2rem; }
.rm-trust-list p { margin: 0; color: var(--muted); font-size: .85rem; line-height: 1.55; }
.rm-stack { display: grid; grid-template-columns: repeat(4, 1fr); gap: .7rem; margin-top: 1.3rem; }
.rm-stack > div { display: flex; align-items: center; gap: .7rem; border: 1px solid var(--line); border-radius: 10px;
  padding: .8rem; background: #171a24; }
.rm-stack span { width: 34px; height: 34px; display: grid; place-items: center; border-radius: 8px;
  background: var(--purple-soft); color: var(--lilac); font-size: .7rem; font-weight: 700; }
.rm-stack b { display: block; font-size: .85rem; } .rm-stack small { color: var(--muted); font-size: .72rem; }
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
