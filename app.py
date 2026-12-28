import html as htmllib
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import upgrade
upgrade.apply(globals())

try:
    from sqlalchemy import create_engine, text
except ImportError:      # MySQL is optional; the app falls back to employees.csv
    create_engine = text = None

# =====================================
# 1. CONFIG
# =====================================

st.set_page_config(page_title="Human Resource Analytics", page_icon="🏢", layout="wide")

BASE = Path(__file__).resolve().parent
TRAIN_PATH = BASE / "train.csv"
MODEL_PATH = BASE / "logistic_model.pkl"
PREPROCESSOR_PATH = BASE / "preprocessor.pkl"
EMPLOYEES_CSV = BASE / "employees.csv"      # fallback when MySQL is not set up

WORKFORCE_SIZE = 5000       # dashboard shows a random sample this big; set to None to use every row

INK, MUTED, GRID = "#12232C", "#5A6B76", "rgba(18,35,44,.10)"
TEAL, STEEL, LEAVE, AMBER, GREY = "#2A8C82", "#5B84B8", "#D64550", "#D9A441", "#74828F"
FONT = "Poppins, 'Segoe UI', sans-serif"
PAGES = ["Overview", "Attrition drivers", "Check an employee"]
TODAY = date.today().strftime("%B, %Y")

# Streamlit only reads its theme from .streamlit/config.toml. Create it if it is missing,
# or replace the light theme an earlier version of this app wrote.
THEME_TOML = ('[theme]\nbase = "dark"\nprimaryColor = "#8FA0E8"\nbackgroundColor = "#07151C"\n'
              'secondaryBackgroundColor = "#12303C"\ntextColor = "#EEF5F8"\n')
try:
    _cfg = BASE / ".streamlit" / "config.toml"
    if not _cfg.exists() or "#D6DBE1" in _cfg.read_text():
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(THEME_TOML)
except OSError:
    pass

# =====================================
# 2. STYLE + MOTION
# =====================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600&display=swap');
:root { --text:#EEF5F8; --muted:#CDDAE2; --ink:#12232C; --soft:#5A6B76; --teal:#2A8C82;
        --glass:rgba(255,255,255,.07); --edge:rgba(255,255,255,.18); }

/* ---- readable text on the dark backdrop; dark text inside white cards ---- */
html, body, .stApp { font-family:'Poppins',sans-serif; color:var(--text); }
.stApp [data-testid="stMarkdownContainer"] { color:var(--text); }
.stApp [data-testid="stMarkdownContainer"] * { color:inherit; font-family:inherit; }
.stApp [data-testid="stWidgetLabel"] *, .stApp [data-testid="stExpander"] summary *,
section[data-testid="stSidebar"] label *, section[data-testid="stSidebar"] [role="radiogroup"] *,
section[data-testid="stSidebar"] [data-testid="stSlider"] *, section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * { color:var(--text) !important; }
.stApp [data-testid="stCaptionContainer"] * { color:var(--muted) !important; font-size:.92rem; }
.stApp h1, .stApp h2, .stApp h3 { font-family:'Poppins',sans-serif; font-weight:600; color:#fff; letter-spacing:-.01em; }
h1 { font-size:2.1rem !important; line-height:1.15; }

/* ---- backdrop: deep teal with glowing corners that drift ---- */
.stApp { background:
  radial-gradient(42% 52% at 96% 2%, rgba(46,140,166,.55) 0%, transparent 70%),
  radial-gradient(38% 48% at 2% 98%, rgba(31,122,140,.60) 0%, transparent 70%),
  radial-gradient(26% 30% at 98% 100%, rgba(143,160,232,.38) 0%, transparent 70%),
  radial-gradient(60% 55% at 50% 35%, #0F2B37 0%, transparent 100%), #07151C;
  background-size:140% 140%; animation:drift 28s ease-in-out infinite alternate; }
@keyframes drift { from { background-position:0% 0%; } to { background-position:100% 100%; } }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"], [data-testid="stDeployButton"], #MainMenu, footer { display:none !important; }
.block-container { padding-top:1.4rem; padding-bottom:3rem; max-width:1200px; position:relative; z-index:0; }

/* ---- top bar and hairline ---- */
.topbar { display:flex; justify-content:space-between; align-items:center; font-size:.95rem; }
.topbar.center { justify-content:center; }
.mark { display:flex; align-items:center; gap:.55rem; font-weight:500; }
.rule { height:1px; background:rgba(255,255,255,.28); transform-origin:left; animation:line 1.2s cubic-bezier(.2,.7,.2,1) .15s both; margin:.7rem 0 1.2rem; }
@keyframes line { from { transform:scaleX(0); } }

/* ---- cover: big title between two orbiting rings ---- */
.stage { position:relative; isolation:isolate; min-height:clamp(360px,52vh,560px); display:grid; place-items:center; text-align:center; }
.stage-title { position:relative; z-index:2; font-weight:500; font-size:clamp(2.8rem,7.2vw,6.2rem); line-height:1.05;
  letter-spacing:-.02em; color:#fff; animation:titlein 1.6s cubic-bezier(.2,.7,.2,1) .15s both; }
@keyframes titlein { from { opacity:0; filter:blur(16px); transform:scale(.96); } to { opacity:1; filter:none; transform:none; } }
.orb { position:absolute; top:50%; width:300px; height:400px; transform:translateY(-50%); pointer-events:none; }
.orb-l { left:-100px; } .orb-r { right:-100px; }
.orb ellipse { fill:none; stroke:rgba(255,255,255,.8); stroke-width:1.3; }
.spin { transform-box:fill-box; transform-origin:center; animation:spin 60s linear infinite; }
.orb-r .spin { animation-direction:reverse; }
@keyframes spin { to { transform:rotate(360deg); } }
.spark { transform-box:fill-box; transform-origin:center; fill:#fff; animation:twinkle 3.2s ease-in-out infinite; }
.sp2 { animation-delay:1.3s; }
@keyframes twinkle { 0%,100% { transform:scale(.6); opacity:.45; } 50% { transform:scale(1.1); opacity:1; } }
.foot { display:flex; justify-content:space-between; color:var(--muted); font-size:1rem; padding:.9rem 0 .3rem; }

/* ---- sidebar ---- */
section[data-testid="stSidebar"] { background:rgba(7,21,28,.72); backdrop-filter:blur(18px); border-right:1px solid var(--edge); }
section[data-testid="stSidebar"] [role="radiogroup"] label { padding:.45rem .7rem; border-radius:999px; width:100%; transition:background .2s; }
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(255,255,255,.1); }

/* ---- inputs and dropdowns: dark glass fields with white text; the open list is white with dark text ---- */
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="select"] > div,
.stApp [data-testid="stTextInputRootElement"], .stApp [data-testid="stTextInputRootElement"] > div {
  background:rgba(255,255,255,.08) !important; border-color:rgba(255,255,255,.28) !important; border-radius:12px; }
.stApp input, .stApp [data-baseweb="select"] * { color:#fff !important; -webkit-text-fill-color:#fff !important; }
.stApp [data-baseweb="tag"] { background:#fff !important; }
.stApp [data-baseweb="tag"] * { color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; }
[data-baseweb="popover"] > div, [data-baseweb="menu"], ul[role="listbox"] { background:#fff !important; }
[data-baseweb="popover"] *, [data-baseweb="menu"] * { color:var(--ink) !important; }
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background:transparent !important; }
[data-testid="stExpander"] { background:var(--glass); border:1px solid var(--edge); border-radius:16px; }

/* ---- buttons: white pill with a circled arrow, and a quiet outline pill ---- */
.stApp [data-testid="stBaseButton-primary"], .stApp button[kind="primary"] {
  background:#fff; border:none; border-radius:999px; padding:.45rem .6rem .45rem 1.5rem; transition:transform .2s, box-shadow .2s; }
.stApp button[kind="primary"] p, .stApp [data-testid="stBaseButton-primary"] p { color:var(--ink) !important; font-weight:500; }
.stApp button[kind="primary"] p::after { content:"\\2192"; display:inline-grid; place-items:center; width:1.9rem; height:1.9rem;
  margin-left:.9rem; border-radius:50%; background:#1F7A8C; color:#fff; transition:transform .25s; }
.stApp button[kind="primary"]:hover { transform:translateY(-2px); box-shadow:0 10px 26px rgba(143,160,232,.4); }
.stApp button[kind="primary"]:hover p::after { transform:translateX(4px); }
.stApp [data-testid="stBaseButton-secondary"], .stApp button[kind="secondary"] {
  background:transparent; border:1px solid rgba(255,255,255,.4); border-radius:999px; padding:.45rem 1.5rem; }
.stApp button[kind="secondary"] p, .stApp [data-testid="stBaseButton-secondary"] p { color:#fff !important; font-weight:500; }
.stApp button[kind="secondary"]:hover { background:rgba(255,255,255,.12); border-color:#fff; }
.stApp button:focus-visible { outline:3px solid #fff; outline-offset:2px; }

/* ---- white cards (charts, tables, tips) and glass stat cards ---- */
.card, [data-testid="stPlotlyChart"] { background:#fff; border-radius:16px; box-shadow:0 12px 32px rgba(0,0,0,.25);
  transition:transform .25s, box-shadow .25s; }
.stApp .card { color:var(--ink); }
.card:hover, [data-testid="stPlotlyChart"]:hover { transform:translateY(-3px); box-shadow:0 18px 40px rgba(0,0,0,.32); }
[data-testid="stPlotlyChart"] { padding:8px 8px 2px; overflow:hidden; }

.stApp .kpi { color:#fff; background:var(--glass); border:1px solid var(--edge); backdrop-filter:blur(14px); box-shadow:none; padding:18px 22px; height:100%; }
.stApp .kpi .label, .stApp .kpi .note { color:var(--muted); }
.stApp .kpi .label { font-size:.92rem; } .stApp .kpi .note { font-size:.86rem; }
.stApp .kpi .value { color:#fff; font-size:2.2rem; font-weight:600; letter-spacing:-.02em; line-height:1.2; margin:.1rem 0 .3rem; }
.stApp .kpi.focus { background:linear-gradient(135deg,#17697A,#4A5CC4); border-color:transparent; }
.stApp .kpi.focus .label, .stApp .kpi.focus .note { color:#E4EBFF; }

.take { padding:16px 22px; }
.take b.h { font-size:1.05rem; }
.take ul { margin:.5rem 0 0; padding-left:1.2rem; line-height:1.75; }
.legend { display:flex; flex-wrap:wrap; gap:1.2rem; font-size:.9rem; margin:.2rem 0 .8rem; }
.legend i { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:.4rem; vertical-align:-1px; }

table.cmp { width:100%; border-collapse:collapse; font-size:.92rem; }
.stApp table.cmp th { text-align:left; color:var(--soft); font-weight:500; font-size:.82rem; padding:.7rem .9rem; border-bottom:1px solid rgba(18,35,44,.15); }
table.cmp td { padding:.65rem .9rem; border-bottom:1px solid rgba(18,35,44,.08); }
table.cmp tr:last-child td { border-bottom:none; }
.recs { display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr)); gap:.2rem 1.4rem; padding:16px 20px; }
.rec { display:flex; flex-direction:column; padding:.5rem 0; border-bottom:1px solid rgba(18,35,44,.08); }
.stApp .rec span { color:var(--soft); font-size:.8rem; } .rec b { font-weight:600; }
.chip { padding:.15rem .65rem; border-radius:999px; font-weight:600; font-size:.82rem; }
.chip.bad { background:#F8D9DC; color:#A12A34 !important; } .chip.good { background:#D4EEE9; color:#17695F !important; }
.chip.flat { background:rgba(18,35,44,.08); }

/* ---- employee result ---- */
.risk { padding:24px 26px 14px; }
.risk-name { font-size:1.4rem; font-weight:600; }
.stApp .risk-role, .stApp .risk-detail { color:var(--soft); }
.risk-role { margin-bottom:12px; } .risk-detail { margin-top:.6rem; }
.badge { display:inline-block; padding:.25rem .8rem; border-radius:999px; font-weight:600; font-size:.85rem; }
.badge.stay { background:#D4EEE9; color:#17695F !important; } .badge.mid { background:#F7E8C6; color:#80600F !important; }
.badge.leave { background:#F8D9DC; color:#A12A34 !important; }
.gauge { width:100%; max-width:300px; display:block; margin:6px auto 0; }
.g-fill { animation:gfill 1.4s cubic-bezier(.2,.8,.2,1) both; }
@keyframes gfill { from { stroke-dashoffset:251.33; } }

.rise { animation:rise .8s cubic-bezier(.2,.7,.2,1) backwards; } .r1 { animation-delay:.1s; } .r2 { animation-delay:.2s; } .r3 { animation-delay:.3s; }
@keyframes rise { from { opacity:0; transform:translateY(20px); } to { opacity:1; transform:none; } }
/* ---- every page: header, backdrop rings, entrances ---- */
.pagehead { margin:.2rem 0 1.5rem; }
.eyebrow { display:flex; align-items:center; gap:.7rem; color:var(--muted); font-size:.9rem; letter-spacing:.06em; }
.eyebrow::before { content:""; width:34px; height:1px; background:var(--muted); transform-origin:left; animation:line 1s cubic-bezier(.2,.7,.2,1) .2s backwards; }
.stApp .ptitle { color:#fff; font-size:clamp(2rem,4vw,2.9rem); font-weight:600; letter-spacing:-.02em; line-height:1.1; margin:.4rem 0 .5rem;
  animation:titlein 1.1s cubic-bezier(.2,.7,.2,1) .1s backwards; }
.stApp .psub { color:var(--muted); font-size:1rem; margin:0; max-width:46rem; animation:rise .9s cubic-bezier(.2,.7,.2,1) .3s backwards; }
.decor { position:fixed; inset:0; z-index:-1; pointer-events:none; overflow:hidden; }
.decor .orb { opacity:.22; transform:none; }
.decor .d1 { top:6%; right:-150px; left:auto; }
.decor .d2 { top:auto; bottom:-120px; left:22%; }

@property --i { syntax:'<integer>'; inherits:false; initial-value:0; }
@property --d { syntax:'<integer>'; inherits:false; initial-value:0; }
.count { counter-reset:ci var(--i) cd var(--d); animation:countup 1.8s cubic-bezier(.2,.7,.2,1) .3s backwards; }
.count::after { content:counter(ci) "." counter(cd) "%"; }
@keyframes countup { from { --i:0; --d:0; } }
.stApp .kpi .value.sm { font-size:1.4rem; font-weight:500; margin:.25rem 0 .4rem; }
.kpi { position:relative; overflow:hidden; }
.kpi.focus::after { content:""; position:absolute; top:0; left:-60%; width:40%; height:100%; transform:skewX(-18deg);
  background:linear-gradient(100deg, transparent, rgba(255,255,255,.28), transparent); animation:shine 6s ease-in-out 2s infinite; }
@keyframes shine { 0% { left:-60%; } 35%, 100% { left:140%; } }

[data-testid="stPlotlyChart"] { animation:wipe 1.1s cubic-bezier(.2,.7,.2,1) backwards; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stPlotlyChart"], [data-testid="column"]:nth-child(2) [data-testid="stPlotlyChart"] { animation-delay:.18s; }
@keyframes wipe { from { clip-path:inset(0 100% 0 0 round 16px); opacity:.2; } to { clip-path:inset(0 0 0 0 round 16px); opacity:1; } }
section[data-testid="stSidebar"] > div { animation:slidein .8s cubic-bezier(.2,.7,.2,1) backwards; }
@keyframes slidein { from { opacity:0; transform:translateX(-24px); } }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:rgba(255,255,255,.14); }

.take li { animation:rise .7s cubic-bezier(.2,.7,.2,1) backwards; }
.take li:nth-child(1) { animation-delay:.35s; } .take li:nth-child(2) { animation-delay:.5s; }
.take li:nth-child(3) { animation-delay:.65s; } .take li:nth-child(4) { animation-delay:.8s; }
table.cmp tr { animation:fadein .7s ease backwards; }
table.cmp tr:nth-child(2) { animation-delay:.35s; } table.cmp tr:nth-child(3) { animation-delay:.45s; } table.cmp tr:nth-child(4) { animation-delay:.55s; }
table.cmp tr:nth-child(5) { animation-delay:.65s; } table.cmp tr:nth-child(6) { animation-delay:.75s; } table.cmp tr:nth-child(7) { animation-delay:.85s; }
@keyframes fadein { from { opacity:0; } }
.rec { animation:fadein .7s ease backwards; }
.rec:nth-child(3n+1) { animation-delay:.1s; } .rec:nth-child(3n+2) { animation-delay:.22s; } .rec:nth-child(3n) { animation-delay:.34s; }
.badge.leave { animation:pulse 2s ease-out infinite; }
@keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(214,69,80,.45); } 100% { box-shadow:0 0 0 12px rgba(214,69,80,0); } }

.hint { display:flex; gap:1.3rem; align-items:center; padding:1.6rem 1.8rem; margin-top:1rem; border:1px dashed rgba(255,255,255,.35);
  border-radius:16px; background:var(--glass); }
.hint svg { flex:none; animation:bob 3s ease-in-out infinite; }
@keyframes bob { 50% { transform:translateY(-6px); } }

/* ---- section headings, tile polish ---- */
.sec { display:flex; align-items:baseline; gap:.9rem; margin:2rem 0 .9rem; padding-bottom:.6rem; border-bottom:1px solid rgba(255,255,255,.18); }
.sec b { font-size:1.2rem; font-weight:600; }
.stApp .sec span { color:var(--muted); font-size:.92rem; }
.stApp .kpi:hover { border-color:rgba(255,255,255,.4); }
.stApp .kpi .value.sm { line-height:1.25; }
.stApp .scale { color:var(--soft); font-size:.78rem; text-align:center; margin:.2rem 0 .7rem; }
.legend { padding:.1rem 0 .4rem; }

/* ---- visibility fixes ---- */
.stApp input::placeholder { color:#A9BCC8 !important; -webkit-text-fill-color:#A9BCC8 !important; opacity:1; }
li[role="option"] { background:#fff !important; }
li[role="option"]:hover, li[role="option"][aria-selected="true"] { background:#E4ECF3 !important; }
[data-testid="stAlert"] { background:rgba(255,255,255,.96) !important; border-radius:14px; }
[data-testid="stAlert"] * { color:var(--ink) !important; }
.card table, .card tr, .card th, .card td { background:transparent !important; border:none !important; }
.stApp table.cmp th { border-bottom:1px solid rgba(18,35,44,.15) !important; }
.stApp table.cmp td { border-bottom:1px solid rgba(18,35,44,.08) !important; }
.stApp table.cmp tr:last-child td { border-bottom:none !important; }
[data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * { color:#fff !important; }

/* ---- home page ---- */
.stApp .grad { background:linear-gradient(90deg,#fff 0%,#9ED8E6 35%,#B9C4FF 65%,#fff 100%); background-size:220% 100%;
  -webkit-background-clip:text; background-clip:text; color:transparent !important; -webkit-text-fill-color:transparent; animation:sheen 7s linear infinite; }
@keyframes sheen { to { background-position:-220% 0; } }
.stApp .hero-sub { color:var(--muted); text-align:center; font-size:1.1rem; max-width:34rem; margin:1rem auto 0; }

/* ---- cover polish ---- */
.stage::before { content:""; position:absolute; left:16%; right:16%; top:10%; bottom:10%; z-index:0; filter:blur(26px);
  background:radial-gradient(closest-side, rgba(46,140,166,.40), transparent 78%); animation:breathe 8s ease-in-out infinite alternate; }
@keyframes breathe { from { opacity:.5; transform:scale(.94); } to { opacity:1; transform:scale(1.06); } }
.stage-inner { position:relative; z-index:2; padding:0 1rem; }
.pill { display:inline-flex; align-items:center; gap:.6rem; padding:.38rem 1rem; border:1px solid rgba(255,255,255,.3);
  border-radius:999px; font-size:.85rem; margin-bottom:1.3rem; background:rgba(255,255,255,.06); backdrop-filter:blur(8px); }
.pill i { width:7px; height:7px; border-radius:50%; background:#7FE3D0; animation:pulsedot 2s ease-out infinite; }
@keyframes pulsedot { 0% { box-shadow:0 0 0 0 rgba(127,227,208,.6); } 100% { box-shadow:0 0 0 9px rgba(127,227,208,0); } }
.dot { transform-box:fill-box; transform-origin:center; fill:#fff; animation:twinkle 4s ease-in-out infinite; }
.orb { filter:drop-shadow(0 0 8px rgba(158,216,230,.45)); }
.stage-title { letter-spacing:-.03em; }

@media (prefers-reduced-motion: reduce) { .stApp, .stApp *, .rule, .spin, .spark, .stage-title, .g-fill, .rise { animation:none !important; transition:none !important; } }
</style>
""", unsafe_allow_html=True)

LOGO = ('<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true" fill="#fff"><circle cx="12" cy="5.5" r="3.6"/>'
        '<circle cx="12" cy="18.5" r="3.6"/><circle cx="5.5" cy="12" r="3.6"/><circle cx="18.5" cy="12" r="3.6"/></svg>')

SPARK = "M0 -10C1 -3 3 -1 10 0 3 1 1 3 0 10 -1 3 -3 1 -10 0 -3 -1 -1 -3 0 -10Z"


def _orb(cls, sparks):
    rings = "".join(f'<ellipse cx="150" cy="200" rx="{rx}" ry="{ry}" stroke-opacity="{o}" transform="rotate({a} 150 200)"/>'
                    for rx, ry, a, o in ((150, 62, -66, .9), (142, 58, -54, .7), (134, 54, -42, .5),
                                         (126, 50, -30, .35), (118, 46, -18, .22)))
    stars = "".join(f'<g transform="translate({x} {y}) scale({k})"><path class="spark sp{i}" d="{SPARK}"/></g>'
                    for i, (x, y, k) in enumerate(sparks, 1))
    dust = "".join(f'<circle class="dot" style="animation-delay:{d}s" cx="{x}" cy="{y}" r="1.6"/>'
                   for x, y, d in ((40, 70, 0), (120, 40, 1.2), (260, 180, 2.1), (30, 300, .6), (210, 360, 1.7), (270, 60, 2.8)))
    return (f'<svg class="orb {cls}" viewBox="0 0 300 400" aria-hidden="true"><g class="spin">{rings}</g>{dust}{stars}</svg>')


STAGE = ('<div class="stage">' + _orb("orb-l", [(215, 105, 1.7), (252, 138, .8), (180, 62, .6)])
         + _orb("orb-r", [(60, 290, 1.4), (96, 314, .8), (118, 262, .6)])
         + '<div class="stage-inner"><span class="pill rise"><i></i>HR attrition insights</span>'
         + '<div class="stage-title">Human Resource<br><span class="grad">Analytics</span></div>'
         + '<p class="hero-sub rise r2">See who may leave, understand why, and know what to do about it.</p></div></div>')


DECOR = ('<div class="decor">' + _orb("d1", [(215, 105, 1.4), (250, 135, .7)])
         + _orb("d2", [(60, 290, 1.2), (96, 312, .7)]) + '</div>')

LEGEND = (f'<div class="legend"><span><i style="background:{LEAVE}"></i>Higher than company average</span>'
          f'<span><i style="background:{GREY}"></i>About the same</span>'
          f'<span><i style="background:{TEAL}"></i>Lower than company average</span></div>')

# =====================================
# 3. HELPERS
# =====================================


def H(markup):
    """Render HTML. Joins lines so Markdown never splits the block."""
    st.markdown(" ".join(line.strip() for line in markup.strip().splitlines()), unsafe_allow_html=True)


def pretty(c):
    return str(c).replace("_pct", " %").replace("_", " ").capitalize()


def fmt(v):
    if isinstance(v, float):
        if v != v:
            return "-"
        return f"{int(v):,}" if v == int(v) else f"{v:,.1f}"
    return htmllib.escape(str(v))


def record_card(row):
    r = row.iloc[0]
    items = "".join(f'<div class="rec"><span>{htmllib.escape(pretty(c))}</span><b>{fmt(r[c])}</b></div>'
                    for c in row.columns)
    return f'<div class="card recs">{items}</div>'


def topbar(center=False):
    right = "" if center else f"<div>{TODAY}</div>"
    H(f'<div class="topbar{" center" if center else ""} rise"><div class="mark">{LOGO}<span>People Analytics</span></div>{right}</div>'
      '<div class="rule"></div>')


def kpi(label, value, note="", focus=False, delay=1, small=False, count=None):
    cls = f"kpi card rise r{delay}" + (" focus" if focus else "")
    if count is not None:           # animated count-up for a percentage
        t = round(count * 10)
        value = f'<span class="count" style="--i:{t // 10};--d:{t % 10}"></span>'
    return (f'<div class="{cls}"><div class="label">{label}</div>'
            f'<div class="value{" sm" if small else ""}">{value}</div><div class="note">{note}</div></div>')


def page_head(eyebrow, title, sub):
    return (f'<div class="pagehead"><div class="eyebrow">{eyebrow}</div><div class="ptitle">{title}</div>'
            f'<p class="psub">{sub}</p></div>')


def section(title, sub=""):
    return f'<div class="sec"><b>{title}</b><span>{sub}</span></div>'


def style_fig(fig, height=340):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=16, t=84, b=8),
        font=dict(family=FONT, color=INK, size=14),
        title=dict(font=dict(size=16, color=INK), x=0.03, y=0.94),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
        hoverlabel=dict(bgcolor="#fff", font=dict(color=INK, family=FONT)),
    )
    for update in (fig.update_xaxes, fig.update_yaxes):
        update(showgrid=False, zeroline=False, showline=False, tickfont=dict(color=INK, size=13),
               title_font=dict(color=MUTED, size=13))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def open_page(page_name):
    st.session_state.entered = True
    st.session_state.page = page_name
    st.rerun()


def shade(rate):
    return LEAVE if rate > overall + 0.5 else TEAL if rate < overall - 0.5 else GREY


def rate_table(keys, order=None):
    """Share of employees who left, per group. keys is a Series aligned with fdf."""
    t = pd.DataFrame({"g": keys, "left": fdf["left"]}).dropna(subset=["g"])
    t["g"] = t["g"].astype(str)
    g = t.groupby("g")["left"].agg(rate="mean", n="size").reset_index()
    g["rate"] *= 100
    if order is not None:
        g["g"] = pd.Categorical(g["g"], [str(o) for o in order], ordered=True)
        return g.sort_values("g")
    return g.sort_values("rate", ascending=False)


def rate_fig(g, title, horizontal=False, height=340):
    if horizontal:
        g = g.sort_values("rate")          # highest bar ends up on top
    labels = [f"{r:.1f}%" for r in g["rate"]]
    top = max(g["rate"].max() * 1.15, overall * 1.3)
    head = f"<b>{title}</b><br><sup><span style='color:{MUTED}'>Share of employees who left</span></sup>"
    avg = dict(line_dash="dash", line_color=MUTED, line_width=1.2, layer="below",
               annotation_text=f"Company average {overall:.1f}%", annotation_font=dict(color=MUTED, size=12))
    if horizontal:
        fig = px.bar(g, x="rate", y="g", orientation="h", text=labels, title=head)
        fig.add_vline(x=overall, annotation_position="top", **avg)
        fig.update_layout(xaxis_range=[0, top], xaxis_title=None, yaxis_title=None)
        fig.update_xaxes(visible=False)
        tip = "%{y}: %{x:.1f}% left<br>%{customdata[0]:,} employees<extra></extra>"
    else:
        fig = px.bar(g, x="g", y="rate", text=labels, title=head)
        fig.add_hline(y=overall, annotation_position="top left", **avg)
        fig.update_layout(yaxis_range=[0, top], xaxis_title=None, yaxis_title=None)
        fig.update_yaxes(visible=False)
        tip = "%{x}: %{y:.1f}% left<br>%{customdata[0]:,} employees<extra></extra>"
    fig.update_traces(marker_color=[shade(r) for r in g["rate"]], textposition="auto", insidetextanchor="end",
                      cliponaxis=False, customdata=g[["n"]].to_numpy(), hovertemplate=tip,
                      insidetextfont=dict(color="#fff", size=13), outsidetextfont=dict(color=INK, size=13))
    fig.update_layout(bargap=0.32)
    try:                                    # rounded bar ends (needs a recent Plotly)
        fig.update_traces(marker_cornerradius=8)
    except Exception:
        pass
    return style_fig(fig, height)


TIPS = {
    "burnout_score": ("Burnout is above average", "Review their workload and offer time off or flexible hours."),
    "overtime_hours_per_week": ("Overtime is above average", "Rebalance the workload or add support to their team."),
    "years_since_promotion": ("Long time since the last promotion", "Talk about their career path and growth options."),
    "engagement_score": ("Engagement is low", "Hold a one-to-one about what would make their work more meaningful."),
    "manager_support_score": ("Manager support is low", "Set regular check-ins with their manager or pair them with a mentor."),
    "work_life_balance_score": ("Work-life balance is low", "Look at flexible hours or remote working options."),
}


def retention_tips(row, data, checks):
    """Up to 3 (headline, advice) pairs for the factors where this employee is furthest from the norm."""
    found = []
    for c, (_, high_bad) in checks.items():
        if c in TIPS and c in row.columns and c in data.columns:
            d = float(row[c].iloc[0]) - float(data[c].mean())
            gap = (d if high_bad else -d) / (float(data[c].std()) or 1.0)
            if gap >= 0.3:
                found.append((gap, TIPS[c]))
    if {"job_level", "monthly_income"} <= set(row.columns) & set(data.columns):
        peers = float(data.loc[data["job_level"] == row["job_level"].iloc[0], "monthly_income"].mean())
        pay = float(row["monthly_income"].iloc[0])
        if peers and pay < peers * 0.9:
            found.append(((peers - pay) / peers * 3, ("Pay is below peers at the same job level",
                                                       "Review their compensation against the job level average.")))
    found.sort(key=lambda t: t[0], reverse=True)
    return [t for _, t in found[:3]]


def band(prob):
    if prob >= 0.5:
        return "High risk", LEAVE, "leave"
    if prob >= 0.3:
        return "Moderate risk", AMBER, "mid"
    return "Low risk", TEAL, "stay"


def risk_card(prob, name, role, dept):
    label, color, cls = band(prob)
    detail = ("Consider a retention conversation soon." if cls == "leave"
              else "Worth checking in at the next review." if cls == "mid"
              else "No action needed right now.")
    full = 251.33
    off = round(full * (1 - prob), 2)
    n, r, d = (htmllib.escape(str(x)) for x in (name, role, dept))
    return (
        f'<div class="risk card rise"><div class="risk-name">{n}</div><div class="risk-role">{r}, {d}</div>'
        f'<span class="badge {cls}">{label}</span><div class="risk-detail">{detail}</div>'
        f'<svg class="gauge" viewBox="0 0 200 118" role="img" aria-label="Risk of leaving {prob:.0%}">'
        f'<path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="rgba(27,31,35,.1)" stroke-width="16" stroke-linecap="round"/>'
        f'<path class="g-fill" d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="16" '
        f'stroke-linecap="round" stroke-dasharray="{full}" stroke-dashoffset="{off}"/>'
        f'<text x="100" y="92" text-anchor="middle" font-size="30" font-weight="700" fill="{INK}">{prob:.0%}</text>'
        f'<text x="100" y="111" text-anchor="middle" font-size="10" fill="{MUTED}">chance of leaving</text></svg>'
        f'<div class="scale">Low below 30%, moderate 30 to 50%, high 50% and above</div></div>'
    )


# =====================================
# 4. DATA, MODEL, DATABASE
# =====================================


@st.cache_data
def load_data():
    d = pd.read_csv(TRAIN_PATH)
    if WORKFORCE_SIZE and len(d) > WORKFORCE_SIZE:
        d = d.sample(WORKFORCE_SIZE, random_state=42).reset_index(drop=True)
    d["left"] = (d["attrition"].astype(str).str.strip().str.lower()
                 .isin(["yes", "1", "left", "true"]).astype(int))
    return d


@st.cache_data
def load_employees_csv():
    return pd.read_csv(EMPLOYEES_CSV)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), joblib.load(PREPROCESSOR_PATH)


@st.cache_resource
def get_engine():
    """Returns a MySQL engine, or None if secrets/DB are not available."""
    if create_engine is None:
        return None
    try:
        db = st.secrets["db"]
        eng = create_engine(f"mysql+pymysql://{db['user']}:{db['password']}@{db['host']}:3306/hr_attrition")
        with eng.connect():
            pass
        return eng
    except Exception:
        return None


def search_employees(name):
    eng = get_engine()
    if eng is not None:
        return pd.read_sql(text("SELECT * FROM employees WHERE full_name LIKE :q LIMIT 50"),
                           eng, params={"q": f"%{name}%"})
    if EMPLOYEES_CSV.exists():
        e = load_employees_csv()
        return e[e["full_name"].str.contains(name, case=False, na=False)].head(50)
    return pd.DataFrame()


def predict_leave_probability(model, preprocessor, row):
    X = row.drop(columns=["id", "full_name", "actual_attrition", "attrition", "left"], errors="ignore")
    if hasattr(preprocessor, "feature_names_in_"):
        X = X.reindex(columns=preprocessor.feature_names_in_)
    return float(model.predict_proba(preprocessor.transform(X))[0][1])


# =====================================
# 5. COVER PAGE
# =====================================

if "entered" not in st.session_state:
    st.session_state.entered = False

if not st.session_state.entered:
    topbar(center=True)
    H(STAGE)
    _, b1, b2, _ = st.columns([1.6, 1.25, 1.25, 1.6])
    with b1:
        if st.button("Open dashboard", type="primary"):
            open_page("Overview")
    with b2:
        if st.button("Check an employee"):
            open_page("Check an employee")
    st.write("")
    H(f'<div class="rule"></div><div class="foot rise r3"><span>HR Attrition Report</span><span>{TODAY}</span></div>')
    st.stop()

# =====================================
# 6. LOAD + SIDEBAR
# =====================================

try:
    df = load_data()
except FileNotFoundError:
    st.error(f"Could not find the dataset at {TRAIN_PATH}. Put train.csv next to app.py.")
    st.stop()

with st.sidebar:
    H(f'<div class="mark" style="margin:.2rem 0 1rem">{LOGO}<span>People Analytics</span></div>')
    H('<div class="side-label">Navigate</div>')
    page = st.radio("View", PAGES, key="page", label_visibility="collapsed")

    fdf = df
    if page != "Check an employee":
        st.divider()
        H('<div class="side-label">Filters</div>')
        depts = st.multiselect("Department", sorted(df["department"].unique()))
        genders = st.multiselect("Gender", sorted(df["gender"].unique()))
        lo, hi = int(df["years_at_company"].min()), int(df["years_at_company"].max())
        tenure = st.slider("Years at company", lo, hi, (lo, hi))
        if depts:
            fdf = fdf[fdf["department"].isin(depts)]
        if genders:
            fdf = fdf[fdf["gender"].isin(genders)]
        if tuple(tenure) != (lo, hi):
            fdf = fdf[fdf["years_at_company"].between(*tenure)]
        st.caption(f"Showing {len(fdf):,} of {len(df):,} employees")

    st.divider()
    if st.button("Back to cover", width="stretch"):
        st.session_state.entered = False
        st.rerun()

if page != "Check an employee" and fdf.empty:
    st.warning("No employees match these filters. Widen the filters in the sidebar.")
    st.stop()

overall = df["left"].mean() * 100
topbar()
H(DECOR)

# =====================================
# 7. OVERVIEW
# =====================================

if page == "Overview":
    H(page_head("Overview", "Workforce overview",
                "Who is leaving, and where. Every chart shows the percentage of employees who left in each group."))

    total, left = len(fdf), int(fdf["left"].sum())
    rate = left / total * 100
    diff = rate - overall
    trend = "same as company" if abs(diff) < 0.05 else f"{abs(diff):.1f} pts {'above' if diff > 0 else 'below'} company"

    cols = st.columns(4, gap="medium")
    cols[0].markdown(kpi("Employees", f"{total:,}", f"of {len(df):,} in total", delay=1), unsafe_allow_html=True)
    cols[1].markdown(kpi("Left the company", f"{left:,}", f"{left / total:.1%} of this group", delay=2), unsafe_allow_html=True)
    cols[2].markdown(kpi("Attrition rate", f"{rate:.1f}%", trend, focus=True, delay=3, count=rate), unsafe_allow_html=True)
    cols[3].markdown(kpi("Average monthly income", f"{fdf['monthly_income'].mean():,.0f}",
                         f"Company: {df['monthly_income'].mean():,.0f}", delay=3), unsafe_allow_html=True)

    dept = rate_table(fdf["department"])
    role = rate_table(fdf["job_role"]).head(10)
    mode = rate_table(fdf["work_mode"])
    tenure_order = ["0-1 yr", "1-3 yrs", "3-6 yrs", "6-10 yrs", "10+ yrs"]
    ten = rate_table(pd.cut(fdf["years_at_company"], [-0.1, 1, 3, 6, 10, 200], labels=tenure_order), tenure_order)
    inc_order = ["Lowest 25%", "Lower-middle", "Upper-middle", "Highest 25%"]
    inc = rate_table(pd.qcut(fdf["monthly_income"], 4, labels=inc_order, duplicates="drop"), inc_order)
    age_order = ["Under 25", "25-34", "35-44", "45-54", "55+"]
    age = rate_table(pd.cut(fdf["age"], [0, 24, 34, 44, 54, 200], labels=age_order), age_order)

    def insight(label, g):
        t = g.sort_values("rate", ascending=False).iloc[0]
        return kpi(label, htmllib.escape(str(t["g"])),
                   f"{t['rate']:.1f}% left, {t['rate'] - overall:+.1f} pts vs company", small=True, delay=2)

    st.write("")
    tiles = [("Highest by department", dept), ("Highest by work mode", mode),
             ("Highest by time at company", ten), ("Highest by pay level", inc)]
    for col, (label, g) in zip(st.columns(4, gap="medium"), tiles):
        col.markdown(insight(label, g), unsafe_allow_html=True)

    H(section("Where is attrition highest?", "Departments and job roles"))
    H(LEGEND)
    a, b = st.columns(2, gap="medium")
    with a:
        show(rate_fig(dept, "Which departments lose the most people?", horizontal=True, height=380))
    with b:
        show(rate_fig(role, "Which 10 job roles lose the most people?", horizontal=True, height=380))

    H(section("When and why do people leave?", "Time at the company and pay"))
    c, d = st.columns(2, gap="medium")
    with c:
        show(rate_fig(ten, "When do people leave? (years at the company)"))
    with d:
        show(rate_fig(inc, "Do lower-paid employees leave more? (pay quartile)"))

    H(section("Who is leaving?", "Work mode and age"))
    e, f = st.columns(2, gap="medium")
    with e:
        show(rate_fig(mode, "Does work mode make a difference?"))
    with f:
        show(rate_fig(age, "Which age groups leave most?"))

# =====================================
# 8. DRIVERS
# =====================================

elif page == "Attrition drivers":
    H(page_head("Attrition drivers", "What drives attrition",
                "Compare people who left with people who stayed, then explore any single factor."))

    num_cols = [c for c in fdf.select_dtypes("number").columns if c not in ("id", "left")]
    cat_cols = [c for c in fdf.select_dtypes(exclude="number").columns if c not in ("attrition", "full_name")]

    m = fdf.groupby("left")[num_cols].mean().T
    if 0 in m.columns and 1 in m.columns:
        m["pct"] = (m[1] - m[0]) / m[0].abs().where(m[0] != 0) * 100
        m = m.dropna(subset=["pct"])
        m = m.reindex(m["pct"].abs().sort_values(ascending=False).head(8).index).sort_values("pct")
        gap = px.bar(m.reset_index(), x="pct", y="index", orientation="h",
                     text=[f"{v:+.0f}%" for v in m["pct"]],
                     title="How do people who left differ from people who stayed?")
        gap.update_traces(marker_color=[LEAVE if v > 0 else STEEL for v in m["pct"]], textposition="outside",
                          cliponaxis=False, textfont=dict(color=INK, size=13),
                          customdata=m[[1, 0]].round(1).to_numpy(),
                          hovertemplate="%{y}<br>Leavers: %{customdata[0]}<br>Stayers: %{customdata[1]}<extra></extra>")
        gap.update_yaxes(ticktext=[pretty(c) for c in m.index], tickvals=list(m.index))
        gap.update_layout(xaxis_title="Leavers compared with stayers (%)", yaxis_title=None,
                          xaxis_range=[m["pct"].min() * 1.4 if m["pct"].min() < 0 else 0,
                                       m["pct"].max() * 1.4 if m["pct"].max() > 0 else 0])
        gap.update_xaxes(ticksuffix="%")
        top3 = m.reindex(m["pct"].abs().sort_values(ascending=False).index).head(3)
        for col, (factor, r), i in zip(st.columns(3, gap="medium"), top3.iterrows(), (1, 2, 3)):
            word = "Higher" if r["pct"] > 0 else "Lower"
            col.markdown(kpi(f"{word} among leavers", pretty(factor),
                             f"{abs(r['pct']):.0f}% {word.lower()} than people who stayed", small=True, delay=i),
                         unsafe_allow_html=True)
        st.write("")
        H(f'<div class="legend"><span><i style="background:{LEAVE}"></i>Higher among people who left</span>'
          f'<span><i style="background:{STEEL}"></i>Lower among people who left</span></div>')
        gap.update_layout(bargap=0.32)
        gfig = style_fig(gap, 420)
        gfig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor=MUTED, zerolinewidth=1)
        try:
            gfig.update_traces(marker_cornerradius=8)
        except Exception:
            pass
        show(gfig)
        st.caption("Example: +20% on burnout means leavers scored 20% higher on burnout than stayers, on average.")

    H(section("Explore one factor", "See how the attrition rate changes across its values"))
    default_idx = num_cols.index("burnout_score") if "burnout_score" in num_cols else 0
    feature = st.selectbox("Explore one factor", num_cols + cat_cols, index=default_idx, format_func=pretty)
    s = fdf[feature]
    order = None
    if feature in num_cols and s.nunique() > 8:
        _, edges = pd.qcut(s, 5, duplicates="drop", retbins=True)
        order = [f"{edges[i]:.1f} to {edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
        keys = pd.cut(s, edges, labels=order, include_lowest=True)
    else:
        keys = s
    g = rate_table(keys, order)
    H(LEGEND)
    show(rate_fig(g, f"Attrition rate by {pretty(feature).lower()}", horizontal=(order is None and len(g) > 6), height=400))

# =====================================
# 9. CHECK AN EMPLOYEE
# =====================================

else:
    H(page_head("Employee check", "Check an employee",
                "Search by name to see how likely the model thinks this person is to leave."))

    if get_engine() is None and not EMPLOYEES_CSV.exists():
        st.error("No employee records found. Connect MySQL or place employees.csv next to app.py.")
        st.stop()

    try:
        model, preprocessor = load_model()
    except FileNotFoundError:
        st.error("Could not find logistic_model.pkl or preprocessor.pkl. Keep both next to app.py.")
        st.stop()

    name = st.text_input("Employee name", placeholder="Start typing a name, e.g. Allison")

    if not name:
        H('<div class="hint rise r2"><svg width="54" height="54" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.5" '
          'stroke-linecap="round" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/></svg>'
          '<div><b>Search for someone to begin</b><br>Type a first or last name above. You will see their chance of leaving, '
          'how they compare with the company, and suggested actions to keep them.</div></div>')

    if name:
        matches = search_employees(name)
        if matches.empty:
            st.warning("No employee found with that name. Check the spelling or type fewer letters.")
            st.stop()

        names = dict(zip(matches["id"], matches["full_name"]))
        emp_id = st.selectbox("Select employee", list(names), format_func=lambda i: f"{names[i]} (ID {i})")
        row = matches[matches["id"] == emp_id]

        try:
            prob = predict_leave_probability(model, preprocessor, row)
        except Exception as e:
            st.error("The model could not score this record. The employee table columns "
                     "must match the columns the model was trained on.")
            st.exception(e)
            st.stop()

        st.write("")
        left_col, right_col = st.columns([1, 1.3], gap="large")
        with left_col:
            H(risk_card(prob, names[emp_id], row["job_role"].iloc[0], row["department"].iloc[0]))

        with right_col:
            checks = {  # (label, is a higher-than-average value worse?)
                "burnout_score": ("Burnout", True),
                "engagement_score": ("Engagement", False),
                "work_life_balance_score": ("Work-life balance", False),
                "manager_support_score": ("Manager support", False),
                "overtime_hours_per_week": ("Overtime hours per week", True),
                "years_since_promotion": ("Years since promotion", True),
            }
            rows = ""
            for c, (label, high_bad) in checks.items():
                if c not in row.columns or c not in df.columns:
                    continue
                v, avg = float(row[c].iloc[0]), float(df[c].mean())
                d = v - avg
                tone = "flat" if abs(d) < 0.05 else ("bad" if (d > 0) == high_bad else "good")
                rows += (f"<tr><td>{label}</td><td>{v:.1f}</td><td>{avg:.1f}</td>"
                         f"<td><span class='chip {tone}'>{d:+.1f}</span></td></tr>")
            H(f'<div class="card rise r2"><table class="cmp"><tr><th>Measure</th><th>This employee</th>'
              f'<th>Company average</th><th>Difference</th></tr>{rows}</table></div>')
            st.caption("Green means better than the company average, red means worse.")

        if prob >= 0.3:
            tips = retention_tips(row, df, checks) or [
                ("No single factor stands out", "Schedule a one-to-one conversation to understand what matters to them.")]
            items = "".join(f"<li><b>{h}.</b> {a}</li>" for h, a in tips)
            st.write("")
            H(f'<div class="card take rise r3"><b class="h">Suggested actions to keep {htmllib.escape(str(names[emp_id]))}</b>'
              f'<ul>{items}</ul></div>')

        st.write("")
        with st.expander("Full employee record"):
            H(record_card(row))

        eng = get_engine()
        if eng is not None and st.session_state.get("last_logged") != (emp_id, round(prob, 4)):
            try:
                with eng.begin() as conn:
                    conn.execute(text("INSERT INTO predictions (employee_id, leave_probability) VALUES (:e, :p)"),
                                 {"e": int(emp_id), "p": prob})
                st.session_state["last_logged"] = (emp_id, round(prob, 4))
            except Exception:
                pass

        st.caption("Predictions are estimates to support retention conversations, "
                   "not to make decisions about someone's job.")