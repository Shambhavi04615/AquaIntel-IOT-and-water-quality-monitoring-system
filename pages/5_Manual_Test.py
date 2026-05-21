# pages/5_Manual_Test.py
# Uses WQMS models for safety + anomaly detection
# Uses Water_Quality_Model for pollution cause + treatment

import streamlit as st
import pandas as pd
from utils.ml_predict import predict_safety_wqms, detect_anomaly_wqms, get_pollution_analysis
from utils.wqi_calculator import calculate_wqi

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Manual Test · AquaIntel",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS  — matches app.py theme exactly
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* ── Base ── */
html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background-color: #FFFFFF !important;
    color: #1A2C3E;
}
.stApp > header { background-color: #FFFFFF !important; }
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E9EEF2;
}
.block-container { padding-top: 2rem !important; }
h1, h2, h3, h4 { color: #0D3B66 !important; font-weight: 700; }
[data-testid="stSidebarNav"] { display: none !important; }

/* ── Sidebar nav buttons ── */
div[data-testid="stSidebar"] .stButton > button {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 16px; margin: 3px 0; border-radius: 12px;
    font-weight: 500; font-size: 0.9rem;
    background-color: #F7FAFC; color: #2C3E50;
    border: 1px solid #E9EEF2; width: 100%;
    text-align: left; transition: all 0.18s ease;
}
div[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #E8F4FB; border-color: #4FB3D9;
    color: #0D3B66; transform: translateX(3px);
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0D3B66 0%, #1565A0 45%, #0E7490 100%);
    border-radius: 24px;
    padding: 2.5rem 2.5rem 2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    animation: fadeSlideDown 0.6s ease both;
}
.hero-banner::before {
    content: '';
    position: absolute; top: -60px; right: -60px;
    width: 260px; height: 260px; border-radius: 50%;
    background: rgba(79,179,217,0.15);
}
.hero-banner::after {
    content: '';
    position: absolute; bottom: -80px; left: 30%;
    width: 180px; height: 180px; border-radius: 50%;
    background: rgba(255,255,255,0.05);
}
.hero-title {
    font-size: 2rem; font-weight: 800;
    color: #FFFFFF !important; margin: 0 0 0.4rem; line-height: 1.2;
}
.hero-sub { color: rgba(255,255,255,0.78); font-size: 0.95rem; margin: 0; }
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.25);
    border-radius: 20px; padding: 4px 14px;
    color: #fff; font-size: 0.78rem; font-weight: 600;
    margin-bottom: 1rem; backdrop-filter: blur(6px);
}

/* ── Section headers ── */
.section-header {
    display: flex; align-items: center; gap: 10px;
    margin: 2rem 0 1rem;
}
.section-header .icon-wrap {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, #0D3B66, #4FB3D9);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; flex-shrink: 0;
}
.section-header h3 { margin: 0 !important; font-size: 1.1rem !important; font-weight: 700; color: #0D3B66 !important; }
.section-header p  { margin: 0; font-size: 0.8rem; color: #6B8EA8; }

/* ── Preset buttons (main area override) ── */
.preset-row .stButton > button {
    background: #F8FBFE !important;
    border: 1.5px solid #DCE9F4 !important;
    border-radius: 14px !important;
    color: #1A2C3E !important;
    font-size: 0.82rem !important; font-weight: 600 !important;
    padding: 10px 8px !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
.preset-row .stButton > button:hover {
    background: linear-gradient(135deg, #E8F4FB, #F0F9FF) !important;
    border-color: #4FB3D9 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 14px rgba(79,179,217,0.18) !important;
}

/* ── Input panel card ── */
.input-panel {
    background: #F8FBFE; border: 1px solid #E4EEF6;
    border-radius: 20px; padding: 1.2rem 1.5rem 0.6rem;
    margin-bottom: 1rem; transition: box-shadow 0.2s;
}
.input-panel:hover { box-shadow: 0 4px 18px rgba(13,59,102,0.07); }
.panel-label {
    font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: #4FB3D9; margin-bottom: 0.4rem;
}

/* ── Run button ── */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0D3B66, #1B6CA8) !important;
    color: #fff !important; border: none !important;
    border-radius: 16px !important; font-weight: 700 !important;
    font-size: 1rem !important; padding: 14px !important;
    letter-spacing: 0.03em;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(13,59,102,0.3) !important;
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(13,59,102,0.4) !important;
    background: linear-gradient(135deg, #0A2E52, #155FA0) !important;
}

/* ── Result cards ── */
.result-card {
    background: #FFFFFF; border: 1px solid #E4EEF6;
    border-radius: 20px; padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 2px 10px rgba(13,59,102,0.05);
    animation: fadeSlideUp 0.5s ease both;
}
.result-card-safe    { border-left: 4px solid #2E8B57; background: linear-gradient(135deg, #F0FBF5 0%, #FFFFFF 60%); }
.result-card-unsafe  { border-left: 4px solid #C0392B; background: linear-gradient(135deg, #FEF5F4 0%, #FFFFFF 60%); }
.result-card-neutral { border-left: 4px solid #4FB3D9; background: linear-gradient(135deg, #F0F9FF 0%, #FFFFFF 60%); }
.result-card-warn    { border-left: 4px solid #E67E22; background: linear-gradient(135deg, #FFF8F0 0%, #FFFFFF 60%); }

/* ── Verdict banner ── */
.verdict-safe {
    background: linear-gradient(135deg, #1A7A4A, #2E8B57);
    border-radius: 16px; padding: 1.2rem 1.5rem;
    color: white; display: flex; align-items: center; gap: 14px;
    margin-bottom: 1rem;
}
.verdict-unsafe {
    background: linear-gradient(135deg, #A93226, #C0392B);
    border-radius: 16px; padding: 1.2rem 1.5rem;
    color: white; display: flex; align-items: center; gap: 14px;
    margin-bottom: 1rem;
}
.verdict-icon  { font-size: 2rem; }
.verdict-label { font-size: 1.2rem; font-weight: 800; }
.verdict-conf  { font-size: 0.85rem; opacity: 0.85; margin-top: 2px; }

/* ── Probability pills ── */
.prob-row { display: flex; gap: 12px; margin: 0.8rem 0; }
.prob-pill { flex: 1; border-radius: 14px; padding: 0.9rem 1rem; text-align: center; }
.prob-pill-safe   { background: #E8F8EF; border: 1px solid #A8DFC0; }
.prob-pill-unsafe { background: #FEF0EF; border: 1px solid #F0B4AD; }
.prob-pill .pill-num { font-size: 1.6rem; font-weight: 800; color: #0D3B66; }
.prob-pill .pill-lbl { font-size: 0.75rem; color: #6B8EA8; margin-top: 2px; }

/* ── WQI ── */
.wqi-score-wrap { text-align: center; padding: 1.2rem; }
.wqi-score-num  { font-size: 3.2rem; font-weight: 900; color: #0D3B66; line-height: 1; }
.wqi-score-lbl  { font-size: 0.8rem; color: #6B8EA8; margin-top: 4px; }
.wqi-badge {
    display: inline-block; border-radius: 20px;
    padding: 4px 18px; font-weight: 700; font-size: 0.9rem; margin-top: 8px;
}

/* ── Breakdown bars ── */
.breakdown-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.breakdown-name { font-size: 0.8rem; color: #4B6F8C; width: 120px; flex-shrink: 0; }
.breakdown-bar-bg   { flex: 1; height: 8px; border-radius: 4px; background: #EEF4FA; }
.breakdown-bar-fill { height: 8px; border-radius: 4px; background: linear-gradient(90deg, #4FB3D9, #0D3B66); }
.breakdown-val { font-size: 0.78rem; font-weight: 700; color: #0D3B66; width: 38px; text-align: right; }

/* ── Tag pills ── */
.tag-pill {
    display: inline-block; border-radius: 20px;
    padding: 5px 14px; font-size: 0.78rem; font-weight: 600;
    margin: 3px 3px 3px 0;
}
.tag-cause     { background: #FEF0EF; color: #A93226; border: 1px solid #F0B4AD; }
.tag-treatment { background: #E8F8EF; color: #1A7A4A; border: 1px solid #A8DFC0; }

/* ── Severity chip ── */
.severity-chip {
    display: inline-flex; align-items: center; gap: 6px;
    border-radius: 20px; padding: 6px 18px;
    font-weight: 700; font-size: 0.92rem;
}

/* ── Anomaly banners ── */
.anomaly-ok, .anomaly-bad {
    border-radius: 14px; padding: 1rem 1.2rem;
    display: flex; align-items: flex-start; gap: 12px;
}
.anomaly-ok  { background: linear-gradient(135deg, #E8F8EF, #F5FFFB); border: 1px solid #A8DFC0; }
.anomaly-bad { background: linear-gradient(135deg, #FEF8E7, #FFFDF5); border: 1px solid #F5CBA7; }
.anomaly-icon  { font-size: 1.6rem; }
.anomaly-title { font-weight: 700; font-size: 0.95rem; color: #0D3B66; }
.anomaly-desc  { font-size: 0.82rem; color: #6B8EA8; margin-top: 3px; }
.anomaly-meta  { font-size: 0.75rem; color: #9EB3C4; margin-top: 6px; }

/* ── Reason bullets ── */
.reason-item {
    display: flex; align-items: flex-start; gap: 8px;
    background: #F8FBFE; border-radius: 10px;
    padding: 8px 12px; margin-bottom: 6px;
    font-size: 0.83rem; color: #2C4A62;
    border: 1px solid #E4EEF6;
}

/* ── Image placeholders ── */
.img-placeholder {
    background: linear-gradient(135deg, #EFF7FF 0%, #F5FBFF 100%);
    border: 1.5px dashed #AAC7DF;
    border-radius: 20px; padding: 1.5rem;
    text-align: center; color: #2C5A7A;
}
.img-label {
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: #4FB3D9; margin-bottom: 0.4rem;
}
.img-hint { font-size: 0.7rem; color: #9EB3C4; margin-top: 0.4rem; font-family: monospace; }

/* ── Fancy divider ── */
.fancy-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #D0E6F3, transparent);
    margin: 2rem 0;
}

/* ── Animations ── */
@keyframes fadeSlideDown {
    from { opacity: 0; transform: translateY(-18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE DEFAULTS  (mirrors app.py)
# ─────────────────────────────────────────────────────────────────────────────
defaults = {
    "channel_id":       "3326582",
    "api_key":          "I861TJ0UM45J7L33",
    "groq_api_key":     "",
    "auto_refresh":     True,
    "refresh_interval": 30,
    "last_fetch":       "Never",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR  (identical nav to app.py)
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:24px;">
        <div style="background:linear-gradient(135deg,#0D3B66,#2E8B57);width:42px;height:42px;
                    border-radius:12px;display:flex;align-items:center;justify-content:center;">
            <span style="color:white;font-size:22px;">💧</span>
        </div>
        <div>
            <div style="font-weight:800;font-size:1.4rem;color:#0D3B66;">AquaGuard</div>
            <div style="font-size:0.7rem;color:#4FB3D9;">Smart Water Monitoring</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Navigation")
    nav_items = [
        ("🏠", "Home",                 "app.py"),
        ("📊", "Live Dashboard",       "pages/1_Live_Dashboard.py"),
        ("📈", "Trends & History",     "pages/2_Trends_History.py"),
        ("🤖", "ML Prediction Detail", "pages/3_ML_Prediction_Detail.py"),
        ("📡", "Sensor Status",        "pages/4_Sensor_Status.py"),
        ("🧪", "Manual Test",          None),
        ("🔬", "Visual Analysis",      "pages/6_Visual_Analysis.py"),
    ]
    for icon, label, page_path in nav_items:
        if st.button(f"{icon}  {label}", key=f"nav_{label}", use_container_width=True):
            if page_path is None:
                st.rerun()
            else:
                st.switch_page(page_path)

    st.divider()
    st.markdown("#### ⚙️ Configuration")
    st.session_state.channel_id = st.text_input(
        "📡 ThingSpeak Channel ID",
        value=st.session_state.channel_id, key="sidebar_channel")
    st.session_state.api_key = st.text_input(
        "🔑 Read API Key",
        value=st.session_state.api_key, type="password", key="sidebar_apikey")
    st.session_state.auto_refresh = st.toggle(
        "🔄 Auto Refresh", value=st.session_state.auto_refresh)
    st.session_state.refresh_interval = st.select_slider(
        "⏱️ Interval (seconds)",
        options=[15, 20, 30, 60], value=st.session_state.refresh_interval)
    if st.session_state.channel_id and st.session_state.api_key:
        st.success("🟢 ThingSpeak configured")
    else:
        st.error("🔴 ThingSpeak not configured")
    st.caption(f"Last fetch: {st.session_state.last_fetch}")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE CONTENT
# ═════════════════════════════════════════════════════════════════════════════

# ── Hero banner ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">🧪 Manual Testing Mode</div>
    <div class="hero-title">Water Quality Manual Test</div>
    <div class="hero-sub">
        Enter parameter values manually to run the full ML pipeline —
        no live sensors required. Great for lab samples, field testing, or scenario simulation.
    </div>
</div>
""", unsafe_allow_html=True)

# ── Hero image slot ───────────────────────────────────────────────────────────
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TO ADD A REAL IMAGE: replace the markdown block below with:           ║
# ║      st.image("assets/manual_test_hero.jpg", use_container_width=True) ║
# ╚══════════════════════════════════════════════════════════════════════════╝
hero_img_col, _ = st.columns([2, 1])
with hero_img_col:
    st.markdown("""
    <div class="img-placeholder" style="height:160px;display:flex;flex-direction:column;
         align-items:center;justify-content:center;">
        <div class="img-label">Hero Image · Slot 1</div>
        <div style="font-size:2.5rem;margin:0.3rem 0;">🧪💧🔬</div>
        <div class="img-hint">st.image("assets/manual_test_hero.jpg", use_container_width=True)</div>
    </div>
    """, unsafe_allow_html=True)

# ── Presets section ───────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <div class="icon-wrap">⚡</div>
    <div>
        <h3>Quick Presets</h3>
        <p>Load a scenario instantly to pre-fill all sliders</p>
    </div>
</div>
""", unsafe_allow_html=True)

PRESETS = {
    "✅ Clean tap water":  {"ph": 7.2,  "turbidity": 1.0,  "tds": 180.0,  "temperature": 22.0, "do": 8.2,  "bod": 1.4,  "lead": 0.003, "mercury": 0.0002, "arsenic": 0.002},
    "⚠️ Contaminated":    {"ph": 5.5,  "turbidity": 8.0,  "tds": 900.0,  "temperature": 34.0, "do": 2.5,  "bod": 14.0, "lead": 0.09,  "mercury": 0.006,  "arsenic": 0.07},
    "🟡 Borderline":      {"ph": 8.2,  "turbidity": 4.5,  "tds": 480.0,  "temperature": 29.0, "do": 4.5,  "bod": 4.0,  "lead": 0.008, "mercury": 0.0005, "arsenic": 0.008},
    "🏭 Industrial":      {"ph": 4.2,  "turbidity": 18.0, "tds": 1400.0, "temperature": 36.0, "do": 2.0,  "bod": 18.0, "lead": 0.09,  "mercury": 0.006,  "arsenic": 0.07},
    "🏔 Mountain spring": {"ph": 7.7,  "turbidity": 0.3,  "tds": 120.0,  "temperature": 11.0, "do": 9.8,  "bod": 0.7,  "lead": 0.001, "mercury": 0.0001, "arsenic": 0.001},
}

st.markdown('<div class="preset-row">', unsafe_allow_html=True)
pcols = st.columns(len(PRESETS))
for col, (label, vals) in zip(pcols, PRESETS.items()):
    with col:
        if st.button(label, use_container_width=True, key=f"preset_{label}"):
            st.session_state["manual_preset"] = vals
st.markdown('</div>', unsafe_allow_html=True)

pv = st.session_state.get("manual_preset", {})

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

# ── Input section ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <div class="icon-wrap">🔢</div>
    <div>
        <h3>Sensor Parameters</h3>
        <p>Adjust sliders or load a preset above</p>
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown('<div class="input-panel"><div class="panel-label">📡 Core IoT Sensors</div></div>', unsafe_allow_html=True)

    # ╔══════════════════════════════════════════════════════════════════════════╗
    # ║  IMAGE SLOT 2 — sensor diagram                                          ║
    # ║  Replace with: st.image("assets/sensor_diagram.png",                   ║
    # ║                          use_container_width=True)                      ║
    # ╚══════════════════════════════════════════════════════════════════════════╝
    st.markdown("""
    <div class="img-placeholder" style="margin-bottom:1rem;">
        <div class="img-label">Sensor Diagram · Slot 2</div>
        <div style="font-size:1.6rem;">📡⚗️🌡️</div>
        <div class="img-hint">st.image("assets/sensor_diagram.png", use_container_width=True)</div>
    </div>
    """, unsafe_allow_html=True)

    turbidity   = st.slider("💧 Turbidity (NTU)",   0.0,   50.0, float(pv.get("turbidity",   3.9)),  step=0.1)
    ph          = st.slider("🔬 pH",                0.0,   14.0, float(pv.get("ph",          7.0)),  step=0.1)
    tds         = st.slider("🧂 TDS (ppm)",         0.0, 2000.0, float(pv.get("tds",         300.0)), step=10.0)
    temperature = st.slider("🌡️ Temperature (°C)",  0.0,   50.0, float(pv.get("temperature", 25.0)),  step=0.5)

with col2:
    st.markdown('<div class="input-panel"><div class="panel-label">🧬 Extended Parameters · Pollution Model</div></div>', unsafe_allow_html=True)

    # ╔══════════════════════════════════════════════════════════════════════════╗
    # ║  IMAGE SLOT 3 — lab / extended params photo                             ║
    # ║  Replace with: st.image("assets/lab_test.png",                         ║
    # ║                          use_container_width=True)                      ║
    # ╚══════════════════════════════════════════════════════════════════════════╝
    st.markdown("""
    <div class="img-placeholder" style="margin-bottom:1rem;">
        <div class="img-label">Lab Photo · Slot 3</div>
        <div style="font-size:1.6rem;">🧪🏭☣️</div>
        <div class="img-hint">st.image("assets/lab_test.png", use_container_width=True)</div>
    </div>
    """, unsafe_allow_html=True)

    do_val   = st.slider("🫧 Dissolved Oxygen (mg/L)", 0.0, 15.0,  float(pv.get("do",      7.0)),  step=0.1)
    bod      = st.slider("🦠 BOD (mg/L)",              0.0, 30.0,  float(pv.get("bod",     3.0)),  step=0.1)
    lead     = st.slider("🔩 Lead (mg/L)",             0.0,  0.2,  float(pv.get("lead",    0.0)),  step=0.001, format="%.3f")
    mercury  = st.slider("⚗️ Mercury (mg/L)",          0.0,  0.02, float(pv.get("mercury", 0.0)),  step=0.0001, format="%.4f")
    arsenic  = st.slider("☠️ Arsenic (mg/L)",          0.0,  0.2,  float(pv.get("arsenic", 0.0)),  step=0.001, format="%.3f")

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

# ── Run button ────────────────────────────────────────────────────────────────
run = st.button("🔍  Run Full ML Analysis", type="primary", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────────────────────
if run:
    with st.spinner("Running models…"):
        safety    = predict_safety_wqms(ph, turbidity, tds)
        anomaly   = detect_anomaly_wqms(ph, turbidity, tds)
        wqi       = calculate_wqi({"ph": ph, "tds": tds, "turbidity": turbidity, "temperature": temperature})
        pollution = get_pollution_analysis({
            "ph": ph, "turbidity": turbidity, "temperature": temperature,
            "do": do_val, "bod": bod,
            "lead": lead, "mercury": mercury, "arsenic": arsenic,
        })

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center;margin-bottom:1.8rem;">
        <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.1em;
                    text-transform:uppercase;color:#4FB3D9;margin-bottom:4px;">
            Analysis Complete
        </div>
        <div style="font-size:1.6rem;font-weight:800;color:#0D3B66;">
            Full ML Pipeline Results
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Row 1 : Safety  +  Anomaly ────────────────────────────────────────────
    r1a, r1b = st.columns(2, gap="large")

    with r1a:
        card_cls = "result-card-safe" if safety["safe"] else "result-card-unsafe"
        st.markdown(f'<div class="result-card {card_cls}">', unsafe_allow_html=True)

        st.markdown("""
        <div class="section-header" style="margin:0 0 1rem;">
            <div class="icon-wrap">🤖</div>
            <div><h3 style="margin:0!important;">Safety Verdict · WQMS</h3></div>
        </div>
        """, unsafe_allow_html=True)

        verdict_cls  = "verdict-safe" if safety["safe"] else "verdict-unsafe"
        verdict_icon = "✅" if safety["safe"] else "❌"
        st.markdown(f"""
        <div class="{verdict_cls}">
            <div class="verdict-icon">{verdict_icon}</div>
            <div>
                <div class="verdict-label">{safety['label']}</div>
                <div class="verdict-conf">Confidence: {safety['confidence']}</div>
            </div>
        </div>
        <div class="prob-row">
            <div class="prob-pill prob-pill-safe">
                <div class="pill-num">{safety['safe_prob']}</div>
                <div class="pill-lbl">Safe Probability</div>
            </div>
            <div class="prob-pill prob-pill-unsafe">
                <div class="pill-num">{safety['unsafe_prob']}</div>
                <div class="pill-lbl">Unsafe Probability</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='font-size:0.8rem;font-weight:700;color:#4B6F8C;margin-bottom:6px;'>Reasons</div>", unsafe_allow_html=True)
        for r in safety["reasons"]:
            st.markdown(f'<div class="reason-item">💬 {r}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with r1b:
        card_cls2 = "result-card-neutral" if not anomaly["is_anomaly"] else "result-card-warn"
        st.markdown(f'<div class="result-card {card_cls2}">', unsafe_allow_html=True)

        st.markdown("""
        <div class="section-header" style="margin:0 0 1rem;">
            <div class="icon-wrap">🔍</div>
            <div><h3 style="margin:0!important;">Anomaly Detection · WQMS</h3></div>
        </div>
        """, unsafe_allow_html=True)

        if anomaly["is_anomaly"]:
            st.markdown(f"""
            <div class="anomaly-bad">
                <div class="anomaly-icon">⚠️</div>
                <div>
                    <div class="anomaly-title">{anomaly['label']}</div>
                    <div class="anomaly-desc">{anomaly['description']}</div>
                    <div class="anomaly-meta">Score: {anomaly['score']} · Threshold: {anomaly['threshold']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="anomaly-ok">
                <div class="anomaly-icon">✅</div>
                <div>
                    <div class="anomaly-title">{anomaly['label']}</div>
                    <div class="anomaly-desc">{anomaly['description']}</div>
                    <div class="anomaly-meta">Score: {anomaly['score']} · Threshold: {anomaly['threshold']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ╔══════════════════════════════════════════════════════════════════════════╗
        # ║  IMAGE SLOT 4 — anomaly visual / chart screenshot                      ║
        # ║  Replace with: st.image("assets/anomaly_chart.png",                   ║
        # ║                          use_container_width=True)                      ║
        # ╚══════════════════════════════════════════════════════════════════════════╝
        st.markdown("""
        <div class="img-placeholder" style="margin-top:1rem;">
            <div class="img-label">Anomaly Visual · Slot 4</div>
            <div style="font-size:1.4rem;">📉🔎</div>
            <div class="img-hint">st.image("assets/anomaly_chart.png", use_container_width=True)</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Row 2 : WQI  +  Pollution ─────────────────────────────────────────────
    r2a, r2b = st.columns(2, gap="large")

    with r2a:
        wqi_color_map = {
            "Excellent":               ("#1A7A4A", "#E8F8EF"),
            "Good":                    ("#2E7D32", "#EDF7ED"),
            "Poor":                    ("#E65100", "#FFF3E0"),
            "Very Poor":               ("#C62828", "#FFEBEE"),
            "Unsuitable for Drinking": ("#7B1FA2", "#F3E5F5"),
        }
        wqi_fg, wqi_bg = wqi_color_map.get(wqi["category"], ("#0D3B66", "#F0F9FF"))

        st.markdown('<div class="result-card result-card-neutral">', unsafe_allow_html=True)

        st.markdown("""
        <div class="section-header" style="margin:0 0 1rem;">
            <div class="icon-wrap">💧</div>
            <div><h3 style="margin:0!important;">Water Quality Index · 4-Sensor</h3></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="wqi-score-wrap">
            <div class="wqi-score-num">{wqi['wqi']:.1f}</div>
            <div class="wqi-score-lbl">out of 100</div>
            <div class="wqi-badge" style="background:{wqi_bg};color:{wqi_fg};">
                {wqi['category']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.progress(min(wqi["wqi"] / 100, 1.0))

        st.markdown("<div style='margin-top:1rem;font-size:0.8rem;font-weight:700;color:#4B6F8C;margin-bottom:0.5rem;'>Parameter Breakdown</div>", unsafe_allow_html=True)
        for param, score in wqi["breakdown"].items():
            bar_w = int(min(score / 100, 1.0) * 100)
            st.markdown(f"""
            <div class="breakdown-row">
                <div class="breakdown-name">{param}</div>
                <div class="breakdown-bar-bg">
                    <div class="breakdown-bar-fill" style="width:{bar_w}%"></div>
                </div>
                <div class="breakdown-val">{score:.0f}</div>
            </div>
            """, unsafe_allow_html=True)

        for flag in wqi["flagged"]:
            st.markdown(f'<div class="reason-item" style="margin-top:4px;">⚑ {flag}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with r2b:
        sev       = pollution.get("severity", "Unknown")
        p_conf    = pollution.get("poll_confidence", 0)
        causes    = pollution.get("causes", [])
        solutions = pollution.get("solutions", [])

        sev_styles = {
            "Safe":               ("🟢", "#1A7A4A", "#E8F8EF"),
            "Low Pollution":      ("🟡", "#7D6608", "#FEFDE7"),
            "Moderate Pollution": ("🟠", "#7E3B00", "#FFF3E0"),
            "High Pollution":     ("🔴", "#A93226", "#FEF0EF"),
            "Severe Pollution":   ("🔴", "#7B1FA2", "#F3E5F5"),
        }
        sev_icon, sev_fg, sev_bg = sev_styles.get(sev, ("⚪", "#0D3B66", "#F0F9FF"))
        sev_card = "result-card-safe" if sev == "Safe" else ("result-card-warn" if "Low" in sev else "result-card-unsafe")

        st.markdown(f'<div class="result-card {sev_card}">', unsafe_allow_html=True)

        st.markdown("""
        <div class="section-header" style="margin:0 0 1rem;">
            <div class="icon-wrap">⚗️</div>
            <div><h3 style="margin:0!important;">Pollution Analysis · Water Quality Model</h3></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="margin-bottom:1rem;">
            <span class="severity-chip" style="background:{sev_bg};color:{sev_fg};">
                {sev_icon} {sev}
            </span>
            <span style="font-size:0.8rem;color:#6B8EA8;margin-left:10px;">
                {p_conf:.0f}% confidence
            </span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='font-size:0.8rem;font-weight:700;color:#4B6F8C;margin-bottom:6px;'>⚠️ Identified Causes</div>", unsafe_allow_html=True)
        if causes:
            tags = "".join(f'<span class="tag-pill tag-cause">{c}</span>' for c in causes)
            st.markdown(f'<div style="margin-bottom:1rem;">{tags}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="reason-item">None identified</div>', unsafe_allow_html=True)

        st.markdown("<div style='font-size:0.8rem;font-weight:700;color:#4B6F8C;margin-bottom:6px;'>✅ Recommended Treatment</div>", unsafe_allow_html=True)
        if solutions:
            tags2 = "".join(f'<span class="tag-pill tag-treatment">{s}</span>' for s in solutions)
            st.markdown(f'<div style="margin-bottom:0.8rem;">{tags2}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="reason-item">No treatment required</div>', unsafe_allow_html=True)

        # ╔══════════════════════════════════════════════════════════════════════════╗
        # ║  IMAGE SLOT 5 — treatment process / water plant photo                  ║
        # ║  Replace with: st.image("assets/treatment_process.png",               ║
        # ║                          use_container_width=True)                      ║
        # ╚══════════════════════════════════════════════════════════════════════════╝
        st.markdown("""
        <div class="img-placeholder" style="margin-top:1rem;">
            <div class="img-label">Treatment Process · Slot 5</div>
            <div style="font-size:1.4rem;">🏭💊🌿</div>
            <div class="img-hint">st.image("assets/treatment_process.png", use_container_width=True)</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center;margin-top:2rem;padding:1rem;
                background:#F8FBFE;border-radius:16px;border:1px solid #E4EEF6;">
        <span style="font-size:0.8rem;color:#6B8EA8;">
            AquaGuard · IoT + ML platform for real-time water intelligence
        </span>
    </div>
    """, unsafe_allow_html=True)