# pages/3_ML_Prediction_Detail.py

import streamlit as st
import pandas as pd
from utils.thingspeak import fetch_latest
from utils.ml_predict import get_predictions
import time

st.set_page_config(
    page_title="ML Prediction · AquaIntel",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- CUSTOM CSS (modern, white background, animations, gradient cards) ----------
st.markdown("""
<style>
/* Hide default Streamlit sidebar nav */
[data-testid="stSidebarNav"] { display: none !important; }

/* Force white background */
.stApp, .stApp > header, .stApp > div, .block-container {
    background-color: #FFFFFF !important;
}
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E9EEF2;
}
html, body, [class*="css"] { color: #1A2C3E; }
h1, h2, h3, h4 { color: #0D3B66 !important; font-weight: 600; }

/* Gradient metric cards */
.metric-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #F4FAFF 100%);
    border: 1px solid #DCE8F2;
    border-radius: 28px;
    padding: 1.2rem;
    text-align: center;
    transition: all 0.3s ease;
    box-shadow: 0 8px 20px rgba(13,59,102,0.06);
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #0D3B66, #4FB3D9, #2E8B57);
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 20px 30px rgba(13,59,102,0.12);
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #0D3B66, #1a5a9a);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.metric-label {
    font-size: 0.75rem;
    color: #5D7F9E;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 0.3rem;
}

/* Section headers with animated underline */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 1.5rem 0 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #EDF2F7;
    position: relative;
}
.section-header::after {
    content: '';
    position: absolute;
    bottom: -2px;
    left: 0;
    width: 60px;
    height: 2px;
    background: linear-gradient(90deg, #4FB3D9, #2E8B57);
    animation: slideIn 0.5s ease-out;
}
@keyframes slideIn {
    from { width: 0; opacity: 0; }
    to { width: 60px; opacity: 1; }
}

/* Parameter flag cards */
.flag-card {
    background: #F8FBFF;
    border-radius: 16px;
    padding: 0.8rem;
    margin: 0.3rem 0;
    border-left: 4px solid;
    transition: all 0.2s;
}
.flag-pass { border-left-color: #2ECC71; background: #F0FFF4; }
.flag-fail { border-left-color: #E74C3C; background: #FFF5F5; }
.flag-card:hover { transform: translateX(4px); }

/* Pollution card */
.pollution-card {
    background: linear-gradient(135deg, #F8FBFF, #EDF4FF);
    border-radius: 20px;
    padding: 1.2rem;
    margin: 0.5rem 0;
    border: 1px solid #D6E8FA;
}
.pollution-severity {
    font-size: 1.2rem;
    font-weight: 700;
    margin-bottom: 0.8rem;
}

/* Image placeholder */
.img-placeholder {
    background: linear-gradient(145deg, #F9FDFF, #F2F8FC);
    border-radius: 24px;
    padding: 1.5rem;
    text-align: center;
    border: 2px dashed #AAC7DF;
    color: #2C5A7A;
    transition: all 0.2s ease;
}
.img-placeholder:hover {
    background: #F0F6FC;
    border-color: #4FB3D9;
    transform: scale(1.01);
}

/* Sidebar buttons */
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

/* Styled dataframe */
.dataframe-container {
    background: #FCFDFF;
    border-radius: 16px;
    padding: 0.5rem;
    border: 1px solid #EAF0F6;
}
</style>
""", unsafe_allow_html=True)

# ---------- SESSION STATE DEFAULTS ----------
defaults = {
    "channel_id": "3326582",
    "api_key": "I861TJ0UM45J7L33",
    "auto_refresh": True,
    "refresh_interval": 30,
    "last_fetch": "Never",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------- SIDEBAR (same navigation) ----------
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
        ("🏠", "Home", "app.py"),
        ("📊", "Live Dashboard", "pages/1_Live_Dashboard.py"),
        ("📈", "Trends & History", "pages/2_Trends_History.py"),
        ("🤖", "ML Prediction Detail", "pages/3_ML_Prediction_Detail.py"),
        ("📡", "Sensor Status", "pages/4_Sensor_Status.py"),
        ("🧪", "Manual Test", "pages/5_Manual_Test.py"),
        ("🔬", "Visual Analysis", "pages/6_Visual_Analysis.py"),
    ]
    for icon, label, page_path in nav_items:
        if st.button(f"{icon}  {label}", key=f"nav_{label}", use_container_width=True):
            st.switch_page(page_path)

    st.divider()
    st.markdown("#### ⚙️ Configuration")
    st.session_state.channel_id = st.text_input(
        "📡 ThingSpeak Channel ID",
        value=st.session_state.channel_id,
        key="sb_ch"
    )
    st.session_state.api_key = st.text_input(
        "🔑 Read API Key",
        value=st.session_state.api_key,
        type="password",
        key="sb_key"
    )
    st.session_state.auto_refresh = st.toggle(
        "🔄 Auto Refresh", value=st.session_state.auto_refresh
    )
    st.session_state.refresh_interval = st.select_slider(
        "⏱️ Interval (s)", options=[15, 20, 30, 60], value=st.session_state.refresh_interval
    )
    if st.session_state.channel_id and st.session_state.api_key:
        st.success("🟢 ThingSpeak configured")
    else:
        st.error("🔴 ThingSpeak not configured")
    st.caption(f"Last fetch: {st.session_state.last_fetch}")

# ---------- MAIN CONTENT ----------
st.markdown("""
<div style="display: flex; align-items: center; gap: 12px; margin-bottom: 0.5rem;">
    <h1 style="margin: 0;">🤖 ML Prediction Details</h1>
</div>
<p style="color: #4B6F8C; margin-bottom: 1.5rem;">Machine learning models — safety classification, anomaly detection, pollution analysis, source identification</p>
""", unsafe_allow_html=True)

# Top image placeholder
col_img_top, _ = st.columns([1, 2])
with col_img_top:
    st.markdown("""
    <div class="img-placeholder">
        🖼️ <strong>ML workflow graphic</strong><br>
        <small>Replace with your image (e.g., model architecture)</small>
    </div>
    """, unsafe_allow_html=True)
st.divider()

# ThingSpeak check
channel_id = st.session_state.get("channel_id")
api_key = st.session_state.get("api_key")

if not channel_id or not api_key:
    st.warning("⚠️ Enter your ThingSpeak Channel ID and API Key in the sidebar.")
    st.stop()

# Fetch data and predictions
with st.spinner("Fetching live data and running ML models..."):
    data = fetch_latest(channel_id, api_key)
    prediction = get_predictions(data)
    st.session_state.last_fetch = time.strftime("%Y-%m-%d %H:%M:%S")

# ---------- SAFETY PROBABILITY (gradient cards + chart) ----------
st.markdown('<div class="section-header"><h3>📊 Safety Probability</h3></div>', unsafe_allow_html=True)

safe_prob = prediction.get("safe_prob", "0%")
unsafe_prob = prediction.get("unsafe_prob", "0%")

def pct(s):
    try:
        return float(str(s).replace("%", ""))
    except Exception:
        return 0.0

safe_val = pct(safe_prob)
unsafe_val = pct(unsafe_prob)

col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{safe_val:.1f}%</div>
        <div class="metric-label">Safe Probability</div>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{unsafe_val:.1f}%</div>
        <div class="metric-label">Unsafe Probability</div>
    </div>
    """, unsafe_allow_html=True)
with col3:
    # Chart placeholder for bar chart (still use st.bar_chart but inside container)
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    prob_df = pd.DataFrame({
        "Category": ["Safe", "Unsafe"],
        "Probability": [safe_val, unsafe_val],
    })
    st.bar_chart(prob_df.set_index("Category"), height=180, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# ---------- WHO PARAMETER FLAGS (card style) ----------
st.markdown('<div class="section-header"><h3>🧪 WHO Safety Checks</h3></div>', unsafe_allow_html=True)

reasons = prediction.get("reasons", [])

flags = [
    ("pH", not any("pH" in r or "ph" in r.lower() for r in reasons)),
    ("Turbidity", not any("turbidity" in r.lower() for r in reasons)),
    ("TDS / Solids", not any("solids" in r.lower() or "tds" in r.lower() for r in reasons)),
    ("Chloramines", not any("chloramine" in r.lower() for r in reasons)),
    ("Sulfate", not any("sulfate" in r.lower() for r in reasons)),
    ("Organic Carbon", not any("organic" in r.lower() for r in reasons)),
    ("Trihalomethanes", not any("trihalomethane" in r.lower() for r in reasons)),
]

# Display as two columns of cards
flag_cols = st.columns(2)
for idx, (param, passed) in enumerate(flags):
    col = flag_cols[idx % 2]
    status_class = "flag-pass" if passed else "flag-fail"
    status_icon = "✅" if passed else "❌"
    status_text = "Pass" if passed else "Fail"
    with col:
        st.markdown(f"""
        <div class="flag-card {status_class}">
            <div style="display: flex; justify-content: space-between;">
                <strong>{param}</strong>
                <span>{status_icon} {status_text}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# Image placeholder for WHO checks
st.markdown("""
<div class="img-placeholder" style="margin-top: 0.5rem;">
    🖼️ <strong>WHO parameter infographic</strong><br>
    <small>Replace with your image (e.g., safety threshold chart)</small>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------- FULL WHO WQI BREAKDOWN ----------
st.markdown('<div class="section-header"><h3>💧 WHO Water Quality Index (7-Param)</h3></div>', unsafe_allow_html=True)

wqi_score = prediction.get("wqi_score", 0)
wqi_category = prediction.get("wqi_category", "Unknown")
wqi_breakdown = prediction.get("wqi_breakdown", {})

col_wqi1, col_wqi2, col_wqi3 = st.columns([1, 1, 1])
with col_wqi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{wqi_score:.2f}</div>
        <div class="metric-label">WQI Score</div>
    </div>
    """, unsafe_allow_html=True)
with col_wqi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{wqi_category}</div>
        <div class="metric-label">Category</div>
    </div>
    """, unsafe_allow_html=True)
with col_wqi3:
    # Breakdown chart
    if wqi_breakdown:
        breakdown_df = pd.DataFrame(
            list(wqi_breakdown.items()),
            columns=["Parameter", "Sub-index (qi)"]
        )
        st.bar_chart(breakdown_df.set_index("Parameter"), height=160, use_container_width=True)
    else:
        st.info("No breakdown data available.")

st.divider()

# ---------- POLLUTION ANALYSIS & TREATMENT PLAN ----------
st.markdown('<div class="section-header"><h3>⚗️ Pollution Analysis & Treatment Plan</h3></div>', unsafe_allow_html=True)

severity = prediction.get("severity", "Unknown")
poll_conf = prediction.get("poll_confidence", 0)
causes = prediction.get("causes", [])
solutions = prediction.get("solutions", [])

sev_icon = {
    "Safe": "🟢", "Low Pollution": "🟡",
    "Moderate Pollution": "🟠", "High Pollution": "🔴", "Severe Pollution": "🔴"
}.get(severity, "⚪")

col_poll1, col_poll2 = st.columns(2)
with col_poll1:
    st.markdown(f"""
    <div class="pollution-card">
        <div class="pollution-severity">{sev_icon} Severity: {severity}</div>
        <div>Confidence: {poll_conf:.0f}%</div>
    </div>
    """, unsafe_allow_html=True)
with col_poll2:
    st.markdown(f"""
    <div class="pollution-card">
        <div class="pollution-severity">🔍 Identified Causes</div>
        {"<br>".join([f"• {c}" for c in causes]) if causes else "No significant causes identified."}
    </div>
    """, unsafe_allow_html=True)

st.markdown(f"""
<div class="pollution-card">
    <div class="pollution-severity">🧴 Recommended Treatment</div>
    {"<br>".join([f"• {s}" for s in solutions]) if solutions else "No treatment required."}
</div>
""", unsafe_allow_html=True)

# Image placeholder for pollution
st.markdown("""
<div class="img-placeholder" style="margin-top: 0.5rem;">
    🖼️ <strong>Pollution source graphic</strong><br>
    <small>Replace with your image (e.g., contamination pathway)</small>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------- GEO SOURCE BREAKDOWN ----------
st.markdown('<div class="section-header"><h3>🌍 Source Probability Breakdown</h3></div>', unsafe_allow_html=True)

all_scores = prediction.get("all_scores", [])

if all_scores:
    def pct_score(s):
        try:
            return float(str(s).replace("%", ""))
        except Exception:
            return 0.0

    source_df = pd.DataFrame(all_scores, columns=["Source", "Score%"])
    source_df["Score"] = source_df["Score%"].apply(pct_score)
    st.bar_chart(source_df.set_index("Source")["Score"], height=250, use_container_width=True)
else:
    st.info("No source data available.")

evidence = prediction.get("evidence", [])
if evidence:
    with st.expander("🔍 Evidence for detected source", expanded=False):
        for e in evidence:
            st.write(f"• {e}")

st.divider()

# ---------- MODEL INPUT (transparency) ----------
with st.expander("📥 Model input values (debug)", expanded=False):
    st.json(prediction.get("input", {}))
    st.caption("Values marked with * use dataset-median defaults (no live sensor)")

# Auto-refresh (if enabled)
if st.session_state.get("auto_refresh"):
    time.sleep(st.session_state.get("refresh_interval", 30))
    st.rerun()