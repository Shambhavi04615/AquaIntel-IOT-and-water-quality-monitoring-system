# pages/4_Sensor_Status.py

import streamlit as st
import pandas as pd
from utils.thingspeak import DEFAULT_VALUES, fetch_latest,fetch_history, DEFAULT_VALUES
from utils.ml_predict import get_predictions
from utils.wqi_calculator import calculate_wqi
from utils.alert_engine import run_alert_checks
from utils.drift_detector import run_cusum
import time

st.set_page_config(
    page_title="Sensor Status · AquaIntel",
    page_icon="📡",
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

/* Sensor card styling */
.sensor-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #F4FAFF 100%);
    border: 1px solid #DCE8F2;
    border-radius: 24px;
    padding: 1.2rem;
    margin: 0.5rem 0;
    transition: all 0.25s ease;
    box-shadow: 0 4px 12px rgba(13,59,102,0.04);
    position: relative;
    overflow: hidden;
}
.sensor-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #0D3B66, #4FB3D9, #2E8B57);
}
.sensor-card:hover {
    transform: translateX(5px);
    box-shadow: 0 12px 20px rgba(13,59,102,0.1);
}
.sensor-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.8rem;
}
.sensor-icon {
    font-size: 1.8rem;
}
.sensor-name {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0D3B66;
}
.sensor-status {
    margin-left: auto;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 4px 10px;
    border-radius: 20px;
}
.status-live {
    background: #E8FFF2;
    color: #1E8449;
}
.status-default {
    background: #FFF3E0;
    color: #E67E22;
}
.sensor-value {
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #0D3B66, #1a5a9a);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    margin: 0.5rem 0;
}
.sensor-meta {
    font-size: 0.7rem;
    color: #7A9BB5;
    display: flex;
    gap: 1rem;
    margin-top: 0.5rem;
}

/* Connection banner */
.conn-banner {
    border-radius: 16px;
    padding: 1rem;
    margin: 1rem 0;
    display: flex;
    align-items: center;
    gap: 12px;
    animation: fadeIn 0.5s ease-out;
}
.conn-success { background: #E8FFF2; border-left: 4px solid #2ECC71; }
.conn-warning { background: #FFF8E8; border-left: 4px solid #F39C12; }
.conn-error   { background: #FFF0F0; border-left: 4px solid #E74C3C; }
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(-10px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Section headers */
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

/* Coverage card */
.coverage-card {
    background: linear-gradient(135deg, #F8FBFF, #EDF4FF);
    border-radius: 20px;
    padding: 1.5rem;
    text-align: center;
    border: 1px solid #D6E8FA;
}
.coverage-number {
    font-size: 2.5rem;
    font-weight: 800;
    color: #0D3B66;
}
.coverage-label {
    font-size: 0.8rem;
    color: #4B6F8C;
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
    <h1 style="margin: 0;">📡 Sensor Status</h1>
</div>
<p style="color: #4B6F8C; margin-bottom: 1.5rem;">Real-time sensor connectivity and data source overview</p>
""", unsafe_allow_html=True)

# Top image placeholder
col_img_top, _ = st.columns([1, 2])
with col_img_top:
    st.markdown("""
    <div class="img-placeholder">
        🖼️ <strong>Sensor network graphic</strong><br>
        <small>Replace with your image (e.g., IoT sensor diagram)</small>
    </div>
    """, unsafe_allow_html=True)
st.divider()

# ThingSpeak check
channel_id = st.session_state.get("channel_id")
api_key = st.session_state.get("api_key")

if not channel_id or not api_key:
    st.warning("⚠️ Enter your ThingSpeak Channel ID and API Key in the sidebar.")
    st.stop()

# Fetch data
with st.spinner("Checking sensor connectivity..."):
    data = fetch_latest(channel_id, api_key)
    st.session_state.last_fetch = time.strftime("%Y-%m-%d %H:%M:%S")

source = data.get("source", "thingspeak")

# Connection banner
if source == "thingspeak":
    st.markdown("""
    <div class="conn-banner conn-success">
        🟢 <strong>ThingSpeak connected</strong> — live data streaming
    </div>
    """, unsafe_allow_html=True)
elif source == "cache":
    st.markdown("""
    <div class="conn-banner conn-warning">
        🟡 <strong>Using cached data</strong> — ThingSpeak unreachable
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="conn-banner conn-error">
        🔴 <strong>Using default values</strong> — no connection, no cache
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ---------- SENSOR CARDS (grid layout) ----------
st.markdown('<div class="section-header"><h3>🔌 Sensor Connectivity</h3></div>', unsafe_allow_html=True)

# Only turbidity is confirmed live via IoT
LIVE = {"turbidity"}

SENSORS = {
    "turbidity":   ("💧", "Turbidity",   "NTU",  5.0),
    "ph":          ("⚗️", "pH",          "",     None),
    "tds":         ("🧂", "TDS",         "ppm",  500.0),
    "temperature": ("🌡️", "Temperature", "°C",   35.0),
}

active = 0

# Create 2x2 grid of sensor cards
cols = st.columns(2)
sensor_items = list(SENSORS.items())
for idx, (key, (icon, label, unit, limit)) in enumerate(sensor_items):
    col = cols[idx % 2]
    value = data.get(key, DEFAULT_VALUES.get(key, 0))
    is_live = key in LIVE
    if is_live:
        active += 1
        status_text = "🟢 LIVE"
        status_class = "status-live"
    else:
        status_text = "⚪ Default"
        status_class = "status-default"
    
    display_value = f"{value:.2f} {unit}".strip()
    if not is_live:
        display_value += " *"
    
    # Determine limit status
    if limit and is_live:
        limit_status = "⚠️ Over limit" if value > limit else "✅ Within limit"
        limit_color = "#E74C3C" if value > limit else "#2ECC71"
    else:
        limit_status = "No sensor" if not is_live else "—"
        limit_color = "#7A9BB5"
    
    with col:
        st.markdown(f"""
        <div class="sensor-card">
            <div class="sensor-header">
                <div class="sensor-icon">{icon}</div>
                <div class="sensor-name">{label}</div>
                <div class="sensor-status {status_class}">{status_text}</div>
            </div>
            <div class="sensor-value">{display_value}</div>
            <div class="sensor-meta">
                <span>📊 {limit_status}</span>
                <span>🔢 Field: {key}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.caption("\\* Default value — no sensor connected for this parameter")

# Image placeholder after sensors
st.markdown("""
<div class="img-placeholder" style="margin-top: 0.5rem;">
    🖼️ <strong>Sensor placement diagram</strong><br>
    <small>Replace with your image (e.g., physical sensor locations)</small>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------- COVERAGE SECTION (with animated progress) ----------
st.markdown('<div class="section-header"><h3>📊 Sensor Coverage</h3></div>', unsafe_allow_html=True)

total = len(SENSORS)
coverage = active / total

col_cov1, col_cov2, col_cov3 = st.columns([1, 2, 1])
with col_cov1:
    st.markdown(f"""
    <div class="coverage-card">
        <div class="coverage-number">{active}/{total}</div>
        <div class="coverage-label">Sensors Live</div>
    </div>
    """, unsafe_allow_html=True)
with col_cov2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.progress(coverage)
    st.caption(f"{coverage*100:.0f}% of expected sensors are transmitting live data")
with col_cov3:
    st.markdown(f"""
    <div class="coverage-card">
        <div class="coverage-number">{total - active}</div>
        <div class="coverage-label">Pending Sensors</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ---------- THINGSPEAK FIELD MAPPING (styled dataframe) ----------
st.markdown('<div class="section-header"><h3>📋 ThingSpeak Field Mapping</h3></div>', unsafe_allow_html=True)

field_map = {
    "field1": ("Turbidity",    "NTU",  "🟢 Connected"),
    "field2": ("pH",           "",     "⚪ Not yet"),
    "field3": ("TDS",          "ppm",  "⚪ Not yet"),
    "field4": ("Temperature",  "°C",   "⚪ Not yet"),
}

map_df_data = [
    {"Field": f, "Parameter": v[0], "Unit": v[1], "Status": v[2]}
    for f, v in field_map.items()
]
df_mapping = pd.DataFrame(map_df_data)

# Custom styled dataframe container
st.markdown('<div class="dataframe-container">', unsafe_allow_html=True)
st.dataframe(df_mapping, use_container_width=True, hide_index=True)
st.markdown('</div>', unsafe_allow_html=True)

st.info(
    "💡 As each new sensor is wired and sending data to ThingSpeak, "
    "update the field mapping in `utils/thingspeak.py` and mark it "
    "LIVE in `utils/ml_predict.py → LIVE_SENSORS`."
)

# Bottom image placeholder
st.markdown("""
<div class="img-placeholder" style="margin-top: 1rem;">
    🖼️ <strong>IoT architecture graphic</strong><br>
    <small>Replace with your image (e.g., data flow diagram)</small>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------- SENSOR DRIFT & CALIBRATION SECTION ----------
st.markdown('<div class="section-header"><h3>🔬 Sensor Drift & Calibration Status</h3></div>', unsafe_allow_html=True)

with st.spinner("Analysing sensor drift over historical data..."):
    history = fetch_history(
        st.session_state.channel_id,
        st.session_state.api_key,
        results=500
    )

sensors_to_check = ["turbidity", "ph", "tds", "temperature"]
drift_cols = st.columns(2)

for idx, sensor in enumerate(sensors_to_check):
    values = [r[sensor] for r in history if r.get(sensor) is not None]
    result = run_cusum(values, sensor)
    col = drift_cols[idx % 2]

    with col:
        if result["status"] == "insufficient_data":
            st.info(f"📊 **{sensor.capitalize()}** — Not enough history yet (need 20+ readings)")
        elif result["drift"]:
            st.warning(
                f"⚠️ **{sensor.capitalize()} may need recalibration**\n\n"
                f"Direction: {result['direction']} drift\n\n"
                f"Since: {result['drift_since']}\n\n"
                f"Baseline: {result['baseline']} | Accumulator: {max(result['S_high'], result['S_low']):.4f} / {result['threshold']:.4f}"
            )
        else:
            st.success(
                f"✅ **{sensor.capitalize()} — Stable**\n\n"
                f"Baseline: {result['baseline']} | No drift detected"
            )

st.caption("Drift detection uses CUSUM statistical analysis on the last 500 ThingSpeak readings.")


# Auto-refresh (if enabled)
if st.session_state.get("auto_refresh"):
    time.sleep(st.session_state.get("refresh_interval", 30))
    st.rerun()

