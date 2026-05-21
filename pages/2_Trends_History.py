# pages/2_Trends_History.py

import streamlit as st
import pandas as pd
from utils.thingspeak import fetch_history
from utils.alert_engine import load_alerts
import time

st.set_page_config(
    page_title="Trends & History · AquaIntel",
    page_icon="📈",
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

/* Gradient statistic cards */
.stat-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #F4FAFF 100%);
    border: 1px solid #DCE8F2;
    border-radius: 28px;
    padding: 1.5rem 1rem;
    text-align: center;
    transition: all 0.3s cubic-bezier(0.2, 0.9, 0.4, 1.1);
    box-shadow: 0 8px 20px rgba(13,59,102,0.06);
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #0D3B66, #4FB3D9, #2E8B57);
    border-radius: 28px 28px 0 0;
}
.stat-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 20px 30px rgba(13,59,102,0.12);
}
.stat-icon {
    font-size: 2rem;
    margin-bottom: 0.5rem;
}
.stat-number {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #0D3B66, #1a5a9a);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    line-height: 1.2;
}
.stat-unit {
    font-size: 1rem;
    font-weight: 500;
    color: #4FB3D9;
}
.stat-label {
    font-size: 0.75rem;
    color: #5D7F9E;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 0.5rem;
}
.stat-minmax {
    display: flex;
    justify-content: center;
    gap: 1rem;
    margin-top: 0.75rem;
    font-size: 0.7rem;
    color: #7A9BB5;
    border-top: 1px solid #E2ECF3;
    padding-top: 0.6rem;
}
.stat-minmax span {
    font-weight: 600;
    color: #0D3B66;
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

/* Chart container styling */
.chart-container {
    background: #FCFDFF;
    border-radius: 24px;
    padding: 1rem;
    border: 1px solid #EAF0F6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.02);
    margin-bottom: 1rem;
    transition: box-shadow 0.2s;
}
.chart-container:hover {
    box-shadow: 0 4px 12px rgba(13,59,102,0.08);
}
.chart-title {
    font-weight: 600;
    color: #0D3B66;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Image placeholder with subtle animation */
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

/* Alert cards */
.alert-card {
    background: #F8FBFF;
    border-radius: 16px;
    padding: 1rem;
    margin: 0.5rem 0;
    border-left: 4px solid;
    transition: all 0.2s;
}
.alert-card:hover {
    transform: translateX(4px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}
.alert-high { border-left-color: #E74C3C; background: #FFF8F8; }
.alert-medium { border-left-color: #F39C12; background: #FFFCF5; }
.alert-low { border-left-color: #3498DB; background: #F5F9FF; }

/* Sidebar buttons (consistent with main app) */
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
    <h1 style="margin: 0;">📈 Trends & History</h1>
</div>
<p style="color: #4B6F8C; margin-bottom: 1.5rem;">Historical sensor data, statistical insights, and alert timeline</p>
""", unsafe_allow_html=True)

# Top image placeholder
col_img_top, _ = st.columns([1, 2])
with col_img_top:
    st.markdown("""
    <div class="img-placeholder">
        🖼️ <strong>Trends overview graphic</strong><br>
        <small>Replace with your image (e.g., time series illustration)</small>
    </div>
    """, unsafe_allow_html=True)
st.divider()

# ThingSpeak check
channel_id = st.session_state.get("channel_id")
api_key = st.session_state.get("api_key")

if not channel_id or not api_key:
    st.warning("⚠️ Enter your ThingSpeak Channel ID and API Key in the sidebar.")
    st.stop()

# Time range selector
time_range = st.selectbox(
    "📅 Select time range",
    ["Last 20 readings", "Last 50 readings", "Last 100 readings"],
    index=0,
    help="Choose how many historical data points to load"
)
results_map = {
    "Last 20 readings": 20,
    "Last 50 readings": 50,
    "Last 100 readings": 100,
}
results = results_map[time_range]

# Fetch data
with st.spinner("Fetching historical data..."):
    history = fetch_history(channel_id, api_key, results)
    st.session_state.last_fetch = time.strftime("%Y-%m-%d %H:%M:%S")

if not history:
    st.error("No historical data available. Check your ThingSpeak connection and channel ID.")
    st.stop()

df = pd.DataFrame(history)
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time")

# ---------- STATISTICS CARDS WITH GRADIENTS & ICONS ----------
st.markdown('<div class="section-header"><h3>📊 Key Statistics</h3></div>', unsafe_allow_html=True)

# Define stats with icons, labels, units
stats_config = [
    {"key": "turbidity", "icon": "💧", "label": "TURBIDITY", "unit": "NTU", "decimals": 2},
    {"key": "ph", "icon": "⚗️", "label": "pH LEVEL", "unit": "", "decimals": 2},
    {"key": "tds", "icon": "🧂", "label": "TDS", "unit": "ppm", "decimals": 0},
    {"key": "temperature", "icon": "🌡️", "label": "TEMPERATURE", "unit": "°C", "decimals": 1},
]

cols = st.columns(4)
for idx, config in enumerate(stats_config):
    key = config["key"]
    icon = config["icon"]
    label = config["label"]
    unit = config["unit"]
    decimals = config["decimals"]
    
    min_val = df[key].min()
    max_val = df[key].max()
    avg_val = df[key].mean()
    
    with cols[idx]:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-icon">{icon}</div>
            <div class="stat-number">{avg_val:.{decimals}f} <span class="stat-unit">{unit}</span></div>
            <div class="stat-label">{label}</div>
            <div class="stat-minmax">
                <span>▼ Min: {min_val:.{decimals}f} {unit}</span>
                <span>▲ Max: {max_val:.{decimals}f} {unit}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# ---------- SENSOR TREND CHARTS (with tabs) ----------
st.markdown('<div class="section-header"><h3>📈 Sensor Trends Over Time</h3></div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["💧 Turbidity", "⚗️ pH Level", "🧂 TDS", "🌡️ Temperature"])

with tab1:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📉 Turbidity (NTU) — safe limit: 5 NTU</div>', unsafe_allow_html=True)
    st.line_chart(df.set_index("time")["turbidity"], height=300, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="img-placeholder" style="margin-top: 0.5rem;">
        🖼️ <strong>Turbidity trend graphic</strong><br>
        <small>Replace with your image (e.g., annotated trend)</small>
    </div>
    """, unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🧪 pH Value — safe range: 6.5 – 8.5</div>', unsafe_allow_html=True)
    st.line_chart(df.set_index("time")["ph"], height=300, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="img-placeholder" style="margin-top: 0.5rem;">
        🖼️ <strong>pH trend graphic</strong><br>
        <small>Replace with your image</small>
    </div>
    """, unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">💎 Total Dissolved Solids (ppm) — safe limit: 500 ppm</div>', unsafe_allow_html=True)
    st.line_chart(df.set_index("time")["tds"], height=300, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="img-placeholder" style="margin-top: 0.5rem;">
        🖼️ <strong>TDS trend graphic</strong><br>
        <small>Replace with your image</small>
    </div>
    """, unsafe_allow_html=True)

with tab4:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🌡️ Temperature (°C) — safe limit: 35 °C</div>', unsafe_allow_html=True)
    st.line_chart(df.set_index("time")["temperature"], height=300, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="img-placeholder" style="margin-top: 0.5rem;">
        🖼️ <strong>Temperature trend graphic</strong><br>
        <small>Replace with your image</small>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ---------- ALERT HISTORY (enhanced) ----------
st.markdown('<div class="section-header"><h3>🚨 Alert History</h3></div>', unsafe_allow_html=True)

alerts = load_alerts()

if alerts:
    alert_df = pd.DataFrame(alerts)
    alert_df = alert_df.sort_values("timestamp", ascending=False)

    severity_filter = st.multiselect(
        "Filter by severity",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key="alert_filter"
    )
    filtered = alert_df[alert_df["severity"].isin(severity_filter)]

    if len(filtered) == 0:
        st.info("No alerts match the selected severity.")
    else:
        for _, alert in filtered.iterrows():
            sev = alert["severity"]
            icon = {"High": "🔴", "Medium": "🟡", "Low": "🔵"}.get(sev, "⚪")
            css_class = f"alert-{sev.lower()}"
            st.markdown(f"""
            <div class="alert-card {css_class}">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 1.2rem;">{icon}</span>
                    <strong style="color:#0D3B66;">{alert['severity']} severity</strong>
                    <span style="color:#7A9BB5; margin-left: auto;">{alert['timestamp']}</span>
                </div>
                <div style="margin-top: 8px;">
                    <strong>{alert['type']}</strong> — {alert['parameter']}: {alert['value']}<br>
                    <span style="font-size: 0.85rem;">{alert['message']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.caption(f"Showing {len(filtered)} of {len(alerts)} total alerts")
else:
    st.success("✅ No alerts recorded. All clear!")

st.divider()

# Bottom placeholder image
st.markdown("""
<div class="img-placeholder" style="margin-top: 1rem;">
    🖼️ <strong>Additional insights graphic</strong><br>
    <small>Replace with your image (e.g., alert timeline infographic)</small>
</div>
""", unsafe_allow_html=True)

# Auto-refresh (if enabled)
if st.session_state.get("auto_refresh"):
    time.sleep(st.session_state.get("refresh_interval", 30))
    st.rerun()