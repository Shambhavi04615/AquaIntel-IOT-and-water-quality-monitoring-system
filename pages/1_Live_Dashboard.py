# pages/1_Live_Dashboard.py

import streamlit as st
import time
from utils.thingspeak import fetch_latest, fetch_history
from utils.ml_predict import get_predictions
from utils.wqi_calculator import calculate_wqi
from utils.alert_engine import run_alert_checks

st.set_page_config(
    page_title="Live Dashboard · AquaIntel",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS + Theme ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebarNav"] { display: none !important; }

.stApp, .block-container { background-color: #FFFFFF !important; }
[data-testid="stSidebar"] { background-color: #FFFFFF !important; border-right: 1px solid #E9EEF2; }
html, body, [class*="css"] { color: #1A2C3E; }
h1, h2, h3, h4 { color: #0D3B66 !important; font-weight: 600; }

/* ── Sensor Cards ── */
.sensor-card {
    background: linear-gradient(135deg, #F8FBFF 0%, #EDF4FF 100%);
    border: 1px solid #D6E8FA;
    border-radius: 20px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    box-shadow: 0 4px 15px rgba(13,59,102,0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    position: relative;
    overflow: hidden;
}
.sensor-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: linear-gradient(90deg, #0D3B66, #4FB3D9);
    border-radius: 20px 20px 0 0;
}
.sensor-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(13,59,102,0.12);
}
.sensor-icon { font-size: 1.8rem; margin-bottom: 0.4rem; }
.sensor-value { font-size: 2.2rem; font-weight: 800; color: #0D3B66; line-height: 1.1; }
.sensor-unit  { font-size: 0.85rem; color: #4B6F8C; font-weight: 500; }
.sensor-label { font-size: 0.78rem; color: #7A9BB5; margin-top: 0.3rem; text-transform: uppercase; letter-spacing: 0.5px; }
.live-dot {
    display: inline-block; width: 8px; height: 8px;
    background: #2ECC71; border-radius: 50%;
    margin-right: 5px;
    animation: pulse 1.5s infinite;
}
@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(46,204,113,0.5); }
    70%  { box-shadow: 0 0 0 8px rgba(46,204,113,0); }
    100% { box-shadow: 0 0 0 0 rgba(46,204,113,0); }
}

/* ── WQI Card ── */
.wqi-card {
    background: linear-gradient(135deg, #0D3B66 0%, #1a5a9a 100%);
    border-radius: 20px;
    padding: 1.5rem;
    color: white;
    text-align: center;
    box-shadow: 0 6px 20px rgba(13,59,102,0.25);
}
.wqi-score { font-size: 3rem; font-weight: 900; color: #4FB3D9; line-height: 1; }
.wqi-label { font-size: 0.8rem; color: rgba(255,255,255,0.7); text-transform: uppercase; letter-spacing: 1px; margin-top: 0.3rem; }
.wqi-category { font-size: 1.3rem; font-weight: 700; margin-top: 0.5rem; }

/* ── Verdict Cards ── */
.verdict-safe {
    background: linear-gradient(135deg, #F0FFF6, #DCFFE8);
    border: 1px solid #A8E6C1;
    border-left: 5px solid #2ECC71;
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    box-shadow: 0 3px 12px rgba(46,204,113,0.1);
}
.verdict-unsafe {
    background: linear-gradient(135deg, #FFF5F5, #FFE8E8);
    border: 1px solid #F5AAAA;
    border-left: 5px solid #E74C3C;
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    box-shadow: 0 3px 12px rgba(231,76,60,0.1);
}
.verdict-warn {
    background: linear-gradient(135deg, #FFFCF0, #FFF3D0);
    border: 1px solid #F5D87A;
    border-left: 5px solid #F39C12;
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    box-shadow: 0 3px 12px rgba(243,156,18,0.1);
}
.verdict-title { font-size: 1.1rem; font-weight: 700; margin-bottom: 0.3rem; }
.verdict-sub   { font-size: 0.88rem; color: #555; }

/* ── Alert Cards ── */
.alert-high {
    background: #FFF0F0; border-left: 4px solid #E74C3C;
    border-radius: 12px; padding: 0.9rem 1.2rem; margin: 6px 0;
    box-shadow: 0 2px 8px rgba(231,76,60,0.08);
}
.alert-medium {
    background: #FFFBF0; border-left: 4px solid #F39C12;
    border-radius: 12px; padding: 0.9rem 1.2rem; margin: 6px 0;
    box-shadow: 0 2px 8px rgba(243,156,18,0.08);
}
.alert-low {
    background: #F0F8FF; border-left: 4px solid #3498DB;
    border-radius: 12px; padding: 0.9rem 1.2rem; margin: 6px 0;
    box-shadow: 0 2px 8px rgba(52,152,219,0.08);
}
.alert-ok {
    background: #F0FFF6; border-left: 4px solid #2ECC71;
    border-radius: 12px; padding: 0.9rem 1.2rem;
    box-shadow: 0 2px 8px rgba(46,204,113,0.08);
}

/* ── Section Headers ── */
.section-header {
    display: flex; align-items: center; gap: 10px;
    margin: 1.5rem 0 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #EDF2F7;
}
.section-header h3 { margin: 0 !important; font-size: 1.1rem !important; color: #0D3B66 !important; }

/* ── Image placeholder ── */
.img-placeholder {
    background: #F3F9FF; border-radius: 16px; padding: 1.5rem;
    text-align: center; border: 2px dashed #AAC7DF; color: #2C5A7A;
    font-size: 0.9rem;
}

/* ── Source Card ── */
.source-card {
    background: #F8FBFF; border: 1px solid #D6E8FA;
    border-radius: 16px; padding: 1.2rem 1.5rem;
    display: flex; align-items: center; gap: 1rem;
}
.source-icon { font-size: 2.5rem; }
.source-info h4 { margin: 0; color: #0D3B66; font-size: 1rem; }
.source-info p  { margin: 0; color: #4B6F8C; font-size: 0.85rem; }

/* ── Prob pills ── */
.prob-row { display: flex; gap: 12px; margin-top: 0.5rem; }
.prob-pill {
    flex: 1; border-radius: 12px; padding: 0.7rem 1rem; text-align: center;
    font-weight: 700; font-size: 1rem;
}
.prob-safe   { background: #E8FFF2; color: #1E8449; border: 1px solid #A8E6C1; }
.prob-unsafe { background: #FFF0F0; color: #C0392B; border: 1px solid #F5AAAA; }

/* ── Sidebar buttons ── */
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

# ── Session state defaults (so page works even if opened directly) ─────────────
_DEFAULTS = {
    "channel_id": "3326582", "api_key": "I861TJ0UM45J7L33",
    "groq_api_key": "", "auto_refresh": True,
    "refresh_interval": 30, "last_fetch": "Never",
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Sidebar ───────────────────────────────────────────────────────────────────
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
        ("🧪", "Manual Test",          "pages/5_Manual_Test.py"),
        ("🔬", "Visual Analysis",      "pages/6_Visual_Analysis.py"),
    ]
    for icon, label, page_path in nav_items:
        if st.button(f"{icon}  {label}", key=f"nav_{label}", use_container_width=True):
            st.switch_page(page_path)

    st.divider()
    st.markdown("#### ⚙️ Configuration")
    st.session_state.channel_id = st.text_input("📡 ThingSpeak Channel ID", value=st.session_state.channel_id, key="sb_ch")
    st.session_state.api_key    = st.text_input("🔑 Read API Key", value=st.session_state.api_key, type="password", key="sb_key")
    st.session_state.auto_refresh     = st.toggle("🔄 Auto Refresh", value=st.session_state.auto_refresh)
    st.session_state.refresh_interval = st.select_slider("⏱️ Interval (s)", options=[15,20,30,60], value=st.session_state.refresh_interval)
    if st.session_state.channel_id and st.session_state.api_key:
        st.success("🟢 ThingSpeak configured")
    else:
        st.error("🔴 ThingSpeak not configured")
    st.caption(f"Last fetch: {st.session_state.last_fetch}")

# ── Page Header ───────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("""
    <div style="margin-bottom:0.5rem;">
        <h1 style="margin:0;font-size:2rem;">📊 Live Water Monitoring Dashboard</h1>
        <p style="color:#4B6F8C;margin:0.3rem 0 0;">Real-time sensor data · ML predictions · Alert monitoring</p>
    </div>
    """, unsafe_allow_html=True)
with col_h2:
    # ── HERO IMAGE SLOT ── replace src with your actual image URL or st.image() below
    st.markdown("""
    <div class="img-placeholder" style="padding:0.8rem;">
        🖼️ <strong>Dashboard Hero</strong><br>
        <small>Replace with your image</small>
    </div>
    """, unsafe_allow_html=True)
    # TO USE YOUR OWN IMAGE: delete the markdown above and uncomment below:
    # st.image("assets/dashboard_hero.png", use_container_width=True)

st.divider()

# ── Credentials check ─────────────────────────────────────────────────────────
channel_id = st.session_state.get("channel_id")
api_key    = st.session_state.get("api_key")

if not channel_id or not api_key:
    st.warning("⚠️ Enter your ThingSpeak Channel ID and API Key in the sidebar.")
    st.stop()

# ── Fetch data ────────────────────────────────────────────────────────────────
with st.spinner("Fetching sensor data..."):
    data    = fetch_latest(channel_id, api_key)
    history = fetch_history(channel_id, api_key, results=20)

st.session_state.last_fetch = data.get("timestamp", "Unknown")

source_tag = data.get("source", "thingspeak")
if source_tag == "cache":
    st.warning("⚠️ ThingSpeak unreachable — showing cached data.")
elif source_tag == "defaults":
    st.error("❌ No cached data — showing system defaults.")

with st.spinner("Running ML models..."):
    prediction = get_predictions(data)
    wqi_result = calculate_wqi(data)
    alerts     = run_alert_checks(data, history)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — SENSOR READINGS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="section-header">
    <h3>📡 Live Sensor Readings</h3>
    <span style="font-size:0.8rem;color:#7A9BB5;">Real-time from ThingSpeak</span>
</div>
""", unsafe_allow_html=True)

coverage   = prediction.get("sensor_coverage", {})
live_count = sum(1 for v in coverage.values() if v)

sensors = [
    ("💧", "Turbidity",    f"{data['turbidity']:.2f}", "NTU",  "Particle clarity"),
    ("⚗️", "pH Level",     f"{data['ph']:.2f}",        "",     "Acidity / alkalinity"),
    ("🧂", "TDS",          f"{data['tds']:.0f}",       "ppm",  "Dissolved solids"),
    ("🌡️", "Temperature",  f"{data['temperature']:.1f}","°C",  "Water temperature"),
]

c1, c2, c3, c4 = st.columns(4)
for col, (icon, label, value, unit, sublabel) in zip([c1,c2,c3,c4], sensors):
    with col:
        st.markdown(f"""
        <div class="sensor-card">
            <div class="sensor-icon">{icon}</div>
            <div class="sensor-value">{value}</div>
            <div class="sensor-unit">{unit}</div>
            <div class="sensor-label">{label}</div>
            <div style="margin-top:0.5rem;font-size:0.75rem;color:#7A9BB5;">{sublabel}</div>
        </div>
        """, unsafe_allow_html=True)

ts = data.get("timestamp")
col_ts, col_live = st.columns([2,1])
with col_ts:
    if ts:
        st.caption(f"🕐 Last updated: {ts}")
with col_live:
    st.caption(f"<span class='live-dot'></span> {live_count} live sensor(s) · {4-live_count} using defaults", unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — WQI + BANNER IMAGE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="section-header">
    <h3>💧 Water Quality Index</h3>
</div>
""", unsafe_allow_html=True)

wqi_val = wqi_result["wqi"]
wqi_cat = wqi_result["category"]
wqi_colors = {
    "Excellent": "#2ECC71", "Good": "#F39C12",
    "Poor": "#E67E22", "Very Poor": "#E74C3C", "Unfit": "#8E44AD"
}
wqi_color = wqi_colors.get(wqi_cat, "#4FB3D9")

col_wqi, col_prog, col_img = st.columns([1, 2, 1])
with col_wqi:
    st.markdown(f"""
    <div class="wqi-card">
        <div class="wqi-label">WQI Score</div>
        <div class="wqi-score">{wqi_val:.1f}</div>
        <div class="wqi-label">out of 100</div>
        <div class="wqi-category" style="color:{wqi_color};">{wqi_cat}</div>
    </div>
    """, unsafe_allow_html=True)

with col_prog:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"**Quality level: {wqi_cat}**")
    st.progress(min(wqi_val / 100, 1.0))
    st.markdown("""
    <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#7A9BB5;margin-top:4px;">
        <span>0 — Excellent</span><span>50 — Poor</span><span>100 — Unfit</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:#F8FBFF;border-radius:12px;padding:0.8rem 1rem;margin-top:1rem;border:1px solid #D6E8FA;">
        <span style="font-size:0.85rem;color:#4B6F8C;">
        💡 WQI below 25 is considered excellent drinking water quality.
        Current reading is <strong style="color:{wqi_color};">{wqi_val:.1f}</strong> — categorised as <strong>{wqi_cat}</strong>.
        </span>
    </div>
    """, unsafe_allow_html=True)

with col_img:
    # ── WQI IMAGE SLOT ── replace with your image
    st.markdown("""
    <div class="img-placeholder">
        🖼️ <strong>WQI Graphic</strong><br>
        <small>e.g. water quality scale infographic</small><br>
        <small>Replace with your image</small>
    </div>
    """, unsafe_allow_html=True)
    # TO USE YOUR OWN IMAGE: delete the markdown above and uncomment:
    # st.image("assets/wqi_scale.png", use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ML SAFETY VERDICT
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="section-header">
    <h3>🤖 ML Safety Verdict · WQMS Model</h3>
</div>
""", unsafe_allow_html=True)

safe       = prediction.get("safe")
label      = prediction.get("label", "Unknown")
confidence = prediction.get("confidence", "—")

col_verd, col_prob = st.columns([3, 2])
with col_verd:
    if safe is True:
        st.markdown(f"""
        <div class="verdict-safe">
            <div class="verdict-title">✅ {label}</div>
            <div class="verdict-sub">Confidence: <strong>{confidence}</strong> · WQMS classification model</div>
        </div>
        """, unsafe_allow_html=True)
    elif safe is False:
        st.markdown(f"""
        <div class="verdict-unsafe">
            <div class="verdict-title">❌ {label}</div>
            <div class="verdict-sub">Confidence: <strong>{confidence}</strong> · WQMS classification model</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="verdict-warn">
            <div class="verdict-title">⚠️ Prediction Unavailable</div>
            <div class="verdict-sub">Check ThingSpeak connection and sensor data.</div>
        </div>
        """, unsafe_allow_html=True)

    reasons = prediction.get("reasons", [])
    if reasons:
        with st.expander("🔍 Why this verdict?", expanded=not safe):
            for r in reasons:
                st.write(f"• {r}")

with col_prob:
    safe_prob   = prediction.get("safe_prob",   "—")
    unsafe_prob = prediction.get("unsafe_prob", "—")
    st.markdown(f"""
    <div style="background:#F8FBFF;border-radius:16px;padding:1.2rem;border:1px solid #D6E8FA;">
        <div style="font-size:0.8rem;color:#7A9BB5;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:0.8rem;">Probability Breakdown</div>
        <div class="prob-row">
            <div class="prob-pill prob-safe">✅ Safe<br><span style="font-size:0.85rem;">{safe_prob}</span></div>
            <div class="prob-pill prob-unsafe">❌ Unsafe<br><span style="font-size:0.85rem;">{unsafe_prob}</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="section-header">
    <h3>🔍 Anomaly Detection · WQMS Model</h3>
</div>
""", unsafe_allow_html=True)

col_anom, col_anom_img = st.columns([2, 1])
with col_anom:
    is_anomaly    = prediction.get("is_anomaly")
    anomaly_label = prediction.get("anomaly_label", "✅ Normal")
    anomaly_desc  = prediction.get("anomaly_desc", "")
    anomaly_score = prediction.get("anomaly_score", "—")

    if is_anomaly:
        st.markdown(f"""
        <div class="verdict-unsafe">
            <div class="verdict-title">⚠️ {anomaly_label}</div>
            <div class="verdict-sub">{anomaly_desc}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="verdict-safe">
            <div class="verdict-title">✅ {anomaly_label}</div>
            <div class="verdict-sub">{anomaly_desc if anomaly_desc else "All sensor readings are within expected ranges."}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="margin-top:0.8rem;background:#F8FBFF;border-radius:10px;padding:0.7rem 1rem;border:1px solid #D6E8FA;font-size:0.85rem;color:#4B6F8C;">
        🔢 Anomaly score: <strong>{anomaly_score}</strong>
    </div>
    """, unsafe_allow_html=True)

with col_anom_img:
    # ── ANOMALY IMAGE SLOT ──
    st.markdown("""
    <div class="img-placeholder">
        🖼️ <strong>Anomaly Chart</strong><br>
        <small>e.g. normal vs anomaly scatter plot</small><br>
        <small>Replace with your image</small>
    </div>
    """, unsafe_allow_html=True)
    # TO USE YOUR OWN IMAGE: delete the markdown above and uncomment:
    # st.image("assets/anomaly_chart.png", use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — GEO SOURCE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="section-header">
    <h3>🌍 Water Source Identification</h3>
</div>
""", unsafe_allow_html=True)

source_type       = prediction.get("source_type", "Unknown")
source_icon       = prediction.get("source_icon", "🌊")
source_confidence = prediction.get("source_confidence", "—")
action            = prediction.get("action", "")

col_src1, col_src2 = st.columns(2)
with col_src1:
    st.markdown(f"""
    <div class="source-card">
        <div class="source-icon">{source_icon}</div>
        <div class="source-info">
            <h4>{source_type}</h4>
            <p>Identified water source</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
with col_src2:
    st.markdown(f"""
    <div class="source-card">
        <div class="source-icon">📊</div>
        <div class="source-info">
            <h4>{source_confidence}</h4>
            <p>Model confidence level</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

if action:
    st.markdown(f"""
    <div style="margin-top:0.8rem;background:#F0F8FF;border-radius:12px;padding:0.9rem 1.2rem;
                border-left:4px solid #3498DB;font-size:0.9rem;color:#1A5276;">
        ℹ️ {action}
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — ALERTS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="section-header">
    <h3>🚨 Active Alerts</h3>
</div>
""", unsafe_allow_html=True)

if alerts:
    for alert in alerts:
        sev = alert.get("severity", "Low")
        msg = f"{alert.get('message','')} — {alert.get('parameter','')}: {alert.get('value','')}"
        css_class = {"High": "alert-high", "Medium": "alert-medium"}.get(sev, "alert-low")
        icon      = {"High": "🔴", "Medium": "🟡"}.get(sev, "🔵")
        st.markdown(f'<div class="{css_class}">{icon} <strong>{sev} severity</strong> — {msg}</div>', unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="alert-ok">
        ✅ <strong>All Clear</strong> — All parameters are within safe limits. No active alerts.
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Auto-refresh ──────────────────────────────────────────────────────────────
if st.session_state.get("auto_refresh"):
    time.sleep(st.session_state.get("refresh_interval", 30))
    st.rerun()