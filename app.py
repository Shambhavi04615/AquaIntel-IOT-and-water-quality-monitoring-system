# app.py

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="AquaIntel- Smart Water Monitoring",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- CSS ----------
st.markdown(
    """
    <style>
    /* ── Hide the ugly auto-generated Streamlit page links at top of sidebar ── */
    [data-testid="stSidebarNav"] {
        display: none !important;
    }

    /* White background everywhere */
    .stApp, .stApp > header, .stApp > div, .block-container {
        background-color: #FFFFFF !important;
    }
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E9EEF2;
    }
    html, body, [class*="css"] { color: #1A2C3E; }
    h1, h2, h3, h4 { color: #0D3B66 !important; font-weight: 600; }

    /* Metric cards */
    .custom-metric {
        background: #F8FBFE;
        border-radius: 20px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #EFF3F8;
        box-shadow: 0 2px 6px rgba(0,0,0,0.02);
    }
    .stat-number { font-size: 2.5rem; font-weight: 800; color: #0D3B66; line-height: 1.2; }
    .stat-label  { font-size: 0.85rem; color: #4B6F8C; }

    /* Problem cards */
    .problem-card {
        background: #0A1F33; border-radius: 20px;
        padding: 1.5rem; color: white; height: 100%;
    }
    .problem-card h4 { color: #4FB3D9 !important; margin-bottom: 0.5rem; }
    .problem-card p  { font-size: 0.85rem; opacity: 0.85; }

    /* Process flow cards */
    .flow-card {
        background: #FCFDFF; border: 1px solid #E6EDF4;
        border-radius: 20px; padding: 1rem; text-align: center;
    }
    .flow-icon { font-size: 2rem; color: #4FB3D9; margin-bottom: 0.5rem; }

    /* Nice sidebar nav buttons */
    div[data-testid="stSidebar"] .stButton > button {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 16px;
        margin: 3px 0;
        border-radius: 12px;
        font-weight: 500;
        font-size: 0.9rem;
        background-color: #F7FAFC;
        color: #2C3E50;
        border: 1px solid #E9EEF2;
        width: 100%;
        text-align: left;
        transition: all 0.18s ease;
    }
    div[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #E8F4FB;
        border-color: #4FB3D9;
        color: #0D3B66;
        transform: translateX(3px);
    }

    /* Placeholder image */
    .img-placeholder {
        background: #F3F9FF; border-radius: 24px; padding: 2rem;
        text-align: center; border: 1px dashed #AAC7DF; color: #2C5A7A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- SESSION STATE DEFAULTS ----------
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

# ---------- SIDEBAR ----------
with st.sidebar:
    # Logo
    st.markdown(
        """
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
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Navigation")

    # Nice buttons wired to st.switch_page for real routing
    nav_items = [
        ("🏠", "Home",                 None),
        ("📊", "Live Dashboard",       "pages/1_Live_Dashboard.py"),
        ("📈", "Trends & History",     "pages/2_Trends_History.py"),
        ("🤖", "ML Prediction Detail", "pages/3_ML_Prediction_Detail.py"),
        ("📡", "Sensor Status",        "pages/4_Sensor_Status.py"),
        ("🧪", "Manual Test",          "pages/5_Manual_Test.py"),
        ("🔬", "Visual Analysis",      "pages/6_Visual_Analysis.py"),
    ]

    for icon, label, page_path in nav_items:
        if st.button(f"{icon}  {label}", key=f"nav_{label}", use_container_width=True):
            if page_path is None:
                st.rerun()
            else:
                st.switch_page(page_path)

    st.divider()

    # ThingSpeak config
    st.markdown("#### ⚙️ Configuration")
    st.session_state.channel_id = st.text_input(
        "📡 ThingSpeak Channel ID",
        value=st.session_state.channel_id,
        key="sidebar_channel",
    )
    st.session_state.api_key = st.text_input(
        "🔑 Read API Key",
        value=st.session_state.api_key,
        type="password",
        key="sidebar_apikey",
    )
    st.session_state.auto_refresh = st.toggle(
        "🔄 Auto Refresh", value=st.session_state.auto_refresh
    )
    st.session_state.refresh_interval = st.select_slider(
        "⏱️ Interval (seconds)",
        options=[15, 20, 30, 60],
        value=st.session_state.refresh_interval,
    )
    if st.session_state.channel_id and st.session_state.api_key:
        st.success("🟢 ThingSpeak configured")
    else:
        st.error("🔴 ThingSpeak not configured")
    st.caption(f"Last fetch: {st.session_state.last_fetch}")


# ══════════════════════════════════════════════
# HOME PAGE CONTENT
# ══════════════════════════════════════════════

# ── Hero ──────────────────────────────────────
col1, col2 = st.columns([1.2, 1])
with col1:
    st.markdown(
        "<h1 style='font-size:2.8rem;'>Real-Time Water Quality Monitoring with IoT and Machine Learning</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size:1rem;color:#2C5A7A;'>Monitor pH, turbidity, TDS and predict water quality risks using intelligent sensor‑based monitoring.</p>",
        unsafe_allow_html=True,
    )
    ca, cb = st.columns(2)
    with ca:
        if st.button("🚀 Start Monitoring", use_container_width=True):
            st.switch_page("pages/1_Live_Dashboard.py")
    with cb:
        if st.button("📈 View Predictions", use_container_width=True):
            st.switch_page("pages/3_ML_Prediction_Detail.py")

    st.markdown(
        """
        <div style="display:flex;gap:1.5rem;flex-wrap:wrap;margin-top:1.5rem;">
            <div class="custom-metric" style="padding:0.5rem 1rem;">
                <span class="stat-number">83%</span><br>
                <span class="stat-label">Prediction Accuracy</span>
            </div>
            <div class="custom-metric" style="padding:0.5rem 1rem;">
                <span class="stat-number">24/7</span><br>
                <span class="stat-label">Live Monitoring</span>
            </div>
            <div class="custom-metric" style="padding:0.5rem 1rem;">
                <span class="stat-number">40%</span><br>
                <span class="stat-label">Faster Detection</span>
            </div>
            <div class="custom-metric" style="padding:0.5rem 1rem;">
                <span class="stat-number">6</span><br>
                <span class="stat-label">Parameters Tracked</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="img-placeholder">
            <div style="font-size:3rem;">📊🔗💧</div>
            <strong>Smart water monitoring dashboard</strong><br>
            Sensor nodes · Graph widgets · IoT visualization
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ── Why This Matters ──────────────────────────
st.markdown("<h2>Why Smart Water Monitoring is Essential</h2>", unsafe_allow_html=True)
st.markdown(
    "<p style='color:#4B6F8C;'>Traditional water testing is slow, manual and reactive. "
    "This platform enables proactive monitoring.</p>",
    unsafe_allow_html=True,
)
c1, c2, c3, c4 = st.columns(4)
stats = [
    ("70%", "of contamination issues detected too late"),
    ("60%", "reduction in response delay with IoT"),
    ("3×",  "ML models: safety, anomaly, pollution"),
    ("24h", "continuous monitoring & alert history"),
]
for col, (num, lbl) in zip([c1, c2, c3, c4], stats):
    col.markdown(
        f"<div class='custom-metric'><span class='stat-number'>{num}</span><br>"
        f"<span class='stat-label'>{lbl}</span></div>",
        unsafe_allow_html=True,
    )

st.divider()

# ── How the system works ──────────────────────
st.markdown("<h2>How the system works</h2>", unsafe_allow_html=True)
flow_items = [
    ("📡", "Sensor Data Collection"),
    ("📊", "Live Monitoring"),
    ("📈", "Historical Trend Analysis"),
    ("🧠", "ML-Based Prediction"),
    ("🧪", "Manual Test Validation"),
    ("🔬", "Visual Analysis"),
]
cols = st.columns(len(flow_items))
for col, (icon, label) in zip(cols, flow_items):
    col.markdown(
        f'<div class="flow-card"><div class="flow-icon">{icon}</div>'
        f'<div style="font-weight:500;">{label}</div></div>',
        unsafe_allow_html=True,
    )

st.divider()

# ── Problem Statement ─────────────────────────
st.markdown(
    "<h2>Without Continuous Monitoring, Water Quality Risks Go Unnoticed</h2>",
    unsafe_allow_html=True,
)
problems = [
    ("⚠️ Delayed contamination detection",
     "By the time manual tests flag an issue, exposure may have already occurred across the supply chain."),
    ("📋 Manual testing gaps",
     "Periodic testing misses transient contamination events that appear and resolve within hours."),
    ("🌡️ Unpredictable quality changes",
     "Temperature, turbidity and pH shift rapidly — continuous tracking is the only reliable approach."),
    ("📡 No real-time decision support",
     "Without live data, responders cannot make informed decisions at the moment they are needed most."),
]
prob_cols = st.columns(4)
for col, (title, desc) in zip(prob_cols, problems):
    col.markdown(
        f'<div class="problem-card"><h4>{title}</h4><p>{desc}</p></div>',
        unsafe_allow_html=True,
    )

st.divider()

# ── Dashboard Preview ─────────────────────────
st.markdown("<h2>One Dashboard for Every Water Quality Stakeholder</h2>", unsafe_allow_html=True)
dl, dr = st.columns([2, 1])
with dl:
    st.markdown(
        """
        <div class="img-placeholder" style="text-align:left;">
            <strong>📈 Analytics Dashboard Wireframe</strong><br>
            • Line graph: turbidity trend<br>
            • pH gauge (safe band 6.5–8.5)<br>
            • TDS &amp; turbidity indicators<br>
            • Sensor status widgets<br>
            <div style="background:#E2ECF3;height:80px;border-radius:12px;margin-top:12px;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with dr:
    st.markdown(
        """
        <div style="background:#F9FCFE;border-radius:24px;padding:1.5rem;border:1px solid #EAF0F6;">
            <h3 style="color:#0D3B66;">Operators · Labs · Administrators</h3>
            <p>Real‑time WQI score, anomaly detection, ML safety verdict, sensor health,
            alert history — unified view for proactive decisions.</p>
            <p>✅ 24/7 uptime &nbsp;|&nbsp; 🔔 smart alerts</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.caption("AquaGuard — IoT + ML platform for real‑time water intelligence")