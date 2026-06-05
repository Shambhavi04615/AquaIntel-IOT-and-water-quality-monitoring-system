# pages/6_Visual_Analysis.py
# Image-based water impurity detection using Groq + LLaMA 4 Scout Vision.
# The Groq API key is read from .env (GROQ_API_KEY) or the sidebar.

import os
import streamlit as st
import base64
import json
import re
import io
from PIL import Image
from dotenv import load_dotenv

# ─────────────────────────────────────────────────────────────────────────────
# Load .env  →  GROQ_API_KEY
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()
_ENV_GROQ_KEY = os.getenv("GROQ_API_KEY", "")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Visual Analysis · AquaGuard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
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

/* ── FIX: give the main block top padding so hero isn't clipped ── */
.block-container {
    padding-top: 2.5rem !important;
    padding-bottom: 2rem !important;
}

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

/* ── Hero banner — margin-top ensures full visibility ── */
.hero-banner {
    background: linear-gradient(135deg, #0D3B66 0%, #1565A0 45%, #0E7490 100%);
    border-radius: 24px;
    padding: 2.5rem 2.5rem 2rem;
    margin-top: 0.5rem;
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

/* ── Upload zone card ── */
.upload-card {
    background: linear-gradient(135deg, #F0F9FF 0%, #F8FBFE 100%);
    border: 2px dashed #4FB3D9;
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin-bottom: 1.5rem;
    transition: all 0.25s ease;
}
.upload-card:hover { border-color: #0D3B66; box-shadow: 0 4px 20px rgba(13,59,102,0.08); }
.upload-icon { font-size: 3rem; margin-bottom: 0.5rem; }
.upload-title { font-size: 1rem; font-weight: 700; color: #0D3B66; margin-bottom: 0.3rem; }
.upload-sub   { font-size: 0.82rem; color: #6B8EA8; }

/* ── Analyze button ── */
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
    background: #FFFFFF;
    border: 1px solid #E4EEF6;
    border-radius: 20px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 2px 10px rgba(13,59,102,0.05);
    animation: fadeSlideUp 0.5s ease both;
}
.result-card-blue   { border-left: 4px solid #4FB3D9; background: linear-gradient(135deg, #F0F9FF 0%, #FFFFFF 60%); }
.result-card-safe   { border-left: 4px solid #2E8B57; background: linear-gradient(135deg, #F0FBF5 0%, #FFFFFF 60%); }
.result-card-unsafe { border-left: 4px solid #C0392B; background: linear-gradient(135deg, #FEF5F4 0%, #FFFFFF 60%); }
.result-card-warn   { border-left: 4px solid #E67E22; background: linear-gradient(135deg, #FFF8F0 0%, #FFFFFF 60%); }

/* ── Stat pills (color / clarity / severity) ── */
.stat-pill-row { display: flex; gap: 12px; margin-bottom: 1rem; flex-wrap: wrap; }
.stat-pill {
    flex: 1; min-width: 120px;
    background: #F8FBFE; border: 1px solid #E4EEF6;
    border-radius: 16px; padding: 1rem;
    text-align: center;
}
.stat-pill .pill-icon { font-size: 1.5rem; }
.stat-pill .pill-lbl  { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;
                         text-transform: uppercase; color: #6B8EA8; margin: 4px 0 2px; }
.stat-pill .pill-val  { font-size: 0.9rem; font-weight: 700; color: #0D3B66; }

/* ── Severity badge ── */
.sev-low    { background:#E8F8EF; color:#1A7A4A; border:1px solid #A8DFC0; border-radius:20px; padding:4px 16px; font-weight:700; font-size:0.9rem; }
.sev-medium { background:#FEFDE7; color:#7D6608; border:1px solid #F5D76E; border-radius:20px; padding:4px 16px; font-weight:700; font-size:0.9rem; }
.sev-high   { background:#FEF0EF; color:#A93226; border:1px solid #F0B4AD; border-radius:20px; padding:4px 16px; font-weight:700; font-size:0.9rem; }

/* ── Impurity object card ── */
.impurity-card {
    border-left: 4px solid #7C3AED;
    background: linear-gradient(135deg, #F5F0FF 0%, #FFFFFF 70%);
    border-radius: 14px; padding: 12px 16px;
    margin-bottom: 10px;
    animation: fadeSlideUp 0.4s ease both;
}
.impurity-name     { font-weight: 700; font-size: 0.92rem; color: #0D3B66; }
.impurity-location { font-size: 0.78rem; color: #7C3AED; font-weight: 600; margin: 2px 0; }
.impurity-desc     { font-size: 0.82rem; color: #4B6F8C; }

/* ── Category tag pills ── */
.tag-pill {
    display: inline-block; border-radius: 20px;
    padding: 5px 14px; font-size: 0.78rem; font-weight: 600;
    margin: 3px 3px 3px 0;
    background: #EEF4FA; color: #0D3B66; border: 1px solid #C8DFF0;
}

/* ── Purification info box ── */
.purif-box {
    background: linear-gradient(135deg, #E8F4FB, #F0F9FF);
    border: 1px solid #B8D8EE; border-radius: 16px;
    padding: 1.2rem 1.4rem; font-size: 0.88rem;
    color: #1A2C3E; line-height: 1.6;
}

/* ── Confidence bar ── */
.conf-row { display: flex; align-items: center; gap: 12px; margin-top: 0.5rem; }
.conf-bar-bg   { flex: 1; height: 10px; border-radius: 5px; background: #EEF4FA; }
.conf-bar-fill { height: 10px; border-radius: 5px; background: linear-gradient(90deg, #4FB3D9, #0D3B66); }
.conf-label { font-size: 0.82rem; font-weight: 700; color: #0D3B66; width: 60px; text-align: right; }

/* ── Image placeholder (swap later) ── */
.img-placeholder {
    background: linear-gradient(135deg, #EFF7FF 0%, #F5FBFF 100%);
    border: 1.5px dashed #AAC7DF;
    border-radius: 20px; padding: 1.5rem;
    text-align: center; color: #2C5A7A;
}
.img-label { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
             text-transform: uppercase; color: #4FB3D9; margin-bottom: 0.4rem; }
.img-hint  { font-size: 0.7rem; color: #9EB3C4; margin-top: 0.4rem; font-family: monospace; }

/* ── API key card ── */
.api-card {
    background: linear-gradient(135deg, #F8FBFE, #EFF7FF);
    border: 1px solid #D0E6F3; border-radius: 16px;
    padding: 1.2rem 1.4rem; margin-bottom: 1.5rem;
}

/* ── Info banner ── */
.info-banner {
    background: linear-gradient(135deg, #E8F4FB, #F0F9FF);
    border: 1px solid #B8D8EE; border-radius: 16px;
    padding: 1rem 1.4rem;
    display: flex; align-items: flex-start; gap: 12px;
    margin-bottom: 1.5rem;
}
.info-banner .info-icon { font-size: 1.4rem; flex-shrink: 0; }
.info-banner .info-text { font-size: 0.85rem; color: #1A2C3E; }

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
# SESSION STATE DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
defaults = {
    "channel_id":       "3326582",
    "api_key":          "I861TJ0UM45J7L33",
    "groq_api_key":     _ENV_GROQ_KEY,
    "auto_refresh":     True,
    "refresh_interval": 30,
    "last_fetch":       "Never",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:24px;">
        <div style="background:linear-gradient(135deg,#0D3B66,#2E8B57);width:42px;height:42px;
                    border-radius:12px;display:flex;align-items:center;justify-content:center;">
            <span style="color:white;font-size:22px;">💧</span>
        </div>
        <div>
            <div style="font-weight:800;font-size:1.4rem;color:#0D3B66;">Aqua</div>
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
        ("🔬", "Visual Analysis",      None),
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

    st.divider()
    st.markdown("#### 🔬 Visual Analysis")
    groq_key = st.text_input(
        "Groq API Key",
        value=st.session_state.get("groq_api_key", ""),
        type="password",
        help="Get a free key at console.groq.com",
    )
    if groq_key:
        st.session_state["groq_api_key"] = groq_key

# ─────────────────────────────────────────────────────────────────────────────
# PROMPT  (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────
PROMPT = """You are an expert water quality analyst and materials scientist. Analyze the provided water sample image for ALL VISIBLE PHYSICAL impurities with exact classification.

IDENTIFY EXACTLY WHAT YOU SEE — be specific:
- Solid objects: stone, gravel, pebble, sand, soil, mud, debris, plastic fragment, glass shard, metal piece, leaf, twig, root, algae clump, plant matter, insect, worm
- Dissolved/suspended: rust particles, iron flakes, sediment, clay, silt, ash
- Surface: oil film, foam, scum, algae bloom, biofilm, soap residue
- Color-based: discoloration from rust, algae, mud, chemicals, sewage
- Clarity: turbid, murky, cloudy, milky, clear, translucent

FEW-SHOT REFERENCE:
* Dark solid chunks settled at bottom → gravel or stone fragments
* Thin flat floating pieces → leaf fragments or plastic debris
* Reddish-orange particles → rust flakes or iron oxide
* Green stringy masses → filamentous algae
* Brown suspended cloud → soil or mud sediment
* White milky haze → clay suspension or soap
* Rainbow surface sheen → oil or petroleum contamination
* Black floating specks → charcoal, ash, or rubber particles
* Yellowish tint + particles → sulfur or organic decay
* Fuzzy growths on surface → biofilm or fungal growth

Respond ONLY in this exact JSON format. No explanation, no markdown, no extra text.
{
  "impurities_detected": ["list of general impurity categories"],
  "impurity_objects": [
    {"object": "exact name", "location": "bottom/surface/suspended/floating", "description": "color, size, shape in one line"}
  ],
  "water_color": "describe exact color",
  "water_clarity": "clear / slightly turbid / turbid / highly turbid / opaque",
  "severity": "low or medium or high",
  "purification_method": "specific method for each detected impurity type",
  "confidence": "low or medium or high"
}
If image is unclear, not water, or no impurities visible:
{"error": "Image unclear or not a valid water sample"}"""

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS  (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────
def resize_image(image_bytes: bytes, max_size: int = 512) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {"error": "Could not parse model response — please try again."}


def analyze_image(image_bytes: bytes, api_key: str) -> dict:
    try:
        from groq import Groq
        client  = Groq(api_key=api_key)
        resized = resize_image(image_bytes)
        b64     = base64.b64encode(resized).decode("utf-8")

        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": PROMPT},
                ],
            }],
            temperature=0.1,
            max_tokens=800,
        )
        return parse_json(response.choices[0].message.content)

    except ImportError:
        return {"error": "groq package not installed. Run: pip install groq"}
    except Exception as e:
        return {"error": f"API error: {e}"}


# ═════════════════════════════════════════════════════════════════════════════
# PAGE CONTENT
# ═════════════════════════════════════════════════════════════════════════════

# ── Hero banner ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">🔬 AI Vision Mode</div>
    <div class="hero-title">Visual Water Analysis</div>
    <div class="hero-sub">
        Upload a photo of a water sample to detect and classify visible impurities
        using AI vision — powered by Groq · LLaMA 4 Scout.
    </div>
</div>
""", unsafe_allow_html=True)

# ── Hero image slot ───────────────────────────────────────────────────────────
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  IMAGE SLOT 1 — hero banner photo                                       ║
# ║  Replace the markdown block below with:                                 ║
# ║      st.image("assets/visual_hero.jpg", use_container_width=True)      ║
# ╚══════════════════════════════════════════════════════════════════════════╝
hero_col, _ = st.columns([2, 1])
with hero_col:
    st.image("assets/sample_guide.png", use_container_width=True)

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

# ── API key gate ──────────────────────────────────────────────────────────────
if not groq_key:
    st.markdown("""
    <div class="info-banner">
        <div class="info-icon">ℹ️</div>
        <div class="info-text">
            <strong>Groq API Key required</strong><br>
            Enter your Groq API Key in the sidebar to enable visual analysis.
            Get a free key at <strong>console.groq.com</strong>.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Upload section ────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <div class="icon-wrap">📤</div>
    <div>
        <h3>Upload Water Sample</h3>
        <p>Supports JPG, PNG, WEBP — image is resized to 512px for analysis</p>
    </div>
</div>
""", unsafe_allow_html=True)

up_col, info_col = st.columns([1.6, 1], gap="large")

with up_col:
    st.markdown("""
    <div class="upload-card">
        <div class="upload-icon">📸</div>
        <div class="upload-title">Drop your water sample image here</div>
        <div class="upload-sub">JPG · PNG · WEBP · Max 200 MB</div>
    </div>
    """, unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload water sample image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

with info_col:
    # ╔══════════════════════════════════════════════════════════════════════════╗
    # ║  IMAGE SLOT 2 — "how to take a good sample photo" guide image          ║
    # ║  Replace with: st.image("assets/sample_guide.png",                    ║
    # ║                          use_container_width=True)                      ║
    # ╚══════════════════════════════════════════════════════════════════════════╝
    st.image("assets/impurity_reference.png", use_container_width=True)

    st.markdown("""
    <div style="background:#F8FBFE;border:1px solid #E4EEF6;border-radius:16px;padding:1rem 1.2rem;margin-top:0.8rem;">
        <div style="font-size:0.78rem;font-weight:700;color:#4FB3D9;letter-spacing:0.06em;
                    text-transform:uppercase;margin-bottom:0.5rem;">Tips for best results</div>
        <div style="font-size:0.82rem;color:#2C4A62;line-height:1.7;">
            📸 Use natural light<br>
            🔍 Photograph against a white background<br>
            📐 Include the full container<br>
            🌊 Keep the water still before shooting
        </div>
    </div>
    """, unsafe_allow_html=True)

if not uploaded:
    st.stop()

# ── Preview + analyse ─────────────────────────────────────────────────────────
st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

image_bytes = uploaded.read()

prev_col, btn_col = st.columns([1.6, 1], gap="large")
with prev_col:
    st.markdown("""
    <div class="section-header" style="margin-top:0;">
        <div class="icon-wrap">🖼️</div>
        <div><h3>Uploaded Sample</h3></div>
    </div>
    """, unsafe_allow_html=True)
    st.image(image_bytes, caption="Water sample ready for analysis", use_container_width=True)

with btn_col:
    st.markdown("""
    <div class="section-header" style="margin-top:0;">
        <div class="icon-wrap">⚙️</div>
        <div>
            <h3>Analysis Settings</h3>
            <p>Model: LLaMA 4 Scout Vision</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#F8FBFE;border:1px solid #E4EEF6;border-radius:16px;padding:1rem 1.2rem;margin-bottom:1rem;">
        <div style="font-size:0.78rem;font-weight:700;color:#4FB3D9;letter-spacing:0.06em;
                    text-transform:uppercase;margin-bottom:0.6rem;">What gets detected</div>
        <div style="font-size:0.82rem;color:#2C4A62;line-height:1.8;">
            🪨 Solid objects (stones, debris)<br>
            🌿 Organic matter (algae, leaves)<br>
            🔶 Rust & metal particles<br>
            🌫️ Suspended sediment & clay<br>
            🌈 Oil films & surface scum<br>
            🦠 Biofilm & microbial growth
        </div>
    </div>
    """, unsafe_allow_html=True)

    run_analysis = st.button("🔍  Analyse with AI Vision", type="primary", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS + RESULTS
# ─────────────────────────────────────────────────────────────────────────────
if not run_analysis:
    st.stop()

with st.spinner("🔍 Analysing impurities with AI vision…"):
    result = analyze_image(image_bytes, groq_key)

if "error" in result:
    st.markdown(f"""
    <div style="background:#FEF5F4;border:1px solid #F0B4AD;border-radius:16px;
                padding:1.2rem 1.4rem;margin-top:1rem;display:flex;gap:12px;align-items:flex-start;">
        <div style="font-size:1.4rem;">⚠️</div>
        <div>
            <div style="font-weight:700;color:#A93226;margin-bottom:4px;">Analysis Failed</div>
            <div style="font-size:0.85rem;color:#2C4A62;">{result['error']}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;margin-bottom:1.8rem;">
    <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.1em;
                text-transform:uppercase;color:#4FB3D9;margin-bottom:4px;">
        Analysis Complete
    </div>
    <div style="font-size:1.6rem;font-weight:800;color:#0D3B66;">
        Water Sample AI Results
    </div>
</div>
""", unsafe_allow_html=True)

# ── Row 1 : stat pills ────────────────────────────────────────────────────────
severity   = result.get("severity",      "unknown").lower()
confidence = result.get("confidence",    "unknown").lower()
water_color= result.get("water_color",   "—")
clarity    = result.get("water_clarity", "—")

sev_icon  = {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(severity, "⚪")
conf_icon = {"low": "🔴", "medium": "🟡", "high": "🟢"}.get(confidence, "⚪")
conf_pct  = {"low": 30,   "medium": 65,   "high": 92}.get(confidence, 50)

st.markdown(f"""
<div class="stat-pill-row">
    <div class="stat-pill">
        <div class="pill-icon">🎨</div>
        <div class="pill-lbl">Water Color</div>
        <div class="pill-val">{water_color}</div>
    </div>
    <div class="stat-pill">
        <div class="pill-icon">👁️</div>
        <div class="pill-lbl">Clarity</div>
        <div class="pill-val">{clarity}</div>
    </div>
    <div class="stat-pill">
        <div class="pill-icon">{sev_icon}</div>
        <div class="pill-lbl">Severity</div>
        <div class="pill-val" style="text-transform:capitalize;">{severity}</div>
    </div>
    <div class="stat-pill">
        <div class="pill-icon">{conf_icon}</div>
        <div class="pill-lbl">AI Confidence</div>
        <div class="pill-val" style="text-transform:capitalize;">{confidence}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Row 2 : Impurity objects  +  Categories & Purification ───────────────────
r2a, r2b = st.columns(2, gap="large")

with r2a:
    objects = result.get("impurity_objects", [])
    sev_card = {"low": "result-card-safe", "medium": "result-card-warn", "high": "result-card-unsafe"}.get(severity, "result-card-blue")

    st.markdown(f'<div class="result-card {sev_card}">', unsafe_allow_html=True)
    st.markdown("""
    <div class="section-header" style="margin:0 0 1rem;">
        <div class="icon-wrap">🔬</div>
        <div><h3 style="margin:0!important;">Exact Impurity Classification</h3></div>
    </div>
    """, unsafe_allow_html=True)

    if objects:
        for obj in objects:
            name     = obj.get("object", "Unknown").title()
            location = obj.get("location", "unknown location")
            desc     = obj.get("description", "")
            st.markdown(f"""
            <div class="impurity-card">
                <div class="impurity-name">🧩 {name}</div>
                <div class="impurity-location">📍 {location}</div>
                <div class="impurity-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:0.85rem;color:#6B8EA8;padding:0.5rem 0;">No specific objects identified.</div>', unsafe_allow_html=True)

    # ╔══════════════════════════════════════════════════════════════════════════╗
    # ║  IMAGE SLOT 3 — impurity reference chart / microscope photo            ║
    # ║  Replace with: st.image("assets/impurity_reference.png",              ║
    # ║                          use_container_width=True)                      ║
    # ╚══════════════════════════════════════════════════════════════════════════╝
    st.image("assets/treatment_visual.png", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

with r2b:
    categories = result.get("impurities_detected", [])
    purif      = result.get("purification_method", "—")

    st.markdown('<div class="result-card result-card-blue">', unsafe_allow_html=True)
    st.markdown("""
    <div class="section-header" style="margin:0 0 1rem;">
        <div class="icon-wrap">🔎</div>
        <div><h3 style="margin:0!important;">General Categories & Treatment</h3></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.8rem;font-weight:700;color:#4B6F8C;margin-bottom:8px;'>🗂️ Impurity Categories</div>", unsafe_allow_html=True)
    if categories:
        tags = "".join(f'<span class="tag-pill">{c}</span>' for c in categories)
        st.markdown(f'<div style="margin-bottom:1.2rem;">{tags}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:0.85rem;color:#6B8EA8;margin-bottom:1rem;">None detected</div>', unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.8rem;font-weight:700;color:#4B6F8C;margin-bottom:8px;'>🧴 Recommended Purification</div>", unsafe_allow_html=True)
    st.markdown(f'<div class="purif-box">{purif}</div>', unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.8rem;font-weight:700;color:#4B6F8C;margin:1rem 0 6px;'>📊 AI Confidence</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="conf-row">
        <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{conf_pct}%"></div>
        </div>
        <div class="conf-label">{conf_icon} {confidence.capitalize()}</div>
    </div>
    """, unsafe_allow_html=True)

    # ╔══════════════════════════════════════════════════════════════════════════╗
    # ║  IMAGE SLOT 4 — water treatment / filtration process photo             ║
    # ║  Replace with: st.image("assets/treatment_visual.png",                ║
    # ║                          use_container_width=True)                      ║
    # ╚══════════════════════════════════════════════════════════════════════════╝
    st.markdown("""
    <div class="img-placeholder" style="margin-top:1.2rem;">
        <div class="img-label">Treatment Visual · Slot 4</div>
        <div style="font-size:1.4rem;">🏭💧🌿</div>
        <div class="img-hint">st.image("assets/treatment_visual.png", use_container_width=True)</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:2rem;padding:1rem;
            background:#F8FBFE;border-radius:16px;border:1px solid #E4EEF6;">
    <span style="font-size:0.8rem;color:#6B8EA8;">
        Powered by Groq · LLaMA 4 Scout Vision · Detects visible physical impurities only
        &nbsp;|&nbsp; AquaGuard · IoT + ML platform for real-time water intelligence
    </span>
</div>
""", unsafe_allow_html=True)