import string
from datetime import datetime

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# -------------------- PAGE CONFIGURATION --------------------

st.set_page_config(
    page_title="EmotionSense | Understand the emotion in your text",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# -------------------- LOAD TRAINED MODEL --------------------

@st.cache_resource
def load_model():
    return joblib.load("emotion_model.pkl")


try:
    model_data = load_model()
    vectorizer = model_data["vectorizer"]
    model = model_data["model"]
    stop_words = model_data["stop_words"]
    emotion_numbers = model_data["emotion_numbers"]
except Exception as error:
    st.error(
        "EmotionSense is temporarily unavailable because its model file could not be loaded. "
        "Check that emotion_model.pkl sits next to app.py and that the library versions match."
    )
    st.exception(error)
    st.stop()


number_to_emotion = {int(number): emotion for emotion, number in emotion_numbers.items()}

EMOTION_DETAILS_DARK = {
    "joy":      {"emoji": "😊", "color": "#10B981", "tint": "rgba(16, 185, 129, 0.14)", "border": "rgba(16, 185, 129, 0.35)", "description": "Happiness, pleasure or excitement."},
    "sadness":  {"emoji": "😢", "color": "#60A5FA", "tint": "rgba(96, 165, 250, 0.14)", "border": "rgba(96, 165, 250, 0.35)", "description": "Unhappiness, disappointment or a low mood."},
    "anger":    {"emoji": "😠", "color": "#F87171", "tint": "rgba(248, 113, 113, 0.14)", "border": "rgba(248, 113, 113, 0.35)", "description": "Frustration, irritation or displeasure."},
    "love":     {"emoji": "💗", "color": "#F472B6", "tint": "rgba(244, 114, 182, 0.14)", "border": "rgba(244, 114, 182, 0.35)", "description": "Affection, care or emotional connection."},
    "fear":     {"emoji": "😨", "color": "#FBBF24", "tint": "rgba(251, 191, 36, 0.14)", "border": "rgba(251, 191, 36, 0.35)", "description": "Worry, anxiety or feeling afraid."},
    "surprise": {"emoji": "😲", "color": "#A78BFA", "tint": "rgba(167, 139, 250, 0.14)", "border": "rgba(167, 139, 250, 0.35)", "description": "A reaction to something unexpected."},
}

EMOTION_DETAILS_LIGHT = {
    "joy":      {"emoji": "😊", "color": "#059669", "tint": "#ECFDF5", "border": "#A7F3D0", "description": "Happiness, pleasure or excitement."},
    "sadness":  {"emoji": "😢", "color": "#2563EB", "tint": "#EFF6FF", "border": "#BFDBFE", "description": "Unhappiness, disappointment or a low mood."},
    "anger":    {"emoji": "😠", "color": "#DC2626", "tint": "#FEF2F2", "border": "#FECACA", "description": "Frustration, irritation or displeasure."},
    "love":     {"emoji": "💗", "color": "#DB2777", "tint": "#FDF2F8", "border": "#FBCFE8", "description": "Affection, care or emotional connection."},
    "fear":     {"emoji": "😨", "color": "#D97706", "tint": "#FFFBEB", "border": "#FDE68A", "description": "Worry, anxiety or feeling afraid."},
    "surprise": {"emoji": "😲", "color": "#7C3AED", "tint": "#F5F3FF", "border": "#DDD6FE", "description": "A reaction to something unexpected."},
}

SAMPLES = {
    "😊 Good news": "I got the job! I can't stop smiling, everything is finally coming together.",
    "😠 Complaint": "I've been waiting two weeks for a reply and nobody has bothered to help me.",
    "😨 Worried": "I'm really nervous about tomorrow's results and I can't stop thinking about them.",
    "💗 Thank you": "I'm so grateful for everything you do. You mean the world to me.",
}


# -------------------- TEXT PREPROCESSING --------------------

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join(c for c in text if not c.isdigit())
    text = "".join(c for c in text if c.isascii())
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)


# -------------------- PREDICTION --------------------

def predict_emotion(text):
    cleaned_text = preprocess_text(text)
    features = vectorizer.transform([cleaned_text])

    predicted_number = int(model.predict(features)[0])
    predicted_emotion = number_to_emotion[predicted_number]

    probabilities = model.predict_proba(features)[0]
    probability_data = []
    for class_number, probability in zip(model.classes_, probabilities):
        emotion = number_to_emotion[int(class_number)]
        probability_data.append({
            "Emotion": emotion.capitalize(),
            "Probability": float(probability),
            "Percentage": f"{probability * 100:.1f}%",
        })

    probability_data.sort(key=lambda item: item["Probability"], reverse=True)
    return predicted_emotion, probability_data, cleaned_text


# -------------------- SESSION STATE --------------------

st.session_state.setdefault("history", [])
st.session_state.setdefault("input_text", "")
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("theme_mode", "Dark")


def use_sample(text):
    st.session_state.input_text = text
    st.session_state.last_result = None


def clear_input():
    st.session_state.input_text = ""
    st.session_state.last_result = None


# -------------------- THEME TOKENS --------------------

DARK_TOKENS = """
--bg-canvas:#0B1120; --bg-gradient:radial-gradient(circle at 50% -10%, #172340 0%, #0B1120 55%);
--bg-surface:#131C31; --bg-elevated:#1A2540; --bg-hover:#243356; --bg-input:#090E1A; --bg-input-focus:#0D1528;
--border-subtle:rgba(148,163,184,0.16); --border-strong:rgba(148,163,184,0.30);
--text-primary:#F8FAFC; --text-secondary:#CBD5E1; --text-muted:#94A3B8; --placeholder:#64748B;
--accent:#6366F1; --accent-hover:#4F46E5; --accent-soft:rgba(99,102,241,0.16); --accent-border:rgba(129,140,248,0.4);
--accent-text:#C7D2FE; --badge-text:#A5B4FC; --focus-ring:rgba(129,140,248,0.25);
--hero-bg:linear-gradient(135deg, #16223E 0%, #1E1B4B 100%); --hero-glow:rgba(99,102,241,0.25);
--shadow-card:0 8px 24px rgba(0,0,0,0.25); --shadow-btn:0 6px 18px rgba(99,102,241,0.35);
--tab-active-bg:rgba(99,102,241,0.18); --tab-active-border:rgba(129,140,248,0.45); --tab-active-text:#E0E7FF;
"""

LIGHT_TOKENS = """
--bg-canvas:#EEF2F6; --bg-gradient:linear-gradient(180deg, #E6ECF5 0%, #EEF2F6 45%, #F4F7FA 100%);
--bg-surface:#FFFFFF; --bg-elevated:#F1F5F9; --bg-hover:#E2E8F0; --bg-input:#F8FAFC; --bg-input-focus:#FFFFFF;
--border-subtle:#CBD5E1; --border-strong:#94A3B8;
--text-primary:#0F172A; --text-secondary:#1E293B; --text-muted:#475569; --placeholder:#64748B;
--accent:#4F46E5; --accent-hover:#4338CA; --accent-soft:#EEF2FF; --accent-border:#A5B4FC;
--accent-text:#4F46E5; --badge-text:#4338CA; --focus-ring:rgba(79,70,229,0.18);
--hero-bg:linear-gradient(135deg, #1E293B 0%, #312E81 100%); --hero-glow:rgba(129,140,248,0.22);
--shadow-card:0 4px 16px rgba(15,23,42,0.06); --shadow-btn:0 4px 14px rgba(79,70,229,0.25);
--tab-active-bg:#EEF2FF; --tab-active-border:#A5B4FC; --tab-active-text:#4338CA;
"""


def emotion_vars(details):
    # Emotion colors become CSS variables so System mode can switch with the device theme
    return "".join(
        f"--c-{k}:{v['color']};--t-{k}:{v['tint']};--b-{k}:{v['border']};" for k, v in details.items()
    )


DARK_ALL = DARK_TOKENS + emotion_vars(EMOTION_DETAILS_DARK)
LIGHT_ALL = LIGHT_TOKENS + emotion_vars(EMOTION_DETAILS_LIGHT)

theme_mode = st.session_state.theme_mode or "Dark"   # segmented control can be deselected

if theme_mode == "Light":
    root_css = f":root {{ {LIGHT_ALL} }}"
elif theme_mode == "System":
    root_css = f":root {{ {DARK_ALL} }} @media (prefers-color-scheme: light) {{ :root {{ {LIGHT_ALL} }} }}"
else:
    root_css = f":root {{ {DARK_ALL} }}"

chart_colors = EMOTION_DETAILS_DARK if theme_mode == "Dark" else EMOTION_DETAILS_LIGHT


# -------------------- DESIGN & RESPONSIVE STYLES --------------------

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; color-scheme: normal; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], button, textarea, input {
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif !important;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--bg-canvas) !important;
    background: var(--bg-gradient) !important;
    color: var(--text-primary) !important;
    overflow-x: hidden;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stSidebar"],
[data-testid="collapsedControl"], [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }

.block-container { max-width: 1020px !important; padding: 1.25rem 1.25rem 3.5rem !important; margin: 0 auto !important; }
[data-testid="stVerticalBlock"] { gap: 0.9rem !important; }

/* Text colors that Streamlit would otherwise take from the device theme */
h1, h2, h3 { color: var(--text-primary) !important; font-weight: 800 !important; letter-spacing: -0.025em !important; }
h3 { font-size: clamp(1.2rem, 2.5vw, 1.45rem) !important; margin: 1.5rem 0 0.25rem !important; padding: 0 !important; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color: var(--text-primary); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--text-muted) !important; }
[data-testid="stWidgetLabel"] p { color: var(--text-primary) !important; font-weight: 700 !important; font-size: 0.95rem !important; }

/* Navbar */
.navbar { background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 16px; padding: 0.85rem 1.25rem; display: flex; align-items: center; justify-content: space-between; gap: 1rem; box-shadow: var(--shadow-card); }
.brand { display: flex; align-items: center; gap: 0.7rem; min-width: 0; }
.brand-dots { display: grid; grid-template-columns: repeat(3, 8px); gap: 3px; flex: none; }
.brand-dots span { width: 8px; height: 8px; border-radius: 50%; display: block; }
.brand-name { font-size: 1.25rem; font-weight: 800; letter-spacing: -0.025em; color: var(--text-primary); }
.navbar-badge { background: var(--accent-soft); color: var(--badge-text); border: 1px solid var(--accent-border); font-size: 0.8rem; font-weight: 700; padding: 0.3rem 0.75rem; border-radius: 999px; white-space: nowrap; }

/* Theme switch (segmented control) */
.st-key-theme_switch [data-testid="stButtonGroup"] [role="radiogroup"] { background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 12px; padding: 3px; gap: 2px; display: flex; width: 100%; box-shadow: var(--shadow-card); }
.st-key-theme_switch button[role="radio"] { flex: 1; background: transparent !important; border: none !important; border-radius: 9px !important; min-height: 2.2rem; padding: 0.25rem 0.5rem !important; box-shadow: none !important; }
.st-key-theme_switch button[role="radio"] p { color: var(--text-secondary) !important; font-size: 0.82rem !important; font-weight: 700 !important; margin: 0 !important; }
.st-key-theme_switch button[role="radio"]:hover { background: var(--bg-elevated) !important; }
.st-key-theme_switch button[role="radio"][aria-checked="true"] { background: var(--accent) !important; }
.st-key-theme_switch button[role="radio"][aria-checked="true"] p { color: #FFFFFF !important; }

.st-key-theme_switch [data-testid="stButtonGroup"], .st-key-theme_switch [data-testid="stElementContainer"] { width: 100% !important; }
.st-key-theme_switch button[role="radio"], .st-key-theme_switch button[role="radio"] * { overflow: visible !important; text-overflow: clip !important; white-space: nowrap !important; max-width: none !important; }
.st-key-theme_switch button[role="radio"] { min-width: fit-content; padding: 0.25rem 0.7rem !important; }

/* Page tabs */
[data-testid="stTabs"] [role="tablist"] { background: var(--bg-surface) !important; border: 1px solid var(--border-subtle) !important; border-radius: 14px !important; padding: 0.35rem !important; gap: 0.35rem !important; width: fit-content; max-width: 100%; box-shadow: var(--shadow-card); margin-top: 0.3rem; }
[data-testid="stTabs"] [role="tablist"]::after, [data-testid="stTabs"] [role="tablist"]::before { display: none !important; }
[data-testid="stTab"] { background: transparent !important; border: 1px solid transparent !important; border-radius: 10px !important; padding: 0.5rem 1.15rem !important; height: auto !important; transition: background-color 0.15s ease; }
[data-testid="stTab"] p { color: var(--text-secondary) !important; font-size: 0.92rem !important; font-weight: 700 !important; margin: 0 !important; }
[data-testid="stTab"]:hover { background: var(--bg-elevated) !important; }
[data-testid="stTab"][aria-selected="true"] { background: var(--tab-active-bg) !important; border-color: var(--tab-active-border) !important; }
[data-testid="stTab"][aria-selected="true"] p { color: var(--tab-active-text) !important; }
[data-testid="stTab"]::after, .react-aria-SelectionIndicator { display: none !important; }

/* Hero */
.hero { background: var(--hero-bg); border: 1px solid var(--border-strong); border-radius: 22px; padding: clamp(1.4rem, 4vw, 2.4rem); margin: 0.5rem 0 0.5rem; color: #FFFFFF; position: relative; overflow: hidden; box-shadow: var(--shadow-card); }
.hero::after { content: ""; position: absolute; top: -40%; right: -10%; width: 380px; height: 380px; background: radial-gradient(circle, var(--hero-glow) 0%, transparent 70%); pointer-events: none; }
.hero-title { font-size: clamp(1.75rem, 5vw, 2.75rem); line-height: 1.12; font-weight: 800; letter-spacing: -0.03em; margin: 0; max-width: 620px; color: #FFFFFF; position: relative; z-index: 1; }
.hero-copy { color: #E2E8F0; font-size: clamp(0.95rem, 2.1vw, 1.06rem); line-height: 1.65; margin-top: 0.85rem; max-width: 560px; position: relative; z-index: 1; }
.hero-pills { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1.25rem; position: relative; z-index: 1; }
.pill { background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.18); color: #F8FAFC; border-radius: 999px; padding: 0.32rem 0.85rem; font-size: 0.82rem; font-weight: 600; }
.hero-strip { display: flex; height: 5px; margin: clamp(1.4rem, 4vw, 2.4rem) calc(-1 * clamp(1.4rem, 4vw, 2.4rem)) calc(-1 * clamp(1.4rem, 4vw, 2.4rem)); }
.hero-strip span { flex: 1; }

/* Composer + text box */
.st-key-composer { background: var(--bg-surface) !important; border: 1px solid var(--border-subtle) !important; border-radius: 20px !important; padding: clamp(1.1rem, 3vw, 1.65rem) !important; box-shadow: var(--shadow-card) !important; }
[data-testid="stTextAreaRootElement"] { background: var(--bg-input) !important; border: 1.5px solid var(--border-strong) !important; border-radius: 14px !important; box-shadow: none !important; transition: border-color 0.18s ease, box-shadow 0.18s ease; }
[data-testid="stTextAreaRootElement"]:hover { border-color: var(--accent) !important; }
[data-testid="stTextAreaRootElement"]:focus-within { background: var(--bg-input-focus) !important; border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--focus-ring) !important; }
[data-testid="stTextAreaRootElement"] textarea { background: transparent !important; color: var(--text-primary) !important; -webkit-text-fill-color: var(--text-primary) !important; caret-color: var(--accent); border: none !important; box-shadow: none !important; font-size: 1rem !important; line-height: 1.6 !important; padding: 0.9rem 1rem !important; }
[data-testid="stTextAreaRootElement"] textarea::placeholder { color: var(--placeholder) !important; -webkit-text-fill-color: var(--placeholder) !important; opacity: 1 !important; }
[data-testid="InputInstructions"] { color: var(--text-muted) !important; }
.section-micro-label { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-muted); margin: 0.35rem 0 0; }

/* Buttons */
[data-testid="stColumn"] [data-testid="stElementContainer"], [data-testid="stColumn"] [data-testid="stVerticalBlock"] { width: 100% !important; }
div.stButton, div[data-testid="stButton"], div.stDownloadButton, div[data-testid="stDownloadButton"] { width: 100%; }
.stButton button, .stDownloadButton button { border-radius: 12px !important; min-height: 2.75rem !important; width: 100% !important; background: var(--bg-elevated) !important; border: 1px solid var(--border-strong) !important; transition: all 0.15s ease !important; }
.stButton button p, .stDownloadButton button p { color: var(--text-primary) !important; font-size: 0.92rem !important; font-weight: 700 !important; margin: 0 !important; }
.stButton button:hover, .stDownloadButton button:hover { border-color: var(--accent) !important; background: var(--bg-hover) !important; }
.stButton button:hover p, .stDownloadButton button:hover p { color: var(--accent-text) !important; }
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] { background: var(--accent) !important; border-color: var(--accent) !important; box-shadow: var(--shadow-btn) !important; }
.stButton button[kind="primary"] p, .stButton button[data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; }
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover { background: var(--accent-hover) !important; border-color: var(--accent-hover) !important; }
.stButton button[kind="primary"]:hover p, .stButton button[data-testid="stBaseButton-primary"]:hover p { color: #FFFFFF !important; }
.stButton button:focus-visible { outline: 3px solid var(--focus-ring) !important; outline-offset: 2px; }
.st-key-samples .stButton button { min-height: 2.45rem !important; background: var(--bg-input) !important; border-color: var(--border-subtle) !important; }
.st-key-samples .stButton button p { font-size: 0.86rem !important; }
.st-key-samples .stButton button:hover { background: var(--accent-soft) !important; border-color: var(--accent-border) !important; }

/* Responsive column wrapping */
[data-testid="stHorizontalBlock"] { gap: 0.65rem !important; row-gap: 0.65rem !important; flex-wrap: wrap !important; }
@media (max-width: 768px) {
    .st-key-samples [data-testid="stColumn"], .st-key-actions [data-testid="stColumn"]:nth-child(-n+2), .st-key-history_actions [data-testid="stColumn"]:nth-child(-n+2) { min-width: calc(50% - 0.4rem) !important; flex: 1 1 calc(50% - 0.4rem) !important; }
    .st-key-actions [data-testid="stColumn"]:nth-child(3), .st-key-history_actions [data-testid="stColumn"]:nth-child(3) { display: none !important; }
}
@media (max-width: 460px) {
    .st-key-actions [data-testid="stColumn"], .st-key-history_actions [data-testid="stColumn"] { min-width: 100% !important; flex: 1 1 100% !important; }
    [data-testid="stTabs"] [role="tablist"] { width: 100% !important; }
    [data-testid="stTab"] { flex: 1; justify-content: center; padding: 0.5rem 0.4rem !important; }
}

/* Responsive grids */
.grid { display: grid; gap: 1rem; margin-top: 0.5rem; }
.grid-result { grid-template-columns: 1.45fr 1fr; }
.grid-3 { grid-template-columns: repeat(3, 1fr); }
@media (max-width: 860px) { .grid-3 { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 740px) { .grid-result { grid-template-columns: 1fr; } }
@media (max-width: 520px) { .grid-3 { grid-template-columns: 1fr; } }

/* Result + cards */
.result-card { border-radius: 20px; padding: clamp(1.25rem, 3vw, 1.8rem); border: 1.5px solid transparent; display: flex; flex-direction: column; justify-content: center; }
.result-top { display: flex; align-items: center; gap: 1rem; }
.result-emoji { font-size: clamp(2.5rem, 7vw, 3.3rem); line-height: 1; flex: none; }
.result-kicker { color: var(--text-secondary); font-size: 0.88rem; font-weight: 600; }
.result-name { font-size: clamp(1.85rem, 5.5vw, 2.4rem); font-weight: 800; letter-spacing: -0.03em; line-height: 1.12; }
.result-desc { color: var(--text-primary); margin-top: 0.9rem; font-size: 0.98rem; line-height: 1.6; }
.panel { background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 20px; padding: clamp(1.25rem, 3vw, 1.8rem); display: flex; flex-direction: column; justify-content: center; box-shadow: var(--shadow-card); }
.panel-title { font-weight: 700; color: var(--text-muted); font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; }
.panel-value { font-size: clamp(2.1rem, 6.5vw, 2.75rem); font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; color: var(--text-primary); margin-top: 0.25rem; }
.bar-track { height: 10px; background: var(--bg-input); border-radius: 999px; overflow: hidden; margin: 0.85rem 0 0.75rem; }
.bar-fill { height: 100%; border-radius: 999px; }
.muted { color: var(--text-muted); font-size: 0.92rem; line-height: 1.6; }
.info-card { background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: 16px; padding: 1.2rem 1.25rem; box-shadow: var(--shadow-card); }
.info-card-title { font-weight: 800; margin: 0.35rem 0 0.3rem; font-size: 1.02rem; color: var(--text-primary); }
.chip-emoji { font-size: 1.65rem; line-height: 1.2; }
.step-no { width: 28px; height: 28px; border-radius: 50%; background: var(--accent-soft); border: 1px solid var(--accent-border); color: var(--accent-text); font-weight: 800; font-size: 0.85rem; display: inline-flex; align-items: center; justify-content: center; margin-bottom: 0.45rem; }
.stat-value { font-size: clamp(1.7rem, 5vw, 2.15rem); font-weight: 800; letter-spacing: -0.03em; color: var(--accent-text); line-height: 1.1; }
.stat-label { color: var(--text-secondary); font-size: 0.9rem; font-weight: 600; margin-top: 0.3rem; }
.empty-state { background: var(--bg-surface); border: 1.5px dashed var(--border-strong); border-radius: 16px; padding: 2.5rem 1.25rem; text-align: center; color: var(--text-muted); font-weight: 500; }

/* Expander, table, chart */
[data-testid="stExpander"] details { background: var(--bg-surface) !important; border: 1px solid var(--border-subtle) !important; border-radius: 14px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span { color: var(--text-primary) !important; }
[data-testid="stExpander"] p { color: var(--text-primary); }
[data-testid="stDataFrame"] { border: 1px solid var(--border-subtle) !important; border-radius: 14px !important; overflow: hidden !important; }
.js-plotly-plot .main-svg text { fill: var(--text-primary) !important; }
.js-plotly-plot .gridlayer path, .js-plotly-plot .xaxislayer-above path { stroke: var(--border-subtle) !important; }

.site-footer { color: var(--text-muted); font-size: 0.84rem; text-align: center; padding-top: 2.2rem; border-top: 1px solid var(--border-subtle); margin-top: 2.5rem; }

@media (max-width: 640px) {
    .block-container { padding: 0.75rem 0.85rem 2.5rem !important; }
    .navbar { padding: 0.75rem 1rem; border-radius: 14px; }
    .navbar-badge { display: none; }
    .hero { border-radius: 18px; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; scroll-behavior: auto !important; } }
"""

st.markdown(f"<style>{root_css}\n{STATIC_CSS}</style>", unsafe_allow_html=True)


def dots_html():
    return "".join(f'<span style="background:var(--c-{k})"></span>' for k in EMOTION_DETAILS_DARK)


# -------------------- HEADER --------------------

top_left, top_right = st.columns([2.5, 1.5], vertical_alignment="center")
with top_left:
    st.markdown(
        f"""<div class="navbar">
<div class="brand"><div class="brand-dots">{dots_html()}</div><div class="brand-name">EmotionSense</div></div>
<div class="navbar-badge">Free · Instant · Private</div>
</div>""",
        unsafe_allow_html=True,
    )
with top_right:
    with st.container(key="theme_switch"):
        st.segmented_control(
            "Appearance",
            options=["Dark", "Light", "System"],
            key="theme_mode",
            label_visibility="collapsed",
        )

tab_analyze, tab_history, tab_about = st.tabs(["Analyze text", "History", "About"])


# -------------------- ANALYZE TAB --------------------

with tab_analyze:
    st.markdown(
        f"""<div class="hero">
<div class="hero-title">Understand how your words feel.</div>
<div class="hero-copy">Paste a message, review, or note. EmotionSense reads the tone and shows which of six core emotions comes through, and how strongly.</div>
<div class="hero-pills"><span class="pill">6 core emotions</span><span class="pill">Instant breakdown</span><span class="pill">No sign-in required</span></div>
<div class="hero-strip">{dots_html()}</div>
</div>""",
        unsafe_allow_html=True,
    )

    with st.container(key="composer"):
        st.text_area(
            "Enter text to analyze",
            key="input_text",
            height=155,
            placeholder="Type or paste a message, customer review, or journal entry here…",
            max_chars=5000,
        )

        st.markdown('<div class="section-micro-label">Try an example</div>', unsafe_allow_html=True)
        with st.container(key="samples"):
            sample_cols = st.columns(len(SAMPLES))
            for col, (label, text) in zip(sample_cols, SAMPLES.items()):
                col.button(label, key=f"sample_{label}", on_click=use_sample, args=(text,))

        with st.container(key="actions"):
            action_col, clear_col, _ = st.columns([1.4, 1, 2.6])
            analyze_clicked = action_col.button("Analyze text", type="primary")
            clear_col.button("Clear", on_click=clear_input)

    if analyze_clicked:
        text = st.session_state.input_text
        if not text.strip():
            st.warning("Add some text above, then select Analyze text.")
        else:
            try:
                with st.spinner("Reading your text…"):
                    emotion, probabilities, cleaned = predict_emotion(text)
                confidence = next(
                    p["Probability"] for p in probabilities if p["Emotion"].lower() == emotion
                )
                st.session_state.last_result = {
                    "emotion": emotion,
                    "probabilities": probabilities,
                    "cleaned": cleaned,
                    "confidence": confidence,
                }
                st.session_state.history.insert(0, {
                    "Time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                    "Text": text,
                    "Emotion": emotion.capitalize(),
                    "Confidence": f"{confidence * 100:.1f}%",
                })
                st.session_state.history = st.session_state.history[:50]
            except Exception as error:
                st.error("We couldn't analyze that text. Please try again with different wording.")
                st.exception(error)

    result = st.session_state.last_result
    if result:
        emotion = result["emotion"]
        details = EMOTION_DETAILS_DARK[emotion]          # emoji + description only; colors come from CSS variables
        confidence = result["confidence"]

        if confidence >= 0.6:
            note = "High confidence: the model detected a clear emotional signal."
        elif confidence >= 0.4:
            note = "Moderate confidence: the text carries a mix of feelings. Compare below."
        else:
            note = "Low confidence: the signal is subtle. Try adding a bit more context."

        st.markdown("### Your result")
        st.markdown(
            f"""<div class="grid grid-result">
<div class="result-card" style="background:var(--t-{emotion}); border-color:var(--b-{emotion});">
<div class="result-top"><div class="result-emoji">{details['emoji']}</div>
<div><div class="result-kicker">Primary emotion detected</div>
<div class="result-name" style="color:var(--c-{emotion})">{emotion.capitalize()}</div></div></div>
<div class="result-desc">{details['description']}</div>
</div>
<div class="panel">
<div class="panel-title">Confidence score</div>
<div class="panel-value">{confidence * 100:.0f}%</div>
<div class="bar-track"><div class="bar-fill" style="width:{confidence * 100:.1f}%; background:var(--c-{emotion})"></div></div>
<div class="muted">{note}</div>
</div>
</div>""",
            unsafe_allow_html=True,
        )

        st.markdown("### Emotion breakdown")
        chart_data = pd.DataFrame(result["probabilities"])
        color_map = {e.capitalize(): d["color"] for e, d in chart_colors.items()}
        figure = px.bar(
            chart_data, x="Probability", y="Emotion", orientation="h",
            text="Percentage", color="Emotion", color_discrete_map=color_map,
        )
        figure.update_layout(
            height=320, showlegend=False, bargap=0.32,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans, system-ui, sans-serif", size=13),
            xaxis=dict(tickformat=".0%", range=[0, 1.15], showgrid=True, title="", fixedrange=True, automargin=True),
            yaxis=dict(title="", categoryorder="total ascending", fixedrange=True, automargin=True),
            margin=dict(l=8, r=16, t=8, b=24),
        )
        figure.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
        st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})

        with st.expander("See how your text was processed"):
            st.write(result["cleaned"] or "Nothing remained after removing common filler words and symbols.")
            st.caption("Common stop words, punctuation, and digits are stripped before scoring.")


# -------------------- HISTORY TAB --------------------

with tab_history:
    st.markdown("### Your recent analyses")
    st.caption("Stored temporarily in this browser session. Closing or refreshing the tab clears this list.")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, width="stretch", hide_index=True)

        with st.container(key="history_actions"):
            download_col, clear_col, _ = st.columns([1.4, 1.2, 3])
            download_col.download_button(
                "Download CSV",
                history_df.to_csv(index=False).encode("utf-8"),
                file_name="emotionsense_history.csv",
                mime="text/csv",
            )
            if clear_col.button("Clear history"):
                st.session_state.history = []
                st.rerun()
    else:
        st.markdown(
            '<div class="empty-state">No analyses yet. Run a check in the <strong>Analyze text</strong> tab to see your history here.</div>',
            unsafe_allow_html=True,
        )


# -------------------- ABOUT TAB --------------------

with tab_about:
    st.markdown("### The six emotions EmotionSense recognizes")
    cards = "".join(
        f"""<div class="info-card" style="border-top:4px solid var(--c-{name});">
<div class="chip-emoji">{d['emoji']}</div>
<div class="info-card-title">{name.capitalize()}</div>
<div class="muted">{d['description']}</div></div>"""
        for name, d in EMOTION_DETAILS_DARK.items()
    )
    st.markdown(f'<div class="grid grid-3">{cards}</div>', unsafe_allow_html=True)

    st.markdown("### How it works")
    steps = [
        ("Clean the text", "Punctuation, numbers, and common filler words are stripped so meaningful terms stand out."),
        ("Find the patterns", "Each remaining word is weighted by distinctiveness using a trained TF-IDF vectorizer."),
        ("Score the emotion", "A Logistic Regression classifier evaluates all six emotions and returns the strongest match."),
    ]
    step_cards = "".join(
        f"""<div class="info-card"><div class="step-no">{i}</div>
<div class="info-card-title">{title}</div><div class="muted">{body}</div></div>"""
        for i, (title, body) in enumerate(steps, start=1)
    )
    st.markdown(f'<div class="grid grid-3">{step_cards}</div>', unsafe_allow_html=True)

    st.markdown("### Model benchmarks")
    stats = [
        ("86.28%", "Test accuracy"),
        ("6", "Emotions classified"),
        (f"{len(vectorizer.vocabulary_):,}", "Vocabulary features"),
    ]
    stat_cards = "".join(
        f'<div class="info-card"><div class="stat-value">{v}</div><div class="stat-label">{l}</div></div>'
        for v, l in stats
    )
    st.markdown(f'<div class="grid grid-3">{stat_cards}</div>', unsafe_allow_html=True)

    st.markdown(
        '<p class="muted" style="margin-top:0.8rem;">EmotionSense provides a statistical estimate rather than an absolute certainty. '
        "Sarcasm, idioms, and ultra-short phrases can be ambiguous, so treat results as a helpful guide.</p>",
        unsafe_allow_html=True,
    )


# -------------------- FOOTER --------------------

st.markdown(
    f'<div class="site-footer">© {datetime.now().year} EmotionSense · Built for fast, clear text tone analysis</div>',
    unsafe_allow_html=True,
)
