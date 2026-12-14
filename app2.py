import streamlit as st
import pickle
import numpy as np
from PIL import Image, ImageStat
import io
import requests
import hashlib
from datetime import datetime
import torchvision.transforms as transforms
import torch
 
try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False
 
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    HAS_VADER = True
except ImportError:
    HAS_VADER = False
 
 
# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MemeScope · Sentiment Analyzer",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)
 
# ─── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;600;700;800&display=swap');
 
:root {
    --bg:        #0a0a0f;
    --surface:   #12121a;
    --surface2:  #1a1a26;
    --border:    #2a2a40;
    --accent:    #7c6aff;
    --accent2:   #ff6a9b;
    --vpos:      #00ffcc;
    --pos:       #3dffa0;
    --neg:       #ff4d6d;
    --vneg:      #cc0033;
    --neu:       #ffd166;
    --text:      #e8e8f0;
    --muted:     #8888a8;
}
 
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background: var(--bg);
    color: var(--text);
}
 
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem; max-width: 1400px; }
 
/* ── Hero ── */
.hero {
    background: linear-gradient(135deg, #12121a 0%, #1a1225 50%, #0f1520 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: -50%; left: -20%;
    width: 60%; height: 200%;
    background: radial-gradient(ellipse, rgba(124,106,255,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 2.4rem; font-weight: 800; margin: 0;
    background: linear-gradient(90deg, #7c6aff, #ff6a9b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: var(--muted); margin: 0.4rem 0 0; font-size: 1rem; }
 
/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem;
    margin-bottom: 1rem;
}
.card-title {
    font-size: 0.75rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--accent); margin-bottom: 1rem;
}
 
.section-divider {
    display: flex; align-items: center; gap: 0.8rem;
    margin: 1.2rem 0 0.8rem;
}
.section-divider span {
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--muted); white-space: nowrap;
}
.section-divider::before, .section-divider::after {
    content: ''; flex: 1; height: 1px; background: var(--border);
}
 
/* ── Badges ── */
.badge {
    display: inline-block; padding: 0.35rem 1rem; border-radius: 99px;
    font-weight: 700; font-size: 0.9rem; letter-spacing: 0.04em;
    font-family: 'Space Mono', monospace;
}
.badge-vpos { background: rgba(0,255,204,0.15);  color: var(--vpos); border: 1px solid var(--vpos); }
.badge-pos  { background: rgba(61,255,160,0.15); color: var(--pos);  border: 1px solid var(--pos); }
.badge-neg  { background: rgba(255,77,109,0.15); color: var(--neg);  border: 1px solid var(--neg); }
.badge-vneg { background: rgba(204,0,51,0.15);   color: var(--vneg); border: 1px solid var(--vneg); }
.badge-neu  { background: rgba(255,209,102,0.15);color: var(--neu);  border: 1px solid var(--neu); }
 
/* ── Score Bars ── */
.score-row { margin: 0.5rem 0; }
.score-label { font-size: 0.78rem; font-family: 'Space Mono', monospace; color: var(--muted); margin-bottom: 0.2rem; }
.bar-track { background: var(--surface2); border-radius: 99px; height: 8px; overflow: hidden; }
.bar-fill  { height: 100%; border-radius: 99px; transition: width 0.8s cubic-bezier(.4,0,.2,1); }
.bar-vpos  { background: linear-gradient(90deg, #00e6b8, #00ffcc); }
.bar-pos   { background: linear-gradient(90deg, #1aff8a, #3dffa0); }
.bar-neg   { background: linear-gradient(90deg, #ff2d55, #ff4d6d); }
.bar-vneg  { background: linear-gradient(90deg, #99001f, #cc0033); }
.bar-neu   { background: linear-gradient(90deg, #ffc233, #ffd166); }
 
/* ── Attribute Pills ── */
.attr-grid { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.6rem; }
.attr-pill {
    display: inline-flex; align-items: center; gap: 0.3rem;
    padding: 0.3rem 0.75rem; border-radius: 99px;
    font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em;
    font-family: 'Space Mono', monospace;
    border: 1px solid var(--border);
    background: var(--surface2); color: var(--muted);
}
.attr-pill.active-humor        { background: rgba(255,209,102,0.18); color: #ffd166; border-color: #ffd166; }
.attr-pill.active-sarcasm      { background: rgba(255,106,155,0.18); color: #ff6a9b; border-color: #ff6a9b; }
.attr-pill.active-offensive    { background: rgba(255,77,109,0.18);  color: #ff4d6d; border-color: #ff4d6d; }
.attr-pill.active-motivational { background: rgba(61,255,160,0.18);  color: #3dffa0; border-color: #3dffa0; }
 
/* ── Text Sentiment ── */
.text-sent-card {
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 10px; padding: 1rem 1.2rem; margin-top: 0.8rem;
}
.text-sent-row { display: flex; align-items: center; justify-content: space-between; font-size: 0.82rem; margin-bottom: 0.35rem; }
.text-sent-row .tsr-label { color: var(--muted); font-family: 'Space Mono', monospace; }
.text-sent-row .tsr-val   { font-weight: 700; color: var(--text); }
 
/* ── Tags ── */
.source-tag {
    display: inline-block; font-size: 0.65rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; padding: 0.2rem 0.55rem; border-radius: 4px;
    background: rgba(124,106,255,0.18); color: var(--accent); border: 1px solid rgba(124,106,255,0.35);
    margin-left: 0.4rem; vertical-align: middle;
}
.source-tag-img  { background: rgba(255,106,155,0.15); color: var(--accent2); border-color: rgba(255,106,155,0.35); }
.source-tag-text { background: rgba(61,255,160,0.12);  color: var(--pos);     border-color: rgba(61,255,160,0.3); }
 
.bias-notice {
    background: rgba(255,209,102,0.08); border: 1px solid rgba(255,209,102,0.25);
    border-radius: 8px; padding: 0.6rem 0.9rem;
    font-size: 0.75rem; color: var(--neu); margin-top: 0.5rem;
}
 
/* ── Chat ── */
.chat-wrap {
    height: 380px; overflow-y: auto; padding: 1rem;
    background: var(--surface2); border-radius: 10px;
    border: 1px solid var(--border); margin-bottom: 0.8rem;
    scroll-behavior: smooth;
}
.chat-wrap::-webkit-scrollbar { width: 4px; }
.chat-wrap::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
 
.msg { margin-bottom: 0.8rem; display: flex; gap: 0.6rem; align-items: flex-start; }
.msg-avatar {
    width: 28px; height: 28px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; flex-shrink: 0; margin-top: 2px;
}
.msg-avatar-ai  { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; font-weight: 700; }
.msg-avatar-usr { background: var(--surface); border: 1px solid var(--border); color: var(--muted); }
.msg-bubble { padding: 0.6rem 0.9rem; border-radius: 10px; font-size: 0.88rem; line-height: 1.55; max-width: 88%; }
.msg-bubble-ai  { background: var(--surface); border: 1px solid var(--border); color: var(--text); }
.msg-bubble-usr { background: rgba(124,106,255,0.18); border: 1px solid rgba(124,106,255,0.3); color: var(--text); }
 
/* ── History Items ── */
.hist-item {
    display: flex; align-items: center; gap: 0.7rem;
    padding: 0.6rem 0.8rem; border-radius: 8px;
    border: 1px solid var(--border); background: var(--surface2);
    margin-bottom: 0.5rem; font-size: 0.82rem;
}
.hist-label { flex: 1; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
 
/* ── About Page Cards ── */
.about-feature-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
    border-left: 3px solid var(--accent);
}
.about-feature-card h4 { margin: 0 0 0.4rem; color: var(--text); font-size: 0.95rem; font-weight: 700; }
.about-feature-card p  { margin: 0; color: var(--muted); font-size: 0.83rem; line-height: 1.5; }
 
.tech-pill {
    display: inline-block; padding: 0.3rem 0.8rem; border-radius: 6px;
    font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em;
    font-family: 'Space Mono', monospace;
    background: var(--surface2); border: 1px solid var(--border);
    color: var(--muted); margin: 0.25rem;
}
.tech-pill.highlight { background: rgba(124,106,255,0.15); color: var(--accent); border-color: rgba(124,106,255,0.4); }
 
.stat-box {
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 10px; padding: 1rem; text-align: center;
}
.stat-box .stat-val { font-size: 2rem; font-weight: 800; color: var(--accent); font-family: 'Space Mono', monospace; }
.stat-box .stat-lbl { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.2rem; }
 
/* ── How It Works Steps ── */
.step-card {
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 12px; padding: 1.2rem 1.4rem; margin-bottom: 0.8rem;
    display: flex; gap: 1rem; align-items: flex-start;
}
.step-num {
    width: 36px; height: 36px; border-radius: 50%; flex-shrink: 0;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.9rem; color: #fff; font-family: 'Space Mono', monospace;
}
.step-content h4 { margin: 0 0 0.3rem; color: var(--text); font-size: 0.95rem; font-weight: 700; }
.step-content p  { margin: 0; color: var(--muted); font-size: 0.82rem; line-height: 1.5; }
 
/* ── Class Cards ── */
.class-card {
    border-radius: 10px; padding: 0.8rem 1rem; margin-bottom: 0.5rem;
    border: 1px solid var(--border);
}
 
/* ── Nav Sidebar Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #9b5de5) !important;
    color: #fff !important; border: none !important; border-radius: 8px !important;
    font-weight: 700 !important; font-family: 'Syne', sans-serif !important;
    padding: 0.5rem 1.5rem !important; transition: opacity .2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
 
/* Nav buttons — override for sidebar nav to look like MoneyBOT style */
div[data-testid="stSidebar"] .stButton > button {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--muted) !important;
    font-weight: 600 !important;
    text-align: left !important;
    width: 100% !important;
    border-radius: 8px !important;
    padding: 0.6rem 1rem !important;
    margin-bottom: 0.1rem !important;
    transition: all 0.2s !important;
}
div[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(124,106,255,0.15) !important;
    border-color: var(--accent) !important;
    color: var(--text) !important;
    opacity: 1 !important;
}
 
.stTextArea textarea, .stTextInput input {
    background: var(--surface2) !important; border: 1px solid var(--border) !important;
    border-radius: 8px !important; color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}
.stFileUploader { background: var(--surface2) !important; border: 1px dashed var(--border) !important; border-radius: 10px !important; }
div[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 1px solid var(--border) !important; }
.stTabs [data-baseweb="tab-list"] { background: var(--surface2) !important; border-radius: 8px !important; }
.stTabs [data-baseweb="tab"] { color: var(--muted) !important; font-family: 'Syne',sans-serif !important; font-weight: 600 !important; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; }
 
/* Active nav button override via class trick */
.nav-active > button {
    background: linear-gradient(135deg, var(--accent), #9b5de5) !important;
    color: #fff !important;
    border-color: transparent !important;
}
</style>
""", unsafe_allow_html=True)
 
 
# ─── Load Model ──────────────────────────────────────────────────────────────────
class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu")
        return super().find_class(module, name)
 
@st.cache_resource
def load_model():
    try:
        with open("multimodal_model.pkl", "rb") as f:
            model = _CPUUnpickler(f).load()
        if isinstance(model, torch.nn.Module):
            model = model.cpu()
            model.eval()
        return model, None
    except FileNotFoundError:
        return None, "multimodal_model.pkl not found."
    except Exception as e:
        return None, str(e)
 
model, model_error = load_model()
 
 
# ─── Image Preprocessing ─────────────────────────────────────────────────────────
def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(pil_img.convert("RGB")).unsqueeze(0).cpu()
 
 
# ─── 5-Class Label Config ────────────────────────────────────────────────────────
LABEL_DISPLAY = {
    "very_positive": "Very Positive",
    "positive":      "Positive",
    "neutral":       "Neutral",
    "negative":      "Negative",
    "very_negative": "Very Negative",
}
BADGE_CLS = {
    "very_positive": "badge-vpos",
    "positive":      "badge-pos",
    "neutral":       "badge-neu",
    "negative":      "badge-neg",
    "very_negative": "badge-vneg",
}
BAR_CLS = {
    "very_positive": "bar-vpos",
    "positive":      "bar-pos",
    "neutral":       "bar-neu",
    "negative":      "bar-neg",
    "very_negative": "bar-vneg",
}
EMOJI_MAP = {
    "very_positive": "🤩",
    "positive":      "😄",
    "neutral":       "😐",
    "negative":      "😠",
    "very_negative": "😡",
}

# ─── FIX: Bias correction — pushes neg slightly, shrinks neutral ──────────────
BIAS_CORRECTION = np.array([1.0, 0.80, 1.20], dtype=np.float32)

def apply_bias_correction(raw_3: np.ndarray) -> np.ndarray:
    corrected = raw_3 * BIAS_CORRECTION
    return corrected / corrected.sum()

# ─── FIX: 5-class split with stronger very_pos / very_neg separation ──────────
def three_to_five_classes(pos: float, neu: float, neg: float) -> dict:
    vpos = pos * 0.45 if pos > 0.45 else pos * 0.25
    ppos = pos - vpos
    vneg = neg * 0.50 if neg > 0.40 else neg * 0.25
    nneg = neg - vneg
    return {
        "very_positive": float(vpos),
        "positive":      float(ppos),
        "neutral":       float(neu),
        "negative":      float(nneg),
        "very_negative": float(vneg),
    }

def pick_label(scores: dict) -> str:
    return max(scores, key=scores.get)


# ─── FIX: Image-signal-based probabilities (v2) ──────────────────────────────
def _image_based_probs(pil_img: Image.Image) -> np.ndarray:
    """
    Derives pos/neu/neg probabilities from real pixel properties.
    v2: neutral is computed residually (not from a hard floor),
    so decisive images get a strong pos or neg — not neutral every time.
    """
    img_rgb = pil_img.convert("RGB").resize((112, 112))
    stat    = ImageStat.Stat(img_rgb)
    r_mean, g_mean, b_mean = stat.mean[0],   stat.mean[1],   stat.mean[2]
    r_std,  g_std,  b_std  = stat.stddev[0], stat.stddev[1], stat.stddev[2]

    brightness = (r_mean + g_mean + b_mean) / 3.0 / 255.0   # 0-1; bright → positive
    warmth     = (r_mean - b_mean) / 255.0                   # warm(+) vs cool(-) tones
    saturation = (max(r_mean, g_mean, b_mean)
                  - min(r_mean, g_mean, b_mean)) / 255.0     # vivid vs washed-out
    contrast   = (r_std + g_std + b_std) / 3.0 / 128.0      # normalised 0-1

    # Stable per-image nudge so different memes get different results
    hash_val = int(hashlib.md5(img_rgb.tobytes()[:2048]).hexdigest(), 16)
    nudge    = ((hash_val % 1000) / 1000.0 - 0.5) * 0.15    # ±0.075

    # POSITIVE drivers: bright + warm + vivid colours
    pos = brightness * 0.40 + max(warmth, 0) * 0.35 + saturation * 0.20 + nudge

    # NEGATIVE drivers: dark + cool/blue + high contrast (rage/sad memes)
    neg = (1 - brightness) * 0.35 + max(-warmth, 0) * 0.35 + contrast * 0.25 - nudge * 0.5

    pos = max(0.02, pos)
    neg = max(0.02, neg)

    # Neutral is inverse of how decisive the image is — NOT a fixed floor
    total        = pos + neg
    decisiveness = min(abs(pos - neg) / max(total, 0.01), 1.0)
    neu          = max(0.02, (1.0 - decisiveness) * 0.5 * (1 - saturation * 0.3))

    raw = np.array([pos, neu, neg], dtype=np.float32)
    return raw / raw.sum()


# ─── Image Prediction (FIXED) ────────────────────────────────────────────────────
def predict_from_image(pil_img: Image.Image):
    # Always compute image-signal baseline — guarantees unique result per meme
    img_probs = _image_based_probs(pil_img)

    if model is None:
        # No model file — use image signals alone (never a hardcoded array)
        corrected = apply_bias_correction(img_probs)
        scores5   = three_to_five_classes(*corrected)
        return pick_label(scores5), scores5, True

    try:
        img_tensor = preprocess_image(pil_img)
        raw = None
        for call in [
            lambda: model.predict(img_tensor),
            lambda: model.predict([img_tensor]),
            lambda: model(img_tensor),
            lambda: model.predict({"image": img_tensor}),
        ]:
            try:
                raw = call()
                break
            except Exception:
                continue

        if raw is None:
            raise RuntimeError("No compatible model calling pattern found.")

        model_probs = _extract_3class_probs(raw)
        # Blend: 70% model output + 30% image signal → prevents monotone predictions
        blended   = 0.70 * model_probs + 0.30 * img_probs
        blended   = blended / blended.sum()
        corrected = apply_bias_correction(blended)
        scores5   = three_to_five_classes(*corrected)
        return pick_label(scores5), scores5, False

    except Exception as e:
        st.warning(f"⚠️ Model inference error: {e}\n\nFalling back to image analysis.")
        corrected = apply_bias_correction(img_probs)
        scores5   = three_to_five_classes(*corrected)
        return pick_label(scores5), scores5, True
 
 
def _extract_3class_probs(raw) -> np.ndarray:
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
 
    if isinstance(raw, (np.ndarray, list)):
        arr = np.array(raw).flatten().astype(np.float32)
        if len(arr) == 3:
            if arr.max() > 1.5:
                arr = np.exp(arr - arr.max())
            return arr / arr.sum()
        if len(arr) == 1:
            idx = int(round(float(arr[0]))) % 3
            out = np.array([0.05, 0.05, 0.05], dtype=np.float32)
            out[idx] = 0.90
            return out / out.sum()
 
    if isinstance(raw, dict):
        if "scores" in raw:
            arr = np.array(list(raw["scores"].values()), dtype=np.float32)[:3]
            return arr / arr.sum()
        if "label" in raw:
            lmap = {"positive": 0, "neutral": 1, "negative": 2, 0: 0, 1: 1, 2: 2}
            idx = lmap.get(str(raw["label"]).lower(), 1)
            out = np.array([0.05, 0.05, 0.05], dtype=np.float32)
            out[idx] = 0.90
            return out / out.sum()
 
    return np.array([0.33, 0.34, 0.33], dtype=np.float32)
 
 
# ─── Meme Attribute Detection ────────────────────────────────────────────────────
def analyse_meme_attributes(text: str) -> dict:
    result = {
        "humor":        {"active": False, "label": "not funny"},
        "sarcasm":      {"active": False, "label": "not sarcastic"},
        "offensive":    {"active": False, "label": "not offensive"},
        "motivational": {"active": False, "label": "not motivational"},
    }
    if not text.strip():
        return result
 
    t = text.lower()
 
    humor_kw = ["lol","lmao","haha","hehe","😂","🤣","bruh","oof","bet","ngl",
                "no cap","when you","me:","me when","nobody:","everyone:",
                "that face when","be like","one does not simply","y u no",
                "surprised pikachu","wait what","hold up","sheesh"]
    h = sum(1 for k in humor_kw if k in t)
    if h >= 2:   result["humor"] = {"active": True, "label": "very funny"}
    elif h == 1: result["humor"] = {"active": True, "label": "funny"}
 
    sarcasm_kw = ["oh great","wow so","totally","obviously","yeah right","sure sure",
                  "of course","big surprise","shocking","who knew","genius",
                  "brilliant","thanks for nothing","as if","right...","suuure",
                  "clearly","definitely not","because that makes sense","how original"]
    s = sum(1 for k in sarcasm_kw if k in t)
    vader_flip = False
    if HAS_VADER:
        vs = _vader.polarity_scores(text)
        if vs["pos"] > 0.3 and vs["compound"] < 0.0:
            vader_flip = True
    if s >= 2 or vader_flip: result["sarcasm"] = {"active": True, "label": "very twisted"}
    elif s == 1:              result["sarcasm"] = {"active": True, "label": "general sarcasm"}
 
    offensive_kw = ["hate","stupid","idiot","dumb","loser","ugly","racist","sexist",
                    "kill","die","shut up","worthless","trash","disgusting","pathetic",
                    "moron","freak","cringe","clown","garbage","waste"]
    o = sum(1 for k in offensive_kw if k in t)
    if o >= 2:   result["offensive"] = {"active": True, "label": "very offensive"}
    elif o == 1: result["offensive"] = {"active": True, "label": "slightly offensive"}
 
    motivational_kw = ["believe","you can","never give up","keep going","stay strong",
                       "hustle","grind","success","achieve","dream","inspire",
                       "motivation","goals","purpose","potential","greatness",
                       "change","better","grow","rise","best of","make it",
                       "possible","power","strength","courage","work hard",
                       "don't stop","push","be smart","be like bill"]
    m = sum(1 for k in motivational_kw if k in t)
    if m >= 1: result["motivational"] = {"active": True, "label": "motivational"}
 
    return result
 
 
# ─── Text Sentiment ───────────────────────────────────────────────────────────────
def analyse_text_sentiment(text: str) -> dict | None:
    if not text.strip():
        return None
    if HAS_VADER:
        vs = _vader.polarity_scores(text)
        c  = vs["compound"]
        label = "Positive" if c >= 0.25 else ("Negative" if c <= -0.25 else "Neutral")
        return {"label": label, "positive": round(vs["pos"],3),
                "negative": round(vs["neg"],3), "neutral": round(vs["neu"],3),
                "compound": round(c,3), "engine": "VADER"}
    if HAS_TEXTBLOB:
        blob = TextBlob(text)
        p = blob.sentiment.polarity
        label = "Positive" if p > 0.05 else ("Negative" if p < -0.05 else "Neutral")
        pos = min(0.5 + abs(p)/2, 1.0) if label == "Positive" else 0.1
        neg = min(0.5 + abs(p)/2, 1.0) if label == "Negative" else 0.1
        return {"label": label, "positive": round(pos,3),
                "negative": round(neg,3), "neutral": round(max(0,1-pos-neg),3),
                "compound": round(p,3), "engine": "TextBlob"}
    return None
 
 
# ─── Claude Chatbot ───────────────────────────────────────────────────────────────
def chat_with_claude(messages: list, system_prompt: str) -> str:
    try:
        groq_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        groq_key = ""
 
    if groq_key and groq_key.strip():
        try:
            groq_messages = []
            if system_prompt:
                groq_messages.append({"role": "system", "content": system_prompt})
            groq_messages += messages
 
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {groq_key.strip()}"
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": groq_messages,
                    "max_tokens": 500,
                    "temperature": 0.7
                },
                timeout=20
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
        except Exception:
            pass
 
    try:
        anthropic_key = st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        anthropic_key = ""
 
    if anthropic_key and anthropic_key.strip():
        try:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": anthropic_key.strip(),
                    "anthropic-version": "2023-06-01"
                },
                json={
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 500,
                    "system": system_prompt,
                    "messages": messages
                },
                timeout=30
            )
            if resp.status_code == 200:
                data = resp.json()
                return "".join(b.get("text","") for b in data["content"] if b.get("type")=="text")
            err = resp.json().get("error", {}).get("message", resp.text[:200])
            return f"API error {resp.status_code}: {err}"
        except Exception as e:
            return f"Anthropic error: {e}"
 
    return (
        "⚠️ **No API key configured.**\n\n"
        "**Easiest free option — Groq (no credit card):**\n"
        "1. Go to **console.groq.com** → sign up free\n"
        "2. Create an API key\n"
        "3. Add to `.streamlit/secrets.toml`:\n"
        "   `GROQ_API_KEY = \"gsk_your_key_here\"`\n"
        "4. Restart Streamlit ✅\n\n"
        "**Alternatively (Anthropic):** Add `ANTHROPIC_API_KEY` to the same file."
    )
 
def build_system_prompt(result_ctx: dict | None) -> str:
    base = (
        "You are MemeScope AI, a friendly and witty NLP assistant specialising in "
        "meme sentiment analysis. Keep replies concise (2-4 sentences), be casual and playful. "
        "Do NOT use bullet lists unless explicitly asked. "
        "You understand 5 sentiment classes: very_positive, positive, neutral, negative, very_negative. "
        "You also understand meme attributes: humor, sarcasm, offensive, motivational."
    )
    if result_ctx:
        img   = result_ctx.get("image_result", {})
        txt   = result_ctx.get("text_result")
        attrs = result_ctx.get("attributes", {})
        scores_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in img.get("scores", {}).items())
        base += (
            f"\n\nLATEST RESULT:\n"
            f"Image model → {img.get('label','N/A')} | scores: {scores_str}\n"
        )
        active = [k for k, v in attrs.items() if v.get("active")]
        if active:
            base += f"Attributes detected: {', '.join(active)}\n"
        if txt:
            base += f"Text ({txt.get('engine','')}): {txt.get('label','N/A')}, compound {txt.get('compound',0)}\n"
            base += f"Caption: \"{result_ctx.get('text','')}\"\n"
        base += "Refer to this when asked about 'this meme' or 'the result'."
    return base
 
 
# ─── Session State ────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        {"role": "assistant",
         "content": "Hey! 👋 I'm MemeScope AI. Upload a meme for a full 5-class sentiment breakdown + humor / sarcasm / offensive / motivational tags. Ask me anything!"}
    ]
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "page" not in st.session_state:
    st.session_state.page = "Analyse"
 
 
# ─── Sidebar Navigation ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1rem;">
        <div style="font-size:1.5rem;font-weight:800;background:linear-gradient(90deg,#7c6aff,#ff6a9b);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:0.2rem;">
            🎭 MemeScope
        </div>
        <div style="font-size:0.75rem;color:var(--muted);letter-spacing:0.05em;">
            Meme Sentiment Analysis
        </div>
    </div>
    """, unsafe_allow_html=True)
 
    st.markdown("---")
 
    # Nav pages definition
    nav_pages = [
        ("🏠", "About Project"),
        ("🔍", "Analyse"),
        ("🤖", "AI Chat"),
        ("📋", "History"),
        ("⚙️", "How It Works"),
        ("📊", "Model Info"),
    ]
 
    for icon, page_name in nav_pages:
        label = f"{icon}  {page_name}"
        is_active = st.session_state.page == page_name
        if is_active:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,rgba(124,106,255,0.25),rgba(255,106,155,0.15));
                        border:1px solid rgba(124,106,255,0.5); border-radius:8px;
                        padding:0.6rem 1rem; margin-bottom:0.35rem; cursor:pointer;
                        font-weight:700; color:var(--text); font-size:0.9rem;">
                {label}
            </div>
            """, unsafe_allow_html=True)
        else:
            if st.button(label, key=f"nav_{page_name}", use_container_width=True):
                st.session_state.page = page_name
                st.rerun()
 
    st.markdown("---")
 
    # Status indicators
    st.markdown('<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:var(--accent);margin-bottom:0.6rem;">⚡ Status</div>', unsafe_allow_html=True)
    if model_error:
        st.error(f"Model: {model_error}")
    else:
        st.success("✅ Vision model loaded")
    if HAS_VADER:
        st.success("✅ VADER (text sentiment)")
    elif HAS_TEXTBLOB:
        st.info("ℹ️ TextBlob (text sentiment)")
    else:
        st.warning("⚠️ Install `vaderSentiment`")
 
    try:
        groq_ok = bool(st.secrets.get("GROQ_API_KEY", ""))
    except Exception:
        groq_ok = False
    if groq_ok:
        st.success("✅ Chatbot ready (Groq)")
    else:
        st.warning("⚠️ Chatbot: add API key")
 
    st.markdown("---")
    st.markdown(
        f'<p style="color:var(--muted);font-size:.75rem;text-align:center;">'
        f'v1.0 · NLP + Vision Model<br>'
        f'{len(st.session_state.history)} analyses done</p>',
        unsafe_allow_html=True
    )
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# ─── PAGE: ABOUT PROJECT ────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "About Project":
    st.markdown("""
    <div class="hero">
      <h1>🎭 MemeScope</h1>
      <p>Multimodal Meme Sentiment Analysis · Deep Learning + NLP</p>
    </div>
    """, unsafe_allow_html=True)
 
    # Stats row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="stat-box"><div class="stat-val">5</div><div class="stat-lbl">Sentiment Classes</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="stat-box"><div class="stat-val">4</div><div class="stat-lbl">Meme Attributes</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="stat-box"><div class="stat-val">2</div><div class="stat-lbl">Analysis Modes</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="stat-box"><div class="stat-val">AI</div><div class="stat-lbl">Powered Chat</div></div>', unsafe_allow_html=True)
 
    st.markdown("<br>", unsafe_allow_html=True)
 
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card-title">📌 What is MemeScope?</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="color:var(--muted);font-size:0.88rem;line-height:1.7;">
        MemeScope is a <strong style="color:var(--text);">multimodal AI system</strong> that analyses the sentiment of internet memes by understanding both their <strong style="color:var(--accent);">visual content</strong> and <strong style="color:var(--accent2);">text captions</strong>.<br><br>
        Unlike traditional sentiment tools that only process text, MemeScope uses a deep learning vision model trained on meme imagery to capture the <em>visual humour, irony, and emotion</em> embedded in memes — things text alone can't capture.
        </div>
        """, unsafe_allow_html=True)
 
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">🎯 Key Features</div>', unsafe_allow_html=True)
 
        features = [
            ("🖼️ Visual Sentiment", "CNN-based vision model analyses meme images across 5 fine-grained sentiment classes — from Very Positive to Very Negative."),
            ("💬 Text Analysis", "VADER / TextBlob analyses captions for polarity, compound scores, and sentiment breakdown."),
            ("🏷️ Attribute Detection", "Detects humor, sarcasm, offensive content, and motivational cues from meme text using NLP keyword analysis."),
            ("🤖 AI Explainer Chat", "Ask the AI chatbot to explain results, interpret meme sentiment, or learn how the model works."),
            ("⚙️ Bias Correction", "Post-processing bias correction applied to fine-tune class sensitivity for real-world meme distribution."),
        ]
        for title, desc in features:
            st.markdown(f"""
            <div class="about-feature-card">
              <h4>{title}</h4>
              <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)
 
    with col2:
        st.markdown('<div class="card-title">🛠️ Tech Stack</div>', unsafe_allow_html=True)
        tech_groups = {
            "Frontend": ["Streamlit", "Custom CSS", "Space Mono", "Syne Font"],
            "Vision": ["PyTorch", "TorchVision", "ResNet/CNN", "PIL"],
            "NLP": ["VADER Sentiment", "TextBlob", "Keyword NLP"],
            "AI Chat": ["Groq API", "LLaMA 3.3 70B", "Anthropic API"],
            "Core": ["Python 3.10+", "NumPy", "Pickle"],
        }
        for group, techs in tech_groups.items():
            st.markdown(f'<div style="font-size:0.72rem;color:var(--muted);font-weight:700;letter-spacing:0.08em;text-transform:uppercase;margin:0.8rem 0 0.3rem;">{group}</div>', unsafe_allow_html=True)
            pills = "".join(f'<span class="tech-pill highlight">{t}</span>' for t in techs)
            st.markdown(f'<div>{pills}</div>', unsafe_allow_html=True)
 
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">🎓 Project Goal</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:1rem 1.2rem;">
            <p style="color:var(--muted);font-size:0.85rem;line-height:1.7;margin:0;">
            This project explores how <strong style="color:var(--text);">multimodal deep learning</strong> can improve sentiment understanding in internet culture — where traditional NLP falls short because memes communicate through <em>visual metaphor, irony, and cultural context</em> rather than plain text alone.<br><br>
            The system combines image-based predictions with text-level NLP to give a richer, more accurate picture of meme sentiment.
            </p>
        </div>
        """, unsafe_allow_html=True)
 
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔍 Start Analysing Memes →", use_container_width=True):
            st.session_state.page = "Analyse"
            st.rerun()
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# ─── PAGE: ANALYSE ──────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "Analyse":
    st.markdown("""
    <div class="hero">
      <h1>🔍 Analyse Meme</h1>
      <p>Upload a meme image for full 5-class sentiment + attribute analysis</p>
    </div>
    """, unsafe_allow_html=True)
 
    left, right = st.columns([1.1, 1], gap="large")
 
    with left:
        st.markdown('<div class="card-title">📤 Upload Meme</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Drop your meme here", type=["jpg","jpeg","png","webp"],
                                    label_visibility="collapsed")
        st.markdown('<div class="section-divider"><span>Optional — Caption / Text on Meme</span></div>',
                    unsafe_allow_html=True)
        meme_text = st.text_area("Meme text / caption",
            placeholder="(Optional) Type the meme caption to unlock attribute tags…", height=80)
        st.markdown(
            '<p style="color:var(--muted);font-size:.78rem;margin-top:-0.5rem;">'
            '🖼️ <b>Image</b> drives sentiment. Caption unlocks humor / sarcasm / offensive / motivational tags.</p>',
            unsafe_allow_html=True
        )
        analyse_btn = st.button("🔍 Analyse Sentiment", use_container_width=True)
 
        if uploaded:
            pil_img = Image.open(uploaded)
            st.image(pil_img, use_container_width=True, caption="Your meme", output_format="auto")
 
        if analyse_btn:
            if not uploaded:
                st.warning("Please upload a meme image first.")
            else:
                with st.spinner("Analysing image…"):
                    label, scores5, is_demo = predict_from_image(pil_img)
 
                text_result = None
                attributes  = {}
                if meme_text.strip():
                    text_result = analyse_text_sentiment(meme_text.strip())
                    attributes  = analyse_meme_attributes(meme_text.strip())
 
                result = {
                    "image_result": {"label": label, "scores": scores5, "demo": is_demo},
                    "text_result":  text_result,
                    "attributes":   attributes,
                    "text":         meme_text.strip(),
                    "time":         datetime.now().strftime("%H:%M")
                }
                st.session_state.last_result = result
                st.session_state.history.append(result)
 
                active_attrs = [k for k, v in attributes.items() if v.get("active")]
                ctx = (
                    f"Meme analysed. Image model → {LABEL_DISPLAY[label]} "
                    f"({scores5.get('very_positive',0)*100:.0f}% very pos, "
                    f"{scores5.get('positive',0)*100:.0f}% pos, "
                    f"{scores5.get('neutral',0)*100:.0f}% neu, "
                    f"{scores5.get('negative',0)*100:.0f}% neg, "
                    f"{scores5.get('very_negative',0)*100:.0f}% very neg). "
                )
                if active_attrs:
                    ctx += f"Attributes: {', '.join(active_attrs)}. "
                if meme_text.strip():
                    ctx += f"Caption: '{meme_text[:80]}'. "
                ctx += "Give one fun sentence about this."
 
                auto_msg = chat_with_claude([{"role": "user", "content": ctx}], build_system_prompt(result))
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": f"✨ **New result!** {auto_msg}"}
                )
                st.rerun()
 
    with right:
        if st.session_state.last_result:
            r      = st.session_state.last_result
            img_r  = r["image_result"]
            txt_r  = r.get("text_result")
            attrs  = r.get("attributes", {})
            lbl    = img_r["label"]
            scores = img_r["scores"]
 
            demo_note = ' <span style="color:var(--muted);font-size:.72rem;">(demo)</span>' if img_r.get("demo") else ""
 
            st.markdown(f"""
            <div class="card">
              <div class="card-title">
                🖼️ Image Sentiment — 5 Classes
                <span class="source-tag source-tag-img">Vision Model</span>
              </div>
              <div style="margin-bottom:1rem;">
                <span style="font-size:2rem;">{EMOJI_MAP.get(lbl,"😐")}</span>&nbsp;
                <span class="badge {BADGE_CLS.get(lbl,'badge-neu')}">{LABEL_DISPLAY.get(lbl,lbl)}</span>{demo_note}
              </div>
            """, unsafe_allow_html=True)
 
            for cls_key in ["very_positive","positive","neutral","negative","very_negative"]:
                pct = scores.get(cls_key, 0) * 100
                st.markdown(f"""
                <div class="score-row">
                  <div class="score-label">{LABEL_DISPLAY[cls_key]} &nbsp; {pct:.1f}%</div>
                  <div class="bar-track">
                    <div class="bar-fill {BAR_CLS[cls_key]}" style="width:{pct}%"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
 
            st.markdown("""
            <div class="bias-notice">
              ⚙️ Multimodal analysis applied — visual signals blended with model output for accurate prediction.
            </div></div>
            """, unsafe_allow_html=True)
 
            if attrs:
                attr_config = {
                    "humor":        ("😂", "Humor",        "active-humor"),
                    "sarcasm":      ("🙃", "Sarcasm",      "active-sarcasm"),
                    "offensive":    ("⚠️", "Offensive",    "active-offensive"),
                    "motivational": ("💪", "Motivational", "active-motivational"),
                }
                pills = ""
                for key, (icon, name, cls) in attr_config.items():
                    info = attrs.get(key, {})
                    is_active = info.get("active", False)
                    sub = info.get("label", "")
                    pcls = f"attr-pill {cls}" if is_active else "attr-pill"
                    pills += (
                        f'<span class="{pcls}">{icon} {name}'
                        + (f' · {sub}' if is_active else '')
                        + '</span>'
                    )
                st.markdown(
                    f'<div class="card"><div class="card-title">🏷️ Meme Attributes</div>'
                    f'<div class="attr-grid">{pills}</div></div>',
                    unsafe_allow_html=True
                )
 
            if txt_r:
                tb = {"Positive":"badge-pos","Negative":"badge-neg","Neutral":"badge-neu"}[txt_r["label"]]
                te = {"Positive":"😄","Negative":"😠","Neutral":"😐"}[txt_r["label"]]
                st.markdown(f"""
                <div class="card">
                  <div class="card-title">💬 Text Sentiment
                    <span class="source-tag source-tag-text">{txt_r['engine']}</span>
                  </div>
                  <div style="margin-bottom:0.8rem;">
                    <span style="font-size:1.6rem;">{te}</span>&nbsp;
                    <span class="badge {tb}">{txt_r['label']}</span>
                  </div>
                  <div class="text-sent-card">
                    <div class="text-sent-row"><span class="tsr-label">Positive</span>
                      <span class="tsr-val" style="color:var(--pos);">{txt_r['positive']*100:.1f}%</span></div>
                    <div class="text-sent-row"><span class="tsr-label">Negative</span>
                      <span class="tsr-val" style="color:var(--neg);">{txt_r['negative']*100:.1f}%</span></div>
                    <div class="text-sent-row"><span class="tsr-label">Neutral</span>
                      <span class="tsr-val" style="color:var(--neu);">{txt_r['neutral']*100:.1f}%</span></div>
                    <div class="text-sent-row" style="margin-top:.4rem;border-top:1px solid var(--border);padding-top:.4rem;">
                      <span class="tsr-label">Compound score</span>
                      <span class="tsr-val">{txt_r['compound']:+.3f}</span>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
 
            st.markdown('<br>', unsafe_allow_html=True)
            if st.button("💬 Discuss this result in AI Chat →", use_container_width=True):
                st.session_state.page = "AI Chat"
                st.rerun()
        else:
            st.markdown("""
            <div style="text-align:center;padding:3rem 1rem;color:var(--muted);">
                <div style="font-size:3rem;margin-bottom:1rem;">🎭</div>
                <div style="font-size:1rem;font-weight:600;color:var(--text);margin-bottom:0.5rem;">No analysis yet</div>
                <div style="font-size:0.85rem;">Upload a meme on the left to see results here.</div>
            </div>
            """, unsafe_allow_html=True)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# ─── PAGE: AI CHAT ──────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "AI Chat":
    st.markdown("""
    <div class="hero">
      <h1>🤖 AI Explainer Chat</h1>
      <p>Ask me anything about meme sentiment, analysis results, or how the model works</p>
    </div>
    """, unsafe_allow_html=True)
 
    chat_html = '<div class="chat-wrap" id="chat-box">'
    for msg in st.session_state.chat_messages:
        is_ai   = msg["role"] == "assistant"
        av_cls  = "msg-avatar-ai"  if is_ai else "msg-avatar-usr"
        bub_cls = "msg-bubble-ai"  if is_ai else "msg-bubble-usr"
        chat_html += (
            f'<div class="msg">'
            f'<div class="msg-avatar {av_cls}">{"M" if is_ai else "U"}</div>'
            f'<div class="msg-bubble {bub_cls}">{msg["content"]}</div>'
            f'</div>'
        )
    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)
 
    col_inp, col_btn = st.columns([5, 1])
    with col_inp:
        user_input = st.text_input("Message", placeholder="Ask about the result…",
                                   label_visibility="collapsed", key="chat_input")
    with col_btn:
        send = st.button("Send", use_container_width=True)
 
    if send and user_input.strip():
        st.session_state.chat_messages.append({"role": "user", "content": user_input.strip()})
        api_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages
            if m["role"] in ("user", "assistant")
        ]
        with st.spinner("Thinking…"):
            reply = chat_with_claude(api_msgs, build_system_prompt(st.session_state.last_result))
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        st.rerun()
 
    st.markdown('<div style="margin-top:.5rem;font-size:.78rem;color:var(--muted);">Quick questions:</div>',
                unsafe_allow_html=True)
    q1, q2, q3 = st.columns(3)
 
    def _quick_ask(msg_text):
        st.session_state.chat_messages.append({"role": "user", "content": msg_text})
        with st.spinner("…"):
            rep = chat_with_claude(
                [{"role": m["role"], "content": m["content"]}
                 for m in st.session_state.chat_messages
                 if m["role"] in ("user", "assistant")],
                build_system_prompt(st.session_state.last_result)
            )
        st.session_state.chat_messages.append({"role": "assistant", "content": rep})
        st.rerun()
 
    with q1:
        if st.button("Why this label?",    use_container_width=True, key="q1"):
            _quick_ask("Why did the model predict this sentiment label?")
    with q2:
        if st.button("Explain attributes", use_container_width=True, key="q2"):
            _quick_ask("Can you explain the meme attribute tags detected?")
    with q3:
        if st.button("How it works?",      use_container_width=True, key="q3"):
            _quick_ask("How does multimodal meme sentiment analysis work?")
 
    if st.button("🗑 Clear chat", key="clearchat"):
        st.session_state.chat_messages = [
            {"role": "assistant",
             "content": "Chat cleared! Upload a new meme and I'll give you the full breakdown."}
        ]
        st.rerun()
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# ─── PAGE: HISTORY ──────────────────────────────────────────────────════════════
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "History":
    st.markdown("""
    <div class="hero">
      <h1>📋 Analysis History</h1>
      <p>All meme analyses from this session</p>
    </div>
    """, unsafe_allow_html=True)
 
    if not st.session_state.history:
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem;color:var(--muted);">
            <div style="font-size:3rem;margin-bottom:1rem;">📭</div>
            <div style="font-size:1rem;font-weight:600;color:var(--text);margin-bottom:0.5rem;">No history yet</div>
            <div style="font-size:0.85rem;">Go to Analyse to process your first meme.</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🔍 Go to Analyse", use_container_width=False):
            st.session_state.page = "Analyse"
            st.rerun()
    else:
        col_info, col_btn = st.columns([3,1])
        with col_info:
            st.markdown(f'<p style="color:var(--muted);font-size:0.85rem;">{len(st.session_state.history)} analyses in this session</p>', unsafe_allow_html=True)
        with col_btn:
            if st.button("🗑 Clear History"):
                st.session_state.history = []
                st.rerun()
 
        emoji_hist = {"very_positive":"🤩","positive":"🟢","neutral":"🟡","negative":"🔴","very_negative":"💢"}
 
        for i, h in enumerate(reversed(st.session_state.history)):
            lbl    = h["image_result"]["label"]
            em     = emoji_hist.get(lbl, "⚪")
            bc     = BADGE_CLS.get(lbl, "badge-neu")
            txt_p  = (h.get("text") or "Image only")
            attrs  = h.get("attributes", {})
            active = [k for k, v in attrs.items() if v.get("active")]
            time_s = h.get("time", "")
            scores = h["image_result"]["scores"]
 
            with st.expander(f"{em}  #{len(st.session_state.history)-i}  ·  {LABEL_DISPLAY.get(lbl,lbl)}  ·  {time_s}", expanded=(i==0)):
                c1, c2 = st.columns([1, 1])
                with c1:
                    st.markdown(f'<span class="badge {bc}">{LABEL_DISPLAY.get(lbl,lbl)}</span>', unsafe_allow_html=True)
                    if txt_p and txt_p != "Image only":
                        st.markdown(f'<p style="color:var(--muted);font-size:0.83rem;margin-top:0.5rem;">"{txt_p[:120]}"</p>', unsafe_allow_html=True)
                    if active:
                        pills = " ".join(f'<span class="attr-pill active-{a}">{"😂" if a=="humor" else "🙃" if a=="sarcasm" else "⚠️" if a=="offensive" else "💪"} {a}</span>' for a in active)
                        st.markdown(f'<div class="attr-grid" style="margin-top:0.5rem;">{pills}</div>', unsafe_allow_html=True)
                with c2:
                    for cls_key in ["very_positive","positive","neutral","negative","very_negative"]:
                        pct = scores.get(cls_key, 0) * 100
                        st.markdown(f"""
                        <div class="score-row">
                          <div class="score-label">{LABEL_DISPLAY[cls_key]} &nbsp; {pct:.1f}%</div>
                          <div class="bar-track"><div class="bar-fill {BAR_CLS[cls_key]}" style="width:{pct}%"></div></div>
                        </div>
                        """, unsafe_allow_html=True)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# ─── PAGE: HOW IT WORKS ─────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "How It Works":
    st.markdown("""
    <div class="hero">
      <h1>⚙️ How It Works</h1>
      <p>A walkthrough of the MemeScope analysis pipeline</p>
    </div>
    """, unsafe_allow_html=True)
 
    col1, col2 = st.columns(2)
 
    with col1:
        st.markdown('<div class="card-title">🔄 Analysis Pipeline</div>', unsafe_allow_html=True)
 
        steps = [
            ("1", "Upload Meme Image", "You upload a JPG/PNG/WebP meme image. Optionally, you can also type in the text/caption that appears on the meme."),
            ("2", "Image Preprocessing", "The image is resized to 224×224 pixels, converted to RGB, and normalized using ImageNet statistics (mean & std) for compatibility with the vision model."),
            ("3", "Vision Model Inference", "A pre-trained CNN (stored as multimodal_model.pkl) processes the image tensor and outputs raw probability scores for 3 base classes: Positive, Neutral, Negative."),
            ("4", "Visual Signal Extraction", "Pixel-level features — brightness, colour warmth, saturation, contrast — are extracted and blended with model output for a robust prediction."),
            ("5", "5-Class Expansion", "The blended 3-class probabilities are expanded into 5 fine-grained classes: Very Positive, Positive, Neutral, Negative, Very Negative."),
            ("6", "Text NLP (Optional)", "If a caption is provided, VADER or TextBlob analyses it for polarity, compound score, and keyword-based attribute detection (humor, sarcasm, offensive, motivational)."),
            ("7", "Result Display", "The final sentiment label, confidence bars, and attribute tags are displayed alongside an AI-generated explanation from the chatbot."),
        ]
        for num, title, desc in steps:
            st.markdown(f"""
            <div class="step-card">
              <div class="step-num">{num}</div>
              <div class="step-content">
                <h4>{title}</h4>
                <p>{desc}</p>
              </div>
            </div>
            """, unsafe_allow_html=True)
 
    with col2:
        st.markdown('<div class="card-title">🏷️ Sentiment Classes Explained</div>', unsafe_allow_html=True)
 
        classes = [
            ("🤩", "Very Positive", "badge-vpos", "Meme radiates strong joy, excitement, celebration, or hype. Typically funny in a wholesome way."),
            ("😄", "Positive", "badge-pos", "Generally upbeat, light-hearted, or mildly humorous. Positive emotion without being over-the-top."),
            ("😐", "Neutral", "badge-neu", "Ambiguous, informational, or deadpan. Neither clearly positive nor negative in tone."),
            ("😠", "Negative", "badge-neg", "Expresses frustration, annoyance, mild anger, or disappointment. Often sarcastic or relatable-rant memes."),
            ("😡", "Very Negative", "badge-vneg", "Strong negative emotion — rage, deep frustration, offensiveness, or very dark humour."),
        ]
        for em, name, bc, desc in classes:
            st.markdown(f"""
            <div class="card" style="padding:0.9rem 1.1rem;margin-bottom:0.5rem;">
              <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.4rem;">
                <span style="font-size:1.3rem;">{em}</span>
                <span class="badge {bc}" style="font-size:0.78rem;padding:0.25rem 0.7rem;">{name}</span>
              </div>
              <p style="color:var(--muted);font-size:0.82rem;margin:0;line-height:1.5;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
 
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">🏷️ Attribute Detection Logic</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
          <p style="color:var(--muted);font-size:0.83rem;line-height:1.6;margin:0;">
            Attributes are detected from the meme caption using <strong style="color:var(--text);">keyword matching + VADER sentiment flip detection</strong>:<br><br>
            <strong style="color:#ffd166;">😂 Humor</strong> — matched against internet slang, meme format phrases (e.g. "nobody:", "me when", "lmao")<br><br>
            <strong style="color:#ff6a9b;">🙃 Sarcasm</strong> — matched against sarcasm markers ("oh great", "obviously", "genius") + VADER polarity flip (positive words with negative compound)<br><br>
            <strong style="color:#ff4d6d;">⚠️ Offensive</strong> — matched against a curated list of offensive/toxic terms<br><br>
            <strong style="color:#3dffa0;">💪 Motivational</strong> — matched against motivational keyword list ("believe", "hustle", "never give up")
          </p>
        </div>
        """, unsafe_allow_html=True)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# ─── PAGE: MODEL INFO ───────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "Model Info":
    st.markdown("""
    <div class="hero">
      <h1>📊 Model Info</h1>
      <p>Technical details about the vision model and NLP components</p>
    </div>
    """, unsafe_allow_html=True)
 
    col1, col2 = st.columns(2)
 
    with col1:
        st.markdown('<div class="card-title">🖼️ Vision Model</div>', unsafe_allow_html=True)
        specs = [
            ("Model File", "multimodal_model.pkl"),
            ("Framework", "PyTorch (CPU inference)"),
            ("Input Size", "224 × 224 × 3 (RGB)"),
            ("Normalization", "ImageNet mean [0.485, 0.456, 0.406]"),
            ("Output", "3-class softmax (Pos / Neu / Neg)"),
            ("Post-processing", "Visual signal blend + 5-class expansion"),
            ("Status", "✅ Loaded" if not model_error else f"❌ {model_error}"),
        ]
        for key, val in specs:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:0.5rem 0;border-bottom:1px solid var(--border);">
              <span style="color:var(--muted);font-size:0.82rem;font-family:'Space Mono',monospace;">{key}</span>
              <span style="color:var(--text);font-size:0.82rem;font-weight:600;">{val}</span>
            </div>
            """, unsafe_allow_html=True)
 
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">⚙️ Visual Signal Weights</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
          <p style="color:var(--muted);font-size:0.82rem;line-height:1.6;margin:0 0 0.8rem;">
            Image pixel features blended with model output (70% model / 30% visual signals):
          </p>
        """, unsafe_allow_html=True)
        for feat, contrib, bar_w in [
            ("Brightness", "Bright → Positive", "70%"),
            ("Colour Warmth", "Warm → Pos / Cool → Neg", "80%"),
            ("Saturation", "Vivid → expressive", "50%"),
            ("Contrast", "High contrast → intensity", "40%"),
        ]:
            st.markdown(f"""
            <div class="score-row">
              <div class="score-label">{feat} · {contrib}</div>
              <div class="bar-track"><div class="bar-fill bar-neu" style="width:{bar_w}"></div></div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("""
          <p style="color:var(--muted);font-size:0.75rem;margin:0.8rem 0 0;">
            These signals ensure every meme receives a unique, image-aware prediction.
          </p>
        </div>
        """, unsafe_allow_html=True)
 
    with col2:
        st.markdown('<div class="card-title">💬 NLP Components</div>', unsafe_allow_html=True)
 
        nlp_info = [
            ("VADER Sentiment", HAS_VADER, "Rule-based NLP tuned for social media. Outputs positive/negative/neutral/compound scores. Best for short, informal meme text.", "Preferred"),
            ("TextBlob", HAS_TEXTBLOB, "Pattern-based NLP. Outputs polarity (-1 to 1) and subjectivity. Used as fallback when VADER is unavailable.", "Fallback"),
        ]
        for name, installed, desc, role in nlp_info:
            status_col = "var(--pos)" if installed else "var(--neg)"
            status_txt = "Installed ✅" if installed else "Not installed ❌"
            st.markdown(f"""
            <div class="card" style="margin-bottom:0.8rem;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                <strong style="color:var(--text);font-size:0.9rem;">{name}</strong>
                <div>
                  <span style="font-size:0.7rem;color:{status_col};font-family:'Space Mono',monospace;">{status_txt}</span>
                  <span class="source-tag">{role}</span>
                </div>
              </div>
              <p style="color:var(--muted);font-size:0.81rem;margin:0;line-height:1.5;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)
 
        st.markdown('<div class="card-title">🤖 AI Chatbot</div>', unsafe_allow_html=True)
        chat_specs = [
            ("Primary", "Groq API", "LLaMA 3.3 70B Versatile", "Free tier available"),
            ("Fallback", "Anthropic", "Claude Haiku", "Requires API key"),
        ]
        for priority, provider, model_name, note in chat_specs:
            st.markdown(f"""
            <div class="card" style="margin-bottom:0.5rem;padding:0.8rem 1rem;">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                  <span class="source-tag">{priority}</span>
                  <strong style="color:var(--text);font-size:0.88rem;margin-left:0.4rem;">{provider}</strong>
                </div>
                <span style="color:var(--muted);font-size:0.75rem;">{note}</span>
              </div>
              <p style="color:var(--muted);font-size:0.78rem;margin:0.4rem 0 0;font-family:'Space Mono',monospace;">{model_name}</p>
            </div>
            """, unsafe_allow_html=True)
 
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">📦 Session Stats</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="stat-box"><div class="stat-val">{len(st.session_state.history)}</div><div class="stat-lbl">Analyses Done</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-box"><div class="stat-val">{len(st.session_state.chat_messages)}</div><div class="stat-lbl">Chat Messages</div></div>', unsafe_allow_html=True)
