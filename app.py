"""SMS Spam / Ham classifier (Streamlit).

What is computed at run time from the saved project files:
  data/data_set_clean.csv, data/common_split_indices.npz, data/SMSSpamCollection,
  artifacts/tfidf_vectorizer.pkl, and the saved models in models/ or artifacts/model/.
That covers the dataset and split facts, the prediction itself, and the score next to every
misclassified message. The comparison tables, the curves and the confusion matrices are the
recorded results of the Task 3 run, embedded below as constants taken from that run's output.
"""

import glob
import html
import math
import os
import re
import string
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

# Keep Streamlit's own toolbar out of the page (menu, deploy, manage app).
st.set_option("client.toolbarMode", "minimal")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "data_set_clean.csv")
SPLIT_NPZ = os.path.join(BASE_DIR, "data", "common_split_indices.npz")
RAW_CSV = os.path.join(BASE_DIR, "data", "SMSSpamCollection")
VECTORIZER_PATH = os.path.join(BASE_DIR, "artifacts", "tfidf_vectorizer.pkl")
MODEL_DIRS = [
    os.path.join(BASE_DIR, "models"),
    os.path.join(BASE_DIR, "artifacts", "model"),
    os.path.join(BASE_DIR, "ML", "project", "models"),
    os.path.join(os.path.dirname(BASE_DIR), "ML", "project", "models"),
]

# The stopword list the project was trained with: nltk english without not / no / nor.
STOPWORDS = frozenset("""
a about above after again against ain all am an and any are aren aren't as at be because been before being below between both but by can couldn couldn't d did didn didn't do does doesn doesn't doing don don't down during each few for from further had hadn hadn't has hasn hasn't have haven haven't having he he'd he'll he's her here hers herself him himself his how i i'd i'll i'm i've if in into is isn isn't it it'd it'll it's its itself just ll m ma me mightn mightn't more most mustn mustn't my myself needn needn't now o of off on once only or other our ours ourselves out over own re s same shan shan't she she'd she'll she's should should've shouldn shouldn't so some such t than that that'll the their theirs them themselves then there these they they'd they'll they're they've this those through to too under until up ve very was wasn wasn't we we'd we'll we're we've were weren weren't what when where which while who whom why will with won won't wouldn wouldn't y you you'd you'll you're you've your yours yourself yourselves
""".split())
PUNCTUATION = str.maketrans("", "", string.punctuation)


def clean_text(text):
    """The project cleaning steps: lowercase, strip punctuation, drop stopwords."""
    words = str(text).lower().translate(PUNCTUATION).split()
    return " ".join(word for word in words if word not in STOPWORDS)


# Scripts the model was never trained on. The dataset is English SMS only.
SCRIPT_RANGES = {
    "Arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "Cyrillic": [(0x0400, 0x04FF), (0x0500, 0x052F)],
    "Greek": [(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    "Hebrew": [(0x0590, 0x05FF)],
    "Chinese": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "Japanese": [(0x3040, 0x309F), (0x30A0, 0x30FF)],
    "Korean": [(0xAC00, 0xD7AF), (0x1100, 0x11FF)],
    "Thai": [(0x0E00, 0x0E7F)],
    "Devanagari": [(0x0900, 0x097F)],
    "Bengali": [(0x0980, 0x09FF)],
    "Tamil": [(0x0B80, 0x0BFF)],
}


def unsupported_script(text):
    """Name of the first non-Latin script found in the text, or None when the text is Latin."""
    for character in str(text):
        code = ord(character)
        for name, spans in SCRIPT_RANGES.items():
            for low, high in spans:
                if low <= code <= high:
                    return name
    return None


CURRENCY_SIGNS = "£$€¥₹"


def text_stats(text):
    """Counts taken from the typed message itself: characters, words, digits, links and so on."""
    raw = str(text)
    letters = [character for character in raw if character.isalpha()]
    capitals = [character for character in letters if character.isupper()]
    counts = {
        "characters": len(raw),
        "words": len(raw.split()),
        "digits": sum(character.isdigit() for character in raw),
        "links": len(re.findall(r"https?://\S+|www\.\S+", raw, flags=re.IGNORECASE)),
        "exclamations": raw.count("!"),
        "capitals": (len(capitals) / len(letters) * 100) if letters else 0.0,
        "currency": sum(character in CURRENCY_SIGNS for character in raw),
    }
    return counts


def weight_model(model_name):
    """The estimator that carries the word weights, unwrapped when the model is a calibrated copy."""
    model = probability_models[model_name]
    if hasattr(model, "coef_"):
        return model
    if hasattr(model, "calibrated_classifiers_"):
        inner = model.calibrated_classifiers_[0]
        if hasattr(inner, "estimator"):
            return inner.estimator
    return None


def word_contributions(model, cleaned, top_n=4):
    """How much each word of this message pushed the model toward spam (positive) or ham (negative)."""
    if model is None or not hasattr(model, "coef_"):
        return None, None
    matrix = vectorizer.transform([cleaned])
    names = vectorizer.get_feature_names_out()
    weights = np.asarray(model.coef_).ravel()
    scored = {}
    for column in matrix.nonzero()[1]:
        scored[names[column]] = float(matrix[0, column] * weights[column])
    spam_side = sorted([item for item in scored.items() if item[1] > 0], key=lambda item: item[1], reverse=True)[:top_n]
    ham_side = sorted([item for item in scored.items() if item[1] < 0], key=lambda item: item[1])[:top_n]
    return spam_side, ham_side


def word_chips(items, side):
    """One small chip per word with the weight it contributed."""
    if not items:
        return '<span class="wnone">no word pushed this way</span>'
    return "".join(
        f'<span class="wchip {side}">{html.escape(word)} <i>{value:+.2f}</i></span>'
        for word, value in items
    )


@st.cache_resource(show_spinner="Loading data, split and vectorizer...")
def load_project():
    df = pd.read_csv(DATA_CSV).set_index("original_index")
    split = np.load(SPLIT_NPZ)
    x_train = df.loc[split["train_idx"], "message_clean"]
    x_test = df.loc[split["test_idx"], "message_clean"]
    y_train = df.loc[split["train_idx"], "y"]
    y_test = df.loc[split["test_idx"], "y"]
    vectorizer = joblib.load(VECTORIZER_PATH)
    X_train = vectorizer.transform(x_train)
    X_test = vectorizer.transform(x_test)
    return df, y_train, y_test, vectorizer, X_train, X_test


def saved_model_paths():
    """Saved model files in models/, artifacts/model/ or ML/project/models/."""
    found = {}
    for folder in MODEL_DIRS:
        if not os.path.isdir(folder):
            continue
        for path in sorted(glob.glob(os.path.join(folder, "*.pkl")) + glob.glob(os.path.join(folder, "*.joblib"))):
            if "vectorizer" in os.path.basename(path).lower():
                continue
            found.setdefault(os.path.splitext(os.path.basename(path))[0], path)
    return found


@st.cache_resource(show_spinner="Loading the saved models...")
def load_models():
    models = {}
    seen = set()
    for name, path in saved_model_paths().items():
        try:
            model = joblib.load(path)
        except Exception as exc:
            st.warning(f"Could not load {os.path.basename(path)}: {exc}")
            continue
        signature = (type(model).__name__, tuple(sorted((k, str(v)) for k, v in model.get_params().items())))
        if signature in seen:
            continue  # same model with the same settings already loaded from another file
        seen.add(signature)
        models[name] = model
    return models


@st.cache_resource(show_spinner="Preparing probabilities...")
def load_probability_models():
    """predict_proba when the saved model has it, otherwise a calibrated copy fitted on the training split."""
    df, y_train, y_test, vectorizer, X_train, X_test = load_project()
    prepared = {}
    for name, model in load_models().items():
        if hasattr(model, "predict_proba"):
            prepared[name] = model
        else:
            calibrated = CalibratedClassifierCV(
                model, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
            calibrated.fit(X_train, y_train)
            prepared[name] = calibrated
    return prepared


@st.cache_data(show_spinner="Reading the task 3 results...")
def task3_results():
    """Model comparison exactly as measured in the task 3 run (same fixed split and TF-IDF)."""
    return TEST_TABLE.copy()


@st.cache_data(show_spinner="Reading the dataset facts...")
def dataset_facts():
    df = pd.read_csv(DATA_CSV).set_index("original_index")
    words = df["message_clean"].str.split().str.len()
    rows = len(df)
    spam = int(df["y"].sum())
    return {"rows": rows, "spam": spam, "ham": rows - spam, "spam_pct": 100 * spam / rows,
            "mean_words": float(words.mean()), "median_words": float(words.median()),
            "min_words": int(words.min()), "max_words": int(words.max())}


@st.cache_data(show_spinner="Re-running the cleaning on the raw file...")
def cleaning_check():
    if not os.path.exists(RAW_CSV):
        return None
    df = pd.read_csv(DATA_CSV).set_index("original_index")
    raw = pd.read_csv(RAW_CSV, sep="\t", header=None, names=["label", "message"]).drop_duplicates()
    raw["original_index"] = raw.index
    raw["recleaned"] = raw["message"].map(clean_text)
    merged = raw.set_index("original_index")["recleaned"].reindex(df.index)
    return int((merged.values == df["message_clean"].values).sum()), len(df)


CSS = """
<style>
:root{
  --green:#22c55e; --green-soft:rgba(34,197,94,.14);
  --bg:#000000; --bar:#000000; --panel:#11161d; --panel-2:#161c24;
  --line:#232a34; --text:#e6edf3; --muted:#8b949e; --input:#3a3f45;
  --boxw:min(78%, 1040px);
}
#MainMenu, footer {visibility:hidden;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"]{background:var(--bg);color:var(--text);}
/* the browser canvas stays black too, so no white strip under the app when the phone keyboard opens */
html,body{background:#000!important;color-scheme:dark;overscroll-behavior:none;}
html,body{overflow-x:hidden!important;max-width:100vw;}
/* Streamlit scrolls inside its own <main>, not the body: pin that one too, so a wide table
   can never slide the whole page sideways. Wide content scrolls inside its own box. */
[data-testid="stMain"]{overflow-x:hidden!important;}
[data-testid="stMainBlockContainer"],.block-container{max-width:100%!important;overflow-x:clip;}
.brand{max-width:calc(100vw - 90px);}
header[data-testid="stHeader"], [data-testid="stDecoration"], [data-testid="stToolbar"], main, .block-container, [data-testid="stMainBlockContainer"]{border:0!important;border-top:0!important;border-bottom:0!important;box-shadow:none!important;}
.block-container{padding-top:78px;padding-bottom:40px;max-width:100%;padding-left:26px;padding-right:26px;}
html, body, [class*="css"]{font-family:'Inter','Segoe UI',system-ui,sans-serif;}

/* top bar: brand + tabs on one row, full width */
header[data-testid="stHeader"]{background:var(--bar)!important;height:56px;border-bottom:0!important;box-shadow:none!important;}
header[data-testid="stHeader"]::after{display:none!important;background:transparent!important;border:0!important;}
hr, [data-testid="stDivider"]{display:none!important;}
header[data-testid="stHeader"] [data-testid="stToolbar"]{color:#8b949e;}
.topbar{position:fixed;top:0;left:0;right:0;height:56px;background:var(--bar);border:0!important;z-index:999970;}
.brand{position:fixed;top:0;left:18px;height:56px;display:flex;align-items:center;gap:10px;z-index:999990;}
.brand svg{width:26px;height:26px;flex:0 0 26px;}
.brand .name{font-size:20px;font-weight:700;letter-spacing:.2px;color:#eef3f8;}
.stTabs [role="tablist"]{position:fixed;top:0;left:auto;right:18px;transform:none;height:56px;display:flex;align-items:center;gap:4px;border:0;background:transparent;z-index:999990;width:auto;}
.stTabs [data-testid="stTab"]{padding:0 20px;height:56px;display:flex;align-items:center;border-radius:0;background:transparent;color:#c6d0da;font-size:15px;cursor:pointer;}
.stTabs [data-testid="stTab"] p{font-size:15px;font-weight:500;}
.stTabs [data-testid="stTab"]:hover{color:#eef3f8;}
.stTabs [data-testid="stTab"][data-selected="true"],
.stTabs [role="tab"][aria-selected="true"]{background:transparent;color:var(--green);box-shadow:inset 0 -3px 0 var(--green);}
.stTabs [data-testid="stTab"][data-selected="true"] p,
.stTabs [role="tab"][aria-selected="true"] p{color:var(--green)!important;font-weight:600;}
.stTabs .react-aria-SelectionIndicator{background:var(--green)!important;height:3px!important;border-radius:0;}
.stTabs [role="tablist"]{border:0!important;border-bottom:0!important;box-shadow:none!important;}
.stTabs [role="tablist"]::before, .stTabs [role="tablist"]::after{display:none!important;}
.stTabs [role="tablist"]>div{background:transparent!important;border:0!important;}
.stTabs [data-baseweb="tab-panel"], .stTabs [role="tabpanel"]{padding-top:0;}

/* search panel: text box with the model picker and settings inside it */
/* the input lives in a bar fixed to the bottom of the screen, above the host badge */
.st-key-panel{position:fixed;left:0;right:0;bottom:84px;z-index:99997;width:auto;max-width:none;margin:0;
  padding:14px 3vw 12px;background:linear-gradient(180deg,rgba(0,0,0,0) 0%,#000 16%,#000 100%);}
.st-key-panel>div{width:100%;max-width:1040px;margin:0 auto;}
/* the cloud "Fork" button and GitHub icon are not part of this app */
.stToolbarActions{display:none!important;}
.st-key-panel [data-testid="stTextArea"],
.st-key-panel [data-testid="stTextAreaRootElement"],
.st-key-panel [data-testid="stTextAreaRootElement"] *{background-color:transparent!important;background-image:none!important;box-shadow:none!important;}
.st-key-panel [data-testid="stTextAreaRootElement"] *::before,
.st-key-panel [data-testid="stTextAreaRootElement"] *::after{background:transparent!important;background-color:transparent!important;box-shadow:none!important;border-color:transparent!important;}
.st-key-panel [data-testid="stTextAreaRootElement"]{background-color:#3f444a!important;border:1px solid #4d535b!important;border-radius:16px!important;height:116px!important;min-height:116px!important;max-height:116px!important;padding:6px 12px 44px!important;overflow:hidden!important;}
.st-key-panel [data-testid="stTextAreaRootElement"] textarea{color:#f1f5f9!important;font-size:16px!important;line-height:1.6!important;padding:8px 8px!important;border:0!important;resize:none!important;height:60px!important;min-height:60px!important;caret-color:var(--green)!important;}
.st-key-panel [data-testid="stTextAreaRootElement"] textarea::placeholder{color:#d5dbe2!important;}
.st-key-controls{position:absolute;right:calc(max(0px, (100vw - 1040px) / 2) + 78px);bottom:26px;width:250px;height:40px;z-index:5;}
/* the send arrow sits inside the box, on the right */
.st-key-sendbtn{position:absolute;right:calc(max(0px, (100vw - 1040px) / 2) + 14px);bottom:26px;width:40px;height:40px;z-index:9;
  pointer-events:none!important;}
.st-key-sendbtn [data-testid="stButton"]{pointer-events:none!important;}
.st-key-sendbtn button{pointer-events:auto!important;}
.st-key-sendbtn [data-testid="stButton"]{width:40px!important;}
.st-key-sendbtn button{width:40px!important;min-width:40px!important;height:40px!important;border-radius:50%!important;
  padding:0!important;display:inline-flex!important;align-items:center!important;justify-content:center!important;}
.st-key-sendbtn button p{display:none!important;}
.st-key-sendbtn button [data-testid="stIconMaterial"]{display:none!important;}
/* the arrow is drawn, not typed, so it stays centred inside the circle */
.st-key-sendbtn button[data-testid="stBaseButton-primary"]{background-color:var(--green)!important;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23081407' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'><path d='M4.5 12h13M11.5 5.5l6.5 6.5-6.5 6.5'/></svg>")!important;
  background-repeat:no-repeat!important;background-position:center center!important;background-size:19px 19px!important;}
.st-key-controls [data-testid="stSelectbox"] .react-aria-ComboBox>div[role="group"]{background:#4a5058!important;border:0!important;border-radius:9px!important;height:40px!important;min-height:40px!important;box-shadow:none!important;}
.st-key-controls [data-testid="stSelectbox"] input{color:#f1f5f9!important;font-weight:600;font-size:14px;}
.st-key-controls [data-testid="stSelectbox"] button{color:#e8eef4!important;}
.st-key-controls [data-testid="stPopoverButton"]{background:#4a5058!important;border:0!important;border-radius:9px!important;height:40px!important;width:40px!important;min-height:40px!important;color:#f1f5f9!important;}
.st-key-controls [data-testid="stPopoverButton"]:hover{background:#59606a!important;color:#ffffff!important;}

/* scan button: small, right aligned, green */
[data-testid="stButton"]{width:fit-content;margin-left:auto;}
[data-testid="stBaseButton-primary"]{background:var(--green)!important;color:#ffffff!important;border:0!important;border-radius:8px!important;height:42px!important;width:auto!important;min-width:0!important;padding:0 16px!important;box-shadow:none!important;}
[data-testid="stBaseButton-primary"]:hover{background:#2ee06a!important;color:#06170c!important;}
[data-testid="stBaseButton-primary"] p{font-size:17px;font-weight:800;color:#ffffff!important;}

/* result */
.st-key-resultbox{width:var(--boxw);max-width:1040px;margin:0 auto;}
.result{position:relative;top:-16px;max-width:none;margin:0 auto;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:18px 24px 20px;}
/* the card and the page pick up a faint tint from the verdict: red for spam, green for ham */
.result.spam{background:#2b1116!important;border-color:rgba(248,113,113,.50)!important;}
.result.ham{background:#0c2417!important;border-color:rgba(34,197,94,.50)!important;}
/* a coloured strip on top of the card so the verdict reads before the text does */
.result::before{content:"";position:absolute;left:-1px;right:-1px;top:-1px;height:3px;border-radius:16px 16px 0 0;}
.result.spam::before{background:linear-gradient(90deg,#ef4444,#f87171);}
.result.ham::before{background:linear-gradient(90deg,#16a34a,#22c55e);}
html:has(.result.spam), body:has(.result.spam), body:has(.result.spam) [data-testid="stApp"],
body:has(.result.spam) [data-testid="stAppViewContainer"], body:has(.result.spam) [data-testid="stMain"],
body:has(.result.spam) .topbar, body:has(.result.spam) header[data-testid="stHeader"]{background:#200b10!important;}
html:has(.result.ham), body:has(.result.ham), body:has(.result.ham) [data-testid="stApp"],
body:has(.result.ham) [data-testid="stAppViewContainer"], body:has(.result.ham) [data-testid="stMain"],
body:has(.result.ham) .topbar, body:has(.result.ham) header[data-testid="stHeader"]{background:#071a10!important;}
body:has(.result.spam) .st-key-panel{background:linear-gradient(180deg,rgba(32,11,16,0) 0%,#200b10 16%,#200b10 100%)!important;}
body:has(.result.ham) .st-key-panel{background:linear-gradient(180deg,rgba(7,26,16,0) 0%,#071a10 16%,#071a10 100%)!important;}
.result .top{display:flex;align-items:center;gap:26px;}
.gaugewrap{flex:0 0 208px;width:208px;text-align:center;}
.gauge{display:block;width:208px;height:auto;}
.gauge .track{fill:none;stroke:#1d242d;stroke-width:13;stroke-linecap:round;}
.gauge .arc{fill:none;stroke:url(#gaugeGrad);stroke-width:13;stroke-linecap:round;animation:arcfill .8s cubic-bezier(.22,.61,.36,1) forwards;}
.gauge .tick{stroke:#cbd5e1;stroke-width:2;opacity:.55;}
.gauge .needle{stroke:#e6edf3;stroke-width:2.6;stroke-linecap:round;}
.gauge .knob{fill:#ffffff;}
.gauge .hub{fill:#e6edf3;}
.gv{font-size:30px;font-weight:800;color:#f3f7fa;line-height:1;margin-top:6px;}
.gv span{font-size:15px;font-weight:700;color:var(--muted);margin-left:1px;}
.glabel{font-size:10.5px;letter-spacing:.7px;text-transform:uppercase;color:var(--muted);margin-top:5px;}
.result .meta{flex:1 1 auto;min-width:0;}
.verdict{display:flex;align-items:center;gap:14px;margin-bottom:12px;}
.thr{color:var(--muted);font-size:12.5px;}
.chip{font-size:16px;font-weight:700;padding:6px 15px;border-radius:999px;letter-spacing:.2px;line-height:1.4;}
.chip.spam{background:rgba(248,113,113,.26);color:#fecaca;border:1px solid rgba(248,113,113,.55);}
.chip.ham{background:rgba(34,197,94,.26);color:#bbf7d0;border:1px solid rgba(34,197,94,.55);}
.result .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;}
.st{background:var(--panel-2);border:1px solid var(--line);border-radius:11px;padding:8px 11px;min-width:0;}
.st b{display:block;font-size:17px;font-weight:700;color:#f3f7fa;line-height:1.3;}
.st span{display:block;font-size:10.5px;color:var(--muted);letter-spacing:.2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.words{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:16px;border-top:1px solid var(--line);padding-top:14px;}
.wcol h4{margin:0 0 9px;font-size:11px;font-weight:700;letter-spacing:.7px;text-transform:uppercase;color:var(--muted);}
.wchip{display:inline-flex;align-items:baseline;gap:6px;font-size:12.5px;padding:4px 9px;border-radius:999px;margin:0 5px 5px 0;border:1px solid;}
.wchip.spam{background:rgba(248,113,113,.1);border-color:rgba(248,113,113,.26);color:#fca5a5;}
.wchip.ham{background:rgba(34,197,94,.1);border-color:rgba(34,197,94,.26);color:#86efac;}
.wchip i{font-style:normal;font-size:11px;opacity:.85;}
.wnone{font-size:12.5px;color:var(--muted);}
.result details{margin-top:0;border-top:1px solid var(--line);padding-top:12px;}
.result summary{cursor:pointer;color:#8b949e;font-size:13px;list-style:none;display:flex;align-items:center;gap:8px;}
.result summary::-webkit-details-marker{display:none;}
.result summary::before{content:"";width:6px;height:6px;border-right:1.6px solid currentColor;border-bottom:1.6px solid currentColor;transform:rotate(-45deg);transition:transform .15s;margin-left:2px;}
.result details[open] summary::before{transform:rotate(45deg);}
.result pre{margin:10px 0 0;background:#0b0f14;border:1px solid var(--line);border-radius:10px;padding:12px 14px;color:#cbd5e1;font-size:12.5px;line-height:1.6;white-space:pre-wrap;word-break:break-word;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}

@media (max-width:1200px){:root{--boxw:min(88%, 900px);}}
@media (max-width:820px){:root{--boxw:94%;} .brand .name{font-size:17px;} .stTabs [data-testid="stTab"]{padding:0 10px;} .stTabs [data-testid="stTab"] p{font-size:13.5px;}}

/* content cards */
.card{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:20px 22px;margin:0 auto 18px;max-width:1100px;}
.card h3{margin:0 0 14px;font-size:16px;font-weight:700;color:#f3f7fa;}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;}
.stat{background:var(--panel-2);border:1px solid var(--line);border-radius:14px;padding:16px;}
.stat .k{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;}
.stat .v{font-size:26px;font-weight:800;color:#f3f7fa;margin-top:6px;}
.dist{display:grid;gap:10px;margin-top:18px;}
.dist .line{display:flex;align-items:center;gap:12px;font-size:13px;color:var(--muted);}
.dist .track{flex:1;height:10px;background:#1d242d;border-radius:999px;overflow:hidden;}
.dist .fill{display:block;height:100%;border-radius:999px;}
ol.steps{margin:0;padding-left:20px;color:#cbd5e1;font-size:14px;line-height:1.85;}
ol.steps code{background:#1a212a;border:1px solid var(--line);border-radius:6px;padding:1px 6px;color:#9fe6b8;font-size:12.5px;}
.note{color:var(--muted);font-size:13px;margin-top:12px;line-height:1.6;}
.chart{width:100%;max-width:640px;height:auto;display:block;margin:0 auto;}
.chart .grid{stroke:#1b212a;stroke-width:1;}
.chart .axis{stroke:#39424f;stroke-width:1.2;}
.chart .diag{stroke:#4b5563;stroke-width:1;stroke-dasharray:4 4;}
.chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round;}
.chart .tick{fill:#7d8794;font-size:10px;text-anchor:middle;}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin-top:10px;font-size:12.5px;color:#cbd5e1;justify-content:center;}
.legend .lg{display:inline-flex;align-items:center;gap:7px;}
.legend i{width:12px;height:3px;border-radius:2px;display:inline-block;}
.cgrid{display:grid;grid-template-columns:1fr 1fr;gap:10px;max-width:640px;margin:0 auto;}
.cm{background:var(--panel-2);border:1px solid var(--line);border-radius:12px;padding:14px 16px;}
.cm b{display:block;font-size:24px;font-weight:800;color:#f3f7fa;line-height:1.2;}
.cm span{display:block;font-size:12px;color:#9aa7b6;margin-top:3px;}
.cm i{display:block;font-style:normal;font-size:11px;color:#6b7684;margin-top:6px;}
.cm.bad{border-color:rgba(248,113,113,.28);}
.cm.good{border-color:rgba(34,197,94,.28);}
table.tbl{width:100%;border-collapse:collapse;font-size:13px;}
table.tbl th{text-align:left;padding:8px 12px;color:#9aa7b6;font-weight:700;border-bottom:1px solid var(--line);font-size:12px;text-transform:uppercase;letter-spacing:.5px;}
table.tbl td{padding:7px 12px;color:#e6edf3;border-bottom:1px solid #1b212a;}
table.tbl tr:last-child td{border-bottom:0;}
table.tbl td:first-child{color:#f3f7fa;font-weight:600;}
table.tbl tr:hover td{background:#151b23;}
table.tbl.err td.msg{max-width:560px;white-space:normal;line-height:1.5;color:#cbd5e1;}
table.tbl.err td.num{font-variant-numeric:tabular-nums;color:#f3f7fa;font-weight:600;}
table.tbl.err td{padding:9px 12px;vertical-align:top;}
/* a wide table scrolls inside its own card: the page never moves sideways */
.tblwrap{width:100%;max-width:100%;overflow-x:auto;overflow-y:hidden;overscroll-behavior-x:contain;
  -webkit-overflow-scrolling:touch;scrollbar-width:thin;scrollbar-color:#39424f transparent;}
.tblwrap::-webkit-scrollbar{height:6px;}
.tblwrap::-webkit-scrollbar-track{background:transparent;}
.tblwrap::-webkit-scrollbar-thumb{background:#39424f;border-radius:3px;}
.tblwrap table.tbl{width:100%;margin:0;}
.ex{font-size:11px;font-weight:800;padding:2px 8px;border-radius:999px;letter-spacing:.4px;}
.ex.fp{background:rgba(248,113,113,.16);color:#f87171;}
.ex.fn{background:rgba(250,204,21,.16);color:#facc15;}

/* popover body + slider */
[data-testid="stPopoverBody"]{background:var(--panel)!important;border:1px solid var(--line)!important;border-radius:14px!important;}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] p{color:var(--green)!important;font-weight:700;}
[data-testid="stSlider"] [role="group"]>div>div:first-child{background:var(--green)!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--green)!important;}
[data-testid="stSlider"] [data-testid="stSliderTickBar"] p{color:#5f6b78!important;font-size:11px!important;}
[data-testid="stExpander"] details{background:var(--panel)!important;border:1px solid var(--line)!important;border-radius:12px!important;}
[data-testid="stExpander"] summary{color:var(--text)!important;}
[data-testid="stExpander"] svg{color:var(--muted)!important;}
[data-testid="stCode"] pre{background:#0f141b!important;border:1px solid var(--line)!important;border-radius:12px!important;}
[data-testid="stAlert"]{background:#1a212a!important;border:1px solid var(--line)!important;color:var(--text)!important;}
[data-testid="stCaptionContainer"] p{color:var(--muted)!important;font-size:12.5px!important;}

/* ---- streamlit menu stays visible at the top right ---- */
[data-testid="stMainMenu"], [data-testid="stMainMenuButton"]{visibility:visible!important;opacity:1!important;}
[data-testid="stMainMenuButton"] button{color:#8b949e!important;}
[data-testid="stMainMenuButton"]:hover button{color:#e6edf3!important;}

/* ---- settings button: a real material icon, no emoji font needed ---- */
.st-key-controls [data-testid="stPopover"] button{
  background:#4a5058!important;border:0!important;border-radius:9px!important;
  width:40px!important;min-width:40px!important;height:40px!important;min-height:40px!important;
  display:flex!important;align-items:center!important;justify-content:center!important;padding:0!important;}
.st-key-controls [data-testid="stPopover"] button:hover{background:#59606a!important;}
/* keep the icon, hide only the label text */
.st-key-controls [data-testid="stPopover"] button [data-testid="stMarkdownContainer"],
.st-key-controls [data-testid="stPopover"] button .stMarkdownEllipsis{display:none!important;}
.st-key-controls [data-testid="stPopover"] button [data-testid="stIconMaterial"]{font-size:19px!important;color:#f1f5f9!important;visibility:visible!important;display:inline-flex!important;}
/* drop the expand chevron so the box stays a clean 40x40 */
.st-key-controls [data-testid="stPopover"] button > div > div[aria-hidden="true"]{display:none!important;}
.st-key-controls [data-testid="stPopover"] button > div{display:flex!important;align-items:center!important;justify-content:center!important;gap:0!important;}
/* the inner wrappers collapse to zero on phones, so pin them */
.st-key-controls [data-testid="stPopover"] > div,
.st-key-controls [data-testid="stPopover"] > div > div,
.st-key-controls [data-testid="stPopover"] span[data-testid="stTooltipHoverTarget"]{
  width:40px!important;min-width:40px!important;height:40px!important;min-height:40px!important;
  display:flex!important;align-items:center!important;justify-content:center!important;}
/* the gear's "Settings" tooltip is not needed and squeezes into the row */
[data-testid="stTooltipContent"], [role="tooltip"]{display:none!important;}

/* ---- prediction page: content sits lower, page never scrolls ---- */
/* only the prediction panel is locked to the screen; the other tabs scroll normally */
[role="tabpanel"]:has(.st-key-panel){overflow-y:auto!important;overflow-x:hidden!important;scrollbar-width:none;}
[role="tabpanel"]:has(.st-key-panel){display:flex;flex-direction:column;justify-content:flex-start;height:auto;min-height:calc(100vh - 174px);min-height:calc(100dvh - 174px);padding-top:18px;padding-bottom:214px;}
[role="tabpanel"]:has(.st-key-panel)>div{flex:0 0 auto!important;}
[role="tabpanel"]:has(.st-key-panel){gap:0!important;}
[role="tabpanel"]:has(.st-key-panel)>div{gap:0!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-panel{gap:0!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-panel{margin-top:0;margin-bottom:0;}
/* the whole block sits at the bottom of the screen: results fill the free space above and never move the search box */
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox{height:auto;min-height:0;max-height:none;margin-bottom:40px;display:block;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox:not(:has(.result)):not(:has([data-testid="stAlert"])) .stMarkdown{display:flex;align-items:center;justify-content:center;min-height:120px;border:1px dashed #3b4148;border-radius:14px;background:rgba(255,255,255,.012);}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox .slot{width:100%;margin:0;text-align:center;color:#8b949e;font-size:13.5px;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox:has(.result) .slot,
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox:has([data-testid="stAlert"]) .slot{display:none;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stElementContainer"],
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox .stMarkdown,
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox .stMarkdown>div,
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stMarkdownContainer"]{height:auto!important;max-height:none!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stAlert"]{background:#201c11!important;border:1px solid rgba(250,204,21,.32)!important;border-radius:14px!important;padding:14px 18px!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stAlert"] p{color:#f2e7c6!important;font-size:14.5px!important;line-height:1.55!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stAlert"] svg{color:#facc15!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-panel [data-testid="stTextAreaRootElement"]{overflow:hidden!important;}

/* ---- phones: the five tabs collapse into one menu button ---- */
.tabburger,.tabmenu,.tabscrim{display:none;}
@media (max-width:640px){
  .stTabs [role="tablist"]{display:none!important;}
  .tabburger{display:inline-flex;align-items:center;justify-content:center;position:fixed;top:16px;right:14px;
    width:30px;height:28px;padding:0;background:transparent;border:0;color:#c6d0da;z-index:999995;cursor:pointer;}
  .tabburger b{display:none;}
  .tabburger .bars{display:inline-flex;flex-direction:column;gap:4px;}
  .tabburger .bars i{display:block;width:17px;height:2px;border-radius:2px;background:#c6d0da;}
  .tabscrim{display:none;position:fixed;inset:0;background:rgba(0,0,0,.5);z-index:999994;}
  .tabscrim.open{display:block;}
  .tabmenu{display:block;position:fixed;top:0;right:0;height:100vh;width:272px;max-width:84vw;z-index:999996;
    background:#0d1218;border-left:1px solid #232a34;box-shadow:-18px 0 44px rgba(0,0,0,.6);
    padding:60px 10px 14px;overflow-y:auto;transform:translateX(103%);transition:transform .22s ease;}
  .tabmenu.open{transform:none;}
  .tabmenu .tabclose{position:absolute;top:12px;right:12px;width:34px;height:34px;padding:0;border:0;border-radius:9px;
    background:#1a2029;cursor:pointer;}
  .tabmenu .tabclose:before,.tabmenu .tabclose:after{content:"";position:absolute;left:9px;top:16px;width:16px;height:2px;
    border-radius:2px;background:#c6d0da;}
  .tabmenu .tabclose:before{transform:rotate(45deg);}
  .tabmenu .tabclose:after{transform:rotate(-45deg);}
  .tabmenu button{display:block;width:100%;text-align:left;background:transparent;border:0;border-radius:9px;
    color:#c6d0da;font-size:14px;padding:11px 12px;cursor:pointer;}
  .tabmenu button.active{color:var(--green);font-weight:700;background:rgba(34,197,94,.12);}
}

/* ---- tablet and phone: the header stacks, nothing overlaps or gets cut ---- */
@media (max-width:820px){
  .brand{left:14px;}
  .brand .name{font-size:17px;}
  .stTabs [data-testid="stTab"]{padding:0 10px;}
  .stTabs [data-testid="stTab"] p{font-size:13px;}
  .st-key-controls{width:220px;}
}
@media (max-width:640px){
  :root{--boxw:92%;}
  .brand{height:50px;left:12px;gap:8px;}
  .brand svg{width:22px;height:22px;flex:0 0 22px;}
  .brand .name{font-size:16px;}
  .stTabs [role="tablist"]{top:50px;left:0;right:0;transform:none;justify-content:center;height:46px;gap:0;}
  .stTabs [data-testid="stTab"]{height:46px;padding:0 3px;}
  .stTabs [data-testid="stTab"] p{font-size:10.5px;letter-spacing:-.1px;}
  .block-container{padding-top:112px!important;padding-left:14px;padding-right:14px;}
  [role="tabpanel"]:has(.st-key-panel){height:auto;min-height:calc(100dvh - 160px);padding-top:12px;padding-bottom:252px;}
  [role="tabpanel"]:has(.st-key-panel) .st-key-resultbox{margin-bottom:12px;}
  [role="tabpanel"]:has(.st-key-panel) .st-key-resultbox:not(:has(.result)):not(:has([data-testid="stAlert"])) .stMarkdown{min-height:120px;}
  [role="tabpanel"]:has(.st-key-panel) .st-key-resultbox .slot{font-size:12.5px;}
  .st-key-panel{bottom:70px!important;}
  .st-key-panel [data-testid="stTextAreaRootElement"]{height:152px!important;min-height:152px!important;max-height:152px!important;padding:6px 10px 62px!important;}
  .st-key-panel [data-testid="stTextAreaRootElement"] textarea{height:90px!important;min-height:90px!important;font-size:15px!important;}
  .st-key-controls{left:calc(3vw + 10px);right:calc(3vw + 82px);bottom:26px;width:auto;}
  .st-key-sendbtn{right:calc(3vw + 14px)!important;bottom:26px!important;}
  .st-key-controls [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:10px!important;align-items:center;justify-content:flex-start!important;width:100%!important;}
  .st-key-controls [data-testid="stColumn"]{width:auto!important;min-width:0!important;flex:0 1 auto!important;}
  .st-key-controls [data-testid="stColumn"]:first-child{flex:0 1 172px!important;max-width:172px!important;}
  .st-key-controls [data-testid="stColumn"]:last-child{flex:0 0 40px!important;}
  .st-key-controls [data-testid="stPopover"]{width:40px!important;}

  .card{padding:16px;}
  .result{padding:10px 12px 12px;top:-10px;}
  .result .top{flex-direction:column;gap:2px;}
  .gaugewrap{flex:0 0 auto;width:108px;}
  .gauge{width:108px;}
  .gv{font-size:17px;margin-top:2px;}
  .glabel{font-size:9px;margin-top:2px;}
  .verdict{gap:8px;margin-bottom:4px;justify-content:center;flex-wrap:wrap;}
  .chip{font-size:14px;padding:5px 12px;}
  .thr{font-size:11px;}
  .result .stats{grid-template-columns:repeat(4,1fr);gap:3px;}
  .st{padding:3px 5px;border-radius:8px;}
  .st b{font-size:13px;}
  .st span{font-size:9px;letter-spacing:0;}
  .words{grid-template-columns:1fr;gap:4px;margin-top:6px;padding-top:6px;}
  .result details{padding-top:8px;}
  .wcol h4{display:inline;margin:0 6px 0 0;font-size:10px;}
  .wchip{font-size:10.5px;padding:2px 6px;margin:0 3px 3px 0;}
  .stats{grid-template-columns:repeat(2,1fr);gap:10px;}
  .stat .v{font-size:22px;}
  /* tables: tighter cells on a phone, and the box itself scrolls, never the page */
  .tblwrap{margin:0 -2px;}
  table.tbl{font-size:11.5px;}
  table.tbl th{padding:6px 7px;font-size:9.5px;letter-spacing:.1px;}
  table.tbl td{padding:6px 7px;}
  table.tbl.err td{padding:7px 7px;}
  table.tbl.err td.msg{max-width:190px;overflow-wrap:anywhere;}
}
</style>
"""

HEADER_HTML = """
<div class="topbar"></div>
<div class="brand">
  <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M12 2.2l7.2 3v6.1c0 4.5-3 8.5-7.2 10.3-4.2-1.8-7.2-5.8-7.2-10.3V5.2l7.2-3z" fill="#22c55e"/>
    <path d="M8.4 12.1l2.5 2.5 4.7-5" stroke="#06170c" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  <span class="name">Spam Detecting</span>
</div>
"""

STEPS_HTML = """
<div class="card">
  <h3>Cleaning &amp; preprocessing</h3>
  <ol class="steps">
    <li>Read the official UCI file <code>data/SMSSpamCollection</code> (dataset 228).</li>
    <li>Drop fully duplicated messages.</li>
    <li>Lowercase the text.</li>
    <li>Remove all punctuation marks.</li>
    <li>Remove English stopwords, keeping <code>not</code>, <code>no</code> and <code>nor</code>.</li>
    <li>Drop messages that become empty after cleaning.</li>
    <li>Fixed 80/20 split with stratify and <code>random_state=42</code>; the indices are stored in <code>data/common_split_indices.npz</code>.</li>
    <li>TF-IDF (unigram) fitted on the training split only and saved in <code>artifacts/tfidf_vectorizer.pkl</code>.</li>
  </ol>
  {check}
</div>
"""


def table_html(frame):
    frame = frame.rename_axis(None)
    table = frame.to_html(classes="tbl", border=0, float_format=lambda value: f"{value:.4f}")
    # the scroll box keeps a table wider than the phone inside its own card instead of moving the page
    return f'<div class="tblwrap">{table}</div>' 


# The 14 misclassified messages of the deployed rule: the calibrated LinearSVC at threshold 0.40
# (7 false positives, 7 false negatives). These are the rows printed in the Task 3 notebook,
# Part 8. The score shown next to each row is recomputed at run time from the saved model.
MISCLASSIFIED = [
    {"message": 'waiting machan call free', "actual": 0, "predicted": 1, "tag": 'FP'},
    {"message": 'check choose babe videos smsshsexnetun fgkslpopw fgkslpo', "actual": 1, "predicted": 0, "tag": 'FN'},
    {"message": 'call', "actual": 0, "predicted": 1, "tag": 'FP'},
    {"message": 'free nowcan call', "actual": 0, "predicted": 1, "tag": 'FP'},
    {"message": 'missed call alert numbers called left no message 07008009200', "actual": 1, "predicted": 0, "tag": 'FN'},
    {"message": 'datingi two started sent text talk sport radio last week connection think coincidence', "actual": 1, "predicted": 0, "tag": 'FN'},
    {"message": 'ringtoneking 84484', "actual": 1, "predicted": 0, "tag": 'FN'},
    {"message": 'hi lucy hubby meetins day fri b alone hotel u fancy cumin pls leave msg 2day 09099726395 lucy x calls£1minmobsmorelkpobox177hp51fl', "actual": 1, "predicted": 0, "tag": 'FN'},
    {"message": 'simpsons movie released july 2007 name band died start film agreen day bblue day cred day send b c', "actual": 1, "predicted": 0, "tag": 'FN'},
    {"message": 'free call pa', "actual": 0, "predicted": 1, "tag": 'FP'},
    {"message": 'latest news police station toilet stolen cops nothing go', "actual": 1, "predicted": 0, "tag": 'FN'},
    {"message": 'heygreat dealfarm tour 9am 5pm 95pax 50 deposit 16 may', "actual": 0, "predicted": 1, "tag": 'FP'},
    {"message": 'text doesnt reply let know log', "actual": 0, "predicted": 1, "tag": 'FP'},
    {"message": 'road cant txt', "actual": 0, "predicted": 1, "tag": 'FP'},
]

@st.cache_data(show_spinner=False)
def error_examples_html():
    """The 14 errors of the deployed rule (calibrated LinearSVC at 0.40), scored again now."""
    table = pd.DataFrame(MISCLASSIFIED)
    name = next(iter(probability_models))
    probability = probability_models[name].predict_proba(
        vectorizer.transform(table["message"].astype(str)))[:, 1]
    table["score"] = probability
    agrees = int(((probability >= 0.40).astype(int) == table["predicted"]).sum())
    rows = []
    for _, row in table.iterrows():
        actual = "Spam" if int(row["actual"]) == 1 else "Ham"
        predicted = "Spam" if int(row["predicted"]) == 1 else "Ham"
        rows.append(
            f'<tr><td><span class="ex {row["tag"].lower()}">{row["tag"]}</span></td>'
            f'<td class="msg">{html.escape(str(row["message"]))}</td>'
            f'<td>{actual}</td><td>{predicted}</td><td class="num">{row["score"]:.3f}</td></tr>'
        )
    head = ('<thead><tr><th>Type</th><th>Message</th><th>Actual</th>'
            '<th>Predicted</th><th>Spam probability</th></tr></thead>')
    table_html_string = ('<div class="tblwrap"><table class="tbl err">' + head + "<tbody>"
                         + "".join(rows) + "</tbody></table></div>")
    return (table_html_string
            + f'<div class="note">Recomputed now: {agrees} of {len(table)} decisions match the recorded ones '
              f'at threshold 0.40.</div>')


# ---- Recorded results of the Task 3 run (same fixed split and TF-IDF as the notebook) ----
# The numbers below are the printed results of Task3_Full_Version_with_sections.ipynb, embedded as
# constants so the app never reads a comparison file at run time. Precision and F1 are computed from
# the counts; everything else is the notebook's own output.


TEST_TABLE = pd.DataFrame([
    {"Model": "LinearSVC", "TP": 118, "FP": 3, "TN": 900, "FN": 13, "Sensitivity": 0.9008, "Specificity": 0.9967, "ROC-AUC": 0.9936, "Accuracy": 0.9845},
    {"Model": "RandomForest", "TP": 106, "FP": 1, "TN": 902, "FN": 25, "Sensitivity": 0.8092, "Specificity": 0.9989, "ROC-AUC": 0.9859, "Accuracy": 0.9749},
    {"Model": "MultinomialNB", "TP": 98, "FP": 0, "TN": 903, "FN": 33, "Sensitivity": 0.7481, "Specificity": 1.0000, "ROC-AUC": 0.9813, "Accuracy": 0.9681},
    {"Model": "DecisionTree", "TP": 90, "FP": 27, "TN": 876, "FN": 41, "Sensitivity": 0.6870, "Specificity": 0.9701, "ROC-AUC": 0.8286, "Accuracy": 0.9342},
    {"Model": "LogisticRegression", "TP": 85, "FP": 4, "TN": 899, "FN": 46, "Sensitivity": 0.6489, "Specificity": 0.9956, "ROC-AUC": 0.9913, "Accuracy": 0.9516},
    {"Model": "KNN", "TP": 79, "FP": 0, "TN": 903, "FN": 52, "Sensitivity": 0.6031, "Specificity": 1.0000, "ROC-AUC": 0.9444, "Accuracy": 0.9497},
]).set_index("Model")

TEST_TABLE["Precision"] = TEST_TABLE["TP"] / (TEST_TABLE["TP"] + TEST_TABLE["FP"])
TEST_TABLE["F1"] = 2 * TEST_TABLE["TP"] / (2 * TEST_TABLE["TP"] + TEST_TABLE["FP"] + TEST_TABLE["FN"])
TEST_TABLE = TEST_TABLE[["TP", "FP", "TN", "FN", "Sensitivity", "Specificity", "Precision", "F1", "Accuracy", "ROC-AUC"]].round(4)



CV_TABLE = pd.DataFrame([
    {"Model": "LinearSVC", "CV F1 Mean": 0.8747, "CV F1 Std": 0.0226, "CV ROC-AUC Mean": 0.9859},
    {"Model": "RandomForest", "CV F1 Mean": 0.8410, "CV F1 Std": 0.0157, "CV ROC-AUC Mean": 0.9823},
    {"Model": "MultinomialNB", "CV F1 Mean": 0.7542, "CV F1 Std": 0.0404, "CV ROC-AUC Mean": 0.9793},
    {"Model": "DecisionTree", "CV F1 Mean": 0.8015, "CV F1 Std": 0.0312, "CV ROC-AUC Mean": 0.8709},
    {"Model": "LogisticRegression", "CV F1 Mean": 0.6408, "CV F1 Std": 0.0174, "CV ROC-AUC Mean": 0.9817},
    {"Model": "KNN", "CV F1 Mean": 0.7143, "CV F1 Std": 0.0294, "CV ROC-AUC Mean": 0.9283},
]).set_index("Model").round(4)



GRID_TABLE = pd.DataFrame([
    {"C": 0.01, "CV F1 Mean": 0.0000, "CV F1 Std": 0.0000},
    {"C": 0.1, "CV F1 Mean": 0.7034, "CV F1 Std": 0.0128},
    {"C": 1.0, "CV F1 Mean": 0.8747, "CV F1 Std": 0.0226},
    {"C": 10.0, "CV F1 Mean": 0.8864, "CV F1 Std": 0.0223},
    {"C": 100.0, "CV F1 Mean": 0.8851, "CV F1 Std": 0.0255},
]).set_index("C")



THRESHOLD_TABLE = pd.DataFrame([
    {"Threshold": 0.1, "TP": 128, "FP": 41, "FN": 3, "Sensitivity": 0.9771, "Specificity": 0.9546, "Precision": 0.7574, "F1": 0.8533},
    {"Threshold": 0.2, "TP": 126, "FP": 21, "FN": 5, "Sensitivity": 0.9618, "Specificity": 0.9767, "Precision": 0.8571, "F1": 0.9065},
    {"Threshold": 0.3, "TP": 125, "FP": 10, "FN": 6, "Sensitivity": 0.9542, "Specificity": 0.9889, "Precision": 0.9259, "F1": 0.9398},
    {"Threshold": 0.4, "TP": 124, "FP": 7, "FN": 7, "Sensitivity": 0.9466, "Specificity": 0.9922, "Precision": 0.9466, "F1": 0.9466},
    {"Threshold": 0.5, "TP": 122, "FP": 6, "FN": 9, "Sensitivity": 0.9313, "Specificity": 0.9934, "Precision": 0.9531, "F1": 0.9421},
    {"Threshold": 0.6, "TP": 121, "FP": 4, "FN": 10, "Sensitivity": 0.9237, "Specificity": 0.9956, "Precision": 0.9680, "F1": 0.9453},
    {"Threshold": 0.7, "TP": 117, "FP": 3, "FN": 14, "Sensitivity": 0.8931, "Specificity": 0.9967, "Precision": 0.9750, "F1": 0.9323},
    {"Threshold": 0.8, "TP": 113, "FP": 2, "FN": 18, "Sensitivity": 0.8626, "Specificity": 0.9978, "Precision": 0.9826, "F1": 0.9187},
    {"Threshold": 0.9, "TP": 108, "FP": 1, "FN": 23, "Sensitivity": 0.8244, "Specificity": 0.9989, "Precision": 0.9908, "F1": 0.9000},
]).set_index("Threshold")



TRAIN_TEST_TABLE = pd.DataFrame([
    {"Model": "DecisionTree", "Train Sensitivity": 1.0000, "Test Sensitivity": 0.6870, "Train Accuracy": 1.0000, "Test Accuracy": 0.9342, "Sensitivity Gap": 0.3130, "Accuracy Gap": 0.0658},
    {"Model": "RandomForest", "Train Sensitivity": 1.0000, "Test Sensitivity": 0.8092, "Train Accuracy": 1.0000, "Test Accuracy": 0.9749, "Sensitivity Gap": 0.1908, "Accuracy Gap": 0.0251},
    {"Model": "LinearSVC", "Train Sensitivity": 0.9962, "Test Sensitivity": 0.9008, "Train Accuracy": 0.9995, "Test Accuracy": 0.9845, "Sensitivity Gap": 0.0954, "Accuracy Gap": 0.0150},
    {"Model": "MultinomialNB", "Train Sensitivity": 0.8027, "Test Sensitivity": 0.7481, "Train Accuracy": 0.9751, "Test Accuracy": 0.9681, "Sensitivity Gap": 0.0546, "Accuracy Gap": 0.0070},
    {"Model": "LogisticRegression", "Train Sensitivity": 0.6992, "Test Sensitivity": 0.6489, "Train Accuracy": 0.9606, "Test Accuracy": 0.9516, "Sensitivity Gap": 0.0504, "Accuracy Gap": 0.0089},
    {"Model": "KNN", "Train Sensitivity": 0.6437, "Test Sensitivity": 0.6031, "Train Accuracy": 0.9550, "Test Accuracy": 0.9497, "Sensitivity Gap": 0.0406, "Accuracy Gap": 0.0053},
]).set_index("Model")



ENSEMBLE_TABLE = pd.DataFrame([
    {"Model": "Stacking", "TP": 119, "FP": 2, "TN": 901, "FN": 12, "Sensitivity": 0.9084, "Specificity": 0.9978, "ROC-AUC": 0.9925},
    {"Model": "Bagging", "TP": 103, "FP": 11, "TN": 892, "FN": 28, "Sensitivity": 0.7863, "Specificity": 0.9878, "ROC-AUC": 0.9762},
    {"Model": "Voting (soft)", "TP": 93, "FP": 0, "TN": 903, "FN": 38, "Sensitivity": 0.7099, "Specificity": 1.0000, "ROC-AUC": 0.9909},
]).set_index("Model")

ENSEMBLE_TABLE["Precision"] = ENSEMBLE_TABLE["TP"] / (ENSEMBLE_TABLE["TP"] + ENSEMBLE_TABLE["FP"])
ENSEMBLE_TABLE["F1"] = 2 * ENSEMBLE_TABLE["TP"] / (2 * ENSEMBLE_TABLE["TP"] + ENSEMBLE_TABLE["FP"] + ENSEMBLE_TABLE["FN"])
ENSEMBLE_TABLE = ENSEMBLE_TABLE[["TP", "FP", "TN", "FN", "Sensitivity", "Specificity", "Precision", "F1", "ROC-AUC"]].round(4)

@st.cache_data(show_spinner="Reading the dataset and split facts...")
def pipeline_facts():
    frame = pd.read_csv(DATA_CSV).set_index("original_index")
    split = np.load(SPLIT_NPZ)
    vectorizer = joblib.load(VECTORIZER_PATH)
    facts = {
        "clean_rows": int(len(frame)),
        "ham": int((frame["y"] == 0).sum()),
        "spam": int(frame["y"].sum()),
        "train_rows": int(len(split["train_idx"])),
        "test_rows": int(len(split["test_idx"])),
        "features": int(len(vectorizer.get_feature_names_out())),
        "raw_rows": None,
        "duplicates": None,
    }
    if os.path.exists(RAW_CSV):
        raw = pd.read_csv(RAW_CSV, sep="\t", header=None, names=["label", "message"])
        facts["raw_rows"] = int(len(raw))
        facts["duplicates"] = int(len(raw) - len(raw.drop_duplicates()))
    return facts


# Curves for the six models of the comparison table, taken from the Task 3 run on the fixed split.
# Split: the fixed 80/20 stratified split in data/common_split_indices.npz (random_state=42) and the TF-IDF in
# artifacts/tfidf_vectorizer.pkl. Every model is scored with the same score its ROC-AUC in the table uses:
# predict_proba for the five probability models and the decision_function for LinearSVC, so the AUC printed on
# each curve is the AUC in the table. Points are (x, y) pairs for the ROC curve (fpr, tpr) and the
# precision-recall curve (recall, precision).
CURVES = [
    {
        "name": "LinearSVC",
        "auc": 0.9936,
        "tn": 900, "fp": 3, "fn": 13, "tp": 118,
        "roc": [(0.0000, 0.0000), (0.0000, 0.0076), (0.0000, 0.5191), (0.0000, 0.5344), (0.0000, 0.5420), (0.0000, 0.5573), (0.0000, 0.7328), (0.0000, 0.7481), (0.0000, 0.7939), (0.0011, 0.7939), (0.0011, 0.8244), (0.0011, 0.8397), (0.0011, 0.8550), (0.0022, 0.8550), (0.0022, 0.8931), (0.0033, 0.8931), (0.0033, 0.9237), (0.0055, 0.9237), (0.0055, 0.9466), (0.0078, 0.9466), (0.0078, 0.9542), (0.0155, 0.9542), (0.0155, 0.9618), (0.0233, 0.9618), (0.0233, 0.9695), (0.0244, 0.9695), (0.0244, 0.9771), (0.1484, 0.9771), (0.1639, 0.9847), (0.2414, 0.9847), (0.2414, 0.9924), (0.3223, 0.9924), (0.3223, 1.0000), (0.3632, 1.0000), (0.3654, 1.0000), (0.9911, 1.0000), (0.9934, 1.0000), (1.0000, 1.0000)],
        "pr": [(0.1267, 1.0000), (0.1289, 1.0000), (0.1311, 1.0000), (0.1335, 1.0000), (0.1359, 1.0000), (0.1383, 1.0000), (0.1409, 1.0000), (0.1435, 1.0000), (0.1462, 1.0000), (0.1492, 1.0000), (0.1521, 1.0000), (0.1552, 1.0000), (0.1584, 1.0000), (0.1617, 1.0000), (0.1654, 1.0000), (0.1690, 1.0000), (0.1728, 1.0000), (0.1768, 1.0000), (0.1809, 1.0000), (0.1856, 1.0000), (0.1901, 1.0000), (0.1949, 1.0000), (0.2000, 1.0000), (0.2053, 1.0000), (0.2110, 1.0000), (0.2172, 1.0000), (0.2235, 1.0000), (0.2302, 1.0000), (0.2373, 1.0000), (0.2449, 1.0000), (0.2534, 1.0000), (0.2620, 1.0000), (0.2712, 1.0000), (0.2811, 1.0000), (0.2924, 1.0000), (0.3047, 1.0000), (0.3148, 0.9924), (0.3283, 0.9924), (0.3430, 0.9924), (0.3591, 0.9924), (0.3739, 0.9847), (0.3945, 0.9847), (0.4161, 0.9847), (0.4403, 0.9847), (0.4885, 0.9771), (0.5224, 0.9771), (0.5639, 0.9771), (0.6095, 0.9771), (0.6632, 0.9771), (0.7273, 0.9771), (0.8050, 0.9771), (0.8936, 0.9618), (0.9758, 0.9237), (0.9906, 0.8015), (1.0000, 0.6718), (1.0000, 0.5344), (1.0000, 0.3969), (1.0000, 0.2595), (1.0000, 0.1298), (1.0000, 0.0000)],
    },
    {
        "name": "RandomForest",
        "auc": 0.9859,
        "tn": 902, "fp": 1, "fn": 25, "tp": 106,
        "roc": [(0.0000, 0.0000), (0.0000, 0.0458), (0.0000, 0.0763), (0.0000, 0.1221), (0.0000, 0.1374), (0.0000, 0.1756), (0.0000, 0.2214), (0.0000, 0.2290), (0.0000, 0.2443), (0.0000, 0.2748), (0.0000, 0.2901), (0.0000, 0.3435), (0.0000, 0.3664), (0.0000, 0.4275), (0.0000, 0.4351), (0.0000, 0.4580), (0.0000, 0.4885), (0.0000, 0.5115), (0.0000, 0.5267), (0.0000, 0.5725), (0.0000, 0.5878), (0.0000, 0.6183), (0.0000, 0.6718), (0.0000, 0.6947), (0.0000, 0.7023), (0.0000, 0.7328), (0.0000, 0.7634), (0.0011, 0.7634), (0.0011, 0.7863), (0.0011, 0.7939), (0.0011, 0.8321), (0.0022, 0.8321), (0.0033, 0.8397), (0.0055, 0.8702), (0.0078, 0.8855), (0.0078, 0.9008), (0.0078, 0.9160), (0.0111, 0.9160), (0.0144, 0.9313), (0.0166, 0.9313), (0.0188, 0.9466), (0.0188, 0.9542), (0.0210, 0.9542), (0.0255, 0.9542), (0.0266, 0.9542), (0.0310, 0.9542), (0.0343, 0.9542), (0.0487, 0.9618), (0.0598, 0.9618), (0.0664, 0.9618), (0.0742, 0.9618), (0.0875, 0.9695), (0.0952, 0.9695), (0.1074, 0.9847), (0.1285, 0.9847), (0.1794, 0.9847), (0.2060, 0.9847), (0.2625, 0.9847), (0.3588, 0.9847), (1.0000, 1.0000)],
        "pr": [(0.1267, 1.0000), (0.2848, 0.9847), (0.4095, 0.9847), (0.4433, 0.9847), (0.5265, 0.9847), (0.5708, 0.9847), (0.5962, 0.9695), (0.6528, 0.9618), (0.6774, 0.9618), (0.7412, 0.9618), (0.7764, 0.9542), (0.8013, 0.9542), (0.8278, 0.9542), (0.8389, 0.9542), (0.8681, 0.9542), (0.8803, 0.9542), (0.8905, 0.9313), (0.8971, 0.9313), (0.9037, 0.9313), (0.9160, 0.9160), (0.9231, 0.9160), (0.9440, 0.9008), (0.9435, 0.8931), (0.9431, 0.8855), (0.9580, 0.8702), (0.9655, 0.8550), (0.9820, 0.8321), (0.9909, 0.8321), (0.9908, 0.8244), (0.9905, 0.7939), (0.9904, 0.7863), (1.0000, 0.7634), (1.0000, 0.7557), (1.0000, 0.7481), (1.0000, 0.7328), (1.0000, 0.7176), (1.0000, 0.6947), (1.0000, 0.6718), (1.0000, 0.6565), (1.0000, 0.6336), (1.0000, 0.6260), (1.0000, 0.5878), (1.0000, 0.5725), (1.0000, 0.5496), (1.0000, 0.5115), (1.0000, 0.4885), (1.0000, 0.4351), (1.0000, 0.4275), (1.0000, 0.3817), (1.0000, 0.3740), (1.0000, 0.3664), (1.0000, 0.2901), (1.0000, 0.2748), (1.0000, 0.2290), (1.0000, 0.2214), (1.0000, 0.1756), (1.0000, 0.1374), (1.0000, 0.1221), (1.0000, 0.0458), (1.0000, 0.0000)],
    },
    {
        "name": "MultinomialNB",
        "auc": 0.9813,
        "tn": 903, "fp": 0, "fn": 33, "tp": 98,
        "roc": [(0.0000, 0.0000), (0.0000, 0.0076), (0.0000, 0.2824), (0.0000, 0.2977), (0.0000, 0.6336), (0.0000, 0.6641), (0.0000, 0.8168), (0.0022, 0.8168), (0.0022, 0.8550), (0.0033, 0.8550), (0.0033, 0.8702), (0.0033, 0.8779), (0.0044, 0.8779), (0.0044, 0.8855), (0.0166, 0.8855), (0.0166, 0.9008), (0.0288, 0.9084), (0.0498, 0.9084), (0.0498, 0.9160), (0.0532, 0.9160), (0.0532, 0.9237), (0.0930, 0.9237), (0.0930, 0.9313), (0.1152, 0.9313), (0.1152, 0.9389), (0.1163, 0.9389), (0.1163, 0.9466), (0.1285, 0.9466), (0.1285, 0.9542), (0.1440, 0.9542), (0.1440, 0.9618), (0.1816, 0.9618), (0.1816, 0.9695), (0.2159, 0.9695), (0.2159, 0.9771), (0.3976, 0.9771), (0.3976, 0.9847), (0.4042, 0.9847), (0.4042, 0.9924), (0.4352, 0.9924), (0.4374, 0.9924), (0.4673, 0.9924), (0.4673, 1.0000), (0.7032, 1.0000), (0.7054, 1.0000), (1.0000, 1.0000)],
        "pr": [(0.1267, 1.0000), (0.1288, 1.0000), (0.1310, 1.0000), (0.1334, 1.0000), (0.1358, 1.0000), (0.1382, 1.0000), (0.1407, 1.0000), (0.1435, 1.0000), (0.1462, 1.0000), (0.1490, 1.0000), (0.1520, 1.0000), (0.1552, 1.0000), (0.1584, 1.0000), (0.1617, 1.0000), (0.1652, 1.0000), (0.1690, 1.0000), (0.1731, 1.0000), (0.1770, 1.0000), (0.1812, 1.0000), (0.1858, 1.0000), (0.1904, 1.0000), (0.1952, 1.0000), (0.2003, 1.0000), (0.2057, 1.0000), (0.2116, 1.0000), (0.2176, 1.0000), (0.2239, 1.0000), (0.2306, 1.0000), (0.2364, 0.9924), (0.2439, 0.9924), (0.2524, 0.9924), (0.2610, 0.9924), (0.2667, 0.9771), (0.2765, 0.9771), (0.2870, 0.9771), (0.2984, 0.9771), (0.3114, 0.9771), (0.3249, 0.9771), (0.3395, 0.9771), (0.3556, 0.9771), (0.3732, 0.9771), (0.3938, 0.9771), (0.4123, 0.9695), (0.4364, 0.9695), (0.4599, 0.9618), (0.4922, 0.9618), (0.5188, 0.9466), (0.5495, 0.9313), (0.5902, 0.9237), (0.6471, 0.9237), (0.7118, 0.9237), (0.7778, 0.9084), (0.9280, 0.8855), (1.0000, 0.8092), (1.0000, 0.6794), (1.0000, 0.5344), (1.0000, 0.4046), (1.0000, 0.2595), (1.0000, 0.1298), (1.0000, 0.0000)],
    },
    {
        "name": "DecisionTree",
        "auc": 0.8286,
        "tn": 876, "fp": 27, "fn": 41, "tp": 90,
        "roc": [(0.0000, 0.0000), (0.0299, 0.6870), (1.0000, 1.0000)],
        "pr": [(0.1267, 1.0000), (0.7692, 0.6870), (1.0000, 0.0000)],
    },
    {
        "name": "LogisticRegression",
        "auc": 0.9913,
        "tn": 899, "fp": 4, "fn": 46, "tp": 85,
        "roc": [(0.0000, 0.0000), (0.0000, 0.0076), (0.0000, 0.0458), (0.0011, 0.0458), (0.0011, 0.3740), (0.0022, 0.3740), (0.0022, 0.4427), (0.0022, 0.4580), (0.0022, 0.5115), (0.0033, 0.5115), (0.0033, 0.6031), (0.0044, 0.6031), (0.0044, 0.6183), (0.0044, 0.6336), (0.0044, 0.6718), (0.0044, 0.6870), (0.0044, 0.7328), (0.0055, 0.7328), (0.0055, 0.7863), (0.0066, 0.7863), (0.0066, 0.7939), (0.0078, 0.7939), (0.0078, 0.8473), (0.0089, 0.8473), (0.0089, 0.8626), (0.0089, 0.8702), (0.0111, 0.8702), (0.0111, 0.8931), (0.0122, 0.8931), (0.0122, 0.9313), (0.0266, 0.9313), (0.0266, 0.9389), (0.0321, 0.9389), (0.0321, 0.9466), (0.0432, 0.9466), (0.0432, 0.9542), (0.0532, 0.9542), (0.0532, 0.9618), (0.0554, 0.9618), (0.0554, 0.9695), (0.0653, 0.9695), (0.0653, 0.9771), (0.0709, 0.9771), (0.0709, 0.9847), (0.1362, 0.9847), (0.1484, 0.9924), (0.2303, 0.9924), (0.2303, 1.0000), (0.7896, 1.0000), (0.7918, 1.0000), (0.9790, 1.0000), (0.9812, 1.0000), (1.0000, 1.0000)],
        "pr": [(0.1267, 1.0000), (0.1288, 1.0000), (0.1311, 1.0000), (0.1335, 1.0000), (0.1359, 1.0000), (0.1383, 1.0000), (0.1409, 1.0000), (0.1436, 1.0000), (0.1464, 1.0000), (0.1492, 1.0000), (0.1521, 1.0000), (0.1556, 1.0000), (0.1588, 1.0000), (0.1621, 1.0000), (0.1656, 1.0000), (0.1695, 1.0000), (0.1733, 1.0000), (0.1773, 1.0000), (0.1814, 1.0000), (0.1861, 1.0000), (0.1907, 1.0000), (0.1955, 1.0000), (0.2006, 1.0000), (0.2060, 1.0000), (0.2120, 1.0000), (0.2180, 1.0000), (0.2243, 1.0000), (0.2310, 1.0000), (0.2386, 1.0000), (0.2462, 1.0000), (0.2544, 1.0000), (0.2631, 1.0000), (0.2729, 1.0000), (0.2829, 1.0000), (0.2937, 1.0000), (0.3054, 1.0000), (0.3187, 1.0000), (0.3325, 1.0000), (0.3475, 1.0000), (0.3639, 1.0000), (0.3819, 1.0000), (0.4000, 0.9924), (0.4221, 0.9924), (0.4467, 0.9924), (0.4745, 0.9924), (0.5265, 0.9847), (0.5658, 0.9847), (0.6114, 0.9847), (0.6649, 0.9847), (0.7159, 0.9618), (0.7799, 0.9466), (0.8592, 0.9313), (0.9200, 0.8779), (0.9528, 0.7710), (0.9545, 0.6412), (0.9571, 0.5115), (0.9615, 0.3817), (0.9706, 0.2519), (0.9412, 0.1221), (1.0000, 0.0000)],
    },
    {
        "name": "KNN",
        "auc": 0.9444,
        "tn": 903, "fp": 0, "fn": 52, "tp": 79,
        "roc": [(0.0000, 0.0000), (0.0000, 0.0916), (0.0000, 0.1527), (0.0000, 0.6031), (0.0011, 0.6947), (0.0133, 0.8931), (1.0000, 1.0000)],
        "pr": [(0.1267, 1.0000), (0.9070, 0.8931), (0.9891, 0.6947), (1.0000, 0.6031), (1.0000, 0.1527), (1.0000, 0.0916), (1.0000, 0.0000)],
    },
]

def curve_data():
    """The embedded curve data: ROC/PR points, AUC and the four confusion numbers per model."""
    return CURVES


CHART_COLORS = ["#22c55e", "#60a5fa", "#f59e0b", "#f87171", "#a78bfa", "#2dd4bf"]


def curve_svg(curves, diagonal=False, width=470, height=300):
    """One SVG line chart for the given series, drawn from the points that were just computed."""
    left, right, top, bottom = 52, 16, 18, 40
    plot_w = width - left - right
    plot_h = height - top - bottom
    def px(value):
        return left + plot_w * value
    def py(value):
        return top + plot_h * (1 - value)
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    for step in range(5):
        frac = step / 4
        parts.append(f'<line class="grid" x1="{px(frac):.1f}" y1="{top}" x2="{px(frac):.1f}" y2="{top + plot_h}"/>')
        parts.append(f'<line class="grid" x1="{left}" y1="{py(frac):.1f}" x2="{left + plot_w}" y2="{py(frac):.1f}"/>')
        parts.append(f'<text class="tick" x="{px(frac):.1f}" y="{top + plot_h + 18}">{frac:.1f}</text>')
        parts.append(f'<text class="tick" x="{left - 10}" y="{py(frac) + 4:.1f}" text-anchor="end">{frac:.1f}</text>')
    if diagonal:
        parts.append(f'<line class="diag" x1="{px(0)}" y1="{py(0)}" x2="{px(1)}" y2="{py(1)}"/>')
    for index, curve in enumerate(curves):
        colour = CHART_COLORS[index % len(CHART_COLORS)]
        points = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in curve["points"])
        parts.append(f'<polyline class="line" points="{points}" stroke="{colour}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}"/>')
    parts.append("</svg>")
    legend = "".join(
        f'<span class="lg"><i style="background:{CHART_COLORS[index % len(CHART_COLORS)]}"></i>{html.escape(curve["label"])}</span>'
        for index, curve in enumerate(curves)
    )
    return "".join(parts) + f'<div class="legend">{legend}</div>'


def matrix_html(matrix):
    """Confusion matrix of one model, drawn as a 2x2 grid of the counts that were just computed."""
    total = matrix["tp"] + matrix["tn"] + matrix["fp"] + matrix["fn"]
    cells = [
        ("TN", matrix["tn"], "ham called ham", "good"),
        ("FP", matrix["fp"], "ham called spam", "bad"),
        ("FN", matrix["fn"], "spam called ham", "bad"),
        ("TP", matrix["tp"], "spam called spam", "good"),
    ]
    boxes = "".join(
        f'<div class="cm {kind}"><b>{count}</b><span>{tag} · {note}</span>'
        f'<i>{count / total * 100:.1f}% of {total}</i></div>'
        for tag, count, note, kind in cells
    )
    return f'<div class="cgrid">{boxes}</div>'


def card(title, body_html, note=""):
    note_html = f'<div class="note">{note}</div>' if note else ""
    return f'<div class="card"><h3>{title}</h3>{body_html}{note_html}</div>'


started = time.time()
df, y_train, y_test, vectorizer, X_train, X_test = load_project()
models = load_models()
model_labels = {}
for name, model in models.items():
    label = type(model).__name__
    if label in model_labels:
        label = f"{label} ({name})"
    model_labels[label] = name
label_of = {name: label for label, name in model_labels.items()}
probability_models = load_probability_models()
facts = dataset_facts()
results = task3_results()
load_seconds = time.time() - started

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(HEADER_HTML, unsafe_allow_html=True)

# The app is served inside Streamlit Cloud's wrapper page, and that page has a transparent body and a
# white theme-color. On a phone, when the keyboard opens, the strip the browser exposes under the wrapper
# (between the app and the keyboard) is painted with that white. Paint the host page dark instead, so no
# white band can show. Guarded: on a cross-origin host, or when the app runs on its own, it does nothing.
HOST_CANVAS_JS = """
<script>
(function () {
  function paint() {
    try {
      var t = window.top;
      var html = t.document.documentElement;
      html.style.backgroundColor = "#000000";
      html.style.colorScheme = "dark";
      if (t.document.body) { t.document.body.style.backgroundColor = "#000000"; }
      var meta = t.document.querySelector('meta[name="theme-color"]');
      if (meta && String(meta.getAttribute("content") || "").toUpperCase() !== "#000000") {
        meta.setAttribute("content", "#000000");
      }
    } catch (e) { /* cross-origin host: nothing to repaint */ }
  }
  paint();
  [200, 800, 2000].forEach(function (delay) { setTimeout(paint, delay); });
  window.addEventListener("resize", paint);
  try {
    if (window.top.visualViewport) { window.top.visualViewport.addEventListener("resize", paint); }
  } catch (e) {}
})();
</script>
"""

# The model picker is a choice, not a text field: keep the combo box readable but not typeable.
MODEL_LOCK_JS = """
<script>
(function () {
  var doc = window.parent.document;
  function lock() {
    doc.querySelectorAll('.st-key-controls input[role="combobox"]').forEach(function (el) {
      el.readOnly = true;
      el.setAttribute("inputmode", "none");
    });
  }
  lock();
  new MutationObserver(lock).observe(doc.body, { childList: true, subtree: true });
})();
</script>
"""
GAUGE_JS = """
<script>
(function () {
  var doc = window.parent.document;
  function animate(card) {
    var target = parseFloat(card.dataset.pct || "0");
    if (card.dataset.shown === String(target)) { return; }
    card.dataset.shown = String(target);
    var number = card.querySelector(".gv b");
    var needle = card.querySelector(".needle");
    var knob = card.querySelector(".knob");
    var arc = card.querySelector(".arc");
    var start = null;
    function draw(value) {
      var radians = Math.PI * value / 100;
      if (number) { number.textContent = value.toFixed(1); }
      if (needle) {
        needle.setAttribute("x2", (100 - 64 * Math.cos(radians)).toFixed(1));
        needle.setAttribute("y2", (110 - 64 * Math.sin(radians)).toFixed(1));
      }
      if (knob) {
        knob.setAttribute("cx", (100 - 80 * Math.cos(radians)).toFixed(1));
        knob.setAttribute("cy", (110 - 80 * Math.sin(radians)).toFixed(1));
      }
      if (arc) { arc.style.strokeDashoffset = (251.3 * (1 - value / 100)).toFixed(1) + "px"; }
    }
    function step(now) {
      if (start === null) { start = now; }
      var k = Math.min(1, (now - start) / 750);
      var eased = 1 - Math.pow(1 - k, 3);
      draw(target * eased);
      if (k < 1) { requestAnimationFrame(step); }
    }
    draw(0);
    requestAnimationFrame(step);
  }
  function scan() {
    var cards = doc.querySelectorAll(".result[data-pct]");
    for (var i = 0; i < cards.length; i++) { animate(cards[i]); }
  }
  scan();
  new MutationObserver(scan).observe(doc.body, { childList: true, subtree: true });
})();
</script>
<script>
(function () {
  var doc = window.parent.document;
  function buildMenu() {
    var list = doc.querySelector('.stTabs [role="tablist"]');
    if (!list || doc.getElementById("tabBurger")) { return; }
    var burger = doc.createElement("button");
    burger.id = "tabBurger"; burger.className = "tabburger"; burger.type = "button";
    burger.setAttribute("aria-label", "Open tabs");
    burger.innerHTML = '<span class="bars"><i></i><i></i><i></i></span>';
    var scrim = doc.createElement("div");
    scrim.id = "tabScrim"; scrim.className = "tabscrim";
    var menu = doc.createElement("div");
    menu.id = "tabMenu"; menu.className = "tabmenu";
    var close = doc.createElement("button");
    close.type = "button"; close.className = "tabclose"; close.setAttribute("aria-label", "Close tabs");
    menu.appendChild(close);
    doc.body.appendChild(scrim); doc.body.appendChild(menu); doc.body.appendChild(burger);
    function openDrawer() { refresh(); menu.classList.add("open"); scrim.classList.add("open"); }
    function shutDrawer() { menu.classList.remove("open"); scrim.classList.remove("open"); }
    burger.addEventListener("click", function (event) {
      event.stopPropagation();
      if (menu.classList.contains("open")) { shutDrawer(); } else { openDrawer(); }
    });
    close.addEventListener("click", function (event) { event.stopPropagation(); shutDrawer(); });
    scrim.addEventListener("click", function (event) { event.stopPropagation(); shutDrawer(); });
    doc.addEventListener("keydown", function (event) { if (event.key === "Escape") { shutDrawer(); } });
    function refresh() {
      var tabs = [].slice.call(list.querySelectorAll('[role="tab"]'));
      menu.innerHTML = "";
      menu.appendChild(close);
      tabs.forEach(function (tab) {
        var label = (tab.innerText || tab.textContent || "").trim();
        var item = doc.createElement("button");
        item.type = "button"; item.textContent = label;
        if (tab.getAttribute("aria-selected") === "true") { item.className = "active"; }
        item.addEventListener("click", function (event) {
          event.stopPropagation();
          tab.click();
          shutDrawer();
          setTimeout(refresh, 350);
        });
        menu.appendChild(item);
      });
    }
    refresh();
    new MutationObserver(refresh).observe(list, { subtree: true, attributes: true, childList: true });
  }
  buildMenu();
  new MutationObserver(buildMenu).observe(doc.body, { childList: true, subtree: true });
})();
</script>
"""
POPOVER_JS = """
<script>
(function () {
  var doc = window.parent.document;
  var win = window.parent;
  function put(el, prop, value) {
    if (el.style.getPropertyValue(prop) !== value) { el.style.setProperty(prop, value, "important"); }
  }
  function place() {
    var body = doc.querySelector('[data-testid="stPopoverBody"]');
    var btn = doc.querySelector('.st-key-controls [data-testid="stPopoverButton"]');
    if (!body || !btn) { return; }
    var r = btn.getBoundingClientRect();
    put(body, "position", "fixed");
    put(body, "top", "auto");
    put(body, "left", "auto");
    put(body, "transform", "none");
    var width = Math.min(320, win.innerWidth - 24);
    var right = Math.round(win.innerWidth - r.right);
    if (win.innerWidth - right - width < 12) { right = Math.round(win.innerWidth - width - 12); }
    put(body, "bottom", Math.round(win.innerHeight - r.top + 8) + "px");
    put(body, "right", right + "px");
    put(body, "max-height", "none");
    put(body, "max-width", width + "px");
  }
  function watch() {
    var body = doc.querySelector('[data-testid="stPopoverBody"]');
    if (!body || body.getAttribute("data-flipped") === "1") { return; }
    body.setAttribute("data-flipped", "1");
    place();
    new MutationObserver(place).observe(body, { attributes: true, attributeFilter: ["style"] });
    win.addEventListener("resize", place);
  }
  watch();
  new MutationObserver(watch).observe(doc.body, { childList: true, subtree: true });
})();
</script>
"""

components.html(HOST_CANVAS_JS + MODEL_LOCK_JS + GAUGE_JS + POPOVER_JS, height=0)

if not models:
    st.error("No saved models found. Put the .pkl files in models/ or artifacts/model/ and reload the page.")
    st.stop()

prediction_tab, project_tab, curves_tab, matrix_tab, comparisons_tab = st.tabs(
    ["Prediction", "Data & preprocessing", "Curves", "Confusion matrix", "Comparisons"]
)

with prediction_tab:
    result_area = st.container(key="resultbox")
    with result_area:
        st.markdown('<div class="slot">Your result will appear here</div>', unsafe_allow_html=True)

    with st.container(key="panel"):
        message = st.text_area("Message", height=58, placeholder="Write here!", label_visibility="collapsed")
        scan = st.button("Send", icon=":material/arrow_forward:", key="sendbtn", type="primary")
        with st.container(key="controls"):
            model_column, settings_column = st.columns([4, 1])
            with model_column:
                chosen_label = st.selectbox("Model", list(model_labels.keys()), label_visibility="collapsed")
                model_name = model_labels[chosen_label]
            with settings_column:
                with st.popover("Settings", icon=":material/settings:"):
                    threshold = st.slider("Spam threshold", 0.05, 0.95, 0.40, 0.01)


    if scan:
        script = unsupported_script(message)
        if not message.strip():
            with result_area:
                st.warning("Write a message first.")
        elif script:
            with result_area:
                st.warning(
                    f"This text is written in {script}, so it cannot be classified. "
                    "The model was trained on English SMS messages only. Write the message in English."
                )
        else:
            cleaned = clean_text(message)
            prob_spam = float(probability_models[model_name].predict_proba(vectorizer.transform([cleaned]))[0, 1])
            label = "Spam" if prob_spam >= threshold else "Ham"
            confidence = prob_spam if label == "Spam" else 1 - prob_spam
            chip = "spam" if label == "Spam" else "ham"
            stats = text_stats(message)
            weights_model = weight_model(model_name)
            spam_words, ham_words = word_contributions(weights_model, cleaned)
            # Course quantities, all computed from this message and the model that is loaded now.
            margin = float(weights_model.decision_function(vectorizer.transform([cleaned]))[0]) if hasattr(weights_model, "decision_function") else None
            odds = (prob_spam / (1 - prob_spam)) if 0 < prob_spam < 1 else None
            if 0 < prob_spam < 1:
                entropy = -(prob_spam * math.log2(prob_spam) + (1 - prob_spam) * math.log2(1 - prob_spam))
            else:
                entropy = 0.0
            if odds is None:
                odds_text = "n/a"
            elif odds >= 1000:
                odds_text = f"{odds:.2e}"
            else:
                odds_text = f"{odds:.2f}"
            arc_length = 251.3
            arc_offset = arc_length * (1 - prob_spam)
            needle_x = 100 - 64 * math.cos(math.pi * prob_spam)
            needle_y = 110 - 64 * math.sin(math.pi * prob_spam)
            knob_x = 100 - 80 * math.cos(math.pi * prob_spam)
            knob_y = 110 - 80 * math.sin(math.pi * prob_spam)
            tick_x1 = 100 - 89 * math.cos(math.pi * threshold)
            tick_y1 = 110 - 89 * math.sin(math.pi * threshold)
            tick_x2 = 100 - 71 * math.cos(math.pi * threshold)
            tick_y2 = 110 - 71 * math.sin(math.pi * threshold)
            if spam_words is None:
                words_html = ('<div class="words"><div class="wcol"><h4>Word contributions</h4>'
                              '<span class="wnone">The selected model does not expose word weights.</span></div></div>')
            else:
                words_html = (f'<div class="words">'
                              f'<div class="wcol"><h4>Words pushing spam</h4>{word_chips(spam_words, "spam")}</div>'
                              f'<div class="wcol"><h4>Words pushing ham</h4>{word_chips(ham_words, "ham")}</div>'
                              f'</div>')
            with result_area:
                st.markdown(f"""
                <style>@keyframes arcfill{{from{{stroke-dashoffset:{arc_length:.1f}px}}to{{stroke-dashoffset:{arc_offset:.1f}px}}}}</style>
                <div class="result {chip}" data-pct="{prob_spam * 100:.1f}" data-threshold="{threshold:.2f}">
                  <div class="top">
                    <div class="gaugewrap">
                      <svg class="gauge" viewBox="0 0 200 122" role="img" aria-label="spam score gauge">
                        <defs>
                          <linearGradient id="gaugeGrad" gradientUnits="userSpaceOnUse" x1="20" y1="0" x2="180" y2="0">
                            <stop offset="0%" stop-color="#22c55e"/>
                            <stop offset="45%" stop-color="#eab308"/>
                            <stop offset="72%" stop-color="#f97316"/>
                            <stop offset="100%" stop-color="#ef4444"/>
                          </linearGradient>
                        </defs>
                        <path class="track" d="M20 110 A80 80 0 0 1 180 110"/>
                        <path class="arc" d="M20 110 A80 80 0 0 1 180 110" style="stroke-dasharray:{arc_length:.1f}px;stroke-dashoffset:{arc_offset:.1f}px"/>
                        <line class="tick" x1="{tick_x1:.1f}" y1="{tick_y1:.1f}" x2="{tick_x2:.1f}" y2="{tick_y2:.1f}"/>
                        <line class="needle" x1="100" y1="110" x2="{needle_x:.1f}" y2="{needle_y:.1f}"/>
                        <circle class="knob" cx="{knob_x:.1f}" cy="{knob_y:.1f}" r="5.2"/>
                        <circle class="hub" cx="100" cy="110" r="5.6"/>
                      </svg>
                      <div class="gv"><b>0.0</b><span>%</span></div>
                      <div class="glabel">spam score</div>
                    </div>
                    <div class="meta">
                      <div class="verdict">
                        <span class="chip {chip}">{label}</span>
                        <span class="thr">threshold {threshold:.2f}</span>
                        <span class="thr">confidence {confidence * 100:.1f}%</span>
                      </div>
                      <div class="stats">
                        <div class="st"><b>{stats['characters']}</b><span>characters</span></div>
                        <div class="st"><b>{stats['words']}</b><span>words</span></div>
                        <div class="st"><b>{stats['digits']}</b><span>digits</span></div>
                        <div class="st"><b>{stats['links']}</b><span>links</span></div>
                        <div class="st"><b>{stats['exclamations']}</b><span>exclamations</span></div>
                        <div class="st"><b>{stats['capitals']:.0f}%</b><span>capitals</span></div>
                        <div class="st"><b>{stats['currency']}</b><span>currency signs</span></div>
                        <div class="st"><b>{len(cleaned.split())}</b><span>after cleaning</span></div>
                        <div class="st"><b>{margin:+.3f}</b><span>decision score</span></div>
                        <div class="st"><b>{odds_text}</b><span>odds p/(1-p)</span></div>
                        <div class="st"><b>{entropy:.3f}</b><span>entropy (bits)</span></div>
                      </div>
                    </div>
                  </div>
                  {words_html}
                  <details>
                    <summary>Text after cleaning</summary>
                    <pre>{html.escape(cleaned) if cleaned else "(empty after cleaning)"}</pre>
                  </details>
                </div>
                """, unsafe_allow_html=True)


with project_tab:
    st.markdown(f"""
    <div class="card">
      <h3>Dataset facts</h3>
      <div class="stats">
        <div class="stat"><div class="k">Messages</div><div class="v">{facts['rows']}</div></div>
        <div class="stat"><div class="k">Ham</div><div class="v">{facts['ham']}</div></div>
        <div class="stat"><div class="k">Spam</div><div class="v">{facts['spam']}</div></div>
        <div class="stat"><div class="k">Spam share</div><div class="v">{facts['spam_pct']:.2f}%</div></div>
      </div>
      <div class="dist">
        <div class="line"><span style="width:46px">Ham</span><div class="track"><span class="fill" style="width:{100 - facts['spam_pct']:.2f}%;background:#22c55e"></span></div><span>{100 - facts['spam_pct']:.2f}%</span></div>
        <div class="line"><span style="width:46px">Spam</span><div class="track"><span class="fill" style="width:{facts['spam_pct']:.2f}%;background:#f87171"></span></div><span>{facts['spam_pct']:.2f}%</span></div>
      </div>
      <div class="note">Message length: mean {facts['mean_words']:.1f} words, median {facts['median_words']:.0f}, shortest {facts['min_words']}, longest {facts['max_words']}. Computed now from data/data_set_clean.csv.</div>
    </div>
    """, unsafe_allow_html=True)

    check = cleaning_check()
    if check is not None:
        matched, total = check
        check_html = (f'<div class="note">Verified live: the same cleaning function re-processed the raw file and matched '
                      f'the saved column on {matched} of {total} messages.</div>')
    else:
        check_html = ""
    st.markdown(STEPS_HTML.replace("{check}", check_html), unsafe_allow_html=True)

    st.markdown(
        '<div class="card"><h3>Model comparison</h3>'
        + table_html(results[["TP", "FP", "TN", "FN", "Sensitivity", "Specificity", "Precision", "F1", "Accuracy", "ROC-AUC"]])
        + f'<div class="note">Same numbers as the Comparisons tab: the task 3 run on the {len(y_test)} held-out test messages '
          f'of the fixed split (values embedded in app.py from the task 3 run). The saved model files are used for the '
          f'prediction in the Prediction tab, not for scoring here.</div>'
        + '</div>',
        unsafe_allow_html=True)


with curves_tab:
    scored = curve_data()
    roc_curves = [{"label": f"{row['name']} · AUC {row['auc']:.3f}", "points": row["roc"]} for row in scored]
    pr_curves = [{"label": row["name"], "points": row["pr"]} for row in scored]
    st.markdown(card(
        "ROC curve on the fixed test split",
        curve_svg(roc_curves, diagonal=True),
        "From the same run as the comparison table, on the fixed 80/20 split (see the note above CURVES in app.py). "
        "LinearSVC is scored with its decision function, so every AUC on a curve is the AUC in the table. "
        "The dashed line is a random classifier."
    ), unsafe_allow_html=True)
    st.markdown(card(
        "Precision-recall curve on the fixed test split",
        curve_svg(pr_curves),
        "Same scores as the ROC curve. Spam is the positive class, so recall is the share of the spam messages that were "
        "caught and precision is the share of the alerts that were really spam."
    ), unsafe_allow_html=True)

with matrix_tab:
    scored = curve_data()
    for row in scored:
        matrix = {"tn": row["tn"], "fp": row["fp"], "fn": row["fn"], "tp": row["tp"]}
        st.markdown(card(
            f"Confusion matrix: {row['name']}",
            matrix_html(matrix),
            f"From the same run as the comparison table (see the note above CURVES in app.py). The split holds "
            f"{matrix['tp'] + matrix['fn']} spam messages and {matrix['tn'] + matrix['fp']} ham messages."
        ), unsafe_allow_html=True)

with comparisons_tab:
    facts_one = pipeline_facts()

    st.markdown(card(
        "Dataset and split (task 1)",
        f"""<div class="stats">
          <div class="stat"><div class="k">Raw messages</div><div class="v">{facts_one['raw_rows']}</div></div>
          <div class="stat"><div class="k">Duplicates removed</div><div class="v">{facts_one['duplicates']}</div></div>
          <div class="stat"><div class="k">Cleaned messages</div><div class="v">{facts_one['clean_rows']}</div></div>
          <div class="stat"><div class="k">TF-IDF features</div><div class="v">{facts_one['features']}</div></div>
          <div class="stat"><div class="k">Train rows</div><div class="v">{facts_one['train_rows']}</div></div>
          <div class="stat"><div class="k">Test rows</div><div class="v">{facts_one['test_rows']}</div></div>
          <div class="stat"><div class="k">Ham</div><div class="v">{facts_one['ham']}</div></div>
          <div class="stat"><div class="k">Spam</div><div class="v">{facts_one['spam']}</div></div>
        </div>""",
        "Computed live from data/SMSSpamCollection, data/data_set_clean.csv, data/common_split_indices.npz and artifacts/tfidf_vectorizer.pkl."
    ), unsafe_allow_html=True)

    best_test = TEST_TABLE["Sensitivity"].idxmax()
    st.markdown(card(
        "Individual models on the test split (task 2 baselines + task 3 models)",
        table_html(TEST_TABLE),
        f"Source: the task 3 run, values embedded in app.py (fixed split, {len(y_test)} test messages). "
        f"All six rows are the notebook's own output, the three task 2 baselines and the three extra models. "
        f"Precision and F1 are computed from the counts. Highest sensitivity: {best_test}."
    ), unsafe_allow_html=True)

    best_cv = CV_TABLE["CV F1 Mean"].idxmax()
    st.markdown(card(
        "5-fold stratified cross-validation on the training split",
        table_html(CV_TABLE),
        f"Source: the task 3 run, values embedded in app.py. F1 mean and standard deviation over the five folds, "
        f"plus the mean ROC-AUC, exactly as Part 3 of the notebook prints them. Highest F1: {best_cv}."
    ), unsafe_allow_html=True)

    best_c = GRID_TABLE["CV F1 Mean"].idxmax()
    st.markdown(card(
        "Grid search on C for LinearSVC",
        table_html(GRID_TABLE),
        f"Source: the task 3 run, values embedded in app.py. Scored by F1, exactly as Part 5 of the notebook: "
        f"the cross-validation ran on the training split only, the test split was never used to pick C. "
        f"Best C: {best_c:g} with CV F1 {GRID_TABLE.loc[best_c, 'CV F1 Mean']:.4f}."
    ), unsafe_allow_html=True)

    best_threshold = THRESHOLD_TABLE["F1"].idxmax()
    st.markdown(card(
        "Threshold sweep for the calibrated LinearSVC",
        table_html(THRESHOLD_TABLE),
        f"Source: threshold sweep computed on the fixed test split with the calibrated LinearSVC (task 3 run). "
        f"The notebook prints 0.3, 0.4 and 0.5; the other rows come from the same sweep. "
        f"Highest F1 at threshold {best_threshold:g} "
        f"(sensitivity {THRESHOLD_TABLE.loc[best_threshold, 'Sensitivity']:.4f}, "
        f"specificity {THRESHOLD_TABLE.loc[best_threshold, 'Specificity']:.4f}, "
        f"F1 {THRESHOLD_TABLE.loc[best_threshold, 'F1']:.4f})."
    ), unsafe_allow_html=True)

    examples = error_examples_html()
    if examples is not None:
        st.markdown(card(
            "Misclassified messages (false positives and false negatives)",
            examples,
            "Source: the task 3 run on the fixed split, values embedded in app.py. These are the 14 errors of the "
            "deployed rule, the calibrated LinearSVC at threshold 0.40 (7 false positives, 7 false negatives), the "
            "same rows the notebook prints in Part 8. The spam probability next to each row is recomputed now from "
            "the saved model, so the table also shows whether today's model still gets the same 14 wrong."
        ), unsafe_allow_html=True)

    widest = TRAIN_TEST_TABLE["Sensitivity Gap"].idxmax()
    st.markdown(card(
        "Train vs test (overfitting)",
        table_html(TRAIN_TEST_TABLE),
        f"Source: the task 3 run, values embedded in app.py. Largest sensitivity gap: {widest} "
        f"({TRAIN_TEST_TABLE.loc[widest, 'Sensitivity Gap']:.4f}), the model that memorises the training set the most."
    ), unsafe_allow_html=True)

    best_ens = ENSEMBLE_TABLE["Sensitivity"].idxmax()
    st.markdown(card(
        "Ensembles",
        table_html(ENSEMBLE_TABLE),
        f"Source: the task 3 run, values embedded in app.py. Voting is soft voting over five models (MultinomialNB, "
        f"LogisticRegression, DecisionTree, RandomForest, KNN), Stacking uses the same five with LogisticRegression as "
        f"the meta model, Bagging wraps DecisionTree with 50 trees, all as in Part 4 of the notebook. "
        f"Highest sensitivity: {best_ens}."
    ), unsafe_allow_html=True)
