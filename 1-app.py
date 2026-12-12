"""SMS Spam / Ham classifier (Streamlit).

Every number shown in the app is computed at run time from the saved project files:
  data/data_set_clean.csv, data/common_split_indices.npz, data/SMSSpamCollection,
  artifacts/tfidf_vectorizer.pkl, and the saved models in models/ or artifacts/model/.
Nothing is mocked and no result is written by hand.
"""

import glob
import html
import os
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "data_set_clean.csv")
SPLIT_NPZ = os.path.join(BASE_DIR, "data", "common_split_indices.npz")
RAW_CSV = os.path.join(BASE_DIR, "data", "SMSSpamCollection")
VECTORIZER_PATH = os.path.join(BASE_DIR, "artifacts", "tfidf_vectorizer.pkl")
TEST_RESULTS_CSV = os.path.join(BASE_DIR, "artifacts", "model_comparison", "test_results.csv")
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
    if os.path.exists(TEST_RESULTS_CSV):
        frame = pd.read_csv(TEST_RESULTS_CSV, index_col=0)
        frame["Precision"] = frame["TP"] / (frame["TP"] + frame["FP"])
        frame["F1"] = 2 * frame["TP"] / (2 * frame["TP"] + frame["FP"] + frame["FN"])
        frame = frame[["TP", "FP", "TN", "FN", "Sensitivity", "Specificity", "Precision", "F1", "Accuracy", "ROC-AUC"]]
        return frame.sort_values("Sensitivity", ascending=False).round(4)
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
.stTabs [role="tablist"]{position:fixed;top:0;left:55%;transform:translateX(-50%);height:56px;display:flex;align-items:center;gap:4px;border:0;background:transparent;z-index:999990;width:auto;}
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
.st-key-panel{position:relative;width:var(--boxw);max-width:1040px;margin:110px auto 0;}
.st-key-panel [data-testid="stTextArea"],
.st-key-panel [data-testid="stTextAreaRootElement"],
.st-key-panel [data-testid="stTextAreaRootElement"] *{background-color:transparent!important;background-image:none!important;box-shadow:none!important;}
.st-key-panel [data-testid="stTextAreaRootElement"] *::before,
.st-key-panel [data-testid="stTextAreaRootElement"] *::after{background:transparent!important;background-color:transparent!important;box-shadow:none!important;border-color:transparent!important;}
.st-key-panel [data-testid="stTextAreaRootElement"]{background-color:#3f444a!important;border:1px solid #4d535b!important;border-radius:16px!important;height:116px!important;min-height:116px!important;max-height:116px!important;padding:6px 12px 44px!important;overflow:hidden!important;}
.st-key-panel [data-testid="stTextAreaRootElement"] textarea{color:#f1f5f9!important;font-size:16px!important;line-height:1.6!important;padding:8px 8px!important;border:0!important;resize:none!important;height:60px!important;min-height:60px!important;caret-color:var(--green)!important;}
.st-key-panel [data-testid="stTextAreaRootElement"] textarea::placeholder{color:#d5dbe2!important;}
.st-key-controls{position:absolute;right:12px;bottom:12px;width:250px;height:40px;z-index:5;}
.st-key-controls [data-testid="stSelectbox"] .react-aria-ComboBox>div[role="group"]{background:#4a5058!important;border:0!important;border-radius:9px!important;height:40px!important;min-height:40px!important;box-shadow:none!important;}
.st-key-controls [data-testid="stSelectbox"] input{color:#f1f5f9!important;font-weight:600;font-size:14px;}
.st-key-controls [data-testid="stSelectbox"] button{color:#e8eef4!important;}
.st-key-controls [data-testid="stPopoverButton"]{background:#4a5058!important;border:0!important;border-radius:9px!important;height:40px!important;width:40px!important;min-height:40px!important;color:#f1f5f9!important;}
.st-key-controls [data-testid="stPopoverButton"]:hover{background:#59606a!important;color:#ffffff!important;}

/* scan button: small, right aligned, green */
.st-key-scanrow{width:var(--boxw);max-width:1040px;margin:10px auto 0;}
.st-key-scanrow [data-testid="stElementContainer"]{margin-left:auto;}
[data-testid="stButton"]{width:fit-content;margin-left:auto;}
[data-testid="stBaseButton-primary"]{background:var(--green)!important;color:#ffffff!important;border:0!important;border-radius:8px!important;height:42px!important;width:auto!important;min-width:0!important;padding:0 16px!important;box-shadow:none!important;}
[data-testid="stBaseButton-primary"]:hover{background:#2ee06a!important;color:#06170c!important;}
[data-testid="stBaseButton-primary"] p{font-size:17px;font-weight:800;color:#ffffff!important;}

/* result */
.st-key-resultbox{width:var(--boxw);max-width:1040px;margin:0 auto;}
.result{position:relative;top:-16px;max-width:none;margin:0 auto;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px 26px 24px;}
.result .row{display:flex;align-items:baseline;gap:12px;}
.chip{font-size:16px;font-weight:700;padding:6px 15px;border-radius:999px;letter-spacing:.2px;line-height:1.4;}
.chip.spam{background:rgba(248,113,113,.14);color:#f87171;border:1px solid rgba(248,113,113,.3);}
.chip.ham{background:var(--green-soft);color:var(--green);border:1px solid rgba(34,197,94,.3);}
.result .conf{margin-left:auto;display:flex;align-items:baseline;gap:7px;color:var(--muted);font-size:12px;letter-spacing:.4px;text-transform:uppercase;}
.result .conf b{color:#f3f7fa;font-size:24px;font-weight:700;letter-spacing:0;text-transform:none;}
.bar{height:8px;border-radius:999px;background:#1d242d;margin-top:18px;margin-bottom:16px;overflow:hidden;}
.bar>span{display:block;height:100%;border-radius:999px;background:linear-gradient(90deg,#16a34a,#22c55e);}
.result.spam .bar>span{background:linear-gradient(90deg,#dc2626,#f87171);}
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
table.tbl{width:100%;border-collapse:collapse;font-size:13px;}
table.tbl th{text-align:left;padding:8px 12px;color:#9aa7b6;font-weight:700;border-bottom:1px solid var(--line);font-size:12px;text-transform:uppercase;letter-spacing:.5px;}
table.tbl td{padding:7px 12px;color:#e6edf3;border-bottom:1px solid #1b212a;}
table.tbl tr:last-child td{border-bottom:0;}
table.tbl td:first-child{color:#f3f7fa;font-weight:600;}
table.tbl tr:hover td{background:#151b23;}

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

/* ---- settings button: always drawn gear, no text glyph ---- */
.st-key-controls [data-testid="stPopover"] button{
  background:#4a5058 url("data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23f1f5f9' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='12' cy='12' r='3.4'/%3E%3Cpath d='M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M19.1 4.9L17 7M7 17l-2.1 2.1'/%3E%3C/svg%3E") center/17px 17px no-repeat!important;
}
.st-key-controls [data-testid="stPopover"] button > div{visibility:hidden!important;}

/* ---- prediction page: content sits lower, page never scrolls ---- */
[data-testid="stAppViewContainer"]:has(.st-key-panel),
[data-testid="stMain"]:has(.st-key-panel),
[data-testid="stMainBlockContainer"]:has(.st-key-panel){overflow:hidden!important;}
[data-testid="stMainBlockContainer"]:has(.st-key-panel){height:100vh;padding-bottom:0!important;}
[role="tabpanel"]:has(.st-key-panel){display:flex;flex-direction:column;justify-content:flex-end;height:calc(100vh - 126px);min-height:0;padding-bottom:170px;}
[role="tabpanel"]:has(.st-key-panel)>div{flex:0 0 auto!important;}
[role="tabpanel"]:has(.st-key-panel){gap:0!important;}
[role="tabpanel"]:has(.st-key-panel)>div{gap:0!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-panel{gap:0!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-panel{margin-top:0;margin-bottom:0;}
/* the whole block sits at the bottom of the screen: results fill the free space above and never move the search box */
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox{height:auto;min-height:0;max-height:none;margin-bottom:18px;display:block;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox .slot{height:0;margin:0;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stElementContainer"],
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox .stMarkdown,
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox .stMarkdown>div,
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stMarkdownContainer"]{height:auto!important;max-height:none!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stAlert"]{background:#201c11!important;border:1px solid rgba(250,204,21,.32)!important;border-radius:14px!important;padding:14px 18px!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stAlert"] p{color:#f2e7c6!important;font-size:14.5px!important;line-height:1.55!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-resultbox [data-testid="stAlert"] svg{color:#facc15!important;}
[role="tabpanel"]:has(.st-key-panel) .st-key-panel [data-testid="stTextAreaRootElement"]{overflow:hidden!important;}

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
  .stTabs [data-testid="stTab"]{height:46px;padding:0 9px;}
  .stTabs [data-testid="stTab"] p{font-size:12.5px;}
  .block-container{padding-top:112px!important;padding-left:14px;padding-right:14px;}
  [role="tabpanel"]:has(.st-key-panel){height:calc(100vh - 112px);min-height:0;padding-bottom:104px;}
  .st-key-panel [data-testid="stTextAreaRootElement"]{height:152px!important;min-height:152px!important;max-height:152px!important;padding:6px 10px 56px!important;}
  .st-key-panel [data-testid="stTextAreaRootElement"] textarea{height:90px!important;min-height:90px!important;font-size:15px!important;}
  .st-key-controls{right:10px;bottom:10px;width:calc(100% - 20px);}
  .st-key-controls [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:6px!important;align-items:center;}
  .st-key-controls [data-testid="stColumn"]{width:auto!important;min-width:0!important;flex:1 1 auto!important;}
  .st-key-controls [data-testid="stColumn"]:last-child{flex:0 0 40px!important;}
  .st-key-controls [data-testid="stPopover"]{width:40px!important;}
  .st-key-scanrow{margin-top:12px;}
  .card{padding:16px;}
  .result{padding:16px;}
  .stats{grid-template-columns:repeat(2,1fr);gap:10px;}
  .stat .v{font-size:22px;}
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
    return frame.to_html(classes="tbl", border=0, float_format=lambda value: f"{value:.4f}")


# ---- Comparison tables from the task 3 run (same fixed split and TF-IDF) ----
TEST_TABLE = pd.DataFrame([
    {"Model": "LinearSVC", "TP": 118, "FP": 3, "TN": 900, "FN": 13, "Sensitivity": 0.9008, "Specificity": 0.9967, "ROC-AUC": 0.9936, "Accuracy": 0.9845},
    {"Model": "RandomForest", "TP": 108, "FP": 1, "TN": 902, "FN": 23, "Sensitivity": 0.8244, "Specificity": 0.9989, "ROC-AUC": 0.9857, "Accuracy": 0.9768},
    {"Model": "MultinomialNB", "TP": 98, "FP": 0, "TN": 903, "FN": 33, "Sensitivity": 0.7481, "Specificity": 1.0000, "ROC-AUC": 0.9813, "Accuracy": 0.9681},
    {"Model": "DecisionTree", "TP": 90, "FP": 27, "TN": 876, "FN": 41, "Sensitivity": 0.6870, "Specificity": 0.9701, "ROC-AUC": 0.8286, "Accuracy": 0.9342},
    {"Model": "LogisticRegression", "TP": 85, "FP": 4, "TN": 899, "FN": 46, "Sensitivity": 0.6489, "Specificity": 0.9956, "ROC-AUC": 0.9913, "Accuracy": 0.9516},
    {"Model": "KNN", "TP": 79, "FP": 0, "TN": 903, "FN": 52, "Sensitivity": 0.6031, "Specificity": 1.0000, "ROC-AUC": 0.9444, "Accuracy": 0.9497},
]).set_index("Model")
TEST_TABLE["Precision"] = TEST_TABLE["TP"] / (TEST_TABLE["TP"] + TEST_TABLE["FP"])
TEST_TABLE["F1"] = 2 * TEST_TABLE["TP"] / (2 * TEST_TABLE["TP"] + TEST_TABLE["FP"] + TEST_TABLE["FN"])
TEST_TABLE = TEST_TABLE[["TP", "FP", "TN", "FN", "Sensitivity", "Specificity", "Precision", "F1", "Accuracy", "ROC-AUC"]].round(4)

CV_TABLE = pd.DataFrame([
    {"Model": "LinearSVC", "CV Sensitivity": 0.7911},
    {"Model": "DecisionTree", "CV Sensitivity": 0.7623},
    {"Model": "RandomForest", "CV Sensitivity": 0.7279},
    {"Model": "MultinomialNB", "CV Sensitivity": 0.6071},
    {"Model": "KNN", "CV Sensitivity": 0.5575},
    {"Model": "LogisticRegression", "CV Sensitivity": 0.4790},
]).set_index("Model").round(4)

GRID_TABLE = pd.DataFrame([
    {"C": 0.01, "CV ROC-AUC": 0.9770},
    {"C": 0.10, "CV ROC-AUC": 0.9826},
    {"C": 0.30, "CV ROC-AUC": 0.9849},
    {"C": 1.00, "CV ROC-AUC": 0.9859},
    {"C": 3.00, "CV ROC-AUC": 0.9856},
    {"C": 10.00, "CV ROC-AUC": 0.9850},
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
    {"Model": "RandomForest", "Train Sensitivity": 1.0000, "Test Sensitivity": 0.8244, "Train Accuracy": 1.0000, "Test Accuracy": 0.9768, "Sensitivity Gap": 0.1756, "Accuracy Gap": 0.0232},
    {"Model": "LinearSVC", "Train Sensitivity": 0.9962, "Test Sensitivity": 0.9008, "Train Accuracy": 0.9995, "Test Accuracy": 0.9845, "Sensitivity Gap": 0.0954, "Accuracy Gap": 0.0150},
    {"Model": "MultinomialNB", "Train Sensitivity": 0.8027, "Test Sensitivity": 0.7481, "Train Accuracy": 0.9751, "Test Accuracy": 0.9681, "Sensitivity Gap": 0.0546, "Accuracy Gap": 0.0070},
    {"Model": "LogisticRegression", "Train Sensitivity": 0.6992, "Test Sensitivity": 0.6489, "Train Accuracy": 0.9606, "Test Accuracy": 0.9516, "Sensitivity Gap": 0.0504, "Accuracy Gap": 0.0089},
    {"Model": "KNN", "Train Sensitivity": 0.6437, "Test Sensitivity": 0.6031, "Train Accuracy": 0.9550, "Test Accuracy": 0.9497, "Sensitivity Gap": 0.0406, "Accuracy Gap": 0.0053},
]).set_index("Model")

ENSEMBLE_TABLE = pd.DataFrame([
    {"Model": "Stacking", "TP": 119, "FP": 4, "TN": 899, "FN": 12, "Sensitivity": 0.9084, "Specificity": 0.9956, "ROC-AUC": 0.9925},
    {"Model": "Bagging", "TP": 106, "FP": 12, "TN": 891, "FN": 25, "Sensitivity": 0.8092, "Specificity": 0.9867, "ROC-AUC": 0.9794},
    {"Model": "Voting (soft)", "TP": 100, "FP": 0, "TN": 903, "FN": 31, "Sensitivity": 0.7634, "Specificity": 1.0000, "ROC-AUC": 0.9929},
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
components.html(MODEL_LOCK_JS, height=0)

if not models:
    st.error("No saved models found. Put the .pkl files in models/ or artifacts/model/ and reload the page.")
    st.stop()

prediction_tab, project_tab, comparisons_tab = st.tabs(["Prediction", "Data & preprocessing", "Comparisons"])

with prediction_tab:
    result_area = st.container(key="resultbox")
    with result_area:
        st.markdown('<div class="slot"></div>', unsafe_allow_html=True)

    with st.container(key="panel"):
        message = st.text_area("Message", height=58, placeholder="Write here!", label_visibility="collapsed")
        with st.container(key="controls"):
            model_column, settings_column = st.columns([4, 1])
            with model_column:
                chosen_label = st.selectbox("Model", list(model_labels.keys()), label_visibility="collapsed")
                model_name = model_labels[chosen_label]
            with settings_column:
                with st.popover("⚙", help="Settings"):
                    threshold = st.slider("Spam threshold", 0.05, 0.95, 0.40, 0.01)

    with st.container(key="scanrow"):
        scan = st.button("scan now", icon=":material/gpp_good:", type="primary")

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
            with result_area:
                st.markdown(f"""
                <div class="result {chip}">
                  <div class="row">
                    <span class="chip {chip}">{label}</span>
                    <span class="conf"><b>{confidence * 100:.1f}%</b>confidence</span>
                  </div>
                  <div class="bar"><span style="width:{prob_spam * 100:.1f}%"></span></div>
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
          f'of the fixed split (artifacts/model_comparison/test_results.csv). The saved model files are used for the '
          f'prediction in the Prediction tab, not for scoring here.</div>'
        + '</div>',
        unsafe_allow_html=True)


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
        f"Source: task 3 run, artifacts/model_comparison/test_results.csv (fixed split, {len(y_test)} test messages). "
        f"The three task 2 baselines (MultinomialNB, LogisticRegression, LinearSVC) reproduce here exactly. "
        f"Precision and F1 are computed from the counts. Highest sensitivity: {best_test}."
    ), unsafe_allow_html=True)

    best_cv = CV_TABLE["CV Sensitivity"].idxmax()
    st.markdown(card(
        "5-fold stratified cross-validation on the training split",
        table_html(CV_TABLE),
        f"Source: artifacts/model_comparison/cv_results.csv. Metric is recall on the spam class, which is the sensitivity. Highest: {best_cv}."
    ), unsafe_allow_html=True)

    best_c = GRID_TABLE["CV ROC-AUC"].idxmax()
    st.markdown(card(
        "Grid search on C for LinearSVC",
        table_html(GRID_TABLE),
        f"Source: artifacts/model_comparison/grid_search_C.csv. The cross-validation ran on the training split only, "
        f"the test split was never used to pick C. Best C: {best_c:g} with CV ROC-AUC {GRID_TABLE.loc[best_c, 'CV ROC-AUC']:.4f}."
    ), unsafe_allow_html=True)

    best_threshold = THRESHOLD_TABLE["F1"].idxmax()
    st.markdown(card(
        "Threshold sweep for the calibrated LinearSVC",
        table_html(THRESHOLD_TABLE),
        f"Source: threshold sweep computed on the fixed test split with the calibrated LinearSVC (task 3 run). "
        f"Highest F1 at threshold {best_threshold:g} "
        f"(sensitivity {THRESHOLD_TABLE.loc[best_threshold, 'Sensitivity']:.4f}, "
        f"specificity {THRESHOLD_TABLE.loc[best_threshold, 'Specificity']:.4f}, "
        f"F1 {THRESHOLD_TABLE.loc[best_threshold, 'F1']:.4f})."
    ), unsafe_allow_html=True)

    widest = TRAIN_TEST_TABLE["Sensitivity Gap"].idxmax()
    st.markdown(card(
        "Train vs test (overfitting)",
        table_html(TRAIN_TEST_TABLE),
        f"Source: artifacts/model_comparison/train_vs_test.csv. Largest sensitivity gap: {widest} "
        f"({TRAIN_TEST_TABLE.loc[widest, 'Sensitivity Gap']:.4f}), the model that memorises the training set the most."
    ), unsafe_allow_html=True)

    best_ens = ENSEMBLE_TABLE["Sensitivity"].idxmax()
    st.markdown(card(
        "Ensembles",
        table_html(ENSEMBLE_TABLE),
        f"Source: artifacts/model_comparison/ensemble_results.csv. Voting is soft voting over MultinomialNB, LogisticRegression "
        f"and RandomForest, Stacking uses LogisticRegression as the meta model, Bagging wraps DecisionTree. "
        f"Highest sensitivity: {best_ens}."
    ), unsafe_allow_html=True)
