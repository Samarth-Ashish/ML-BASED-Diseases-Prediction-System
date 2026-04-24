import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import io

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── SESSION STATE ─────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = {}
if "last_disease" not in st.session_state:
    st.session_state.last_disease = ""

# ─── THEME STYLES ──────────────────────────────────────────────────────────────
def inject_css(dark):
    if dark:
        bg        = "#0d1117"
        sidebar   = "#161b22"
        card      = "#1c2333"
        border    = "#30363d"
        text      = "#e6edf3"
        subtext   = "#8b949e"
        accent    = "#00d4aa"
        accent2   = "#58a6ff"
        danger    = "#f85149"
        warning   = "#e3b341"
        success   = "#3fb950"
        input_bg  = "#21262d"
        shadow    = "rgba(0,212,170,0.15)"
    else:
        bg        = "#f0f4f8"
        sidebar   = "#ffffff"
        card      = "#ffffff"
        border    = "#d0d7de"
        text      = "#1c2128"
        subtext   = "#57606a"
        accent    = "#0d6efd"
        accent2   = "#0891b2"
        danger    = "#cf222e"
        warning   = "#9a6700"
        success   = "#1a7f37"
        input_bg  = "#ffffff"
        shadow    = "rgba(13,110,253,0.12)"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

    /* ── Root ── */
    :root {{
        --bg: {bg};
        --sidebar: {sidebar};
        --card: {card};
        --border: {border};
        --text: {text};
        --subtext: {subtext};
        --accent: {accent};
        --accent2: {accent2};
        --danger: {danger};
        --warning: {warning};
        --success: {success};
        --input-bg: {input_bg};
        --shadow: {shadow};
    }}

    /* ── Global ── */
    html, body, [class*="css"] {{
        font-family: 'Sora', sans-serif !important;
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }}
    .stApp {{ background-color: var(--bg) !important; }}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {{
        background-color: var(--sidebar) !important;
        border-right: 1px solid var(--border);
    }}
    [data-testid="stSidebar"] * {{ color: var(--text) !important; }}

    /* ── Header ── */
    .app-header {{
        background: linear-gradient(135deg, var(--card) 0%, {'#162032' if dark else '#e8f4fd'} 100%);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 28px 32px 22px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }}
    .app-header::before {{
        content: '';
        position: absolute;
        top: -40px; right: -40px;
        width: 180px; height: 180px;
        background: radial-gradient(circle, var(--accent) 0%, transparent 70%);
        opacity: 0.08;
        border-radius: 50%;
    }}
    .app-title {{
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
        background: linear-gradient(90deg, var(--accent), var(--accent2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
    }}
    .app-subtitle {{
        color: var(--subtext);
        font-size: 0.95rem;
        margin-top: 4px;
        font-weight: 400;
    }}

    /* ── Disease Cards in Sidebar ── */
    .disease-card-active, .disease-card {{
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 6px;
        cursor: pointer;
        transition: all 0.2s;
        font-size: 0.88rem;
        font-weight: 500;
    }}

    /* ── Section Cards ── */
    .section-card {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 22px 24px;
        margin-bottom: 18px;
        box-shadow: 0 4px 24px var(--shadow);
    }}
    .section-title {{
        font-size: 1.05rem;
        font-weight: 600;
        color: var(--accent);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .section-title::after {{
        content: '';
        flex: 1;
        height: 1px;
        background: var(--border);
    }}

    /* ── Inputs ── */
    .stNumberInput input, .stSelectbox select, .stTextInput input {{
        background-color: var(--input-bg) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text) !important;
        font-family: 'Sora', sans-serif !important;
        font-size: 0.9rem !important;
        transition: border-color 0.2s !important;
    }}
    .stNumberInput input:focus, .stSelectbox select:focus {{
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px rgba(0,212,170,0.1) !important;
        outline: none !important;
    }}
    label {{ color: var(--text) !important; font-size: 0.85rem !important; font-weight: 500 !important; }}
    .stSlider {{ color: var(--text) !important; }}

    /* ── Predict Button ── */
    .stButton > button {{
        background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 28px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.3px !important;
        transition: all 0.2s !important;
        box-shadow: 0 4px 14px var(--shadow) !important;
        width: 100% !important;
    }}
    .stButton > button:hover {{
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px var(--shadow) !important;
        opacity: 0.92 !important;
    }}

    /* ── Result Box ── */
    .result-positive {{
        background: linear-gradient(135deg, {'#2d1b1b' if dark else '#fff0f0'}, {'#1c1c2e' if dark else '#fdf0ff'});
        border: 1.5px solid var(--danger);
        border-radius: 14px;
        padding: 24px;
        text-align: center;
    }}
    .result-negative {{
        background: linear-gradient(135deg, {'#1b2d1b' if dark else '#f0fff0'}, {'#1c2a1c' if dark else '#f0fef0'});
        border: 1.5px solid var(--success);
        border-radius: 14px;
        padding: 24px;
        text-align: center;
    }}
    .result-label {{
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 6px;
    }}
    .result-sub {{
        font-size: 0.9rem;
        color: var(--subtext);
        margin-bottom: 14px;
    }}

    /* ── Confidence Bar ── */
    .conf-bar-wrap {{
        background: var(--border);
        border-radius: 100px;
        height: 10px;
        margin: 8px 0 4px;
        overflow: hidden;
    }}
    .conf-bar {{
        height: 100%;
        border-radius: 100px;
        transition: width 1s ease;
    }}

    /* ── Risk Badge ── */
    .badge-high   {{ background: var(--danger);  color: white; padding: 3px 12px; border-radius: 100px; font-size: 0.78rem; font-weight: 600; }}
    .badge-medium {{ background: var(--warning); color: white; padding: 3px 12px; border-radius: 100px; font-size: 0.78rem; font-weight: 600; }}
    .badge-low    {{ background: var(--success); color: white; padding: 3px 12px; border-radius: 100px; font-size: 0.78rem; font-weight: 600; }}

    /* ── Info Chips ── */
    .info-chip {{
        display: inline-block;
        background: {'rgba(0,212,170,0.1)' if dark else 'rgba(13,110,253,0.08)'};
        color: var(--accent);
        border: 1px solid var(--accent);
        border-radius: 100px;
        padding: 2px 12px;
        font-size: 0.78rem;
        font-weight: 500;
        margin: 2px;
    }}

    /* ── Download button ── */
    .stDownloadButton > button {{
        background: {'#21262d' if dark else '#f0f4f8'} !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        width: 100% !important;
    }}
    .stDownloadButton > button:hover {{
        border-color: var(--accent) !important;
        color: var(--accent) !important;
    }}

    /* ── Hide streamlit branding ── */
    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    header {{ visibility: hidden; }}

    /* ── Selectbox / Dropdown ── */
    [data-baseweb="select"] > div {{
        background-color: var(--input-bg) !important;
        border-color: var(--border) !important;
        border-radius: 8px !important;
    }}
    [data-baseweb="select"] * {{ color: var(--text) !important; }}
    [data-baseweb="popover"] * {{
        background-color: var(--card) !important;
        color: var(--text) !important;
    }}

    /* ── Radio ── */
    .stRadio label {{ font-size: 0.88rem !important; }}

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {{
        background: var(--card);
        border-radius: 10px;
        padding: 4px;
        border: 1px solid var(--border);
        gap: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px !important;
        color: var(--subtext) !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
    }}
    .stTabs [aria-selected="true"] {{
        background: var(--accent) !important;
        color: white !important;
    }}

    /* ── Divider ── */
    hr {{ border-color: var(--border) !important; }}

    /* ── Scrollbar ── */
    ::-webkit-scrollbar {{ width: 6px; }}
    ::-webkit-scrollbar-track {{ background: var(--bg); }}
    ::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 10px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: var(--subtext); }}

    /* ── Metric ── */
    [data-testid="metric-container"] {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px 18px !important;
    }}
    [data-testid="metric-container"] label {{ color: var(--subtext) !important; font-size: 0.78rem !important; }}
    [data-testid="metric-container"] [data-testid="stMetricValue"] {{ color: var(--text) !important; font-size: 1.4rem !important; font-weight: 700 !important; }}

    /* ── Tooltip helper text ── */
    .help-text {{ color: var(--subtext); font-size: 0.78rem; margin-top: -6px; margin-bottom: 10px; }}
    </style>
    """, unsafe_allow_html=True)

inject_css(st.session_state.dark_mode)

# ─── DISEASE CONFIGURATION ─────────────────────────────────────────────────────
DISEASE_CONFIG = {
    "🩸 Anemia": {
        "key": "anemia",
        "icon": "🩸",
        "description": "Blood disorder affecting red blood cells and hemoglobin levels",
        "color": "#ff6b6b",
        "features": {
            "Gender":     {"type": "select",  "options": [0, 1], "labels": ["Female (0)", "Male (1)"],   "help": "Biological sex"},
            "Hemoglobin": {"type": "number",  "min": 3.0,  "max": 20.0, "default": 13.5, "step": 0.1,  "help": "g/dL — Normal: 12–17"},
            "MCH":        {"type": "number",  "min": 10.0, "max": 45.0, "default": 27.5, "step": 0.1,  "help": "pg — Normal: 27–33"},
            "MCHC":       {"type": "number",  "min": 20.0, "max": 40.0, "default": 32.5, "step": 0.1,  "help": "g/dL — Normal: 32–36"},
            "MCV":        {"type": "number",  "min": 50.0, "max": 130.0,"default": 85.0, "step": 0.5,  "help": "fL — Normal: 80–100"},
        }
    },
    "🍬 Diabetes": {
        "key": "diabetes",
        "icon": "🍬",
        "description": "Metabolic disease causing high blood sugar (Pima Indians Dataset)",
        "color": "#ffd93d",
        "features": {
            "Pregnancies":              {"type": "number", "min": 0,   "max": 20,   "default": 1,    "step": 1,    "help": "Number of pregnancies"},
            "Glucose":                  {"type": "number", "min": 0,   "max": 300,  "default": 110,  "step": 1,    "help": "mg/dL — Plasma glucose (2-hr OGTT). Normal: 70–140"},
            "BloodPressure":            {"type": "number", "min": 0,   "max": 130,  "default": 72,   "step": 1,    "help": "mm Hg — Diastolic. Normal: 60–80"},
            "SkinThickness":            {"type": "number", "min": 0,   "max": 100,  "default": 23,   "step": 1,    "help": "mm — Triceps skin fold. Normal: 10–40"},
            "Insulin":                  {"type": "number", "min": 0,   "max": 900,  "default": 79,   "step": 1,    "help": "µU/mL — 2-Hr serum insulin. Normal: 16–166"},
            "BMI":                      {"type": "number", "min": 0.0, "max": 70.0, "default": 32.0, "step": 0.1,  "help": "kg/m² — Body Mass Index. Normal: 18.5–24.9"},
            "DiabetesPedigreeFunction": {"type": "number", "min": 0.0, "max": 2.5,  "default": 0.47, "step": 0.01, "help": "Genetic risk function (0–2.5)"},
            "Age":                      {"type": "number", "min": 1,   "max": 120,  "default": 33,   "step": 1,    "help": "Age in years"},
        }
    },
    "🦋 Hypothyroid": {
        "key": "hypothyroid",
        "icon": "🦋",
        "description": "Underactive thyroid gland failing to produce sufficient hormones",
        "color": "#a29bfe",
        "features": {
            "age":                       {"type": "number", "min": 0,   "max": 120, "default": 45,  "step": 1,    "help": "Age in years"},
            "sex":                       {"type": "select", "options": [0, 1], "labels": ["Female (0)", "Male (1)"], "help": "Biological sex"},
            "on thyroxine":              {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Currently on thyroxine medication"},
            "query on thyroxine":        {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Query regarding thyroxine"},
            "on antithyroid medication": {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "On antithyroid meds"},
            "sick":                      {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Currently sick"},
            "pregnant":                  {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Currently pregnant"},
            "thyroid surgery":           {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "History of thyroid surgery"},
            "I131 treatment":            {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Radioactive iodine treatment"},
            "query hypothyroid":         {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Query: hypothyroid?"},
            "query hyperthyroid":        {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Query: hyperthyroid?"},
            "lithium":                   {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Lithium medication"},
            "goitre":                    {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Goitre present"},
            "tumor":                     {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Tumor present"},
            "hypopituitary":             {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Hypopituitary condition"},
            "psych":                     {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Psychiatric condition"},
            "TSH":                       {"type": "number", "min": 0.0, "max": 500.0, "default": 2.5,  "step": 0.01, "help": "mIU/L — Thyroid Stimulating Hormone. Normal: 0.4–4.0"},
            "T3":                        {"type": "number", "min": 0.0, "max": 20.0,  "default": 1.7,  "step": 0.01, "help": "nmol/L — Triiodothyronine. Normal: 1.0–2.8"},
            "TT4":                       {"type": "number", "min": 0.0, "max": 400.0, "default": 107.0,"step": 0.1,  "help": "nmol/L — Total T4. Normal: 58–161"},
            "T4U":                       {"type": "number", "min": 0.0, "max": 3.0,   "default": 1.0,  "step": 0.01, "help": "T4U binding ratio. Normal: 0.7–1.3"},
            "FTI":                       {"type": "number", "min": 0.0, "max": 400.0, "default": 111.0,"step": 0.1,  "help": "Free Thyroxine Index. Normal: 65–170"},
        }
    },
    "🫘 Kidney": {
        "key": "kidney",
        "icon": "🫘",
        "description": "Chronic kidney disease affecting filtering ability of kidneys",
        "color": "#fd79a8",
        "features": {
            "age":  {"type": "number", "min": 0,   "max": 100, "default": 50,   "step": 1,    "help": "Age in years"},
            "bp":   {"type": "number", "min": 50,  "max": 180, "default": 80,   "step": 1,    "help": "mm/Hg — Blood pressure. Normal: 60–80"},
            "sg":   {"type": "number", "min": 1.00,"max": 1.03,"default": 1.02, "step": 0.001,"help": "Specific gravity of urine. Normal: 1.005–1.025"},
            "al":   {"type": "number", "min": 0,   "max": 5,   "default": 0,    "step": 1,    "help": "Albumin (0–5 scale). Normal: 0"},
            "su":   {"type": "number", "min": 0,   "max": 5,   "default": 0,    "step": 1,    "help": "Sugar (0–5 scale). Normal: 0"},
            "rbc":  {"type": "select", "options": [0, 1], "labels": ["Normal (0)", "Abnormal (1)"], "help": "Red blood cells in urine"},
            "pc":   {"type": "select", "options": [0, 1], "labels": ["Normal (0)", "Abnormal (1)"], "help": "Pus cells in urine"},
            "pcc":  {"type": "select", "options": [0, 1], "labels": ["Not Present (0)", "Present (1)"], "help": "Pus cell clumps"},
            "ba":   {"type": "select", "options": [0, 1], "labels": ["Not Present (0)", "Present (1)"], "help": "Bacteria"},
            "bgr":  {"type": "number", "min": 22,  "max": 500, "default": 121,  "step": 1,    "help": "mgs/dl — Blood glucose random. Normal: 70–140"},
            "bu":   {"type": "number", "min": 1,   "max": 400, "default": 36,   "step": 1,    "help": "mgs/dl — Blood urea. Normal: 7–20"},
            "sc":   {"type": "number", "min": 0.0, "max": 80.0,"default": 1.2,  "step": 0.1,  "help": "mgs/dl — Serum creatinine. Normal: 0.5–1.2"},
            "sod":  {"type": "number", "min": 100, "max": 165, "default": 137,  "step": 0.5,  "help": "mEq/L — Sodium. Normal: 135–145"},
            "pot":  {"type": "number", "min": 2.0, "max": 50.0,"default": 4.6,  "step": 0.1,  "help": "mEq/L — Potassium. Normal: 3.5–5.0"},
            "hemo": {"type": "number", "min": 3.0, "max": 18.0,"default": 13.5, "step": 0.1,  "help": "g — Hemoglobin. Normal: 12–17"},
            "pcv":  {"type": "number", "min": 9,   "max": 55,  "default": 41,   "step": 1,    "help": "% — Packed cell volume. Normal: 36–50"},
            "wc":   {"type": "number", "min": 2200,"max": 26400,"default":8400, "step": 100,  "help": "cells/cumm — WBC count. Normal: 4000–11000"},
            "rc":   {"type": "number", "min": 2.1, "max": 8.0, "default": 4.7,  "step": 0.1,  "help": "millions/cmm — RBC count. Normal: 4.5–5.5"},
            "htn":  {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Hypertension"},
            "dm":   {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Diabetes mellitus"},
            "cad":  {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Coronary artery disease"},
            "appet":{"type": "select", "options": [0, 1], "labels": ["Poor (0)", "Good (1)"], "help": "Appetite"},
            "pe":   {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Pedal edema (swollen feet)"},
            "ane":  {"type": "select", "options": [0, 1], "labels": ["No (0)", "Yes (1)"], "help": "Anemia"},
        }
    },
    "🫀 Liver": {
        "key": "liver",
        "icon": "🫀",
        "description": "Liver disease detection from blood enzyme and protein levels",
        "color": "#55efc4",
        "features": {
            "age":              {"type": "number", "min": 1,   "max": 100,  "default": 45,  "step": 1,   "help": "Age in years"},
            "gender":           {"type": "select", "options": [0, 1], "labels": ["Female (0)", "Male (1)"], "help": "Biological sex"},
            "total_bilirubin":  {"type": "number", "min": 0.0, "max": 100.0,"default": 0.7, "step": 0.1, "help": "mg/dL — Total Bilirubin. Normal: 0.2–1.0"},
            "direct_bilirubin": {"type": "number", "min": 0.0, "max": 50.0, "default": 0.1, "step": 0.1, "help": "mg/dL — Direct Bilirubin. Normal: 0–0.3"},
            "alkphos":          {"type": "number", "min": 60,  "max": 3000, "default": 200, "step": 1,   "help": "IU/L — Alkaline Phosphatase. Normal: 44–147"},
            "sgpt":             {"type": "number", "min": 7,   "max": 3000, "default": 25,  "step": 1,   "help": "IU/L — Alanine Aminotransferase (ALT). Normal: 7–56"},
            "sgot":             {"type": "number", "min": 10,  "max": 4000, "default": 28,  "step": 1,   "help": "IU/L — Aspartate Aminotransferase (AST). Normal: 10–40"},
            "total_proteins":   {"type": "number", "min": 2.0, "max": 10.0, "default": 6.8, "step": 0.1, "help": "g/dL — Total Proteins. Normal: 6.3–8.2"},
            "albumin":          {"type": "number", "min": 0.0, "max": 6.0,  "default": 3.5, "step": 0.1, "help": "g/dL — Albumin. Normal: 3.5–5.5"},
            "ag_ratio":         {"type": "number", "min": 0.0, "max": 3.0,  "default": 1.0, "step": 0.01,"help": "Albumin/Globulin ratio. Normal: 1.0–2.5"},
        }
    },
}

# ─── HELPER FUNCTIONS ──────────────────────────────────────────────────────────
def load_artifacts(disease_key):
    """Load all pkl artifacts for a given disease."""
    artifacts = {}
    required = ["model", "scaler", "imputer", "feature_names", "threshold"]
    for name in required:
        path = f"models/{disease_key}_{name}.pkl"
        if not os.path.exists(path):
            return None, f"Missing file: `{path}`"
        with open(path, "rb") as f:
            artifacts[name] = pickle.load(f)
    return artifacts, None


def safe_impute(df, imputer, feature_names):
    """
    Bug-fix: bypass imputer.transform() to avoid sklearn version mismatches.
    Reads imputer.statistics_ directly (always available across all sklearn versions)
    and fills NaN values using pandas .fillna() — completely sidesteps the
    SimpleImputer internal attribute incompatibility between Colab and local envs.
    """
    df_copy = df.copy()
    for i, col in enumerate(feature_names):
        if col in df_copy.columns and i < len(imputer.statistics_):
            df_copy[col] = df_copy[col].fillna(float(imputer.statistics_[i]))
    return df_copy[feature_names]


def predict(patient_data, disease_key):
    """Run full prediction pipeline with safe_impute fix."""
    artifacts, err = load_artifacts(disease_key)
    if err:
        return None, err

    model         = artifacts["model"]
    scaler        = artifacts["scaler"]
    imputer       = artifacts["imputer"]
    feature_names = artifacts["feature_names"]
    threshold     = artifacts["threshold"]

    # Build DataFrame in correct column order
    patient_df = pd.DataFrame([patient_data])
    # Ensure all required features exist (fill missing with NaN)
    for col in feature_names:
        if col not in patient_df.columns:
            patient_df[col] = np.nan

    # ── Safe impute (sklearn-version-safe) ──
    patient_imputed = safe_impute(patient_df, imputer, feature_names)

    # ── Scale ──
    patient_scaled = scaler.transform(patient_imputed)

    # ── Predict ──
    probability = float(model.predict_proba(patient_scaled)[0, 1])
    prediction  = 1 if probability >= threshold else 0

    risk = "HIGH" if probability >= 0.70 else ("MEDIUM" if probability >= 0.40 else "LOW")

    return {
        "prediction":  prediction,
        "probability": probability,
        "threshold":   threshold,
        "risk":        risk,
        "label":       "POSITIVE — Disease Detected" if prediction == 1 else "NEGATIVE — No Disease Found",
    }, None


# ─── PDF REPORT GENERATOR ──────────────────────────────────────────────────────
def generate_pdf_report(disease_name, patient_data, result, feature_config):
    """Generate a downloadable PDF report using ReportLab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    # ── Color palette ──
    TEAL   = colors.HexColor("#00c4a0")
    NAVY   = colors.HexColor("#0d1b2a")
    GRAY   = colors.HexColor("#57606a")
    RED    = colors.HexColor("#cf222e")
    GREEN  = colors.HexColor("#1a7f37")
    YELLOW = colors.HexColor("#9a6700")
    LIGHT  = colors.HexColor("#f6f8fa")
    WHITE  = colors.white

    styles = getSampleStyleSheet()
    story  = []

    # ── Title Block ──
    title_style = ParagraphStyle("title", fontSize=22, fontName="Helvetica-Bold",
                                  textColor=NAVY, alignment=TA_CENTER, spaceAfter=4)
    sub_style   = ParagraphStyle("sub",   fontSize=10, fontName="Helvetica",
                                  textColor=GRAY, alignment=TA_CENTER, spaceAfter=16)

    story.append(Paragraph("🧬 MediPredict AI", title_style))
    story.append(Paragraph("AI-Powered Disease Risk Assessment Report", sub_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL, spaceAfter=12))

    # ── Meta info ──
    now = datetime.now().strftime("%B %d, %Y  |  %I:%M %p")
    meta_data = [
        ["Disease Module:", disease_name],
        ["Report Generated:", now],
        ["Model Type:", "XGBoost Ensemble (SMOTE + Threshold-Tuned)"],
    ]
    meta_table = Table(meta_data, colWidths=[4*cm, 13*cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME",  (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",  (0, 0), (-1, -1), 9),
        ("FONTNAME",  (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("TEXTCOLOR", (1, 0), (1, -1), GRAY),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # ── Result Banner ──
    is_positive = result["prediction"] == 1
    result_color = RED if is_positive else GREEN
    risk_color   = {
        "HIGH": RED, "MEDIUM": YELLOW, "LOW": GREEN
    }.get(result["risk"], GREEN)

    result_data = [[
        Paragraph(f"<b>{result['label']}</b>",
                  ParagraphStyle("res", fontSize=13, fontName="Helvetica-Bold",
                                  textColor=WHITE, alignment=TA_CENTER)),
    ]]
    result_table = Table(result_data, colWidths=[17*cm])
    result_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), result_color),
        ("ROUNDEDCORNERS", [8]),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 10))

    # ── Probability + Risk ──
    prob_pct = round(result["probability"] * 100, 2)
    stats_data = [
        ["Metric", "Value", "Interpretation"],
        ["Disease Probability", f"{prob_pct}%",
         "High Risk" if prob_pct >= 70 else ("Moderate Risk" if prob_pct >= 40 else "Low Risk")],
        ["Decision Threshold", f"{round(result['threshold']*100, 1)}%", "Model-tuned on validation set"],
        ["Risk Level", result["risk"], "Based on probability score"],
    ]
    stats_table = Table(stats_data, colWidths=[6*cm, 4*cm, 7*cm])
    stats_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT, WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#d0d7de")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TEXTCOLOR", (1, 1), (1, -1), risk_color),
        ("FONTNAME",  (1, 1), (1, -1), "Helvetica-Bold"),
    ]))
    story.append(stats_table)
    story.append(Spacer(1, 16))

    # ── Input Values Table ──
    story.append(Paragraph("Patient Input Values",
                            ParagraphStyle("sec", fontSize=11, fontName="Helvetica-Bold",
                                            textColor=NAVY, spaceAfter=8)))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#d0d7de"), spaceAfter=8))

    input_rows = [["Parameter", "Value Entered", "Reference / Notes"]]
    for feat, val in patient_data.items():
        cfg  = feature_config.get(feat, {})
        help_txt = cfg.get("help", "—")
        # For select fields, show the label
        if cfg.get("type") == "select":
            labels = cfg.get("labels", [])
            opts   = cfg.get("options", [])
            try:
                idx  = opts.index(int(val))
                disp = labels[idx] if idx < len(labels) else str(val)
            except (ValueError, IndexError):
                disp = str(val)
        else:
            disp = str(val)
        input_rows.append([feat, disp, help_txt])

    col_w = [5.5*cm, 4*cm, 7.5*cm]
    input_table = Table(input_rows, colWidths=col_w, repeatRows=1)
    input_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  TEAL),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT, WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d7de")),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ALIGN",         (1, 0), (1, -1),  "CENTER"),
    ]))
    story.append(input_table)
    story.append(Spacer(1, 16))

    # ── Disclaimer ──
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#d0d7de"), spaceAfter=8))
    disclaimer = (
        "<b>⚠ Medical Disclaimer:</b> This report is generated by an AI/ML model for "
        "informational and educational purposes only. It does NOT constitute a medical "
        "diagnosis. Please consult a qualified healthcare professional for any medical "
        "advice, diagnosis, or treatment. The model's predictions are based on statistical "
        "patterns and may not be accurate for every individual."
    )
    story.append(Paragraph(
        disclaimer,
        ParagraphStyle("disc", fontSize=7.5, fontName="Helvetica", textColor=GRAY,
                        leading=11, spaceBefore=4)
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer


# ─── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Theme toggle
    col_logo, col_theme = st.columns([3, 1])
    with col_logo:
        st.markdown("### 🧬 MediPredict")
    with col_theme:
        theme_label = "☀️" if st.session_state.dark_mode else "🌙"
        if st.button(theme_label, key="theme_btn", help="Toggle theme"):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()

    st.markdown("<hr style='margin:8px 0;border-color:var(--border)'>", unsafe_allow_html=True)
    st.markdown("<p style='color:var(--subtext);font-size:0.78rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;margin-bottom:10px'>Select Disease Module</p>", unsafe_allow_html=True)

    disease_display = list(DISEASE_CONFIG.keys())
    selected_disease = st.radio(
        "disease_select",
        disease_display,
        label_visibility="collapsed",
        key="disease_radio"
    )

    st.markdown("<hr style='margin:14px 0;border-color:var(--border)'>", unsafe_allow_html=True)

    cfg = DISEASE_CONFIG[selected_disease]
    st.markdown(f"""
    <div style='background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px;'>
      <div style='font-size:1.4rem;margin-bottom:4px'>{cfg['icon']}</div>
      <div style='font-weight:600;font-size:0.9rem;color:var(--text);margin-bottom:4px'>{selected_disease.split(' ', 1)[1]}</div>
      <div style='font-size:0.78rem;color:var(--subtext);line-height:1.5'>{cfg['description']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:14px 0;border-color:var(--border)'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='color:var(--subtext);font-size:0.75rem;line-height:1.6'>
      <b style='color:var(--text)'>Model Stack</b><br>
      XGBoost · RandomForest<br>
      Voting Classifier · SMOTE<br>
      StandardScaler · Median Imputer<br><br>
      <b style='color:var(--text)'>Diseases Covered</b><br>
      Anemia · Diabetes · Thyroid<br>
      Kidney Disease · Liver Disease
    </div>
    """, unsafe_allow_html=True)


# ─── MAIN CONTENT ──────────────────────────────────────────────────────────────
# Header
st.markdown("""
<div class="app-header">
  <h1 class="app-title">🧬 MediPredict AI</h1>
  <p class="app-subtitle">Multiple Disease Prediction System &nbsp;·&nbsp; ML-Powered Clinical Risk Assessment</p>
</div>
""", unsafe_allow_html=True)

cfg          = DISEASE_CONFIG[selected_disease]
disease_key  = cfg["key"]
feat_config  = cfg["features"]
feature_list = list(feat_config.keys())

# ── If disease changed, clear previous result ──
if st.session_state.last_disease != selected_disease:
    st.session_state.prediction_result = None
    st.session_state.last_disease = selected_disease

# ── Input Form ──
st.markdown(f"""
<div class="section-card">
  <div class="section-title">{cfg['icon']} Patient Data Input — {selected_disease.split(' ',1)[1]}</div>
</div>
""", unsafe_allow_html=True)

# Determine grid columns (2 or 3 depending on feature count)
n_features = len(feat_config)
n_cols     = 3 if n_features > 8 else 2

input_values = {}
feat_items   = list(feat_config.items())

with st.form(key="prediction_form"):
    # Render in rows of n_cols
    for row_start in range(0, n_features, n_cols):
        row_items = feat_items[row_start: row_start + n_cols]
        cols = st.columns(n_cols)
        for col_idx, (feat_name, feat_cfg) in enumerate(row_items):
            with cols[col_idx]:
                if feat_cfg["type"] == "select":
                    options = feat_cfg["options"]
                    labels  = feat_cfg["labels"]
                    label_map = dict(zip(labels, options))
                    selected_label = st.selectbox(
                        f"{feat_name}",
                        options=labels,
                        help=feat_cfg.get("help", ""),
                        key=f"inp_{feat_name}"
                    )
                    input_values[feat_name] = label_map[selected_label]
                else:
                    input_values[feat_name] = st.number_input(
                        f"{feat_name}",
                        min_value=float(feat_cfg["min"]),
                        max_value=float(feat_cfg["max"]),
                        value=float(feat_cfg["default"]),
                        step=float(feat_cfg["step"]),
                        help=feat_cfg.get("help", ""),
                        key=f"inp_{feat_name}"
                    )

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.form_submit_button(
        f"  🔍  Run {selected_disease.split(' ',1)[1]} Prediction  ",
        use_container_width=True
    )

# ── Prediction Logic ──
if predict_btn:
    with st.spinner("Analyzing patient data…"):
        result, error = predict(input_values, disease_key)

    if error:
        st.error(f"**Model Error:** {error}\n\n"
                 f"Make sure your `.pkl` files are inside a `models/` folder "
                 f"in the same directory as `app.py`.")
    else:
        st.session_state.prediction_result = result
        st.session_state.last_inputs       = input_values.copy()

# ── Result Display ──
if st.session_state.prediction_result:
    result   = st.session_state.prediction_result
    prob_pct = round(result["probability"] * 100, 2)
    is_pos   = result["prediction"] == 1

    result_class = "result-positive" if is_pos else "result-negative"
    result_icon  = "🔴" if is_pos else "🟢"
    result_color = "#f85149" if is_pos else "#3fb950"
    badge_class  = f"badge-{result['risk'].lower()}"

    bar_color = (
        "#f85149" if result["risk"] == "HIGH"
        else ("#e3b341" if result["risk"] == "MEDIUM" else "#3fb950")
    )

    st.markdown(f"""
    <div class="{result_class}" style="margin-top:20px">
      <div class="result-label" style="color:{result_color}">{result_icon} {result['label']}</div>
      <div class="result-sub">{selected_disease.split(' ',1)[1]} Assessment</div>
      <span class="{badge_class}">⚡ {result['risk']} RISK</span>
      <div style="margin-top:18px;max-width:400px;margin-left:auto;margin-right:auto">
        <div style="display:flex;justify-content:space-between;font-size:0.82rem;color:var(--subtext);margin-bottom:4px">
          <span>Disease Probability</span>
          <span style="font-weight:700;color:{result_color}">{prob_pct}%</span>
        </div>
        <div class="conf-bar-wrap">
          <div class="conf-bar" style="width:{prob_pct}%;background:{bar_color}"></div>
        </div>
        <div style="display:flex;justify-content:flex-end;font-size:0.75rem;color:var(--subtext)">
          Threshold: {round(result['threshold']*100,1)}%
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Metrics ──
    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Disease Probability", f"{prob_pct}%")
    with m2:
        st.metric("Risk Level", result["risk"])
    with m3:
        st.metric("Decision Threshold", f"{round(result['threshold']*100,1)}%")

    # ── PDF Download ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-title' style='font-size:0.85rem'>📄 Download Report</div>",
                unsafe_allow_html=True)

    pdf_buffer = generate_pdf_report(
        disease_name = selected_disease.split(' ', 1)[1],
        patient_data = st.session_state.last_inputs,
        result       = result,
        feature_config = feat_config
    )

    fname = f"MediPredict_{disease_key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    st.download_button(
        label   = "⬇️  Download Patient Report (PDF)",
        data    = pdf_buffer,
        file_name = fname,
        mime    = "application/pdf",
        use_container_width=True
    )

    st.markdown("""
    <div style="margin-top:14px;padding:10px 14px;border-radius:8px;
    background:rgba(255,193,7,0.08);border:1px solid rgba(255,193,7,0.25);
    font-size:0.78rem;color:var(--subtext);line-height:1.6">
      ⚠️ <strong>Disclaimer:</strong> This AI prediction is for informational purposes only.
      It is not a medical diagnosis. Please consult a qualified healthcare professional.
    </div>
    """, unsafe_allow_html=True)


# ─── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;color:var(--subtext);font-size:0.75rem;
border-top:1px solid var(--border);padding-top:16px">
  MediPredict AI &nbsp;·&nbsp; Built with Streamlit &amp; scikit-learn
  &nbsp;·&nbsp; XGBoost · LightGBM · SMOTE
</div>
""", unsafe_allow_html=True)
