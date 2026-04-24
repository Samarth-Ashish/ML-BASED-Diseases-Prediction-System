import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
from datetime import datetime
import io

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediPredict — Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# NEOMORPHIC CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg: #e8ecf1;
    --shadow-light: #ffffff;
    --shadow-dark: #b8bec7;
    --accent: #4f7cff;
    --accent-2: #7c53ff;
    --text-primary: #2d3748;
    --text-secondary: #718096;
    --success: #38a169;
    --danger: #e53e3e;
    --warning: #d69e2e;
    --card-bg: #e8ecf1;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text-primary);
}

/* Main background */
.stApp {
    background-color: var(--bg) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #dde2ea !important;
    border-right: none !important;
    box-shadow: 4px 0 15px rgba(0,0,0,0.06) !important;
}

/* Hide default streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; }

/* Neomorphic card */
.neo-card {
    background: var(--card-bg);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 8px 8px 20px var(--shadow-dark), -8px -8px 20px var(--shadow-light);
    margin-bottom: 1.5rem;
    border: 1px solid rgba(255,255,255,0.6);
}

.neo-card-inner {
    background: var(--card-bg);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    box-shadow: inset 3px 3px 8px var(--shadow-dark), inset -3px -3px 8px var(--shadow-light);
    margin-bottom: 1rem;
}

/* Page title */
.page-title {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
    letter-spacing: -0.5px;
}

.page-subtitle {
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin-bottom: 1.5rem;
    font-weight: 400;
}

/* Section labels */
.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.8rem;
    margin-top: 1.2rem;
}

/* Disease badge */
.disease-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: white;
    padding: 0.3rem 0.9rem;
    border-radius: 50px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    box-shadow: 0 4px 12px rgba(79,124,255,0.3);
    margin-bottom: 1rem;
}

/* Result display */
.result-positive {
    background: linear-gradient(135deg, #fff5f5, #fed7d7);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    border-left: 4px solid var(--danger);
    box-shadow: 6px 6px 16px #c8cdd5, -4px -4px 12px #ffffff;
}

.result-negative {
    background: linear-gradient(135deg, #f0fff4, #c6f6d5);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    border-left: 4px solid var(--success);
    box-shadow: 6px 6px 16px #c8cdd5, -4px -4px 12px #ffffff;
}

.result-title {
    font-size: 1.3rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}

.result-subtitle {
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-bottom: 1rem;
}

/* Risk meter */
.risk-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 1rem;
    border-radius: 50px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.risk-high { background: #fed7d7; color: #c53030; }
.risk-medium { background: #fefcbf; color: #975a16; }
.risk-low { background: #c6f6d5; color: #276749; }

/* Confidence bar */
.conf-bar-container {
    background: #d1d8e2;
    border-radius: 50px;
    height: 10px;
    overflow: hidden;
    box-shadow: inset 2px 2px 5px #b8bec7, inset -2px -2px 5px #ffffff;
    margin: 0.5rem 0 1rem 0;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 50px;
    transition: width 0.8s ease;
}

/* Streamlit widget overrides */
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] > div > div {
    background: var(--card-bg) !important;
    border: none !important;
    border-radius: 10px !important;
    box-shadow: inset 2px 2px 6px var(--shadow-dark), inset -2px -2px 6px var(--shadow-light) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

div[data-testid="stNumberInput"] input:focus {
    box-shadow: inset 2px 2px 6px var(--shadow-dark), inset -2px -2px 6px var(--shadow-light), 0 0 0 2px var(--accent) !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.3px !important;
    box-shadow: 5px 5px 14px #b0b8c5, -3px -3px 10px #ffffff, 0 4px 15px rgba(79,124,255,0.35) !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 6px 6px 18px #b0b8c5, -3px -3px 12px #ffffff, 0 6px 20px rgba(79,124,255,0.45) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
    box-shadow: inset 3px 3px 8px rgba(0,0,0,0.15) !important;
}

/* Download button */
.stDownloadButton > button {
    background: linear-gradient(135deg, #38a169, #2f855a) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.7rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    box-shadow: 5px 5px 14px #b0b8c5, 0 4px 15px rgba(56,161,105,0.35) !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 6px 6px 18px #b0b8c5, 0 6px 20px rgba(56,161,105,0.45) !important;
}

/* Radio and checkbox */
.stRadio > div, .stCheckbox > div {
    background: transparent !important;
}

/* Horizontal divider */
.neo-divider {
    border: none;
    height: 1px;
    background: linear-gradient(to right, transparent, var(--shadow-dark), transparent);
    margin: 1.5rem 0;
}

/* Sidebar header */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1.5rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid rgba(0,0,0,0.07);
}
.sidebar-brand-text {
    font-size: 1.1rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* Info metric */
.metric-box {
    text-align: center;
    padding: 1rem;
    background: var(--card-bg);
    border-radius: 14px;
    box-shadow: 5px 5px 12px var(--shadow-dark), -5px -5px 12px var(--shadow-light);
}
.metric-value {
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-label {
    font-size: 0.72rem;
    color: var(--text-secondary);
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

/* Disclaimer */
.disclaimer {
    background: #f7fafc;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.72rem;
    color: var(--text-secondary);
    border-left: 3px solid var(--accent);
    box-shadow: inset 2px 2px 5px var(--shadow-dark), inset -2px -2px 5px #ffffff;
}

/* Stale info tag */
.info-tag {
    font-size: 0.7rem;
    font-weight: 500;
    color: var(--text-secondary);
    background: #edf2f7;
    border-radius: 6px;
    padding: 0.2rem 0.6rem;
    display: inline-block;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DISEASE CONFIG  (features, labels, ranges, types)
# ─────────────────────────────────────────────────────────────────────────────
DISEASE_CONFIG = {
    "Diabetes": {
        "key": "diabetes",
        "icon": "🩸",
        "color": "#4f7cff",
        "description": "Detects Type 2 Diabetes using the Pima Indians dataset.",
        "features": {
            "Pregnancies":              {"label": "Pregnancies",              "type": "int",   "min": 0,   "max": 20,    "default": 1,   "unit": "count", "help": "Number of times pregnant"},
            "Glucose":                  {"label": "Glucose",                  "type": "float", "min": 0,   "max": 300,   "default": 120, "unit": "mg/dL", "help": "Plasma glucose concentration (2-hr oral glucose tolerance)"},
            "BloodPressure":            {"label": "Blood Pressure",           "type": "float", "min": 0,   "max": 150,   "default": 72,  "unit": "mm Hg", "help": "Diastolic blood pressure"},
            "SkinThickness":            {"label": "Skin Thickness",           "type": "float", "min": 0,   "max": 100,   "default": 23,  "unit": "mm",    "help": "Triceps skin fold thickness"},
            "Insulin":                  {"label": "Insulin",                  "type": "float", "min": 0,   "max": 900,   "default": 79,  "unit": "μU/mL", "help": "2-Hour serum insulin"},
            "BMI":                      {"label": "BMI",                      "type": "float", "min": 0,   "max": 70,    "default": 32,  "unit": "kg/m²", "help": "Body mass index"},
            "DiabetesPedigreeFunction": {"label": "Diabetes Pedigree Fn",    "type": "float", "min": 0.0, "max": 3.0,   "default": 0.47,"unit": "",      "help": "Diabetes pedigree function (family history score)", "step": 0.001},
            "Age":                      {"label": "Age",                      "type": "int",   "min": 1,   "max": 120,   "default": 33,  "unit": "yrs",   "help": "Patient age in years"},
        }
    },
    "Liver Disease": {
        "key": "liver",
        "icon": "🟤",
        "color": "#d69e2e",
        "description": "Detects Liver Disease using the Indian Liver Patient Dataset.",
        "features": {
            "age":              {"label": "Age",                    "type": "int",   "min": 1,    "max": 120,   "default": 45,   "unit": "yrs",   "help": "Patient age"},
            "gender":           {"label": "Gender",                 "type": "bool",  "options": {"Male": 1, "Female": 0},    "default": "Male",  "help": "Patient gender"},
            "total_bilirubin":  {"label": "Total Bilirubin",        "type": "float", "min": 0.0,  "max": 75.0,  "default": 1.0,  "unit": "mg/dL", "help": "Total bilirubin level"},
            "direct_bilirubin": {"label": "Direct Bilirubin",       "type": "float", "min": 0.0,  "max": 20.0,  "default": 0.3,  "unit": "mg/dL", "help": "Direct (conjugated) bilirubin"},
            "alkphos":          {"label": "Alkaline Phosphotase",   "type": "int",   "min": 0,    "max": 2200,  "default": 210,  "unit": "IU/L",  "help": "Alkaline phosphotase enzyme level"},
            "sgpt":             {"label": "SGPT (ALT)",             "type": "int",   "min": 0,    "max": 2000,  "default": 28,   "unit": "IU/L",  "help": "Alanine aminotransferase (liver enzyme)"},
            "sgot":             {"label": "SGOT (AST)",             "type": "int",   "min": 0,    "max": 5000,  "default": 42,   "unit": "IU/L",  "help": "Aspartate aminotransferase (liver enzyme)"},
            "total_proteins":   {"label": "Total Proteins",         "type": "float", "min": 0.0,  "max": 10.0,  "default": 6.8,  "unit": "g/dL",  "help": "Total protein level in blood"},
            "albumin":          {"label": "Albumin",                "type": "float", "min": 0.0,  "max": 6.0,   "default": 3.5,  "unit": "g/dL",  "help": "Serum albumin level"},
            "ag_ratio":         {"label": "A/G Ratio",              "type": "float", "min": 0.0,  "max": 3.0,   "default": 1.0,  "unit": "",      "help": "Albumin-to-globulin ratio"},
        }
    },
    "Kidney Disease": {
        "key": "kidney",
        "icon": "🟡",
        "color": "#e53e3e",
        "description": "Detects Chronic Kidney Disease (CKD) using clinical data.",
        "features": {
            "age":  {"label": "Age",              "type": "float", "min": 1,   "max": 120,  "default": 50,  "unit": "yrs",   "help": "Patient age"},
            "bp":   {"label": "Blood Pressure",   "type": "float", "min": 50,  "max": 180,  "default": 80,  "unit": "mm/Hg", "help": "Diastolic blood pressure"},
            "sg":   {"label": "Specific Gravity", "type": "float", "min": 1.0, "max": 1.03, "default": 1.02,"unit": "",      "help": "Urine specific gravity", "step": 0.001},
            "al":   {"label": "Albumin",          "type": "float", "min": 0,   "max": 5,    "default": 0,   "unit": "",      "help": "Urine albumin (0–5 scale)"},
            "su":   {"label": "Sugar",            "type": "float", "min": 0,   "max": 5,    "default": 0,   "unit": "",      "help": "Urine sugar (0–5 scale)"},
            "rbc":  {"label": "Red Blood Cells",  "type": "bool",  "options": {"Normal": 0, "Abnormal": 1},     "default": "Normal",    "help": "RBC in urine"},
            "pc":   {"label": "Pus Cells",        "type": "bool",  "options": {"Normal": 0, "Abnormal": 1},     "default": "Normal",    "help": "Pus cells in urine"},
            "pcc":  {"label": "Pus Cell Clumps",  "type": "bool",  "options": {"Not Present": 0, "Present": 1}, "default": "Not Present","help": "Pus cell clumps in urine"},
            "ba":   {"label": "Bacteria",         "type": "bool",  "options": {"Not Present": 0, "Present": 1}, "default": "Not Present","help": "Bacteria in urine"},
            "bgr":  {"label": "Blood Glucose",    "type": "float", "min": 22,  "max": 500,  "default": 120, "unit": "mg/dL", "help": "Random blood glucose"},
            "bu":   {"label": "Blood Urea",       "type": "float", "min": 1,   "max": 400,  "default": 35,  "unit": "mg/dL", "help": "Blood urea level"},
            "sc":   {"label": "Serum Creatinine", "type": "float", "min": 0.0, "max": 15.0, "default": 1.2, "unit": "mg/dL", "help": "Serum creatinine level"},
            "sod":  {"label": "Sodium",           "type": "float", "min": 100, "max": 170,  "default": 137, "unit": "mEq/L", "help": "Serum sodium level"},
            "pot":  {"label": "Potassium",        "type": "float", "min": 2.0, "max": 10.0, "default": 4.5, "unit": "mEq/L", "help": "Serum potassium level"},
            "hemo": {"label": "Hemoglobin",       "type": "float", "min": 3.0, "max": 18.0, "default": 13.5,"unit": "g/dL",  "help": "Hemoglobin level"},
            "pcv":  {"label": "Packed Cell Vol.", "type": "float", "min": 9,   "max": 54,   "default": 40,  "unit": "%",     "help": "Packed cell volume (hematocrit)"},
            "wc":   {"label": "WBC Count",        "type": "float", "min": 2000,"max": 26400,"default": 7500,"unit": "/mm³",  "help": "White blood cell count"},
            "rc":   {"label": "RBC Count",        "type": "float", "min": 2.0, "max": 8.0,  "default": 4.7, "unit": "mill/cmm","help": "Red blood cell count"},
            "htn":  {"label": "Hypertension",     "type": "bool",  "options": {"No": 0, "Yes": 1},           "default": "No",         "help": "Hypertension"},
            "dm":   {"label": "Diabetes Mellitus","type": "bool",  "options": {"No": 0, "Yes": 1},           "default": "No",         "help": "Diabetes mellitus"},
            "cad":  {"label": "Coronary Art. Disease","type": "bool","options": {"No": 0, "Yes": 1},         "default": "No",         "help": "Coronary artery disease"},
            "appet":{"label": "Appetite",         "type": "bool",  "options": {"Good": 1, "Poor": 0},        "default": "Good",       "help": "Patient appetite"},
            "pe":   {"label": "Pedal Edema",      "type": "bool",  "options": {"No": 0, "Yes": 1},           "default": "No",         "help": "Pedal edema"},
            "ane":  {"label": "Anemia",           "type": "bool",  "options": {"No": 0, "Yes": 1},           "default": "No",         "help": "Anemia"},
        }
    },
    "Hypothyroid": {
        "key": "hypothyroid",
        "icon": "🦋",
        "color": "#7c53ff",
        "description": "Detects Hypothyroidism using thyroid panel data.",
        "features": {
            "age":                       {"label": "Age",                      "type": "float", "min": 1,  "max": 120, "default": 45,  "unit": "yrs",  "help": "Patient age"},
            "sex":                       {"label": "Sex",                      "type": "bool",  "options": {"Male": 1, "Female": 0},            "default": "Female",  "help": "Patient sex"},
            "on thyroxine":              {"label": "On Thyroxine",             "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Currently on thyroxine medication"},
            "query on thyroxine":        {"label": "Query on Thyroxine",       "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Query about thyroxine"},
            "on antithyroid medication": {"label": "On Antithyroid Meds",      "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "On antithyroid medication"},
            "sick":                      {"label": "Currently Sick",           "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Patient is currently sick"},
            "pregnant":                  {"label": "Pregnant",                 "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Patient is pregnant"},
            "thyroid surgery":           {"label": "Thyroid Surgery",          "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "History of thyroid surgery"},
            "I131 treatment":            {"label": "I131 Treatment",           "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Had I131 radioactive iodine treatment"},
            "query hypothyroid":         {"label": "Query Hypothyroid",        "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Query for hypothyroid"},
            "query hyperthyroid":        {"label": "Query Hyperthyroid",       "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Query for hyperthyroid"},
            "lithium":                   {"label": "Lithium",                  "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "On lithium treatment"},
            "goitre":                    {"label": "Goitre",                   "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Goitre present"},
            "tumor":                     {"label": "Tumor",                    "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Tumor present"},
            "hypopituitary":             {"label": "Hypopituitary",            "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Hypopituitary condition"},
            "psych":                     {"label": "Psych",                    "type": "bool",  "options": {"No": 0, "Yes": 1},                 "default": "No",      "help": "Psychological condition"},
            "TSH":                       {"label": "TSH Level",                "type": "float", "min": 0.0, "max": 100.0,"default": 2.0, "unit": "mIU/L","help": "Thyroid stimulating hormone level", "step": 0.01},
            "T3":                        {"label": "T3 Level",                 "type": "float", "min": 0.0, "max": 15.0, "default": 2.0, "unit": "nmol/L","help": "Triiodothyronine level", "step": 0.01},
            "TT4":                       {"label": "TT4 Level",                "type": "float", "min": 0.0, "max": 500.0,"default": 100.0,"unit": "nmol/L","help": "Total thyroxine level"},
            "T4U":                       {"label": "T4U Level",                "type": "float", "min": 0.0, "max": 3.0,  "default": 1.0,  "unit": "",    "help": "T4U binding protein level", "step": 0.01},
            "FTI":                       {"label": "FTI",                      "type": "float", "min": 0.0, "max": 500.0,"default": 100.0,"unit": "",    "help": "Free thyroxine index"},
        }
    },
    "Anemia": {
        "key": "anemia",
        "icon": "💉",
        "color": "#e53e3e",
        "description": "Detects Anemia based on CBC blood test parameters.",
        "features": {
            "Gender":     {"label": "Gender",      "type": "bool",  "options": {"Male": 1, "Female": 0}, "default": "Male", "help": "Patient gender"},
            "Hemoglobin": {"label": "Hemoglobin",  "type": "float", "min": 3.0, "max": 20.0, "default": 13.5,"unit": "g/dL", "help": "Hemoglobin level"},
            "MCH":        {"label": "MCH",         "type": "float", "min": 10.0,"max": 45.0, "default": 27.0,"unit": "pg",   "help": "Mean corpuscular hemoglobin"},
            "MCHC":       {"label": "MCHC",        "type": "float", "min": 25.0,"max": 40.0, "default": 33.0,"unit": "g/dL", "help": "Mean corpuscular hemoglobin concentration"},
            "MCV":        {"label": "MCV",         "type": "float", "min": 50.0,"max": 120.0,"default": 85.0,"unit": "fL",   "help": "Mean corpuscular volume"},
        }
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
MODELS_DIR = "models"

@st.cache_resource
def load_artifacts(disease_key):
    """Load model artifacts from pickle files."""
    artifacts = {}
    required = ["model", "scaler", "imputer", "feature_names", "threshold"]
    try:
        for name in required:
            fpath = os.path.join(MODELS_DIR, f"{disease_key}_{name}.pkl")
            if not os.path.exists(fpath):
                return None, f"Missing: `{fpath}`"
            with open(fpath, "rb") as f:
                artifacts[name] = pickle.load(f)
        return artifacts, None
    except Exception as e:
        return None, str(e)


def predict(patient_data: dict, artifacts: dict):
    model        = artifacts["model"]
    scaler       = artifacts["scaler"]
    imputer      = artifacts["imputer"]
    feature_names = artifacts["feature_names"]
    threshold    = artifacts["threshold"]

    patient_df = pd.DataFrame([patient_data])[feature_names]
    patient_imp = pd.DataFrame(imputer.transform(patient_df), columns=feature_names)
    patient_scaled = scaler.transform(patient_imp)

    prob  = model.predict_proba(patient_scaled)[0, 1]
    pred  = 1 if prob >= threshold else 0
    risk  = "HIGH" if prob >= 0.7 else "MEDIUM" if prob >= 0.4 else "LOW"

    return {
        "prediction": pred,
        "probability": round(float(prob) * 100, 2),
        "threshold": round(float(threshold), 4),
        "risk": risk,
    }


def generate_report_text(patient_name, patient_age, patient_gender,
                          disease_name, result, config, inputs) -> str:
    """Generate a plain-text medical-style report."""
    now = datetime.now().strftime("%B %d, %Y  %I:%M %p")
    pred_label = "POSITIVE — Disease Detected" if result["prediction"] == 1 else "NEGATIVE — No Disease Detected"
    risk_label = result["risk"]
    conf = result["probability"]

    lines = [
        "=" * 70,
        "               MEDIPREDICT — DIAGNOSTIC PREDICTION REPORT",
        "=" * 70,
        "",
        f"  Report Date   : {now}",
        f"  Patient Name  : {patient_name or 'N/A'}",
        f"  Age           : {patient_age or 'N/A'}",
        f"  Gender        : {patient_gender or 'N/A'}",
        f"  Disease Panel : {disease_name}",
        "",
        "-" * 70,
        "  PREDICTION RESULT",
        "-" * 70,
        "",
        f"  Outcome       : {pred_label}",
        f"  Confidence    : {conf:.1f}%",
        f"  Risk Level    : {risk_label}",
        f"  Threshold     : {result['threshold']}",
        "",
        "-" * 70,
        "  INPUT PARAMETERS",
        "-" * 70,
        "",
    ]

    feat_cfg = config["features"]
    for feat_key, val in inputs.items():
        if feat_key in feat_cfg:
            label = feat_cfg[feat_key]["label"]
            unit  = feat_cfg[feat_key].get("unit", "")
            unit_str = f" {unit}" if unit else ""
            lines.append(f"  {label:<35} {val}{unit_str}")

    lines += [
        "",
        "=" * 70,
        "  DISCLAIMER",
        "=" * 70,
        "",
        "  This report is generated by an AI/ML model for informational",
        "  purposes only. It does NOT constitute a medical diagnosis.",
        "  Please consult a qualified healthcare professional for",
        "  clinical interpretation and treatment decisions.",
        "",
        "                        — MediPredict AI System —",
        "=" * 70,
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand"><span style="font-size:1.5rem">🩺</span><span class="sidebar-brand-text">MediPredict</span></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Select Disease Panel</div>', unsafe_allow_html=True)
    selected_disease = st.radio(
        label="disease_selector",
        options=list(DISEASE_CONFIG.keys()),
        format_func=lambda x: f"{DISEASE_CONFIG[x]['icon']}  {x}",
        label_visibility="collapsed"
    )

    st.markdown('<hr class="neo-divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Patient Info (for report)</div>', unsafe_allow_html=True)
    patient_name   = st.text_input("Full Name",   placeholder="e.g. Rajan Mehta")
    patient_age    = st.text_input("Age",          placeholder="e.g. 34")
    patient_gender = st.selectbox("Gender", ["—", "Male", "Female", "Other"])

    st.markdown('<hr class="neo-divider">', unsafe_allow_html=True)
    st.markdown('<div class="disclaimer">⚠️ <strong>For educational use only.</strong> Predictions are not a substitute for professional medical advice.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
config = DISEASE_CONFIG[selected_disease]
disease_key = config["key"]

st.markdown(f'<div class="page-title">Disease Prediction</div>', unsafe_allow_html=True)
st.markdown(f'<div class="page-subtitle">Enter patient parameters below to generate a diagnostic prediction.</div>', unsafe_allow_html=True)

# Disease badge + description
st.markdown(f"""
<div class="neo-card" style="padding:1.2rem 1.8rem; margin-bottom:1.2rem;">
    <div class="disease-badge">{config['icon']} {selected_disease}</div>
    <div style="font-size:0.85rem; color:var(--text-secondary);">{config['description']}</div>
</div>
""", unsafe_allow_html=True)

# Check model availability
artifacts, err = load_artifacts(disease_key)
if err:
    st.markdown(f"""
    <div class="neo-card" style="border-left: 4px solid #e53e3e;">
        <div style="font-size:1.1rem; font-weight:600; color:#e53e3e; margin-bottom:0.5rem;">⚠️ Model Files Not Found</div>
        <div style="font-size:0.85rem; color:var(--text-secondary);">
            Place your downloaded <code>.pkl</code> files in a folder called <strong>models/</strong> next to <code>app.py</code>.<br><br>
            <strong>Expected files:</strong><br>
            <code>{disease_key}_model.pkl</code> &nbsp;|&nbsp;
            <code>{disease_key}_scaler.pkl</code> &nbsp;|&nbsp;
            <code>{disease_key}_imputer.pkl</code> &nbsp;|&nbsp;
            <code>{disease_key}_feature_names.pkl</code> &nbsp;|&nbsp;
            <code>{disease_key}_threshold.pkl</code>
        </div>
        <div style="margin-top:0.8rem; font-size:0.78rem; color:#e53e3e;">Error: {err}</div>
    </div>
    """, unsafe_allow_html=True)

# ── Input form
features = config["features"]
feat_keys = list(features.keys())
inputs = {}

# Divide features into two columns
mid = (len(feat_keys) + 1) // 2
left_keys  = feat_keys[:mid]
right_keys = feat_keys[mid:]

st.markdown('<div class="section-label">Patient Parameters</div>', unsafe_allow_html=True)

col_l, col_r = st.columns(2, gap="large")

def render_inputs(col, keys):
    with col:
        for fk in keys:
            fc = features[fk]
            step = fc.get("step", 1 if fc["type"] == "int" else 0.1)
            if fc["type"] == "bool":
                opts = list(fc["options"].keys())
                val = st.selectbox(
                    f'{fc["label"]}',
                    opts,
                    index=opts.index(fc["default"]),
                    help=fc.get("help", ""),
                    key=f"input_{disease_key}_{fk}"
                )
                inputs[fk] = fc["options"][val]
            else:
                unit = f' ({fc["unit"]})' if fc.get("unit") else ""
                val = st.number_input(
                    f'{fc["label"]}{unit}',
                    min_value=float(fc["min"]),
                    max_value=float(fc["max"]),
                    value=float(fc["default"]),
                    step=float(step),
                    help=fc.get("help", ""),
                    key=f"input_{disease_key}_{fk}"
                )
                inputs[fk] = val

render_inputs(col_l, left_keys)
render_inputs(col_r, right_keys)

# ── Predict button
st.markdown("<br>", unsafe_allow_html=True)
pred_col, _ = st.columns([1, 2])
with pred_col:
    predict_clicked = st.button("🔍  Run Prediction", use_container_width=True)

# ── Results
if predict_clicked:
    if artifacts is None:
        st.error("Cannot predict: model files are missing. See instructions above.")
    else:
        with st.spinner("Analyzing patient data…"):
            try:
                result = predict(inputs, artifacts)
            except Exception as ex:
                st.error(f"Prediction error: {ex}")
                st.stop()

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Prediction Result</div>', unsafe_allow_html=True)

        is_positive = result["prediction"] == 1
        result_class = "result-positive" if is_positive else "result-negative"
        result_icon  = "🔴" if is_positive else "🟢"
        result_text  = f"POSITIVE — {selected_disease} Detected" if is_positive else f"NEGATIVE — No {selected_disease} Detected"

        risk = result["risk"]
        risk_class = {"HIGH": "risk-high", "MEDIUM": "risk-medium", "LOW": "risk-low"}[risk]
        risk_icon  = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}[risk]

        conf = result["probability"]
        bar_color = "#e53e3e" if is_positive else "#38a169"

        st.markdown(f"""
        <div class="{result_class}">
            <div class="result-title" style="color:{'#c53030' if is_positive else '#276749'}">
                {result_icon} {result_text}
            </div>
            <div class="result-subtitle">AI model confidence score</div>

            <div style="display:flex; gap:1.5rem; align-items:center; flex-wrap:wrap;">
                <div>
                    <div style="font-size:2rem; font-weight:700; color:{'#c53030' if is_positive else '#276749'}">
                        {conf:.1f}%
                    </div>
                    <div style="font-size:0.72rem; color:var(--text-secondary); text-transform:uppercase; letter-spacing:0.8px;">Confidence</div>
                </div>
                <div style="flex:1; min-width:180px;">
                    <div class="conf-bar-container">
                        <div class="conf-bar-fill" style="width:{conf}%; background:{bar_color};"></div>
                    </div>
                    <div class="risk-pill {risk_class}">{risk_icon} {risk} Risk</div>
                </div>
                <div>
                    <div style="font-size:0.85rem; font-weight:600; color:var(--text-secondary);">Threshold</div>
                    <div style="font-size:1rem; font-weight:700;">{result['threshold']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Download report
        st.markdown("<br>", unsafe_allow_html=True)
        report_text = generate_report_text(
            patient_name, patient_age,
            patient_gender if patient_gender != "—" else "",
            selected_disease, result, config, inputs
        )

        dl_col, _ = st.columns([1, 2])
        with dl_col:
            st.download_button(
                label="📄  Download Patient Report",
                data=report_text,
                file_name=f"MediPredict_{disease_key}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )

        # ── Summary metrics row
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Summary</div>', unsafe_allow_html=True)
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(f'<div class="metric-box"><div class="metric-value">{conf:.0f}%</div><div class="metric-label">Confidence</div></div>', unsafe_allow_html=True)
        with mc2:
            st.markdown(f'<div class="metric-box"><div class="metric-value" style="font-size:1.2rem">{"POS" if is_positive else "NEG"}</div><div class="metric-label">Outcome</div></div>', unsafe_allow_html=True)
        with mc3:
            st.markdown(f'<div class="metric-box"><div class="metric-value" style="font-size:1.2rem; {"color:#c53030" if risk=="HIGH" else "color:#975a16" if risk=="MEDIUM" else "color:#276749"}">{risk}</div><div class="metric-label">Risk Level</div></div>', unsafe_allow_html=True)
        with mc4:
            st.markdown(f'<div class="metric-box"><div class="metric-value" style="font-size:1.1rem">{len(inputs)}</div><div class="metric-label">Parameters</div></div>', unsafe_allow_html=True)
