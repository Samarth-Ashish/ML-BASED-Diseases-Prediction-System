# 🧬 MediPredict AI — Deployment Guide

## Folder Structure (REQUIRED)

Your GitHub repo must look **exactly** like this:

```
your-repo/
│
├── app.py                          ← Main Streamlit app
├── requirements.txt                ← Python dependencies
├── runtime.txt                     ← Python version (python-3.12)
│
└── models/                         ← ALL .pkl files go here
    ├── anemia_model.pkl
    ├── anemia_scaler.pkl
    ├── anemia_imputer.pkl
    ├── anemia_feature_names.pkl
    ├── anemia_threshold.pkl
    │
    ├── diabetes_model.pkl
    ├── diabetes_scaler.pkl
    ├── diabetes_imputer.pkl
    ├── diabetes_feature_names.pkl
    ├── diabetes_threshold.pkl
    │
    ├── hypothyroid_model.pkl
    ├── hypothyroid_scaler.pkl
    ├── hypothyroid_imputer.pkl
    ├── hypothyroid_feature_names.pkl
    ├── hypothyroid_threshold.pkl
    │
    ├── kidney_model.pkl
    ├── kidney_scaler.pkl
    ├── kidney_imputer.pkl
    ├── kidney_feature_names.pkl
    ├── kidney_threshold.pkl
    │
    ├── liver_model.pkl
    ├── liver_scaler.pkl
    ├── liver_imputer.pkl
    ├── liver_feature_names.pkl
    └── liver_threshold.pkl
```

> **Important:** Create the `models/` folder and move all your `.pkl` files into it.

---

## Steps to Deploy on Streamlit Cloud

1. **Create `runtime.txt`** in your repo root:
   ```
   python-3.12
   ```

2. **Create the `models/` folder** and upload all 25 `.pkl` files (5 per disease).

3. **Push everything** to GitHub.

4. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
   - Repository: your repo
   - Branch: `main`
   - Main file: `app.py`
   - Click **Deploy**

---

## Bug Fix Explained: safe_impute()

The `safe_impute()` function in `app.py` bypasses `imputer.transform()` entirely.

**Why?** scikit-learn changed internal attributes between versions (the version used
in Google Colab vs. the version on Streamlit Cloud may differ). Instead of calling
`imputer.transform()`, we read `imputer.statistics_` directly (which is always
available in every sklearn version) and apply it via pandas `.fillna()`.

```python
def safe_impute(df, imputer, feature_names):
    df_copy = df.copy()
    for i, col in enumerate(feature_names):
        if col in df_copy.columns and i < len(imputer.statistics_):
            df_copy[col] = df_copy[col].fillna(float(imputer.statistics_[i]))
    return df_copy[feature_names]
```

---

## Features

- 🩸 **Anemia** — Hemoglobin, MCH, MCHC, MCV
- 🍬 **Diabetes** — Pima Indians Dataset (8 features)
- 🦋 **Hypothyroid** — 21 clinical + hormonal features
- 🫘 **Kidney Disease** — 24 blood/urine test features
- 🫀 **Liver Disease** — 10 enzyme/protein markers

## App Features

- ☀️/🌙 Light / Dark theme toggle
- AI prediction with confidence score & risk level
- PDF report download with full patient data summary
- Tooltips and reference ranges for every input field
