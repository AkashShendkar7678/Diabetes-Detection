# GlucoCheck — Diabetes Risk Predictor

A clean, responsive **Flask** web application that uses a trained **Logistic Regression** model (`scikit-learn`) to estimate diabetes risk from 8 patient health metrics.

> **Medical Disclaimer:** This project is for **educational and demonstration purposes only**. It is not a medical device and must not be used as a substitute for professional medical advice, diagnosis, or treatment.

---

## Features

- **Modern Multi-Page UI (Flask + Jinja2 + Pure CSS/JS)** — zero external CDN dependencies or build step; works cleanly offline.
- **Risk Assessment Page (`/`)**
  - Measurements grouped into **Lab & Clinical Measurements** and **Personal & History** sections.
  - Hover, keyboard-focus, and tap-friendly **`?` tooltips** explaining every field.
  - Inline **typical dataset range hints** plus gentle live notes when values fall outside the training range.
  - Built-in **BMI Calculator** (enter height in cm and weight in kg to calculate and auto-fill BMI with WHO category).
  - One-click **Low-Risk Sample** and **High-Risk Sample** buttons for quick demos.
  - Server-side validation for missing, blank, non-numeric, non-finite (`NaN`/`Inf`), negative, and physiologically invalid zero values (while preserving typed inputs).
- **Interactive Result Popup Modal**
  - Animated **SVG radial risk gauge** showing estimated diabetes probability.
  - **Model confidence** and **estimated risk** metrics.
  - **Top Influencing Factors** computed directly from the patient's standardized inputs and Logistic Regression coefficients (`βᵢ × zᵢ`).
  - **Actionable wellness tips** tailored to lower-risk vs. higher-risk estimates (doctor follow-up, diet, movement, hydration, sleep).
  - Close via **×**, **Got It**, clicking outside, or **Escape**, plus a clean **Print Summary** option.
- **Model & Feature Guide Page (`/about`)**
  - Dataset overview (`768` records) and class distribution bar.
  - Held-out test-set metrics (**70.8% accuracy**, **60.0% precision**, **50.0% recall**, **54.5% F1** on class 1) and confusion matrix.
  - Horizontal bar chart of the **standardized model coefficients** loaded live from `diabetes_model.pkl`.
  - Detailed feature reference table (min, median, max, zero-imputation counts, units, descriptions).
  - Interactive FAQ section.

---

## Tech Stack

- **Backend:** Python 3.12, Flask
- **ML & Data:** scikit-learn (`1.7.2`), pandas, NumPy, joblib
- **Frontend:** Jinja2 HTML templates, custom CSS design system, lightweight vanilla JavaScript
- **Training Notebook:** Jupyter Notebook ([Diabetes.ipynb](Diabetes.ipynb))

---

## Project Structure

```text
Logistic Regression Project/
├── app.py                  # Flask server, validation, explainability, and routes
├── requirements.txt        # Python dependencies
├── diabetes.csv            # Pima Indians Diabetes dataset (768 rows)
├── Diabetes.ipynb          # EDA, preprocessing, model training, and export notebook
├── diabetes_model.pkl      # Saved LogisticRegression model
├── scaler.pkl              # Saved StandardScaler
├── templates/
│   ├── base.html           # Shared navbar, SVG logo, and footer
│   ├── index.html          # Main risk assessment page + result popup modal
│   └── about.html          # Model overview, metrics, coefficients, and FAQ
├── static/
│   ├── style.css           # Responsive design system and print styles
│   └── app.js              # Presets, BMI calculator, tooltips, range notes, modal JS
├── README.md               # Project documentation
└── MODEL_CARD.md           # Model details, exact metrics, and limitations
```

---

## Getting Started

### 1. Create / activate a virtual environment (optional if `venv/` already exists)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

> Tip: `diabetes_model.pkl` and `scaler.pkl` were saved with `scikit-learn 1.7.2`. Matching that version prevents pickle deserialization warnings or errors.

### 3. Run the Flask app

```powershell
.\venv\Scripts\python.exe app.py
```

Open your browser at:

- **Risk Assessment:** `http://127.0.0.1:5000/`
- **Model & Guide:** `http://127.0.0.1:5000/about`

To enable Flask's development reloader/debugger locally:

```powershell
$env:FLASK_DEBUG = "true"
.\venv\Scripts\python.exe app.py
```

---

## Routes

| Method | Path | Description |
| ------ | ---- | ----------- |
| `GET` | `/` | Renders the diabetes risk assessment form and quick reference sidebar. |
| `POST` | `/predict` | Validates the 8 form inputs, scales them with `scaler.pkl`, runs `diabetes_model.pkl`, and returns the page with the result popup modal (`200` on valid input, `400` on validation error). |
| `GET` | `/about` | Displays dataset stats, evaluation metrics, standardized feature coefficients, feature reference table, and FAQ. |

### Expected Form Fields (`POST /predict`)

`pregnancies`, `glucose`, `blood_pressure`, `skin_thickness`, `insulin`, `bmi`, `diabetes_pedigree`, `age`

- `pregnancies` and `diabetes_pedigree` must be finite and `>= 0`.
- All other fields must be finite and `> 0`.

---

## Model Summary

See [MODEL_CARD.md](MODEL_CARD.md) for full details on dataset preprocessing, exact metrics, feature coefficients, and limitations (including the known median-imputation data-leakage caveat from the original notebook).

---

## Potential Future Improvements

- Wrap preprocessing (`SimpleImputer(strategy="median")` + `StandardScaler` + `LogisticRegression`) inside a single `sklearn.pipeline.Pipeline` fit strictly on `x_train`.
- Replace the hardcoded CSV path in [Diabetes.ipynb](Diabetes.ipynb) with `"diabetes.csv"`.
- Pin exact versions in [requirements.txt](requirements.txt).
- Tune the classification threshold or class weights to improve recall for positive diabetes cases.
- Add automated `pytest` tests and a production WSGI server (e.g., `gunicorn` or `waitress`) for deployment.
