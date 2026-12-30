import math
import os
from pathlib import Path

from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

ZERO_AS_MISSING_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

FIELD_SPECS = [
    {
        "name": "pregnancies",
        "column": "Pregnancies",
        "label": "Pregnancies",
        "unit": "count",
        "group": "personal",
        "step": "1",
        "min_html": "0",
        "must_be_positive": False,
        "placeholder": "e.g. 2",
        "range_label": "0 – 17",
        "typical_min": 0,
        "typical_max": 17,
        "tooltip": "Total number of times pregnant. Enter 0 if never pregnant.",
        "description": "Number of pregnancies recorded.",
    },
    {
        "name": "glucose",
        "column": "Glucose",
        "label": "Glucose",
        "unit": "mg/dL",
        "group": "clinical",
        "step": "any",
        "min_html": "0.01",
        "must_be_positive": True,
        "placeholder": "e.g. 120",
        "range_label": "44 – 199 mg/dL",
        "typical_min": 44,
        "typical_max": 199,
        "tooltip": "Plasma glucose concentration measured 2 hours after an oral glucose tolerance test.",
        "description": "2-hour oral glucose tolerance test result.",
    },
    {
        "name": "blood_pressure",
        "column": "BloodPressure",
        "label": "Blood Pressure",
        "unit": "mm Hg",
        "group": "clinical",
        "step": "any",
        "min_html": "0.01",
        "must_be_positive": True,
        "placeholder": "e.g. 72",
        "range_label": "24 – 122 mm Hg",
        "typical_min": 24,
        "typical_max": 122,
        "tooltip": "Diastolic blood pressure — the bottom number in a blood pressure reading.",
        "description": "Diastolic blood pressure reading.",
    },
    {
        "name": "skin_thickness",
        "column": "SkinThickness",
        "label": "Skin Thickness",
        "unit": "mm",
        "group": "clinical",
        "step": "any",
        "min_html": "0.01",
        "must_be_positive": True,
        "placeholder": "e.g. 29",
        "range_label": "7 – 99 mm",
        "typical_min": 7,
        "typical_max": 99,
        "tooltip": "Triceps skin fold thickness, an indicator used to estimate subcutaneous body fat.",
        "description": "Triceps skin fold thickness measurement.",
    },
    {
        "name": "insulin",
        "column": "Insulin",
        "label": "Insulin",
        "unit": "mu U/mL",
        "group": "clinical",
        "step": "any",
        "min_html": "0.01",
        "must_be_positive": True,
        "placeholder": "e.g. 125",
        "range_label": "14 – 846 mu U/mL",
        "typical_min": 14,
        "typical_max": 846,
        "tooltip": "2-hour serum insulin concentration measured after a glucose load.",
        "description": "2-hour serum insulin level.",
    },
    {
        "name": "bmi",
        "column": "BMI",
        "label": "BMI",
        "unit": "kg/m²",
        "group": "personal",
        "step": "any",
        "min_html": "0.01",
        "must_be_positive": True,
        "placeholder": "e.g. 28.5",
        "range_label": "18.2 – 67.1 kg/m²",
        "typical_min": 18.2,
        "typical_max": 67.1,
        "tooltip": "Body Mass Index: weight in kg divided by height in meters squared. Use the calculator button if unsure.",
        "description": "Weight (kg) divided by height squared (m²).",
    },
    {
        "name": "diabetes_pedigree",
        "column": "DiabetesPedigreeFunction",
        "label": "Diabetes Pedigree Function",
        "unit": "score",
        "group": "personal",
        "step": "any",
        "min_html": "0",
        "must_be_positive": False,
        "placeholder": "e.g. 0.37",
        "range_label": "0.08 – 2.42",
        "typical_min": 0.08,
        "typical_max": 2.42,
        "tooltip": "A score estimating genetic predisposition to diabetes based on family history. Typical average is ~0.37.",
        "description": "Family-history genetic risk score.",
    },
    {
        "name": "age",
        "column": "Age",
        "label": "Age",
        "unit": "years",
        "group": "personal",
        "step": "1",
        "min_html": "1",
        "must_be_positive": True,
        "placeholder": "e.g. 35",
        "range_label": "21 – 81 years",
        "typical_min": 21,
        "typical_max": 81,
        "tooltip": "Patient age in full years.",
        "description": "Age in years (training data covers 21–81).",
    },
]

CLINICAL_FIELDS = [f for f in FIELD_SPECS if f["group"] == "clinical"]
PERSONAL_FIELDS = [f for f in FIELD_SPECS if f["group"] == "personal"]
FIELD_BY_COLUMN = {f["column"]: f for f in FIELD_SPECS}

POSITIVE_TIPS = [
    "Schedule a visit with a healthcare professional for diagnostic testing (such as fasting blood glucose or HbA1c).",
    "Choose balanced, high-fiber meals with non-starchy vegetables, whole grains, and lean protein while limiting sugary drinks.",
    "Aim for regular gentle movement — even a 20–30 minute walk after meals helps support healthy blood sugar levels.",
    "Prioritize consistent sleep, stay well hydrated, and note symptoms such as increased thirst, frequent urination, or fatigue.",
]

NEGATIVE_TIPS = [
    "Keep up balanced meals rich in vegetables, whole grains, healthy fats, and lean proteins.",
    "Stay physically active — around 150 minutes of moderate movement per week supports long-term metabolic health.",
    "Limit sugary beverages and refined snacks, and keep water as your go-to drink.",
    "Continue routine annual checkups to stay ahead of changes in blood sugar, blood pressure, and weight.",
]

app = Flask(__name__)

# Load trained Logistic Regression model and StandardScaler relative to this script
model = joblib.load(BASE_DIR / "diabetes_model.pkl")
scaler = joblib.load(BASE_DIR / "scaler.pkl")


def format_value(value, unit):
    if unit == "count" or unit == "years":
        return str(int(value)) if float(value).is_integer() else f"{value:.1f}"
    if unit == "score":
        return f"{value:.2f}"
    return f"{value:.1f}" if not float(value).is_integer() else str(int(value))


def build_key_drivers(scaled_row, raw_values):
    """Compute the top 3 standardized log-odds contributors for this prediction."""
    contributions = scaled_row * model.coef_[0]
    ranked_indices = np.argsort(np.abs(contributions))[::-1][:3]
    drivers = []

    for idx in ranked_indices:
        col = FEATURE_COLUMNS[idx]
        spec = FIELD_BY_COLUMN[col]
        contrib = float(contributions[idx])
        if abs(contrib) < 0.05:
            continue
        display_val = format_value(raw_values[idx], spec["unit"])
        unit_suffix = "" if spec["unit"] in ("count", "score") else f" {spec['unit']}"
        drivers.append({
            "label": spec["label"],
            "value": f"{display_val}{unit_suffix}",
            "direction": "higher" if contrib > 0 else "lower",
            "impact": "Raises risk" if contrib > 0 else "Lowers risk",
            "strength": min(100, round(abs(contrib) / 2.2 * 100)),
        })

    return drivers


def load_about_context():
    """Build dataset stats, feature weights, and evaluation metrics from local artifacts."""
    coefs = model.coef_[0]
    max_abs_coef = float(np.max(np.abs(coefs))) or 1.0
    weights = []
    for col, coef in zip(FEATURE_COLUMNS, coefs):
        spec = FIELD_BY_COLUMN[col]
        weights.append({
            "label": spec["label"],
            "coef": round(float(coef), 3),
            "direction": "positive" if coef >= 0 else "negative",
            "bar_pct": round(abs(float(coef)) / max_abs_coef * 100, 1),
        })
    weights.sort(key=lambda w: abs(w["coef"]), reverse=True)

    context = {
        "weights": weights,
        "intercept": round(float(model.intercept_[0]), 3),
        "dataset": None,
        "metrics": None,
        "feature_stats": [],
    }

    csv_path = BASE_DIR / "diabetes.csv"
    if not csv_path.exists():
        return context

    df = pd.read_csv(csv_path)
    counts = df["Outcome"].value_counts().to_dict()
    total = len(df)
    neg_count = int(counts.get(0, 0))
    pos_count = int(counts.get(1, 0))

    df_clean = df.copy()
    df_clean[ZERO_AS_MISSING_COLUMNS] = df_clean[ZERO_AS_MISSING_COLUMNS].replace(0, np.nan)

    stats = []
    for spec in FIELD_SPECS:
        col = spec["column"]
        series = df_clean[col].dropna()
        zeros_treated = int((df[col] == 0).sum()) if col in ZERO_AS_MISSING_COLUMNS else 0
        stats.append({
            "label": spec["label"],
            "unit": spec["unit"],
            "description": spec["description"],
            "min": round(float(series.min()), 2),
            "median": round(float(series.median()), 2),
            "max": round(float(series.max()), 2),
            "zeros_imputed": zeros_treated,
        })

    for col in ZERO_AS_MISSING_COLUMNS:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    X = df_clean.drop("Outcome", axis=1)
    y = df_clean["Outcome"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    y_pred = model.predict(scaler.transform(X_test))
    cm = confusion_matrix(y_test, y_pred)

    context["dataset"] = {
        "total": total,
        "negative": neg_count,
        "positive": pos_count,
        "negative_pct": round(neg_count / total * 100, 1),
        "positive_pct": round(pos_count / total * 100, 1),
        "test_size": int(len(y_test)),
        "train_size": int(total - len(y_test)),
    }
    context["metrics"] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 1),
        "precision": round(float(precision_score(y_test, y_pred)) * 100, 1),
        "recall": round(float(recall_score(y_test, y_pred)) * 100, 1),
        "f1": round(float(f1_score(y_test, y_pred)) * 100, 1),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    context["feature_stats"] = stats
    return context


ABOUT_CONTEXT = load_about_context()


def render_home(status=200, **kwargs):
    context = {
        "clinical_fields": CLINICAL_FIELDS,
        "personal_fields": PERSONAL_FIELDS,
        "reference_fields": FIELD_SPECS,
        "form_data": {},
        "active_page": "home",
    }
    context.update(kwargs)
    return render_template("index.html", **context), status


@app.route("/")
def home():
    return render_home()


@app.route("/about")
def about():
    return render_template("about.html", active_page="about", **ABOUT_CONTEXT)


@app.route("/predict", methods=["POST"])
def predict():
    values = []
    form_data = request.form

    for spec in FIELD_SPECS:
        field_name = spec["name"]
        label = spec["label"]
        must_be_positive = spec["must_be_positive"]

        raw_value = request.form.get(field_name)
        if raw_value is None or raw_value.strip() == "":
            return render_home(
                status=400,
                prediction_text=f"Please enter a value for {label}.",
                result_type="error",
                form_data=form_data,
            )

        try:
            num_value = float(raw_value)
        except ValueError:
            return render_home(
                status=400,
                prediction_text="Please enter valid numerical values.",
                result_type="error",
                form_data=form_data,
            )

        if not math.isfinite(num_value):
            return render_home(
                status=400,
                prediction_text=f"{label} must be a finite number.",
                result_type="error",
                form_data=form_data,
            )

        if must_be_positive and num_value <= 0:
            return render_home(
                status=400,
                prediction_text=f"{label} must be greater than 0.",
                result_type="error",
                form_data=form_data,
            )

        if not must_be_positive and num_value < 0:
            return render_home(
                status=400,
                prediction_text=f"{label} cannot be negative.",
                result_type="error",
                form_data=form_data,
            )

        values.append(num_value)

    # Use DataFrame with exact training column names to avoid sklearn warnings
    input_data = pd.DataFrame([values], columns=FEATURE_COLUMNS)

    # Apply the same scaling used during training
    scaled_data = scaler.transform(input_data)

    # Predict class and probability using the saved model
    prediction = model.predict(scaled_data)[0]
    probabilities = model.predict_proba(scaled_data)[0]
    diabetes_prob = round(float(probabilities[1]) * 100, 1)
    key_drivers = build_key_drivers(scaled_data[0], values)

    if prediction == 1:
        result = "Diabetes Detected"
        result_type = "positive"
        confidence = diabetes_prob
        summary = (
            "Your inputs indicate a higher estimated risk. Don't panic — "
            "this is only an educational screening estimate, not a diagnosis."
        )
        tips = POSITIVE_TIPS
    else:
        result = "No Diabetes Detected"
        result_type = "negative"
        confidence = round(float(probabilities[0]) * 100, 1)
        summary = (
            "Your inputs indicate a lower estimated risk. "
            "Keep up your healthy habits and regular wellness checkups!"
        )
        tips = NEGATIVE_TIPS

    return render_home(
        status=200,
        prediction_text=result,
        result_type=result_type,
        result_summary=summary,
        tips=tips,
        key_drivers=key_drivers,
        confidence=confidence,
        diabetes_prob=diabetes_prob,
        form_data=form_data,
    )


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=5000, debug=debug_mode)
