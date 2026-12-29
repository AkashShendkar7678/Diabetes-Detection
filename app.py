import math
import os
from pathlib import Path

from flask import Flask, render_template, request
import joblib
import pandas as pd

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

FORM_FIELDS = [
    ("pregnancies", "Pregnancies", False),
    ("glucose", "Glucose", True),
    ("blood_pressure", "Blood Pressure", True),
    ("skin_thickness", "Skin Thickness", True),
    ("insulin", "Insulin", True),
    ("bmi", "BMI", True),
    ("diabetes_pedigree", "Diabetes Pedigree Function", False),
    ("age", "Age", True),
]

app = Flask(__name__)

# Load existing trained model and scaler relative to this script
model = joblib.load(BASE_DIR / "diabetes_model.pkl")
scaler = joblib.load(BASE_DIR / "scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html", form_data={})


@app.route("/predict", methods=["POST"])
def predict():
    values = []
    form_data = request.form

    for field_name, label, must_be_positive in FORM_FIELDS:
        raw_value = request.form.get(field_name)
        if raw_value is None or raw_value.strip() == "":
            return (
                render_template(
                    "index.html",
                    prediction_text=f"Please enter a value for {label}.",
                    result_type="error",
                    form_data=form_data,
                ),
                400,
            )

        try:
            num_value = float(raw_value)
        except ValueError:
            return (
                render_template(
                    "index.html",
                    prediction_text="Please enter valid numerical values.",
                    result_type="error",
                    form_data=form_data,
                ),
                400,
            )

        if not math.isfinite(num_value):
            return (
                render_template(
                    "index.html",
                    prediction_text=f"{label} must be a finite number.",
                    result_type="error",
                    form_data=form_data,
                ),
                400,
            )

        if must_be_positive and num_value <= 0:
            return (
                render_template(
                    "index.html",
                    prediction_text=f"{label} must be greater than 0.",
                    result_type="error",
                    form_data=form_data,
                ),
                400,
            )

        if not must_be_positive and num_value < 0:
            return (
                render_template(
                    "index.html",
                    prediction_text=f"{label} cannot be negative.",
                    result_type="error",
                    form_data=form_data,
                ),
                400,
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

    if prediction == 1:
        result = "Diabetes Detected"
        result_type = "positive"
        confidence = diabetes_prob
        summary = "Your inputs indicate a higher estimated risk. Don't panic — this is only a screening estimate."
        tips = [
            "Schedule a visit with a doctor for proper diagnostic testing (e.g., fasting blood glucose or HbA1c).",
            "Choose balanced, high-fiber meals and cut back on sugary drinks and refined carbs.",
            "Aim for light daily physical activity, such as a 30-minute walk after meals.",
            "Stay hydrated, get consistent sleep, and track any symptoms like excessive thirst or fatigue.",
        ]
    else:
        result = "No Diabetes Detected"
        result_type = "negative"
        confidence = round(float(probabilities[0]) * 100, 1)
        summary = "Your inputs indicate a lower estimated risk. Keep up your healthy habits!"
        tips = [
            "Continue eating balanced meals rich in vegetables, whole grains, and lean proteins.",
            "Stay active regularly — even 150 minutes of moderate activity per week makes a big difference.",
            "Limit sugary snacks and stay well hydrated throughout the day.",
            "Keep up with routine annual health checkups to stay informed about your wellness.",
        ]

    return render_template(
        "index.html",
        prediction_text=result,
        result_type=result_type,
        result_summary=summary,
        tips=tips,
        confidence=confidence,
        diabetes_prob=diabetes_prob,
        form_data=form_data,
    )


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=5000, debug=debug_mode)