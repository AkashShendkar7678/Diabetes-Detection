# Model Card — GlucoCheck Logistic Regression

## Overview

- **Model type:** `sklearn.linear_model.LogisticRegression(max_iter=1000)`
- **Preprocessing:** `sklearn.preprocessing.StandardScaler()`
- **Artifacts:** `diabetes_model.pkl`, `scaler.pkl` (trained with `scikit-learn 1.7.2`)
- **Task:** Binary classification (`0` = No Diabetes Recorded, `1` = Diabetes Recorded)
- **Intended use:** Educational demonstration and portfolio web app. **Not** approved or suitable for clinical diagnosis.

---

## Dataset

- **File:** `diabetes.csv` (Pima Indians Diabetes dataset)
- **Size:** `768` rows, `8` numeric input features, `1` binary target (`Outcome`)
- **Class balance:** `500` negative (`65.1%`) / `268` positive (`34.9%`)
- **Split:** Stratified 80/20 (`614` train / `154` test, `random_state=42`)

### Valid Non-Zero Feature Ranges & Missing-Value Imputation

In `Diabetes.ipynb`, zeros in 5 clinical columns were treated as missing values and imputed with the column median:

| Feature | Unit | Min | Median | Max | Zeros Imputed |
| --- | --- | ---: | ---: | ---: | ---: |
| `Pregnancies` | count | 0 | 3.00 | 17 | 0 *(0 is valid)* |
| `Glucose` | mg/dL | 44.0 | 117.00 | 199.0 | 5 |
| `BloodPressure` | mm Hg | 24.0 | 72.00 | 122.0 | 35 |
| `SkinThickness` | mm | 7.0 | 29.00 | 99.0 | 227 |
| `Insulin` | mu U/mL | 14.0 | 125.00 | 846.0 | 374 |
| `BMI` | kg/m² | 18.2 | 32.30 | 67.1 | 11 |
| `DiabetesPedigreeFunction` | score | 0.08 | 0.37 | 2.42 | 0 |
| `Age` | years | 21 | 29.00 | 81 | 0 |

---

## Evaluation Metrics (Held-Out Test Set, `n = 154`)

| Metric | Value |
| --- | ---: |
| Accuracy | **70.8%** (`70.78%`) |
| Precision (Class 1 — Diabetes) | **60.0%** |
| Recall (Class 1 — Diabetes) | **50.0%** |
| F1 Score (Class 1 — Diabetes) | **54.5%** |

### Confusion Matrix

| | Predicted: No (`0`) | Predicted: Yes (`1`) |
| --- | ---: | ---: |
| **Actual: No (`0`)** | 82 *(TN)* | 18 *(FP)* |
| **Actual: Yes (`1`)** | 27 *(FN)* | 27 *(TP)* |

---

## Standardized Model Parameters

- **Intercept:** `-0.872`

| Feature | Standardized Coefficient (`β`) | Direction |
| --- | ---: | --- |
| `Glucose` | `+1.183` | Higher → higher predicted risk |
| `BMI` | `+0.689` | Higher → higher predicted risk |
| `Pregnancies` | `+0.378` | Higher → higher predicted risk |
| `DiabetesPedigreeFunction` | `+0.233` | Higher → higher predicted risk |
| `Age` | `+0.148` | Higher → higher predicted risk |
| `Insulin` | `-0.066` | Slight negative linear adjustment |
| `BloodPressure` | `-0.044` | Slight negative linear adjustment |
| `SkinThickness` | `+0.028` | Slight positive linear adjustment |

*Note: Individual prediction "Top Influencing Factors" in the web UI are computed as exact linear log-odds contributions `βᵢ × zᵢ`, where `zᵢ` is the standardized value from `scaler.pkl`.*

---

## Known Limitations & Caveats

1. **Pre-split median imputation leakage:** `Diabetes.ipynb` computes medians on the full dataset before `train_test_split`, which leaks minor test-set summary statistics into training preprocessing.
2. **Moderate recall (50%):** Half of the positive test cases are missed at the default `0.50` probability threshold. Do not rely on a negative prediction to rule out diabetes.
3. **Narrow population scope:** The Pima Indians Diabetes dataset covers female patients aged 21–81 from a specific cohort; predictions may not generalize to other demographics.
4. **Heavy missingness in `Insulin` and `SkinThickness`:** Nearly half (`374/768`) of `Insulin` values and `227/768` of `SkinThickness` values were originally zero/missing and imputed with medians.
5. **Version sensitivity:** Always load `.pkl` artifacts with a compatible `scikit-learn` version (`1.7.2` used at training time).
