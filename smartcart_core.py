"""
smartcart_core.py - the "brain" behind the SmartCart web app.

This file contains NO screen code. It only:
  1. loads your saved, already-trained pipeline (it never trains anything),
  2. checks the values a user typed in,
  3. builds the one-row table the pipeline expects (the original 17 columns),
  4. asks the pipeline for the prediction and probability,
  5. writes a short, plain-language interpretation.

Keeping this separate from app.py lets us test it on its own
(see test_smartcart_core.py).
"""
from __future__ import annotations

import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

# ---------------------------------------------------------------------------
# Paths. smartcart_features.py must be importable because the saved pipeline
# stores a *reference* to engineer_and_select() inside it.
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MODEL_FILE = BASE_DIR / "models" / "smartcart_final_pipeline.joblib"
DATA_FILES = [
    BASE_DIR / "data" / "online_shoppers_intention.csv",
    BASE_DIR / "online_shoppers_intention.csv",
]

# ---------------------------------------------------------------------------
# The exact schema the saved pipeline expects: the ORIGINAL 17 columns,
# in this order. (The pipeline creates AvgTimePerPage, ProductPageShare and
# HasPageValue itself, and drops BounceRates internally.)
# ---------------------------------------------------------------------------
RAW_COLUMNS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend",
]
COUNT_COLUMNS = ["Administrative", "Informational", "ProductRelated"]
DURATION_COLUMNS = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
INT_CODE_COLUMNS = ["OperatingSystems", "Browser", "Region", "TrafficType"]

# Valid category values = the categories the pipeline's encoder was fitted on.
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["New_Visitor", "Returning_Visitor", "Other"]
OPERATING_SYSTEMS = list(range(1, 9))
BROWSERS = list(range(1, 14))
REGIONS = list(range(1, 10))
TRAFFIC_TYPES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20]
SPECIAL_DAY_VALUES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# Generous upper limits (the real data's maxima are 705 pages and ~64,000 s).
MAX_PAGES = 1000
MAX_SECONDS = 100000.0
MAX_PAGE_VALUE = 1000.0

DECISION_THRESHOLD = 0.5  # the pipeline's predict() uses 0.5 for this model

# ---------------------------------------------------------------------------
# Results copied from YOUR notebook outputs (nothing invented).
# ---------------------------------------------------------------------------
MODEL_FACTS = {
    "model_name": "Gradient Boosting (hyperparameter-tuned)",
    "dataset_name": "Online Shoppers Purchasing Intention Dataset",
    "dataset_url": "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset",
    "sessions_total": 12205,        # after removing 125 duplicate rows from 12,330
    "duplicates_removed": 125,
    "purchase_rate": 15.63,         # % of sessions that ended in a purchase
    "train_rows": 9764,
    "test_rows": 2441,
    "raw_features": 17,
    "model_features": 19,
}

TEST_METRICS = pd.DataFrame(
    {
        "Baseline (Logistic Regression)": {
            "Accuracy": 0.8624, "Precision": 0.5383, "Recall": 0.8455,
            "F1": 0.6578, "ROC-AUC": 0.9264, "PR-AUC": 0.6937,
        },
        "Final model (tuned Gradient Boosting)": {
            "Accuracy": 0.9037, "Precision": 0.7221, "Recall": 0.6257,
            "F1": 0.6704, "ROC-AUC": 0.9366, "PR-AUC": 0.7501,
        },
    }
)

CV_COMPARISON = pd.DataFrame(
    {
        "F1": [0.6509, 0.6898, 0.6445, 0.6162],
        "ROC-AUC": [0.9299, 0.9287, 0.9187, 0.8932],
        "PR-AUC": [0.7400, 0.7360, 0.6678, 0.6385],
    },
    index=["Gradient Boosting", "Random Forest", "Logistic Regression", "Decision Tree"],
)
TUNED_CV_ROC_AUC = 0.9315

# Final model on the 2,441 held-out test sessions
CONFUSION = {"tn": 1967, "fp": 92, "fn": 143, "tp": 239}

# From the project's EDA (chart 03): share of sessions with PageValues > 0
PAGEVALUE_SHARE_BUYERS = 80.6
PAGEVALUE_SHARE_NON_BUYERS = 11.6
DATASET_MEAN_EXIT_RATE = 0.041


# ---------------------------------------------------------------------------
# Friendly errors (the screen shows these messages; no paths or tracebacks)
# ---------------------------------------------------------------------------
class ModelLoadError(Exception):
    """The saved pipeline could not be loaded."""


class InputError(Exception):
    """The user's inputs are not valid. .messages holds one line per problem."""

    def __init__(self, messages):
        super().__init__("; ".join(messages))
        self.messages = list(messages)


class PredictionError(Exception):
    """The pipeline failed while scoring a valid-looking session."""


# ---------------------------------------------------------------------------
# 1. Load the saved pipeline (never trains)
# ---------------------------------------------------------------------------
def load_pipeline(model_path=MODEL_FILE):
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelLoadError(
            "The trained model file was not found. Make sure "
            "'smartcart_final_pipeline.joblib' is inside the 'models' folder "
            "next to app.py, then reload this page."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline = joblib.load(model_path)
    except (ModuleNotFoundError, AttributeError):
        raise ModelLoadError(
            "The model needs the helper file 'smartcart_features.py'. "
            "Place it in the same folder as app.py and reload this page."
        ) from None
    except Exception:
        raise ModelLoadError(
            "The model file could not be read. It may be damaged, or it was "
            "saved with a different scikit-learn version than the one installed."
        ) from None

    if not (hasattr(pipeline, "predict") and hasattr(pipeline, "predict_proba")):
        raise ModelLoadError("The file does not contain a prediction pipeline with probabilities.")
    names = getattr(pipeline, "feature_names_in_", None)
    if names is not None and list(names) != RAW_COLUMNS:
        raise ModelLoadError("The saved model expects different input columns than this app provides.")
    return pipeline


def load_dataset():
    """Return the cleaned dataset (duplicates removed) for the Home charts, or None."""
    for path in DATA_FILES:
        if path.exists():
            try:
                return pd.read_csv(path).drop_duplicates().reset_index(drop=True)
            except Exception:
                return None
    return None


# ---------------------------------------------------------------------------
# 2. Validate what the user typed
# ---------------------------------------------------------------------------
def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x  # x == x filters NaN


def validate_session(values):
    """Return a list of plain-language problems (empty list = all good)."""
    problems = []

    missing = [c for c in RAW_COLUMNS if c not in values]
    if missing:
        return ["Some fields are missing: " + ", ".join(missing) + "."]

    for col in COUNT_COLUMNS:
        v = values[col]
        if not _is_number(v) or v != int(v) or v < 0 or v > MAX_PAGES:
            problems.append(f"{col}: enter a whole number from 0 to {MAX_PAGES}.")

    for col in DURATION_COLUMNS:
        v = values[col]
        if not _is_number(v) or v < 0 or v > MAX_SECONDS:
            problems.append(f"{col}: enter a number of seconds from 0 to {int(MAX_SECONDS)}.")

    for count_col, dur_col in zip(COUNT_COLUMNS, DURATION_COLUMNS):
        if (_is_number(values[count_col]) and _is_number(values[dur_col])
                and values[count_col] == 0 and values[dur_col] > 0):
            problems.append(f"{dur_col} is above 0 but {count_col} is 0. "
                            f"Time cannot be spent on pages that were not visited.")

    for col in ["BounceRates", "ExitRates"]:
        v = values[col]
        if not _is_number(v) or v < 0 or v > 1:
            problems.append(f"{col}: enter a rate between 0 and 1 (for example 0.02 for 2%).")

    v = values["PageValues"]
    if not _is_number(v) or v < 0 or v > MAX_PAGE_VALUE:
        problems.append(f"PageValues: enter a number from 0 to {int(MAX_PAGE_VALUE)}.")

    if values["SpecialDay"] not in SPECIAL_DAY_VALUES:
        problems.append("SpecialDay: choose one of 0, 0.2, 0.4, 0.6, 0.8 or 1.")
    if values["Month"] not in MONTHS:
        problems.append("Month: choose a month from the list.")
    if values["VisitorType"] not in VISITOR_TYPES:
        problems.append("VisitorType: choose a visitor type from the list.")
    for col, allowed in [("OperatingSystems", OPERATING_SYSTEMS), ("Browser", BROWSERS),
                         ("Region", REGIONS), ("TrafficType", TRAFFIC_TYPES)]:
        if values[col] not in allowed:
            problems.append(f"{col}: choose a code from the list.")
    if not isinstance(values["Weekend"], bool):
        problems.append("Weekend: must be checked or unchecked.")
    return problems


# ---------------------------------------------------------------------------
# 3. Build the one-row table in the exact raw schema
# ---------------------------------------------------------------------------
def build_input_frame(values):
    row = {}
    for col in RAW_COLUMNS:
        v = values[col]
        if col in COUNT_COLUMNS or col in INT_CODE_COLUMNS:
            row[col] = int(v)
        elif col in DURATION_COLUMNS or col in ["BounceRates", "ExitRates", "PageValues", "SpecialDay"]:
            row[col] = float(v)
        elif col == "Weekend":
            row[col] = bool(v)
        else:
            row[col] = str(v)
    return pd.DataFrame([row], columns=RAW_COLUMNS)


# ---------------------------------------------------------------------------
# 4. Predict with the saved pipeline
# ---------------------------------------------------------------------------
def predict_session(pipeline, values):
    problems = validate_session(values)
    if problems:
        raise InputError(problems)

    frame = build_input_frame(values)
    try:
        probability = float(pipeline.predict_proba(frame)[0, 1])
        label = int(pipeline.predict(frame)[0])
    except Exception:
        raise PredictionError(
            "The model could not score this session. Please check the values and try again."
        ) from None

    return {
        "label": label,
        "outcome": "Purchase Likely" if label == 1 else "Purchase Unlikely",
        "probability": probability,
    }


# ---------------------------------------------------------------------------
# 5. Plain-language interpretation
# ---------------------------------------------------------------------------
def interpret(result, values):
    p = result["probability"]
    pct = f"{p * 100:.1f}%"
    if p >= DECISION_THRESHOLD:
        band = "high"
        text = (f"The model estimates a {pct} probability of purchase. Sessions with a "
                f"similar profile in the training data often ended in a purchase.")
    elif p >= 0.20:
        band = "moderate"
        text = (f"The model estimates a {pct} probability of purchase. This is below the 50% "
                f"cut-off, so the session is classed as unlikely to buy, but it is not far "
                f"from a typical hesitant visitor.")
    else:
        band = "low"
        text = (f"The model estimates a {pct} probability of purchase. Sessions with a "
                f"similar profile in the training data rarely ended in a purchase.")

    notes = []
    if values["PageValues"] > 0:
        notes.append(f"Page Values is above 0. In the project dataset, {PAGEVALUE_SHARE_BUYERS}% of "
                     f"purchasing sessions had a Page Value above 0, against "
                     f"{PAGEVALUE_SHARE_NON_BUYERS}% of non-purchasing sessions.")
    else:
        notes.append(f"Page Values is 0. In the project dataset, only {PAGEVALUE_SHARE_NON_BUYERS}% of "
                     f"non-purchasing sessions had a Page Value above 0, but "
                     f"{PAGEVALUE_SHARE_BUYERS}% of purchasing sessions did, so a value of 0 "
                     f"usually lowers the estimate.")
    if values["ExitRates"] > DATASET_MEAN_EXIT_RATE:
        notes.append("The exit rate is above the dataset average (about 4.1%), which usually goes "
                     "with sessions that do not end in a purchase.")
    else:
        notes.append("The exit rate is at or below the dataset average (about 4.1%).")

    return {
        "band": band,
        "text": text,
        "notes": notes,
        "disclaimer": ("This is a model estimate learned from past sessions. It is not a guarantee "
                       "that this visitor will or will not buy."),
    }


# ---------------------------------------------------------------------------
# 6. Prediction history helpers
# ---------------------------------------------------------------------------
def make_history_row(number, result):
    return {
        "Prediction #": number,
        "Date/Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Predicted outcome": result["outcome"],
        "Estimated purchase probability (%)": round(result["probability"] * 100, 1),
    }


def history_to_csv(rows):
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def purchase_rate_by_month(df):
    """Percent of sessions ending in a purchase, per month (calendar order)."""
    rate = df.groupby("Month")["Revenue"].mean().mul(100).round(1)
    return rate.reindex([m for m in MONTHS if m in rate.index])
