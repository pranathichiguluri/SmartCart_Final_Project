"""
Tests for the SmartCart frontend's model integration.

Run from your project folder:   python test_smartcart_core.py
No extra libraries needed. Every test prints PASS or FAIL.
"""
import re
import tempfile
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import smartcart_core as core  # noqa: E402

RESULTS = []


def test(func):
    try:
        func()
        RESULTS.append((func.__name__, True, ""))
        print(f"PASS  {func.__name__}")
    except Exception:
        RESULTS.append((func.__name__, False, traceback.format_exc(limit=2)))
        print(f"FAIL  {func.__name__}\n{traceback.format_exc(limit=2)}")
    return func


PIPE = core.load_pipeline()
GOOD = {
    "Administrative": 2, "Administrative_Duration": 60.0, "Informational": 0, "Informational_Duration": 0.0,
    "ProductRelated": 35, "ProductRelated_Duration": 1400.0, "BounceRates": 0.0, "ExitRates": 0.015,
    "PageValues": 22.5, "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2, "Browser": 2,
    "Region": 1, "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": False,
}


def with_(**changes):
    d = dict(GOOD)
    d.update(changes)
    return d


@test
def t01_model_loads_with_expected_steps():
    assert [name for name, _ in PIPE.steps] == ["features", "prep", "model"]
    assert type(PIPE.steps[-1][1]).__name__ == "GradientBoostingClassifier"


@test
def t02_schema_matches_saved_pipeline():
    assert list(PIPE.feature_names_in_) == core.RAW_COLUMNS
    prep = PIPE.named_steps["prep"]
    cat_cols = prep.transformers_[1][2]
    encoder = prep.named_transformers_["cat"]
    expected = {
        "OperatingSystems": core.OPERATING_SYSTEMS, "Browser": core.BROWSERS, "Region": core.REGIONS,
        "TrafficType": core.TRAFFIC_TYPES, "Month": core.MONTHS, "VisitorType": core.VISITOR_TYPES,
    }
    for col, cats in zip(cat_cols, encoder.categories_):
        assert sorted(map(str, cats)) == sorted(map(str, expected[col])), col


@test
def t03_valid_input_gives_real_prediction():
    r = core.predict_session(PIPE, GOOD)
    assert 0.0 <= r["probability"] <= 1.0
    assert r["outcome"] in ("Purchase Likely", "Purchase Unlikely")
    assert (r["probability"] >= 0.5) == (r["label"] == 1)


@test
def t04_probability_comes_from_the_model():
    frame = pd.DataFrame([GOOD])[core.RAW_COLUMNS]
    direct = float(PIPE.predict_proba(frame)[0, 1])
    via_app = core.predict_session(PIPE, GOOD)["probability"]
    assert abs(direct - via_app) < 1e-12


@test
def t05_matches_pipeline_on_real_dataset_rows():
    df = core.load_dataset()
    assert df is not None, "dataset file not found"
    sample = df.sample(40, random_state=7)
    for _, row in sample.iterrows():
        values = {c: row[c] for c in core.RAW_COLUMNS}
        for c in core.COUNT_COLUMNS + core.INT_CODE_COLUMNS:
            values[c] = int(values[c])
        for c in core.DURATION_COLUMNS + ["BounceRates", "ExitRates", "PageValues", "SpecialDay"]:
            values[c] = float(values[c])
        values["Weekend"] = bool(values["Weekend"])
        direct = float(PIPE.predict_proba(pd.DataFrame([row[core.RAW_COLUMNS]]))[0, 1])
        assert abs(core.predict_session(PIPE, values)["probability"] - direct) < 1e-9


@test
def t06_repeated_predictions_work_and_are_stable():
    first = core.predict_session(PIPE, GOOD)["probability"]
    for _ in range(5):
        assert core.predict_session(PIPE, GOOD)["probability"] == first
    different = core.predict_session(PIPE, with_(PageValues=0.0, ExitRates=0.15, ProductRelated=2,
                                                 ProductRelated_Duration=10.0))["probability"]
    assert different != first
    assert different < first  # a quick, zero-PageValue session scores lower than an engaged one


@test
def t07_invalid_inputs_are_rejected_with_messages():
    bad_cases = {
        "negative pages": with_(ProductRelated=-1),
        "fractional pages": with_(ProductRelated=2.5),
        "bounce rate above 1": with_(BounceRates=1.5),
        "negative exit rate": with_(ExitRates=-0.1),
        "negative page value": with_(PageValues=-3.0),
        "unknown month": with_(Month="Jan"),
        "unknown visitor type": with_(VisitorType="Robot"),
        "unknown browser code": with_(Browser=99),
        "bad special day": with_(SpecialDay=0.3),
        "time without pages": with_(Informational=0, Informational_Duration=50.0),
        "NaN duration": with_(ProductRelated_Duration=float("nan")),
        "weekend as text": with_(Weekend="yes"),
    }
    for name, values in bad_cases.items():
        try:
            core.predict_session(PIPE, values)
        except core.InputError as err:
            assert err.messages, name
        else:
            raise AssertionError(f"'{name}' was accepted")
    try:
        core.predict_session(PIPE, {"Month": "Nov"})
    except core.InputError:
        pass
    else:
        raise AssertionError("missing fields were accepted")


@test
def t08_missing_model_file_is_handled_without_leaking_paths():
    folder = tempfile.mkdtemp()
    missing = Path(folder) / "nope.joblib"
    try:
        core.load_pipeline(missing)
    except core.ModelLoadError as err:
        assert folder not in str(err) and "Traceback" not in str(err)
    else:
        raise AssertionError("no error for missing file")


@test
def t09_corrupted_model_file_is_handled():
    folder = tempfile.mkdtemp()
    broken = Path(folder) / "broken.joblib"
    broken.write_bytes(b"this is not a model")
    try:
        core.load_pipeline(broken)
    except core.ModelLoadError as err:
        assert folder not in str(err) and "Traceback" not in str(err)
    else:
        raise AssertionError("no error for corrupted file")


@test
def t10_prediction_failure_hides_internal_details():
    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("secret /private/path stack detail")

        def predict(self, X):
            raise RuntimeError("secret /private/path stack detail")

    try:
        core.predict_session(Broken(), GOOD)
    except core.PredictionError as err:
        assert "secret" not in str(err) and "/private" not in str(err)
    else:
        raise AssertionError("no PredictionError")


@test
def t11_no_training_happens_in_the_frontend():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from unittest import mock

    def forbidden(*args, **kwargs):
        raise AssertionError("fit() was called")

    with mock.patch.object(Pipeline, "fit", forbidden), mock.patch.object(GradientBoostingClassifier, "fit", forbidden):
        for _ in range(3):
            core.predict_session(PIPE, GOOD)
    for name in ("app.py", "smartcart_core.py"):
        source = (core.BASE_DIR / name).read_text()
        code_only = "\n".join(line for line in source.splitlines() if not line.strip().startswith(("#", '"""')))
        assert not re.search(r"\.(fit|fit_transform|partial_fit)\(", code_only), name
        assert not re.search(r"import random|from random|np\.random|numpy\.random|random\.(rand|choice|uniform|random)", code_only), name


@test
def t12_history_csv_export_round_trips():
    import io
    rows = []
    for i, v in enumerate([GOOD, with_(PageValues=0.0, ExitRates=0.15)], start=1):
        rows.append(core.make_history_row(i, core.predict_session(PIPE, v)))
    csv_bytes = core.history_to_csv(rows)
    back = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(back) == 2
    assert list(back.columns) == ["Prediction #", "Date/Time", "Predicted outcome",
                                  "Estimated purchase probability (%)"]
    assert back["Predicted outcome"].isin(["Purchase Likely", "Purchase Unlikely"]).all()


@test
def t13_interpretation_bands_and_wording():
    hi = core.interpret({"probability": 0.8, "label": 1}, GOOD)
    mid = core.interpret({"probability": 0.3, "label": 0}, GOOD)
    lo = core.interpret({"probability": 0.05, "label": 0}, with_(PageValues=0.0))
    assert (hi["band"], mid["band"], lo["band"]) == ("high", "moderate", "low")
    for info in (hi, mid, lo):
        text = " ".join([info["text"], info["disclaimer"], *info["notes"]]).lower()
        assert "guarantee" in info["disclaimer"].lower()
        assert "confidence" not in text and "guaranteed" not in info["text"].lower()


@test
def t14_dataset_stats_match_project_facts():
    df = core.load_dataset()
    assert len(df) == core.MODEL_FACTS["sessions_total"]
    assert round(df["Revenue"].mean() * 100, 2) == core.MODEL_FACTS["purchase_rate"]
    assert round(float(df["ExitRates"].mean()), 3) == core.DATASET_MEAN_EXIT_RATE
    rate = core.purchase_rate_by_month(df)
    assert list(rate.index) == core.MONTHS


@test
def t15_confusion_matrix_constants_are_consistent():
    c = core.CONFUSION
    assert c["tn"] + c["fp"] == 2059 and c["fn"] + c["tp"] == 382
    assert abs(c["tp"] / (c["tp"] + c["fp"]) - core.TEST_METRICS.loc["Precision"].iloc[1]) < 1e-3
    assert abs(c["tp"] / (c["tp"] + c["fn"]) - core.TEST_METRICS.loc["Recall"].iloc[1]) < 1e-3
    assert abs((c["tn"] + c["tp"]) / 2441 - core.TEST_METRICS.loc["Accuracy"].iloc[1]) < 1e-3


passed = sum(1 for _, ok, _ in RESULTS if ok)
print(f"\n{passed} of {len(RESULTS)} tests passed")
raise SystemExit(0 if passed == len(RESULTS) else 1)
