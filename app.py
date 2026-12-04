"""
SmartCart - AI-Powered Purchase Intention Prediction  (Streamlit frontend)

Run with:   streamlit run app.py

This file only draws the screens. All model work (loading the saved pipeline,
checking inputs, predicting) lives in smartcart_core.py.
The model is LOADED here, never trained.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import smartcart_core as core

st.set_page_config(
    page_title="SmartCart - Purchase Intention Prediction",
    page_icon="🛒",
    layout="wide",
)

NAVY = "#0B2A5B"
BLUE = "#1F5FBF"
SKY = "#A9C4EC"
INK = "#14213D"

# ---------------------------------------------------------------------------
# Look and feel (light background, navy and blue accents)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp { font-family: 'Manrope', -apple-system, 'Segoe UI', Roboto, sans-serif; color: #14213D; }
h1, h2, h3, h4, h5 { font-family: 'Manrope', -apple-system, 'Segoe UI', Roboto, sans-serif; color: #0B2A5B; letter-spacing: -0.01em; }
.block-container { padding-top: 2rem; max-width: 1150px; }

.sc-hero { background: #0B2A5B; border-radius: 14px; padding: 2.4rem 2.2rem; margin-bottom: 1.4rem; }
.sc-hero h1 { color: #FFFFFF; font-size: 2.3rem; line-height: 1.2; font-weight: 800; margin: 0 0 0.8rem 0; padding: 0; }
.sc-hero p { color: #D6E2F7; font-size: 1.05rem; line-height: 1.6; max-width: 46rem; margin: 0; }

.sc-page-title { font-size: 1.8rem; font-weight: 800; color: #0B2A5B; margin: 0 0 0.2rem 0; }
.sc-page-sub { color: #4A5B7A; margin: 0 0 1.2rem 0; font-size: 1rem; }

.sc-step { background: #FFFFFF; border: 1px solid #DCE3F0; border-radius: 12px; padding: 1rem 1.1rem; height: 100%; }
.sc-step b { color: #0B2A5B; font-size: 1.02rem; }
.sc-step span { display: block; color: #4A5B7A; font-size: 0.93rem; margin-top: 0.25rem; line-height: 1.5; }
.sc-step em.n { display: inline-block; width: 1.6rem; height: 1.6rem; line-height: 1.6rem; text-align: center; font-style: normal;
                background: #1F5FBF; color: #fff; border-radius: 50%; font-weight: 700; font-size: 0.85rem; margin-right: 0.5rem; }

.sc-outcome { border-radius: 14px; padding: 1.4rem 1.6rem; margin-bottom: 1rem; border: 1px solid; }
.sc-outcome.likely   { background: #E8F5F0; border-color: #A8D8C6; }
.sc-outcome.unlikely { background: #FDF3E1; border-color: #EBCB8B; }
.sc-outcome .lbl { font-size: 0.9rem; color: #4A5B7A; }
.sc-outcome .txt { font-size: 2rem; font-weight: 800; line-height: 1.2; }
.sc-outcome.likely .txt   { color: #0F6B52; }
.sc-outcome.unlikely .txt { color: #8A5A0B; }

div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #DCE3F0; border-radius: 12px; padding: 0.8rem 1rem; }
div[data-testid="stForm"] { background: #F6F8FC; border: 1px solid #DCE3F0; border-radius: 12px; }

@media (max-width: 640px) {
  .sc-hero { padding: 1.5rem 1.2rem; }
  .sc-hero h1 { font-size: 1.6rem; }
  .sc-outcome .txt { font-size: 1.5rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Default form values and plain-language help text
# ---------------------------------------------------------------------------
DEFAULTS = {
    "Administrative": 0, "Administrative_Duration": 0.0,
    "Informational": 0, "Informational_Duration": 0.0,
    "ProductRelated": 10, "ProductRelated_Duration": 300.0,
    "BounceRates": 0.02, "ExitRates": 0.04, "PageValues": 0.0, "SpecialDay": 0.0,
    "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
    "VisitorType": "Returning_Visitor", "Weekend": False,
}

HELP = {
    "Administrative": "Number of account-management pages (login, profile, settings) viewed in the session.",
    "Informational": "Number of pages with company, contact or help information viewed in the session.",
    "ProductRelated": "Number of product pages viewed in the session.",
    "BounceRates": "Share of visitors who leave the site after viewing only one page. For example, 0.02 means 2%.",
    "ExitRates": "Share of page views that were the last page of a session. For example, 0.04 means 4%.",
    "PageValues": "Average value of the pages visited before the shopper reached a purchase page. 0 means none of the visited pages led to a purchase.",
    "SpecialDay": "How close the visit is to a special shopping day such as Valentine's Day. 0 means not close, 1 means the day itself.",
    "Codes": "These are anonymous codes from the dataset, not names.",
}

# ---------------------------------------------------------------------------
# Session state: things the app remembers while the browser tab is open
# ---------------------------------------------------------------------------
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("saved_inputs", DEFAULTS.copy())


@st.cache_resource(show_spinner="Loading the trained model...")
def get_pipeline():
    """Load the saved pipeline once and reuse it for every prediction."""
    return core.load_pipeline()


@st.cache_data(show_spinner=False)
def get_dataset():
    return core.load_dataset()


def require_model():
    """Return the pipeline, or show a friendly message and stop the page."""
    try:
        return get_pipeline()
    except core.ModelLoadError as err:
        st.error(str(err))
        st.stop()


def page_header(title, subtitle):
    st.markdown(f'<div class="sc-page-title">{title}</div><div class="sc-page-sub">{subtitle}</div>',
                unsafe_allow_html=True)


def style_fig(fig, height=330):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK), legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------
def home_page():
    st.markdown(
        """
<div class="sc-hero">
  <h1>SmartCart — AI-Powered Purchase Intention Prediction</h1>
  <p>Most visitors to an online store leave without buying. Describe what a shopper did in one
  session, and SmartCart's trained model estimates how likely that session is to end in a purchase,
  so a store can offer help or a discount to hesitant visitors and leave likely buyers alone.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    if st.button("Predict Purchase Intention", type="primary"):
        st.switch_page(PAGE_PREDICT)

    st.markdown("#### How it works")
    c1, c2, c3 = st.columns(3)
    steps = [
        ("Enter session data", "Fill in the pages viewed, time spent, bounce and exit rates, and visit details."),
        ("ML prediction", "The saved Gradient Boosting pipeline scores the session. Nothing is retrained."),
        ("Results", "See the predicted outcome, the estimated purchase probability and what it means."),
    ]
    for i, (col, (title, text)) in enumerate(zip((c1, c2, c3), steps), start=1):
        col.markdown(f'<div class="sc-step"><b><em class="n">{i}</em>{title}</b>'
                     f'<span>{text}</span></div>', unsafe_allow_html=True)

    st.markdown("#### About the model and data")
    f = core.MODEL_FACTS
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sessions in the dataset", f"{f['sessions_total']:,}")
    m2.metric("Sessions ending in purchase", f"{f['purchase_rate']}%")
    m3.metric("Final model", "Gradient Boosting")
    m4.metric("Test ROC-AUC", f"{core.TEST_METRICS.loc['ROC-AUC'].iloc[1]:.3f}")
    st.caption(f"Data: {f['dataset_name']} (UCI Machine Learning Repository), after removing "
               f"{f['duplicates_removed']} duplicate rows. Test ROC-AUC is measured on "
               f"{f['test_rows']:,} sessions the model never saw during training or tuning.")

    df = get_dataset()
    if df is not None:
        rate = core.purchase_rate_by_month(df)
        fig = go.Figure(go.Bar(x=list(rate.index), y=list(rate.values), marker_color=BLUE,
                               text=[f"{v}%" for v in rate.values], textposition="outside"))
        fig.update_layout(title="Share of sessions that ended in a purchase, by month",
                          yaxis_title="Purchase rate (%)", yaxis_range=[0, max(rate.values) * 1.2])
        st.plotly_chart(style_fig(fig, 320))
        st.caption("Calculated from the project dataset. The dataset has no January or April sessions.")


# ---------------------------------------------------------------------------
# Page: Predict (form, then results)
# ---------------------------------------------------------------------------
def restore_inputs():
    """Widgets forget their value when you leave the page, so refill from our saved copy."""
    for name, default in DEFAULTS.items():
        key = f"f_{name}"
        if key not in st.session_state:
            st.session_state[key] = st.session_state.saved_inputs.get(name, default)


def reset_form():
    st.session_state.saved_inputs = DEFAULTS.copy()
    for name, default in DEFAULTS.items():
        st.session_state[f"f_{name}"] = default
    st.session_state.last_result = None


def clear_result():
    st.session_state.last_result = None


def render_form():
    """Draw the input form. Returns (values dict, was the button pressed?)."""
    v = {}
    with st.form("session_form"):
        st.markdown("##### Pages visited and time spent")
        a, b, c = st.columns(3)
        with a:
            v["Administrative"] = st.number_input("Administrative pages", 0, core.MAX_PAGES, step=1,
                                                  key="f_Administrative", help=HELP["Administrative"])
            v["Administrative_Duration"] = st.number_input("Time on administrative pages (seconds)", 0.0,
                                                           core.MAX_SECONDS, step=10.0, format="%.1f",
                                                           key="f_Administrative_Duration")
        with b:
            v["Informational"] = st.number_input("Informational pages", 0, core.MAX_PAGES, step=1,
                                                 key="f_Informational", help=HELP["Informational"])
            v["Informational_Duration"] = st.number_input("Time on informational pages (seconds)", 0.0,
                                                          core.MAX_SECONDS, step=10.0, format="%.1f",
                                                          key="f_Informational_Duration")
        with c:
            v["ProductRelated"] = st.number_input("Product pages", 0, core.MAX_PAGES, step=1,
                                                  key="f_ProductRelated", help=HELP["ProductRelated"])
            v["ProductRelated_Duration"] = st.number_input("Time on product pages (seconds)", 0.0,
                                                           core.MAX_SECONDS, step=10.0, format="%.1f",
                                                           key="f_ProductRelated_Duration")

        st.markdown("##### Session quality")
        d, e, f_, g = st.columns(4)
        v["BounceRates"] = d.number_input("Bounce rate", 0.0, 1.0, step=0.01, format="%.3f",
                                          key="f_BounceRates", help=HELP["BounceRates"])
        v["ExitRates"] = e.number_input("Exit rate", 0.0, 1.0, step=0.01, format="%.3f",
                                        key="f_ExitRates", help=HELP["ExitRates"])
        v["PageValues"] = f_.number_input("Page value", 0.0, core.MAX_PAGE_VALUE, step=1.0, format="%.2f",
                                          key="f_PageValues", help=HELP["PageValues"])
        v["SpecialDay"] = g.selectbox("Closeness to a special day", core.SPECIAL_DAY_VALUES,
                                      key="f_SpecialDay", help=HELP["SpecialDay"])

        st.markdown("##### Visit details")
        h, i, j, k = st.columns(4)
        v["Month"] = h.selectbox("Month", core.MONTHS, key="f_Month")
        v["VisitorType"] = i.selectbox("Visitor type", core.VISITOR_TYPES, key="f_VisitorType",
                                       format_func=lambda x: x.replace("_", " "))
        v["OperatingSystems"] = j.selectbox("Operating system code", core.OPERATING_SYSTEMS,
                                            key="f_OperatingSystems", help=HELP["Codes"])
        v["Browser"] = k.selectbox("Browser code", core.BROWSERS, key="f_Browser", help=HELP["Codes"])
        l, m, n = st.columns(3)
        v["Region"] = l.selectbox("Region code", core.REGIONS, key="f_Region", help=HELP["Codes"])
        v["TrafficType"] = m.selectbox("Traffic source code", core.TRAFFIC_TYPES, key="f_TrafficType",
                                       help=HELP["Codes"])
        with n:
            st.write("")
            v["Weekend"] = st.checkbox("Session took place on a weekend", key="f_Weekend")

        submitted = st.form_submit_button("Predict Purchase Intention", type="primary")
    return v, submitted


def show_result():
    data = st.session_state.last_result
    result, values = data["result"], data["values"]
    info = core.interpret(result, values)
    likely = result["label"] == 1

    st.markdown(
        f'<div class="sc-outcome {"likely" if likely else "unlikely"}">'
        f'<div class="lbl">Predicted outcome</div><div class="txt">{result["outcome"]}</div></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        pct = result["probability"] * 100
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=pct, number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Estimated purchase probability"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY},
                   "steps": [{"range": [0, 20], "color": "#E9EFFA"},
                             {"range": [20, 50], "color": "#CFDDF4"},
                             {"range": [50, 100], "color": SKY}],
                   "threshold": {"line": {"color": BLUE, "width": 4}, "value": 50}},
        ))
        st.plotly_chart(style_fig(fig, 280))
        st.caption("The blue line marks the 50% cut-off the model uses to decide between "
                   "Purchase Likely and Purchase Unlikely.")
    with right:
        st.markdown("#### What this means")
        st.write(info["text"])
        for note in info["notes"]:
            st.markdown(f"- {note}")
        st.info(info["disclaimer"])

    st.button("Make another prediction", type="primary", on_click=clear_result)

    with st.expander("Session values used for this prediction"):
        shown = pd.DataFrame({"Field": list(values.keys()), "Value": [str(x) for x in values.values()]})
        st.dataframe(shown, hide_index=True)


def predict_page():
    page_header("Predict purchase intention",
                "Describe one online shopping session. The saved model returns its prediction and an "
                "estimated probability.")
    pipeline = require_model()

    if st.session_state.last_result is not None:
        show_result()
        return

    restore_inputs()
    top_l, top_r = st.columns([5, 1])
    top_l.caption("Defaults are typical values. Change any field, then press the button below the form.")
    top_r.button("Reset form", on_click=reset_form)

    values, submitted = render_form()

    if submitted:
        st.session_state.saved_inputs = dict(values)
        try:
            result = core.predict_session(pipeline, values)
        except core.InputError as err:
            st.error("Please fix the following before predicting:")
            for message in err.messages:
                st.markdown(f"- {message}")
        except core.PredictionError as err:
            st.error(str(err))
        else:
            row = core.make_history_row(len(st.session_state.history) + 1, result)
            st.session_state.history.append(row)
            st.session_state.last_result = {"result": result, "values": values}
            st.rerun()


# ---------------------------------------------------------------------------
# Page: Prediction history
# ---------------------------------------------------------------------------
def clear_history():
    st.session_state.history = []


def history_page():
    page_header("Prediction history",
                "Predictions made in this browser session. These are model estimates, not real customer purchases.")
    rows = st.session_state.history
    if not rows:
        st.info("No predictions yet. Make a prediction and it will appear here.")
        if st.button("Go to Predict", type="primary"):
            st.switch_page(PAGE_PREDICT)
        return

    likely = sum(1 for r in rows if r["Predicted outcome"] == "Purchase Likely")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predictions made", len(rows))
    c2.metric("Purchase Likely", likely)
    c3.metric("Purchase Unlikely", len(rows) - likely)

    st.dataframe(pd.DataFrame(rows), hide_index=True)

    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Download CSV", data=core.history_to_csv(rows),
                       file_name="smartcart_prediction_history.csv", mime="text/csv")
    d2.button("Clear history", on_click=clear_history)


# ---------------------------------------------------------------------------
# Page: Model information
# ---------------------------------------------------------------------------
def model_page():
    page_header("Model information",
                "What the model is, where the data comes from, and how well it performed on unseen data.")
    f = core.MODEL_FACTS

    st.markdown("#### Final model")
    st.write(f"**{f['model_name']}** inside one pipeline: feature engineering, then scaling and encoding, "
             f"then the classifier. A raw 17-column session goes in, and the pipeline creates the "
             f"{f['model_features']} model features itself.")
    st.write(f"Four models were compared with 5-fold cross-validation on the training data. Gradient Boosting "
             f"had the best ROC-AUC ({core.CV_COMPARISON.loc['Gradient Boosting', 'ROC-AUC']:.4f}). "
             f"After tuning, its cross-validated ROC-AUC was {core.TUNED_CV_ROC_AUC:.4f}.")
    try:
        classifier = get_pipeline().named_steps["model"]
        params = classifier.get_params()
        chosen = {k: params[k] for k in ("n_estimators", "learning_rate", "max_depth", "subsample") if k in params}
        st.write("Tuned settings read from the saved model: " + ", ".join(f"{k} = {v}" for k, v in chosen.items()) + ".")
    except Exception:
        st.caption("Tuned settings are unavailable because the model file could not be loaded.")

    st.markdown("#### Dataset")
    st.write(f"[{f['dataset_name']}]({f['dataset_url']}) from the UCI Machine Learning Repository. "
             f"{f['sessions_total']:,} sessions remain after removing {f['duplicates_removed']} duplicates; "
             f"{f['purchase_rate']}% of them ended in a purchase. {f['train_rows']:,} sessions were used for "
             f"training and {f['test_rows']:,} were held back for testing.")

    st.markdown("#### Held-out test results")
    st.info("These numbers come from evaluating the models on the held-out test sessions, which were never "
            "used for training or tuning. The predictions you make in this app are separate: they are "
            "model estimates for the values you enter, not evidence of real purchases and not a new evaluation.")
    table = core.TEST_METRICS.apply(lambda col: col.map("{:.4f}".format))
    st.dataframe(table)

    fig = go.Figure()
    for name, colour in zip(core.TEST_METRICS.columns, (SKY, NAVY)):
        fig.add_bar(name=name, x=list(core.TEST_METRICS.index), y=list(core.TEST_METRICS[name]), marker_color=colour)
    fig.update_layout(barmode="group", yaxis_range=[0, 1], title="Baseline vs final model on the test set")
    st.plotly_chart(style_fig(fig, 340))

    st.write("The final model raised precision (fewer false alarms) and ROC-AUC, but it finds fewer of the "
             "real buyers than the baseline (lower recall). Which one is better depends on the store's goal: "
             "the final model suits a costly discount campaign, the baseline suits a goal of missing as few "
             "buyers as possible.")

    cm = core.CONFUSION
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    heat = go.Figure(go.Heatmap(z=z, x=["Predicted: no purchase", "Predicted: purchase"],
                                y=["Actual: no purchase", "Actual: purchase"], text=z,
                                texttemplate="%{text}", colorscale="Blues", showscale=False))
    heat.update_layout(title="Final model: confusion matrix on the 2,441 test sessions", yaxis_autorange="reversed")
    st.plotly_chart(style_fig(heat, 330))

    st.markdown("#### Model comparison (cross-validation on training data)")
    st.dataframe(core.CV_COMPARISON.apply(lambda col: col.map("{:.4f}".format)))

    st.markdown("#### Machine learning workflow")
    st.markdown(
        "1. Collected the UCI dataset and explored it with charts.\n"
        "2. Removed duplicates, split into training and test sets.\n"
        "3. Engineered three features and selected 19 by removing redundant ones.\n"
        "4. Trained a baseline, compared four models, and tuned the best one.\n"
        "5. Evaluated once on the held-out test set.\n"
        "6. Saved the whole pipeline with Joblib and reused it here without retraining."
    )


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
PAGE_HOME = st.Page(home_page, title="Home", icon=":material/home:", default=True)
PAGE_PREDICT = st.Page(predict_page, title="Predict", icon=":material/insights:", url_path="predict")
PAGE_HISTORY = st.Page(history_page, title="Prediction history", icon=":material/history:", url_path="history")
PAGE_MODEL = st.Page(model_page, title="Model information", icon=":material/info:", url_path="model")

navigation = st.navigation([PAGE_HOME, PAGE_PREDICT, PAGE_HISTORY, PAGE_MODEL])
with st.sidebar:
    st.caption("SmartCart shows model predictions for the values you enter. They are estimates, not real purchases.")
navigation.run()
