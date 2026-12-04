# SmartCart: AI-Powered Purchase Intention Prediction (web frontend)

A Streamlit app that loads your **already-trained** Gradient Boosting pipeline
(`models/smartcart_final_pipeline.joblib`) and predicts whether an online shopping
session is likely to end in a purchase. It never trains or retrains anything.

## 1. Folder layout

Put the new files into your existing project folder. Do not copy the model or dataset again.

```
SmartCart_Project/
├── app.py                      <- NEW: the screens (Streamlit)
├── smartcart_core.py           <- NEW: loads the model, checks inputs, predicts
├── test_smartcart_core.py      <- NEW: tests for the model integration
├── requirements.txt            <- NEW
├── README.md                   <- NEW
├── .streamlit/config.toml      <- NEW: light theme with navy/blue accents
├── smartcart_features.py       <- YOURS (required by the saved pipeline)
├── models/
│   └── smartcart_final_pipeline.joblib   <- YOURS
└── data/
    └── online_shoppers_intention.csv     <- YOURS (optional; used for the Home chart.
                                              The app also finds it in the project root.)
```

`smartcart_features.py` IS required. The saved pipeline stores a reference to the
function `engineer_and_select` inside it, so loading fails without that file.

## 2. Run it on your Mac (Anaconda)

Open Terminal and run these one at a time. Replace the folder path with your own.

```bash
cd ~/path/to/SmartCart_Project
conda activate base            # or the environment you use for the notebook
python -c "import sklearn; print(sklearn.__version__)"    # your notebook used 1.9.0
pip install -r requirements.txt
python test_smartcart_core.py  # should end with: 15 of 15 tests passed
streamlit run app.py           # opens http://localhost:8501
```

Stop the app with `Ctrl + C` in the Terminal. If `pip install` complains about a
package on a very new Python, run `pip install --upgrade streamlit plotly` and try again.

## 3. How the frontend connects to your model

1. `app.py` asks `smartcart_core.load_pipeline()` to load the `.joblib` file once and reuse it.
2. The form collects the **original 17 columns** (the same ones in your dataset, without `Revenue`).
3. `smartcart_core.validate_session()` checks the values and shows plain-language messages.
4. `build_input_frame()` makes a one-row table with the exact column names, order and types.
5. `pipeline.predict_proba()` and `pipeline.predict()` run your saved pipeline. Inside it,
   `engineer_and_select` creates AvgTimePerPage, ProductPageShare and HasPageValue and drops
   BounceRates, then the scaler/encoder and the Gradient Boosting model do the rest.
6. The result page shows `predict()` as Purchase Likely / Purchase Unlikely and
   `predict_proba()` as the estimated probability. Nothing is random or hard-coded.

Dropdown values (months, visitor types, OS/browser/region/traffic codes) are the categories
your encoder was fitted on. `test_smartcart_core.py` checks that they still match the saved model.

## 4. Pages

| Page | What it does |
|---|---|
| Home | Intro, 3-step workflow, dataset and model facts, purchase rate by month (from your CSV) |
| Predict | Input form with Reset, validation messages, then the result, gauge, interpretation, "Make another prediction" |
| Prediction history | This browser session's predictions, Clear history, Download CSV |
| Model information | Final model, tuned settings read from the file, your notebook metrics, confusion matrix, workflow |

The metrics on the Model information page are copied from your notebook outputs
(test set: accuracy 0.9037, precision 0.7221, recall 0.6257, F1 0.6704, ROC-AUC 0.9366, PR-AUC 0.7501).
They are stored in `smartcart_core.py`, so if you re-run your notebook and the numbers change, edit them there.

## 5. Tests and results

**Automated (`python test_smartcart_core.py`): 15 of 15 passed** when I ran it against your uploaded
model, dataset and helper file.

| # | Test | Result |
|---|---|---|
| 1 | Model loads; steps are features, prep, model; classifier is Gradient Boosting | Pass |
| 2 | Input columns and dropdown categories match the saved pipeline | Pass |
| 3 | Valid session gives a probability between 0 and 1 and a consistent label | Pass |
| 4 | Displayed probability equals `pipeline.predict_proba` on the same row | Pass |
| 5 | 40 real dataset rows give the same probabilities through the app and directly | Pass |
| 6 | Repeated predictions work; same input gives same output; different input differs | Pass |
| 7 | 12 kinds of invalid input are rejected with messages; missing fields rejected | Pass |
| 8 | Missing model file gives a friendly error with no file path | Pass |
| 9 | Corrupted model file gives a friendly error | Pass |
| 10 | A failure inside the model shows a safe message, no internal details | Pass |
| 11 | `fit()` is never called (checked by blocking it) and no random numbers are used | Pass |
| 12 | History rows export to a CSV with the right columns | Pass |
| 13 | Interpretation bands (low / moderate / high) and wording avoid "guarantee" claims | Pass |
| 14 | Dataset facts used on screen match the file (12,205 sessions, 15.63% purchases) | Pass |
| 15 | Confusion-matrix numbers are consistent with the reported metrics | Pass |

Also done: `app.py` compiles, and all four pages plus the result, history and reset code ran
without Python errors against stand-in Streamlit/Plotly modules.

**Not tested by me: the real browser screens.** My environment could not install Streamlit, so please
check these once on your Mac:

- [ ] Home loads, the "Predict Purchase Intention" button opens the Predict page
- [ ] Press Predict with the defaults: a result appears with outcome, gauge and explanation
- [ ] "Make another prediction" returns to the form with your last values kept
- [ ] "Reset form" restores the defaults
- [ ] Set Informational pages to 0 and Informational time to 50: an error message appears and no prediction is made
- [ ] Make 3 predictions, open Prediction history, download the CSV, then Clear history
- [ ] Rename the `models` folder temporarily: the Predict page shows a friendly error, then rename it back
- [ ] Narrow the browser window (or open on your phone via the Network URL): columns stack and stay readable

## 6. Viva questions you can answer with this app

- **Does the app retrain the model?** No. It only calls `joblib.load`, `predict` and `predict_proba`.
- **Why is smartcart_features.py needed?** The saved pipeline refers to `engineer_and_select` by name.
- **What does the percentage mean?** The model's estimated probability for this session, learned from past sessions. It is not a guarantee, and it is not the same as "confidence".
- **Where do the metrics come from?** From the held-out test set in the notebook, not from the sessions entered in the app.
- **Why does the final model have lower recall than the baseline?** Tuning improved precision and ROC-AUC. It flags fewer sessions, so it has fewer false alarms but misses more real buyers.

## 7. Troubleshooting

| Message or problem | Fix |
|---|---|
| "The trained model file was not found" | Check `models/smartcart_final_pipeline.joblib` exists next to `app.py` |
| "The model needs the helper file" | Put `smartcart_features.py` in the same folder as `app.py` |
| "could not be read ... different scikit-learn version" | Install the version used in the notebook: `pip install scikit-learn==1.9.0` |
| `streamlit: command not found` | `python -m streamlit run app.py` |
| Browser does not open | Go to http://localhost:8501 |
