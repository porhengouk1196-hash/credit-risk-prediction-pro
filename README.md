# Credit Risk Prediction System — Banking Decision Support Demo

A richer, multi-page variant of the Credit Risk Prediction Streamlit app,
styled as an internal bank decision-support tool: sidebar navigation, a
risk gauge, native Plotly analytics, and an Approve / Manual Review / Reject
recommendation layer.

This is a **separate variant** — your original simpler app is untouched.
Both use the exact same model bundle format, so you can copy your existing
`model/credit_risk_model.pkl` straight into this project's `model/` folder
instead of retraining, **or** run `python model/train_model.py` here (it now
also saves each model's real test-set predicted probabilities, used by the
Dashboard's probability-distribution chart).

## Why some fields from a typical banking-demo template aren't here

Loan Term, Credit Utilization Ratio, Number of Open Accounts, Months Since
Last Delinquent, Number of Credit Problems, Residence Type, and Verification
Status are common fields in *other* credit-scoring datasets, but they are
**not columns in `cr_loan.csv`** and the trained model was never given them
as inputs. Including them as form fields would either do nothing (misleading)
or require fabricating a score that isn't from the real model. They were left
out so that every number this app shows is a genuine result of the trained
model or a real statistic from the dataset.

## Pages

- **Prediction** — the same 11 real features as the main app, grouped into
  Borrower Information / Loan Information / Model Selection cards, plus a
  richer result view: risk gauge, feature-importance chart, key insights,
  an Approve/Review/Reject recommendation, and an "Explainable AI" panel
  showing which real top-importance features are pushing this specific
  applicant's risk up or down.
- **Dashboard** — reference analytics computed from `cr_loan.csv` and the
  model bundle: default-rate pie chart, historical base-rate gauge, best
  model's real feature importance, and (if you've retrained with the
  updated `train_model.py`) a histogram of the model's real predicted
  probabilities across the held-out test set.
- **History** — placeholder, as scoped: a production system would log
  every scored application here.
- **About** — project description, the real model comparison table (pulled
  live from the trained bundle's metrics), which fields the model uses, and
  the lending disclaimer.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python model/train_model.py    # only if you don't already have a compatible .pkl
python -m streamlit run app.py
```

## Design

- Palette: Navy `#0A2342`, White `#FFFFFF`, Gold `#D4AF37` accent, Light
  Grey `#F5F7FA` background — set in `assets/style.css` and
  `.streamlit/config.toml` (the config file locks a light theme so the UI
  doesn't invert if a viewer's browser is in dark mode).
- Recommendation thresholds: Approve `<30%`, Manual Review `30–70%`,
  Reject `>70%` — a separate, coarser business-action layer from the
  Low/Medium/High risk tier shown elsewhere in the project (which uses
  25%/50% thresholds), kept distinct on purpose rather than merged.
