"""
Credit Risk Prediction System — Banking Decision Support demo.

A richer, multi-page variant of the main Streamlit app: sidebar navigation
(Prediction / Dashboard / History / About), a semicircle risk gauge, native
Plotly charts, and an Approve / Manual Review / Reject recommendation layer.

Every number shown is either a live prediction from the trained model bundle
(model/credit_risk_model.pkl) or a real statistic computed from cr_loan.csv /
the bundle's own metrics — nothing here is placeholder or fabricated data.
Only the 11 features the model was actually trained on are collected from
the user; several fields from the original design brief (loan term, credit
utilization ratio, number of credit problems, months since delinquency,
residence type, verification status) aren't in the training data, so they
were left out rather than shown as decorative inputs that don't affect the
score.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from utils.model_loader import load_model_bundle
from utils.preprocessing import (
    HOME_OWNERSHIP_OPTIONS, LOAN_GRADE_OPTIONS, LOAN_INTENT_OPTIONS,
    align_columns, build_applicant_row, encode_features,
    estimated_interest_rate, risk_level,
)
from utils.styling import (
    load_css, render_card_open, render_card_close, render_metric_card,
    render_badge, render_insight_row,
)

st.set_page_config(
    page_title="Credit Risk Prediction System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_css("assets/style.css")

FEATURE_LABELS = {
    "loan_percent_income": "Loan-to-Income Ratio",
    "loan_grade": "Loan Grade",
    "person_income": "Annual Income",
    "loan_int_rate": "Interest Rate",
    "cb_person_default_on_file": "Previous Default",
    "cb_person_cred_hist_length": "Credit History Length",
    "person_emp_length": "Employment Length",
    "person_age": "Age",
    "loan_amnt": "Loan Amount",
    "person_home_ownership_RENT": "Renting (vs. owning)",
    "person_home_ownership_OWN": "Home Ownership",
    "person_home_ownership_OTHER": "Home Ownership (Other)",
}

FEATURE_HELP = {
    "age": "Applicant's age in years.",
    "income": "Applicant's annual income in dollars.",
    "emp_length": "Number of years in the applicant's current job.",
    "home_ownership": "Whether the applicant rents, owns, has a mortgage, or other.",
    "credit_history_length": "Number of years of credit history on file.",
    "previous_default": "Whether the applicant has previously defaulted on a loan.",
    "loan_amount": "The amount of money being requested.",
    "interest_rate": "Set automatically from Loan Grade and Loan Intent, using each combination's real average rate in the training data.",
    "loan_intent": "The reason the applicant is borrowing.",
    "loan_grade": "Lender-assigned credit grade for this loan, A (best) to G (worst).",
    "loan_percent_income": "Loan amount as a share of annual income — calculated automatically from Income and Loan Amount.",
}


def _predict(bundle, model_name, raw_row):
    encoded = encode_features(raw_row)
    encoded = encoded.drop(columns=["loan_status"], errors="ignore")
    aligned = align_columns(encoded, bundle["columns"])
    model = bundle["models"][model_name]
    if model_name == "Logistic Regression" and bundle.get("scaler") is not None:
        aligned = pd.DataFrame(bundle["scaler"].transform(aligned), columns=aligned.columns)
    return float(model.predict_proba(aligned)[:, 1][0])


def _recommendation(probability):
    if probability < 0.30:
        return "APPROVE", "approve"
    elif probability <= 0.70:
        return "MANUAL REVIEW", "review"
    else:
        return "REJECT", "reject"


def _risk_gauge(probability):
    pct = probability * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 40, "color": "#0A2342"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#0A2342"},
            "bar": {"color": "#0A2342", "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "#2ECC71"},
                {"range": [25, 50], "color": "#F1C40F"},
                {"range": [50, 75], "color": "#E67E22"},
                {"range": [75, 100], "color": "#E74C3C"},
            ],
        },
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=10))
    return fig


def _feature_importance_chart(importance_dict, top_n=7):
    items = sorted(importance_dict.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    labels = [FEATURE_LABELS.get(k, k.replace("_", " ").title()) for k, _ in items]
    values = [v for _, v in items]
    fig = px.bar(
        x=values[::-1], y=labels[::-1], orientation="h",
        color=values[::-1], color_continuous_scale=["#F5E6B8", "#D4AF37", "#0A2342"],
        labels={"x": "Relative Importance", "y": ""},
    )
    fig.update_layout(
        height=320, margin=dict(l=10, r=10, t=10, b=10),
        coloraxis_showscale=False, showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=False),
    )
    return fig, items


def _key_insights(kwargs, probability):
    insights = []
    if kwargs["loan_percent_income"] > 0.35:
        insights.append(("⬆", "High loan-to-income ratio increases default risk."))
    elif kwargs["loan_percent_income"] < 0.15:
        insights.append(("⬇", "Low loan-to-income ratio supports approval."))
    if kwargs["loan_int_rate"] >= 15:
        insights.append(("⬆", "Elevated interest rate (reflecting a lower loan grade) adds to repayment burden."))
    if kwargs["cb_person_default_on_file"] == "Y":
        insights.append(("⬆", "Previous default on file is a strong risk indicator."))
    else:
        insights.append(("⬇", "No prior default on file supports a lower risk profile."))
    if kwargs["cb_person_cred_hist_length"] >= 10:
        insights.append(("⬇", "Longer credit history reduces default risk."))
    if kwargs["person_home_ownership"] == "RENT":
        insights.append(("⬆", "Renting (vs. owning) is associated with higher historical default rates."))
    if probability > 0.70:
        insights.append(("⚠", "Recommend manual review or additional documentation for this application."))
    return insights


def _explainable_ai(importance_items, kwargs):
    """Split the model's top real feature-importance drivers into ones that
    push THIS applicant's risk up vs. down, using the same directional
    signals as the Key Insights above."""
    risk_up, risk_down = [], []
    for key, _ in importance_items:
        label = FEATURE_LABELS.get(key, key.replace("_", " ").title())
        if key == "loan_percent_income":
            (risk_up if kwargs["loan_percent_income"] > 0.25 else risk_down).append(f"{'High' if kwargs['loan_percent_income'] > 0.25 else 'Low'} Loan-to-Income Ratio")
        elif key == "loan_grade":
            grade_rank = "ABCDEFG".index(kwargs["loan_grade"])
            (risk_up if grade_rank >= 3 else risk_down).append(f"Loan Grade {kwargs['loan_grade']}")
        elif key == "person_income":
            (risk_down if kwargs["person_income"] >= 45000 else risk_up).append("Annual Income")
        elif key == "loan_int_rate":
            (risk_up if kwargs["loan_int_rate"] >= 15 else risk_down).append("Interest Rate")
        elif key == "cb_person_default_on_file":
            (risk_up if kwargs["cb_person_default_on_file"] == "Y" else risk_down).append("Previous Default")
        elif key == "cb_person_cred_hist_length":
            (risk_down if kwargs["cb_person_cred_hist_length"] >= 8 else risk_up).append("Credit History Length")
        elif key == "person_emp_length":
            (risk_down if kwargs["person_emp_length"] >= 5 else risk_up).append("Employment Length")
        elif key.startswith("person_home_ownership_RENT"):
            (risk_up if kwargs["person_home_ownership"] == "RENT" else risk_down).append("Home Ownership")
    # de-dupe, keep order, cap at 3 each
    def dedupe(seq):
        seen, out = set(), []
        for x in seq:
            if x and x not in seen:
                seen.add(x); out.append(x)
        return out[:3]
    return dedupe(risk_up), dedupe(risk_down)


# ---------------------------------------------------------------- Sidebar --
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.1rem;">
            <span style="font-size:1.8rem;">🏦</span>
            <span style="font-size:1.15rem; font-weight:800; line-height:1.15;">CREDIT RISK<br/>PREDICTION</span>
        </div>
        <div style="opacity:0.75; font-size:0.85rem; margin-bottom:1.2rem;">Decision Support System</div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation", ["Prediction", "Dashboard", "History", "About"],
        label_visibility="collapsed",
    )
    st.markdown("<hr/>", unsafe_allow_html=True)

    bundle = load_model_bundle()
    st.markdown('<div class="sidebar-info">', unsafe_allow_html=True)
    st.markdown("**Model Information**")
    if bundle:
        st.markdown(f"Best Model: **{bundle.get('best_model_name', 'N/A')}**")
        st.markdown("Dataset: **Credit Risk Dataset**")
        st.markdown("Version: **1.0**")
        st.markdown("Status: **Production Demo**")
    else:
        st.markdown("_No trained model loaded yet._")
    st.markdown('</div>', unsafe_allow_html=True)


# ------------------------------------------------------------ Prediction --
def prediction_page():
    c1, c2 = st.columns([5, 1])
    with c1:
        st.title("Credit Risk Prediction System")
        st.caption("Predict the probability of loan default using Machine Learning.")
    with c2:
        with st.popover("ℹ️ How to Use", use_container_width=True):
            st.write(
                "Fill in the borrower and loan details, choose a model, and click "
                "**Predict Credit Risk**. The result panel shows the model's prediction, "
                "an approval recommendation, and the real factors driving that score."
            )

    if not bundle:
        st.error(
            "No trained model found. Run `python model/train_model.py` from the project "
            "root first — see README.md for setup steps."
        )
        return

    model_names = list(bundle["models"].keys())
    model_name = st.selectbox(
        "Model", model_names,
        index=model_names.index(bundle["best_model_name"]) if bundle["best_model_name"] in model_names else 0,
    )

    with st.form("prediction_form"):
        render_card_open("1. BORROWER INFORMATION")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=35, help=FEATURE_HELP["age"])
            income = st.number_input("Annual Income (USD)", min_value=0, value=65000, step=1000, help=FEATURE_HELP["income"])
            cred_hist = st.number_input("Credit History Length (years)", min_value=0, max_value=40, value=8, help=FEATURE_HELP["credit_history_length"])
        with col2:
            emp_length = st.number_input("Employment Length (years)", min_value=0.0, max_value=40.0, value=5.0, step=0.5, help=FEATURE_HELP["emp_length"])
            home_ownership = st.selectbox("Home Ownership", HOME_OWNERSHIP_OPTIONS, help=FEATURE_HELP["home_ownership"])
            prev_default = st.selectbox("Previous Default", ["No", "Yes"], help=FEATURE_HELP["previous_default"])
        render_card_close()

        render_card_open("2. LOAN INFORMATION")
        col3, col4 = st.columns(2)
        with col3:
            loan_amount = st.number_input("Loan Amount (USD)", min_value=500, value=15000, step=500, help=FEATURE_HELP["loan_amount"])
            loan_intent = st.selectbox("Loan Intent", LOAN_INTENT_OPTIONS, help=FEATURE_HELP["loan_intent"])
        with col4:
            loan_grade = st.selectbox("Loan Grade", LOAN_GRADE_OPTIONS, index=1, help=FEATURE_HELP["loan_grade"])
            interest_rate = estimated_interest_rate(loan_grade, loan_intent)
            st.metric("Interest Rate (auto, by grade + intent)", f"{interest_rate:.2f}%", help=FEATURE_HELP["interest_rate"])
        loan_percent_income = (loan_amount / income) if income > 0 else 0.0
        st.metric("Loan Percent Income (auto)", f"{loan_percent_income:.2%}", help=FEATURE_HELP["loan_percent_income"])
        render_card_close()

        render_card_open("3. MODEL SELECTION & COMPARISON")
        st.caption(f"Scoring with **{model_name}**. Switch the model above and re-run to compare scores.")
        m = bundle["metrics"].get(model_name, {})
        if m:
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Accuracy", f"{m.get('Accuracy', 0):.1%}")
            mc2.metric("ROC-AUC", f"{m.get('ROC AUC', 0):.3f}")
            mc3.metric("Recall", f"{m.get('Recall', 0):.1%}")
        render_card_close()

        submitted = st.form_submit_button("🧮  Predict Credit Risk", use_container_width=True)
        st.caption("Note: all fields are required for prediction.")

    if not submitted:
        return

    kwargs = dict(
        person_age=age, person_income=income, person_home_ownership=home_ownership,
        person_emp_length=emp_length, loan_intent=loan_intent, loan_grade=loan_grade,
        loan_amnt=loan_amount, loan_int_rate=interest_rate, loan_percent_income=loan_percent_income,
        cb_person_default_on_file="Y" if prev_default == "Yes" else "N",
        cb_person_cred_hist_length=cred_hist,
    )
    raw_row = build_applicant_row(**kwargs)

    try:
        probability = _predict(bundle, model_name, raw_row)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    tier = risk_level(probability)
    confidence = max(probability, 1 - probability)
    rec_text, rec_tone = _recommendation(probability)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.subheader("Prediction Result")

    k1, k2, k3, k4 = st.columns(4)
    tone = {"Low": "low", "Medium": "medium", "High": "high"}[tier]
    with k1:
        render_metric_card("RISK LEVEL", f"{tier.upper()} RISK", tone=tone)
    with k2:
        render_metric_card("DEFAULT PROBABILITY", f"{probability:.1%}", sub="Probability of Default")
    with k3:
        st.markdown(
            f'<div class="metric-card"><div class="label">RECOMMENDATION</div>'
            f'<div style="margin-top:0.3rem;">{render_badge(rec_text, rec_tone)}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        render_metric_card("MODEL CONFIDENCE", f"{confidence:.1%}", sub="")

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    g1, g2 = st.columns([1, 1])
    with g1:
        render_card_open("Risk Probability Gauge")
        st.plotly_chart(_risk_gauge(probability), use_container_width=True, config={"displayModeBar": False})
        render_card_close()
    with g2:
        render_card_open("Top Risk Factors (Feature Importance)")
        importance = bundle.get("feature_importance", {}).get(model_name, {})
        if importance:
            fig, importance_items = _feature_importance_chart(importance)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            importance_items = []
            st.caption("Feature importance not available for this model.")
        render_card_close()

    g3, g4 = st.columns([1, 1])
    with g3:
        render_card_open("Key Insights")
        for icon, text in _key_insights(kwargs, probability):
            render_insight_row(f"{icon} &nbsp; {text}")
        render_card_close()
    with g4:
        render_card_open("Explainable AI — Why This Score")
        risk_up, risk_down = _explainable_ai(importance_items, kwargs) if importance_items else ([], [])
        st.markdown("**Highest Risk Factors**")
        if risk_up:
            for f in risk_up:
                render_insight_row(f"• {f}")
        else:
            st.caption("No elevated risk factors identified among the top drivers.")
        st.markdown("**Lowest Risk Factors**")
        if risk_down:
            for f in risk_down:
                render_insight_row(f"• {f}")
        else:
            st.caption("No protective factors identified among the top drivers.")
        render_card_close()


# -------------------------------------------------------------- Dashboard --
def dashboard_page():
    st.title("Dashboard")
    st.caption("Reference analytics computed from the training dataset and the trained model.")

    if not bundle:
        st.error("No trained model found. Run `python model/train_model.py` first.")
        return

    try:
        df = pd.read_csv("cr_loan.csv")
    except FileNotFoundError:
        df = None

    d1, d2 = st.columns(2)
    with d1:
        render_card_open("Risk Distribution (Test Set)")
        if df is not None:
            default_rate = df["loan_status"].mean()
            counts = df["loan_status"].value_counts()
            fig = px.pie(
                names=["Non-Default", "Default"],
                values=[counts.get(0, 0), counts.get(1, 0)],
                color_discrete_sequence=["#0A2342", "#D4AF37"],
                hole=0.5,
            )
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(f"Real historical default rate in the full dataset: {default_rate:.1%}.")
        else:
            st.caption("cr_loan.csv not found — cannot compute.")
        render_card_close()

    with d2:
        render_card_open("Default Probability — Historical Base Rate")
        if df is not None:
            st.plotly_chart(_risk_gauge(df["loan_status"].mean()), use_container_width=True, config={"displayModeBar": False})
        render_card_close()

    d3, d4 = st.columns(2)
    with d3:
        render_card_open("Feature Importance (Best Model)")
        importance = bundle.get("feature_importance", {}).get(bundle["best_model_name"], {})
        if importance:
            fig, _ = _feature_importance_chart(importance)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        render_card_close()

    with d4:
        render_card_open("Prediction Probability Distribution (Test Set)")
        test_probs = bundle.get("test_probabilities", {}).get(bundle["best_model_name"])
        if test_probs:
            fig = px.histogram(
                x=test_probs, nbins=25,
                labels={"x": "Predicted Probability of Default"},
                color_discrete_sequence=["#0A2342"],
            )
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), bargap=0.05)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.caption(
                "Not available for this model bundle — retrain with the updated "
                "model/train_model.py to populate this chart."
            )
        render_card_close()


# ---------------------------------------------------------------- History --
def history_page():
    st.title("History")
    render_card_open()
    st.info("Prediction history is not implemented in this demo. In a production system, "
            "each scored application would be logged here with the applicant's inputs, "
            "the model's prediction, and the final decision.")
    render_card_close()


# ------------------------------------------------------------------ About --
def about_page():
    st.title("About This System")

    render_card_open("Project Overview")
    st.write(
        "This is a final-year machine learning project that predicts loan default risk "
        "from applicant and loan attributes, trained on the Kaggle Credit Risk Dataset "
        "(32,581 loan applications). Four models were trained and compared — Logistic "
        "Regression, Decision Tree, Random Forest, and XGBoost — and the best performer "
        "by ROC-AUC powers this decision-support demo."
    )
    render_card_close()

    if bundle:
        render_card_open("Model Comparison")
        rows = []
        for name, m in bundle["metrics"].items():
            rows.append({
                "Model": name,
                "Accuracy": f"{m.get('Accuracy', 0):.1%}",
                "Precision": f"{m.get('Precision', 0):.1%}",
                "Recall": f"{m.get('Recall', 0):.1%}",
                "ROC-AUC": f"{m.get('ROC AUC', 0):.3f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        render_card_close()

    render_card_open("Fields Used by the Model")
    st.write(
        "Age, Annual Income, Employment Length, Home Ownership, Credit History Length, "
        "Previous Default, Loan Amount, Interest Rate, Loan Intent, Loan Grade, and "
        "Loan-to-Income Ratio (derived). Interest rate is auto-filled from real grade/intent "
        "averages in the training data rather than asked as a free input."
    )
    render_card_close()

    render_card_open("Disclaimer")
    st.write(
        "This prediction is intended to support credit officers. Final lending decisions "
        "should comply with bank policies, regulatory requirements, and manual credit assessment."
    )
    render_card_close()


PAGES = {
    "Prediction": prediction_page,
    "Dashboard": dashboard_page,
    "History": history_page,
    "About": about_page,
}
PAGES[page]()

st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
st.markdown(
    '<div class="muted">🛡️ This prediction is intended to support credit officers. '
    'Final lending decisions should comply with bank policies, regulatory requirements, '
    'and manual credit assessment.</div>',
    unsafe_allow_html=True,
)
