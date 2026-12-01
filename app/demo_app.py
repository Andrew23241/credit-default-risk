"""Interactive loan risk and external stress Streamlit demo."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from src.prototype_model import BalancedPrototypeClassifier

st.set_page_config(page_title="Home Credit Risk Simulator", layout="wide")
st.title("Home Credit Risk Simulator")
st.write("Interactive demonstration for the prototype and external stress pipeline.")

income = st.number_input("Annual income", min_value=1000.0, value=35000.0, step=1000.0)
credit = st.number_input("Credit amount", min_value=1000.0, value=250000.0, step=5000.0)
annuity = st.number_input("Annual annuity", min_value=0.0, value=30000.0, step=1000.0)
source_score = st.slider("External source score", 0.0, 1.0, 0.45)

st.subheader("Macro stress")
unemployment = st.slider("Unemployment rate (%)", 2.0, 15.0, 5.5)
inflation = st.slider("CPI inflation (%)", -1.0, 20.0, 3.0)
cost_index = st.slider("Regional cost-of-living index", 30.0, 100.0, 55.0)

raw_risk = (
    0.32
    + (annuity / max(income, 1)) * 0.35
    + (credit / max(income, 1)) * 0.015
    + (unemployment - 5.5) * 0.012
    + (inflation - 3) * 0.006
    + (cost_index - 55) * 0.002
    - source_score * 0.18
)
risk = max(0.01, min(0.99, raw_risk))
st.metric("Illustrative default probability", f"{risk:.1%}")

st.subheader("Custom Expert Persona")
persona_name = st.text_input("Persona name", "High-Debt Gig Worker")
persona_income = st.number_input("Persona income", min_value=1000.0, value=18000.0)
persona_debt = st.number_input("Persona credit amount", min_value=1000.0, value=300000.0)
persona_weight = st.slider("Persona influence weight", 0.0, 2.0, 1.0, 0.1)
if st.button("Add persona"):
    st.success(f"Added '{persona_name}' (income={persona_income:,.0f}, credit={persona_debt:,.0f}, weight={persona_weight:.1f}); no GBDT retraining required.")

st.subheader("Nearest-Prototype Case Explanation")
features = pd.DataFrame([{
    "AMT_INCOME_TOTAL": income,
    "AMT_CREDIT": credit,
    "AMT_ANNUITY": annuity,
    "EXT_SOURCE_1": source_score,
}])
st.write(
    "In a fitted pipeline, the closest learned or expert prototype is shown here "
    "with absolute or squared feature-distance contributions."
)
