import pandas as pd
import streamlit as st
from model import FEATURES, train

st.set_page_config(page_title="Customer churn explorer", page_icon="📊")
st.title("Customer churn explorer")
st.caption("Subscription analytics · Synthetic customer cohort")
model, results = st.cache_resource(train)()
score, evaluation = st.tabs(["Customer prediction", "Model evaluation"])
with score:
    st.write("Estimate the chance that a customer cancels in the next 30 days.")
    with st.form("customer"):
        left, right = st.columns(2)
        tenure = left.number_input("Tenure (months)", 1, 72, 18)
        fee = left.number_input("Monthly fee (USD)", 20.0, 125.0, 60.0)
        contract = left.selectbox("Contract", ["Monthly", "Annual"])
        days = right.slider("Active days in the last 30 days", 0, 30, 15)
        tickets = right.number_input("Support tickets in the last 30 days", 0, 10, 1)
        submitted = st.form_submit_button("Estimate churn risk")
    if submitted:
        customer = pd.DataFrame([[tenure, fee, days, tickets, contract]], columns=FEATURES)
        probability = model.predict_proba(customer)[0, 1]
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.write("Flagged for review" if probability >= 0.5 else "Below review threshold")
        st.caption("The demo flags scores of 50% or higher.")
with evaluation:
    st.write("Results on 800 held-out synthetic customers. The majority baseline predicts retention for everyone.")
    st.dataframe(results.style.format("{:.3f}"))
    st.write("Recall measures the share of churners flagged. Precision measures the share of flagged customers who churned.")
    st.caption("These results describe the simulated cohort. Real-world performance requires testing on actual customer outcomes.")
