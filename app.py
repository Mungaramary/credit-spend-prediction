import streamlit as st
import pandas as pd
import numpy as np
from src.predict import run_prediction_pipeline

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Credit Spend Risk Dashboard",
    layout="wide"
)

st.title("📊 Credit Spend Prediction Dashboard")
st.caption("Uncertainty-aware credit decision support system")

# ==============================
# SIDEBAR – INPUT OPTIONS
# ==============================
st.sidebar.header("✏️ Input Options")

mode = st.sidebar.radio(
    "Choose input method:",
    ["Upload customer CSV", "Generate sample customers", "Manual single customer"]
)

# ==============================
# SAMPLE DATA GENERATION
# ==============================
def generate_sample_customers(n):
    return pd.DataFrame({
        "LIMIT_BAL": np.random.randint(20000, 300000, n),
        "avg_bill_last_3": np.random.randint(2000, 80000, n),
        "avg_payment_last_3": np.random.randint(1000, 70000, n),
        "utilization_ratio": np.round(np.random.uniform(0.05, 0.95, n), 2),
        "payment_consistency": np.round(np.random.uniform(0.3, 1.0, n), 2),
        "AGE": np.random.randint(21, 70, n)
    })

# ==============================
# INPUT HANDLING
# ==============================
df_input = None

if mode == "Upload customer CSV":
    file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if file:
        df_input = pd.read_csv(file)

elif mode == "Generate sample customers":
    n = st.sidebar.slider("Number of customers", 5, 500, 25)
    if st.sidebar.button("Generate & Predict"):
        df_input = generate_sample_customers(n)

elif mode == "Manual single customer":
    st.sidebar.subheader("Manual Entry")

    data = {
        "LIMIT_BAL": st.sidebar.number_input("Credit Limit", 10000, 500000, 50000),
        "avg_bill_last_3": st.sidebar.number_input("Avg Bill (3m)", 0, 200000, 10000),
        "avg_payment_last_3": st.sidebar.number_input("Avg Payment (3m)", 0, 200000, 8000),
        "utilization_ratio": st.sidebar.slider("Utilization Ratio", 0.0, 1.0, 0.3),
        "payment_consistency": st.sidebar.slider("Payment Consistency", 0.0, 1.0, 0.8),
        "AGE": st.sidebar.number_input("Age", 18, 80, 30)
    }

    if st.sidebar.button("Predict Customer"):
        df_input = pd.DataFrame([data])

# ==============================
# RUN PREDICTIONS
# ==============================
if df_input is None:
    st.info("Please provide input data to begin.")
    st.stop()

try:
    predictions = run_prediction_pipeline(df_input)
except Exception as e:
    st.error("Prediction failed")
    st.exception(e)
    st.stop()

# ==============================
# PORTFOLIO SUMMARY KPIs
# ==============================
st.subheader("📊 Portfolio Risk Summary")

auto_pct = (predictions["decision_flag"] == "AUTO_APPROVE").mean() * 100
review_pct = (predictions["decision_flag"] == "REVIEW").mean() * 100
block_pct = (predictions["decision_flag"] == "BLOCK").mean() * 100
avg_risk = predictions["risk_score"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("✅ Auto-Approved", f"{auto_pct:.1f}%")
c2.metric("🟡 Review", f"{review_pct:.1f}%")
c3.metric("⛔ Blocked", f"{block_pct:.1f}%")
c4.metric("📈 Avg Risk Score", f"{avg_risk:.2f}")

# ==============================
# CUSTOMER SELECTION
# ==============================
st.sidebar.header("📌 Customer View")
customer_idx = st.sidebar.selectbox(
    "Select customer",
    predictions.index.tolist()
)

customer = predictions.loc[customer_idx]

# ==============================
# CUSTOMER KPIs
# ==============================
k1, k2, k3, k4 = st.columns(4)
k1.metric("Segment", customer["segment"].upper())
k2.metric("Lower Spend", f"KES {customer['spend_lower']:,.0f}")
k3.metric("Upper Spend", f"KES {customer['spend_upper']:,.0f}")
k4.metric("Decision", customer["decision_flag"])

# ==============================
# DECISION EXPLANATION
# ==============================
st.subheader("🧠 Decision Explanation")
st.info(customer["decision_explanation"])

# ==============================
# RISK ASSESSMENT
# ==============================
st.subheader("⚠️ Risk Assessment")
risk = customer["risk_score"]

if risk < 0.35:
    st.success(f"Low risk (score={risk:.2f})")
elif risk < 0.65:
    st.warning(f"Moderate risk (score={risk:.2f})")
else:
    st.error(f"High risk (score={risk:.2f})")

# ==============================
# CUSTOMER PROFILE
# ==============================
st.subheader("🧾 Customer Profile")

profile_cols = [
    "LIMIT_BAL",
    "avg_bill_last_3",
    "avg_payment_last_3",
    "utilization_ratio",
    "payment_consistency",
    "AGE"
]

st.dataframe(customer[profile_cols].to_frame("Value"))

# ==============================
# FULL TABLE
# ==============================
st.subheader("📋 All Predictions")
st.dataframe(predictions)

# ==============================
# MODEL LIMITATIONS
# ==============================
st.markdown("---")
st.subheader("⚠️ Model Limitations & Responsible Use")

st.markdown("""
- This system is a **decision support tool**, not a fully automated credit approval engine.
- Predictions are based on **historical behavior patterns** and may not reflect sudden changes in customer circumstances.
- Spend ranges are estimated using **quantile regression**, which models uncertainty but does not guarantee outcomes.
- Risk scores represent **relative portfolio risk**, not default probability.
- Business rules and compliance policies may override model outputs.
- Human review is recommended for *REVIEW* and *BLOCK* decisions.
""")

