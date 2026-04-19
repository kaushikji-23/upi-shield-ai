import io
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.predict import load_models, predict_bulk, predict_transaction
from src.preprocessing import load_dataset

st.set_page_config(
    page_title="UPI Shield AI",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .reportview-container { background: #0f172a; color: #f8fafc; }
    .st-bf { color: #10b981; }
    .st-at { color: #f97316; }
    .st-dg { color: #ef4444; }
    .css-1d391kg { background-color: #020617; }
    .css-1v3fvcr { color: #e2e8f0; }
    .css-10trblm { color: #e2e8f0; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_data():
    return load_dataset(str(ROOT_DIR / "data" / "upi_transactions.csv"))

@st.cache_data
def load_models_cached():
    return load_models()

@st.cache_data
def get_model_metrics():
    df_metrics = pd.read_csv(str(ROOT_DIR / "models" / "model_metrics.csv"))
    return df_metrics


def render_dashboard(df: pd.DataFrame):
    total_transactions = len(df)
    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = fraud_count / total_transactions * 100
    avg_risk = int(df["fraud_risk_score"].mean())

    st.header("UPI Shield AI — Fraud Detection Dashboard")
    st.subheader("Smart monitoring for UPI transactions with risk insights")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", total_transactions)
    col2.metric("Detected Fraud", fraud_count, f"{fraud_rate:.2f}%")
    col3.metric("Average Risk Score", avg_risk)
    col4.metric("International Txns", int(df["is_international"].sum()))

    risk_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_risk,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Average Fraud Risk"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#22c55e"},
            "steps": [
                {"range": [0, 40], "color": "#16a34a"},
                {"range": [40, 70], "color": "#f59e0b"},
                {"range": [70, 100], "color": "#dc2626"},
            ],
        },
    ))
    st.plotly_chart(risk_fig, use_container_width=True)

    fig1 = px.histogram(df, x="transaction_type", color="is_fraud", barmode="group", title="Fraud by Transaction Type")
    fig2 = px.histogram(df, x="device_type", color="is_fraud", barmode="group", title="Device Type and Fraud")
    fig3 = px.histogram(df, x="transaction_hour", nbins=24, title="Transaction Hour Distribution")
    fig4 = px.histogram(df, x="failed_otp_attempts", color="is_fraud", title="OTP Failure Patterns")

    st.plotly_chart(fig1, use_container_width=True)
    st.plotly_chart(fig2, use_container_width=True)
    st.plotly_chart(fig3, use_container_width=True)
    st.plotly_chart(fig4, use_container_width=True)

    risk_distribution = px.histogram(df, x="fraud_risk_score", nbins=20, title="Fraud Risk Score Distribution")
    st.plotly_chart(risk_distribution, use_container_width=True)


def render_prediction_panel():
    st.header("Transaction Risk Prediction")
    with st.expander("Manual transaction entry"):
        with st.form(key="manual_prediction"):
            cols = st.columns(3)
            transaction_id = cols[0].text_input("Transaction ID", "TXN0000001")
            user_id = cols[1].number_input("User ID", min_value=1, max_value=5000, value=123)
            amount = cols[2].number_input("Amount", min_value=1.0, value=1450.0, step=10.0)
            merchant_name = st.selectbox("Merchant", [
                "PayMart", "QuickPay", "GreenShop", "FoodDash", "Travelio", "HealthBox",
                "GadgetHub", "BillEase", "FuelFlow", "EduLearn", "FashionFi", "GiftLane"
            ])
            transaction_time = st.date_input("Transaction Date")
            time_of_day = st.time_input("Transaction Time")
            location = st.selectbox("City", [
                "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Pune", "Kolkata",
                "Jaipur", "Lucknow", "Ahmedabad", "Surat", "Goa", "Indore", "Coimbatore", "Vadodara"
            ])
            device_type = st.selectbox("Device Type", ["mobile", "web"])
            transaction_type = st.selectbox("Transaction Type", ["P2P", "P2M"])
            is_international = st.selectbox("International", [0, 1])
            previous_transaction_count = st.number_input("Previous Txns (24h)", min_value=0, max_value=20, value=1)
            avg_transaction_amount = st.number_input("Avg Transaction Amt", min_value=10.0, value=1200.0, step=10.0)
            otp_attempts = st.number_input("OTP Attempts", min_value=1, max_value=10, value=1)
            failed_otp_attempts = st.number_input("Failed OTP Attempts", min_value=0, max_value=otp_attempts, value=0)
            time_since_last_txn = st.number_input("Minutes Since Last Txn", min_value=1, max_value=1440, value=120)
            submit = st.form_submit_button("Run Fraud Check")

            if submit:
                transaction_time_ts = pd.to_datetime(f"{transaction_time} {time_of_day}")
                input_data = {
                    "transaction_id": transaction_id,
                    "user_id": int(user_id),
                    "amount": float(amount),
                    "merchant_name": merchant_name,
                    "transaction_time": transaction_time_ts,
                    "location": location,
                    "device_type": device_type,
                    "transaction_type": transaction_type,
                    "is_international": int(is_international),
                    "previous_transaction_count": int(previous_transaction_count),
                    "avg_transaction_amount": float(avg_transaction_amount),
                    "otp_attempts": int(otp_attempts),
                    "failed_otp_attempts": int(failed_otp_attempts),
                    "time_since_last_txn": int(time_since_last_txn),
                }
                result = predict_transaction(input_data)
                st.metric("Fraud Prediction", "Yes" if result["is_fraud"] else "No", delta=f"{result['probability']*100:.1f}% confidence")
                if result["is_fraud"]:
                    st.error("🚨 Fraud alert detected. Review transaction immediately.")
                else:
                    st.success("✅ Transaction appears low risk.")
                score_fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result["fraud_risk_score"],
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#ef4444"}},
                    title={"text": "Fraud Risk Score"},
                ))
                st.plotly_chart(score_fig, use_container_width=True)

    with st.expander("Bulk CSV upload"):
        upload = st.file_uploader("Upload a transaction CSV", type=["csv"])
        model_choice = st.selectbox("Choose model for bulk prediction", ["Logistic Regression", "SVM"])
        if upload is not None:
            bytes_data = upload.read()
            df_predictions = predict_bulk(bytes_data, model_name=model_choice)
            st.write(df_predictions.head(10))
            csv = df_predictions.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download predictions CSV",
                data=csv,
                file_name="upi_bulk_predictions.csv",
                mime="text/csv",
            )


def render_model_comparison():
    st.header("Model Comparison")
    try:
        df_metrics = get_model_metrics()
        st.dataframe(df_metrics)
        fig = px.bar(df_metrics, x="model", y=["accuracy", "precision", "recall", "f1_score", "roc_auc"], barmode="group")
        st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.warning("Model metrics file not found. Train the models first to see comparison charts.")


def main():
    df = load_data()
    df["transaction_time"] = pd.to_datetime(df["transaction_time"])
    render_dashboard(df)
    render_model_comparison()
    render_prediction_panel()

    st.markdown("---")
    st.markdown("### About UPI Shield AI")
    st.markdown(
        "A FinTech-focused fraud analytics system for UPI transactions. It uses feature engineering, OTP analysis, and model pipelines to provide real-time fraud detection and risk scoring."
    )

if __name__ == "__main__":
    main()
