import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import estimate_prediction_time, predict_bulk

BUILTIN_DATASET_PATH = ROOT_DIR / "data" / "upi_transactions_2024.csv"

st.set_page_config(
    page_title="UPI Shield AI",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37,99,235,0.22), transparent 28%),
            radial-gradient(circle at top right, rgba(16,185,129,0.18), transparent 22%),
            linear-gradient(180deg, #08111f 0%, #0b1324 100%);
        color: #e5eefc;
    }
    .hero {
        padding: 1.3rem 1.4rem;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(15,23,42,0.92), rgba(17,24,39,0.82));
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.22);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.3rem;
        color: #f8fafc;
    }
    .hero p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    .pill {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        margin-right: 0.45rem;
        border-radius: 999px;
        background: rgba(30, 41, 59, 0.95);
        border: 1px solid rgba(148, 163, 184, 0.2);
        color: #cbd5e1;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_builtin_dataset_bytes():
    return BUILTIN_DATASET_PATH.read_bytes()


@st.cache_data(show_spinner=False)
def score_dataset_cached(csv_bytes, model_name):
    return predict_bulk(csv_bytes, model_name=model_name, return_metadata=True)


def selected_model_name(key_suffix):
    use_svm = st.toggle(
        "Use SVM model",
        value=False,
        help="Turn on for SVM. Turn off for Logistic Regression.",
        key=f"use_svm_{key_suffix}",
    )
    return "SVM" if use_svm else "Logistic Regression"


def render_header():
    st.markdown(
        """
        <div class="hero">
            <div class="pill">Fraud Analytics</div>
            <div class="pill">Built-in 2024 Dataset</div>
            <div class="pill">Model Toggle</div>
            <h1>UPI Shield AI Dashboard</h1>
            <p>Review predictions, fraud risk insights, and model behavior on the hardcoded 2024 UPI dataset inside this project.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(df, dataset_label):
    total_transactions = len(df)
    flagged_count = int(df["predicted_is_fraud"].sum())
    flagged_rate = (flagged_count / total_transactions * 100) if total_transactions else 0
    avg_risk = int(df["fraud_risk_score"].mean()) if total_transactions else 0
    high_risk_count = int((df["fraud_risk_score"] >= 70).sum())

    st.subheader(f"Prediction Overview: {dataset_label}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions Scored", f"{total_transactions:,}")
    col2.metric("Predicted Fraud", f"{flagged_count:,}", f"{flagged_rate:.2f}%")
    col3.metric("Average Risk Score", avg_risk)
    col4.metric("High Risk (70+)", f"{high_risk_count:,}")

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


def render_dataset_summary(dataset_info, model_choice, dataset_label):
    st.subheader("Dataset Readiness")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset", dataset_label)
    col2.metric("Approx Rows", f"{dataset_info['approx_rows']:,}")
    col3.metric("Columns", dataset_info["column_count"])
    col4.metric("Estimated Time", f"{dataset_info['estimated_seconds_low']}-{dataset_info['estimated_seconds_high']} sec", model_choice)
    st.caption(f"File size: {dataset_info['file_size_mb']:.2f} MB")
    with st.expander("Detected Columns"):
        st.write(dataset_info["columns"])


def render_upload_notes(metadata):
    st.subheader("Normalization Notes")
    if metadata["renamed_columns"]:
        rename_lines = [f"`{source}` -> `{target}`" for source, target in metadata["renamed_columns"].items()]
        st.info("Mapped columns: " + ", ".join(rename_lines))
    if metadata["derived_columns"]:
        st.info("Derived columns: " + ", ".join(f"`{column}`" for column in metadata["derived_columns"]))
    if metadata["defaulted_columns"]:
        st.warning("Defaulted columns: " + ", ".join(f"`{column}`" for column in metadata["defaulted_columns"]))
    if metadata["notes"]:
        for note in metadata["notes"]:
            st.caption(note)


def render_processing_summary(metadata):
    summary = metadata.get("processing_summary")
    if not summary:
        return

    st.subheader("Processing Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows Processed", f"{summary['rows_processed']:,}")
    col2.metric("Model Used", summary["model_used"])
    col3.metric("Total Time", f"{summary['total_seconds']:.2f} sec")
    col4.metric("Columns Produced", summary["columns_processed"])

    timing_df = pd.DataFrame(
        {
            "Stage": ["Data preparation", "Feature engineering", "Model preprocessing", "Prediction"],
            "Seconds": [
                summary["data_preparation_seconds"],
                summary["feature_engineering_seconds"],
                summary["preprocessing_seconds"],
                summary["prediction_seconds"],
            ],
        }
    )
    st.plotly_chart(
        px.bar(
            timing_df,
            x="Seconds",
            y="Stage",
            orientation="h",
            title="Stage-wise Processing Time",
            color="Seconds",
            color_continuous_scale="Blues",
        ),
        use_container_width=True,
    )


def render_label_comparison(df):
    if "actual_is_fraud" not in df.columns:
        return

    st.subheader("Actual vs Predicted Fraud")
    actual_count = int(df["actual_is_fraud"].sum())
    predicted_count = int(df["predicted_is_fraud"].sum())
    agreement = float((df["actual_is_fraud"] == df["predicted_is_fraud"]).mean() * 100)
    col1, col2, col3 = st.columns(3)
    col1.metric("Actual Fraud Cases", f"{actual_count:,}")
    col2.metric("Predicted Fraud Cases", f"{predicted_count:,}")
    col3.metric("Agreement", f"{agreement:.2f}%")

    comparison = pd.DataFrame(
        {
            "Actual": df["actual_is_fraud"].map({0: "Legit", 1: "Fraud"}),
            "Predicted": df["predicted_is_fraud"].map({0: "Legit", 1: "Fraud"}),
        }
    )
    confusion = comparison.value_counts().reset_index(name="Count")
    st.plotly_chart(
        px.density_heatmap(
            confusion,
            x="Actual",
            y="Predicted",
            z="Count",
            text_auto=True,
            color_continuous_scale="Tealgrn",
            title="Actual vs Predicted Heatmap",
        ),
        use_container_width=True,
    )


def render_charts(df):
    top_left, top_right = st.columns(2)
    with top_left:
        st.plotly_chart(
            px.histogram(
                df,
                x="fraud_risk_score",
                nbins=30,
                color="predicted_is_fraud",
                title="Fraud Risk Score Distribution",
                color_discrete_sequence=["#38bdf8", "#f97316"],
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            px.histogram(
                df,
                x="transaction_hour",
                nbins=24,
                color="predicted_is_fraud",
                title="Transaction Hour Distribution",
                color_discrete_sequence=["#0ea5e9", "#ef4444"],
            ),
            use_container_width=True,
        )
    with top_right:
        st.plotly_chart(
            px.histogram(
                df,
                x="transaction_type",
                color="predicted_is_fraud",
                barmode="group",
                title="Predicted Fraud by Transaction Type",
                color_discrete_sequence=["#22c55e", "#ef4444"],
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            px.histogram(
                df,
                x="device_type",
                color="predicted_is_fraud",
                barmode="group",
                title="Predicted Fraud by Device Type",
                color_discrete_sequence=["#8b5cf6", "#f97316"],
            ),
            use_container_width=True,
        )

    bottom_left, bottom_right = st.columns(2)
    with bottom_left:
        location_counts = (
            df.groupby("location", as_index=False)["predicted_is_fraud"]
            .sum()
            .sort_values("predicted_is_fraud", ascending=False)
            .head(15)
        )
        st.plotly_chart(
            px.bar(
                location_counts,
                x="predicted_is_fraud",
                y="location",
                orientation="h",
                title="Top States by Predicted Fraud Count",
                color="predicted_is_fraud",
                color_continuous_scale="OrRd",
            ),
            use_container_width=True,
        )
    with bottom_right:
        merchant_counts = (
            df.groupby("merchant_name", as_index=False)["predicted_is_fraud"]
            .sum()
            .sort_values("predicted_is_fraud", ascending=False)
            .head(12)
        )
        st.plotly_chart(
            px.bar(
                merchant_counts,
                x="merchant_name",
                y="predicted_is_fraud",
                title="Merchant Categories with Highest Predicted Fraud",
                color="predicted_is_fraud",
                color_continuous_scale="Sunset",
            ),
            use_container_width=True,
        )

    if "actual_is_fraud" in df.columns:
        trend_df = (
            df.assign(month=df["transaction_time"].dt.to_period("M").astype(str))
            .groupby("month", as_index=False)[["actual_is_fraud", "predicted_is_fraud"]]
            .sum()
        )
        trend_long = trend_df.melt(id_vars="month", value_vars=["actual_is_fraud", "predicted_is_fraud"], var_name="series", value_name="count")
        st.plotly_chart(
            px.line(
                trend_long,
                x="month",
                y="count",
                color="series",
                markers=True,
                title="Actual vs Predicted Fraud Trend by Month",
                color_discrete_sequence=["#38bdf8", "#f97316"],
            ),
            use_container_width=True,
        )


def render_top_risks(df):
    st.subheader("Highest Risk Transactions")
    display_columns = [
        "transaction_id",
        "amount",
        "merchant_name",
        "transaction_time",
        "location",
        "device_type",
        "transaction_type",
        "fraud_risk_score",
        "predicted_probability",
        "predicted_is_fraud",
        "actual_is_fraud",
    ]
    available_columns = [column for column in display_columns if column in df.columns]
    preview = (
        df.sort_values(["fraud_risk_score", "predicted_probability"], ascending=[False, False])
        .head(30)[available_columns]
        .copy()
    )
    if "predicted_probability" in preview.columns:
        preview["predicted_probability"] = preview["predicted_probability"].map(lambda value: f"{value:.2%}")
    st.dataframe(preview, use_container_width=True, height=420)


def render_predictions(dataset_label, csv_bytes, model_choice, button_key):
    try:
        dataset_info = estimate_prediction_time(csv_bytes, model_choice)
    except ValueError as exc:
        st.error(str(exc))
        return

    render_dataset_summary(dataset_info, model_choice, dataset_label)

    if not st.button(f"Run Predictions for {dataset_label}", type="primary", key=button_key):
        st.info("The dataset is ready. Click the button above to generate predictions, graphs, and downloadable output.")
        return

    with st.spinner(f"Scoring {dataset_label} with {model_choice}..."):
        df_predictions, metadata = score_dataset_cached(csv_bytes, model_choice)

    st.success(f"Prediction complete for {dataset_label} using {model_choice}.")
    render_upload_notes(metadata)
    render_processing_summary(metadata)
    render_overview(df_predictions, dataset_label)
    render_label_comparison(df_predictions)
    render_charts(df_predictions)
    render_top_risks(df_predictions)

    csv = df_predictions.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {dataset_label} predictions",
        data=csv,
        file_name=f"{dataset_label.lower().replace(' ', '_')}_{model_choice.lower().replace(' ', '_')}_predictions.csv",
        mime="text/csv",
    )


def render_builtin_dataset():
    st.subheader("Built-in Dataset")
    st.write(f"The app is preloaded with your dataset: `{BUILTIN_DATASET_PATH.name}`")
    model_choice = selected_model_name("builtin")
    render_predictions("Built-in 2024 Dataset", load_builtin_dataset_bytes(), model_choice, "predict_builtin")


def main():
    render_header()
    render_builtin_dataset()

    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "This dashboard ships with your 2024 UPI dataset inside the project and supports model switching between Logistic Regression and SVM."
    )


if __name__ == "__main__":
    main()
