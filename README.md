# UPI Shield AI – Smart Fraud Detection System for UPI Transactions

## Project Overview
UPI Shield AI is a FinTech-ready fraud detection system designed to identify suspicious UPI transactions using machine learning and pattern analytics. The platform includes synthetic data generation, feature engineering, a training pipeline for Logistic Regression and SVM models, and a modern Streamlit dashboard.

## Problem Statement
UPI fraud is increasingly common. This project predicts transaction-level fraud using transaction metadata, behavioral signals, OTP patterns, and location anomalies. The system also produces a risk score and supports manual entry plus batch CSV predictions.

## Architecture Diagram (Text)

1. User input or CSV upload
2. Data preprocessing + feature engineering
3. Model training and evaluation
4. Model saving
5. Prediction API
6. Streamlit UI dashboard

## Dataset Explanation
The synthetic dataset includes 10,000 rows and the following fields:
- `transaction_id`
- `user_id`
- `amount`
- `merchant_name`
- `transaction_time`
- `location`
- `device_type`
- `transaction_type`
- `is_international`
- `previous_transaction_count`
- `avg_transaction_amount`
- `otp_attempts`
- `failed_otp_attempts`
- `time_since_last_txn`
- `is_fraud`

Realistic fraud patterns are injected using:
- high-value transactions
- rapid repeated transactions
- high OTP failure rate
- unusual city locations
- night-time activity
- international flags

## ML Models Used
- Logistic Regression
- SVM (as a second classifier)

Evaluation uses:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Project Structure

```
upi-shield-ai/
│── data/
│   ├── generate_data.py
│   ├── upi_transactions.csv
│── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── predict.py
│── models/
│   ├── feature_coefficients.csv
│   ├── logistic_regression_model.joblib
│   ├── model_metrics.csv
│   ├── preprocessor.joblib
│   ├── svm_model.joblib
│── app/
│   ├── app.py
│── requirements.txt
│── README.md
```

## Setup Instructions

1. Create a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate the synthetic dataset:

```bash
python data/generate_data.py
```

4. Train models:

```bash
python src/train.py
```

5. Run the Streamlit dashboard:

```bash
streamlit run app/app.py
```

## How to Use the App

- Dashboard homepage shows totals, fraud rates, risk charts, and OTP patterns.
- Use the manual form to simulate a transaction and receive instant fraud prediction.
- Upload a CSV file to score transactions in bulk and download predictions.
- Monitor model comparison metrics and risk distribution.

## Screenshot Placeholders

- Dashboard overview
- Manual fraud prediction form
- Bulk prediction table
- Risk gauge chart
- Model comparison plot

## Future Improvements

- Add real UPI behavioral data and user history tracking
- Implement explainable AI (SHAP / LIME)
- Deploy with FastAPI backend and React frontend
- Add user authentication and alert notifications

## Deployment

### Streamlit Cloud
1. Push the repository to GitHub.
2. Create a new Streamlit app from the GitHub repo.
3. Set the main file to `app/app.py`.
4. Add `requirements.txt`.

### Render / Railway
1. Push the repo to GitHub.
2. Add a Python service.
3. Set start command `streamlit run app/app.py --server.port $PORT`.
4. Add environment variables if needed.
