# UPI Shield AI

UPI Shield AI is a Streamlit-based fraud analytics dashboard for UPI transaction monitoring.  
The final version of this project is built around a hardcoded 2024 dataset inside the repository and lets you switch between two trained models:

- `Logistic Regression`
- `SVM`

The dashboard predicts suspicious transactions, calculates a fraud risk score, compares predictions with the dataset's fraud label, and visualizes the results through charts and tables.

## Final Project Overview

This project is no longer a generic upload-first tool and no longer depends on manual transaction entry.

The final app now opens directly on the built-in dataset:

- `data/upi_transactions_2024.csv`

When the app starts, it:

1. Loads the built-in 2024 UPI dataset
2. Normalizes the dataset schema to the model input format
3. Generates engineered fraud-risk features
4. Runs prediction using either Logistic Regression or SVM
5. Displays:
   - overall fraud prediction metrics
   - risk score analytics
   - actual vs predicted comparison
   - visual fraud trends
   - top risky transactions
   - downloadable prediction results

## Dataset Used

The main dataset used in the final project is:

- [data/upi_transactions_2024.csv](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/data/upi_transactions_2024.csv>)

### Dataset size

- Approx rows: `250,000`
- Main label column: `fraud_flag`

### Original columns in the dataset

- `transaction id`
- `timestamp`
- `transaction type`
- `merchant_category`
- `amount (INR)`
- `transaction_status`
- `sender_age_group`
- `receiver_age_group`
- `sender_state`
- `sender_bank`
- `receiver_bank`
- `device_type`
- `network_type`
- `fraud_flag`
- `hour_of_day`
- `day_of_week`
- `is_weekend`

### How the dataset is used

This dataset does not originally match the exact model schema, so the project maps it internally:

- `transaction id` -> `transaction_id`
- `timestamp` -> `transaction_time`
- `transaction type` -> `transaction_type`
- `merchant_category` -> `merchant_name`
- `amount (INR)` -> `amount`
- `sender_state` -> `location`
- `fraud_flag` -> `actual_is_fraud`

Some features required by the models are not present in the dataset, so the system derives or defaults them:

- `user_id`
- `previous_transaction_count`
- `avg_transaction_amount`
- `otp_attempts`
- `failed_otp_attempts`
- `time_since_last_txn`
- `is_international`

These defaults and derived features allow the existing trained models to score the dataset consistently.

## Models Used

The project includes two trained models stored in:

- [models/logistic_regression_model.joblib](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/models/logistic_regression_model.joblib>)
- [models/svm_model.joblib](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/models/svm_model.joblib>)
- [models/preprocessor.joblib](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/models/preprocessor.joblib>)

### Logistic Regression

- much faster on large datasets
- best choice for interactive use
- good for quick dashboard refreshes

### SVM

- slower on large datasets
- still available through the UI toggle
- useful for comparing model behavior

## Actual results on the built-in dataset

The built-in 2024 dataset was scored successfully with both models.

### Logistic Regression

- Rows processed: `250,000`
- Predicted fraud transactions: `3,765`
- Average risk score: `4.08`
- Actual fraud rows in dataset: `480`
- Agreement with actual fraud label: `98.31%`
- Runtime: about `1.90 seconds`

### SVM

- Rows processed: `250,000`
- Predicted fraud transactions: `4,075`
- Average risk score: `4.08`
- Actual fraud rows in dataset: `480`
- Agreement with actual fraud label: `98.19%`
- Runtime: about `78.79 seconds`

## Features in the Final Dashboard

The final Streamlit app includes:

- built-in dataset loading from project storage
- toggle switch between Logistic Regression and SVM
- prediction overview metrics
- average fraud risk gauge
- fraud risk score distribution
- transaction hour distribution
- fraud by transaction type
- fraud by device type
- top states by predicted fraud count
- top merchant categories by predicted fraud count
- actual vs predicted fraud heatmap
- monthly actual vs predicted fraud trend
- top risky transactions table
- processing summary with timing breakdown
- CSV download of scored predictions

## Important Code Changes Made

### 1. Hardcoded dataset integration

Your dataset was copied into the project and wired into the app as the default source:

- [data/upi_transactions_2024.csv](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/data/upi_transactions_2024.csv>)

The app now starts directly on this dataset instead of waiting for a manual upload.

### 2. Better UI and dashboard design

[app/app.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/app/app.py>) was redesigned to provide:

- cleaner hero section
- more polished layout
- model toggle
- better chart coverage
- clearer dataset summary
- actual vs predicted comparison
- more useful risk reporting

### 3. Faster prediction pipeline

[src/feature_engineering.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/src/feature_engineering.py>) was optimized by replacing row-wise risk score calculation with vectorized NumPy logic.

[src/predict.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/src/predict.py>) was improved by:

- caching model loading
- adding dataset schema mapping for your CSV
- generating processing summaries
- reducing slow per-user derivation when no real user history exists

### 4. Removal of unnecessary flows

The main app flow was simplified by removing:

- manual transaction entry UI
- upload-first main workflow
- unused helper path for expected-column display in the UI
- extra app complexity that did not help the final built-in dataset use case

The final code is now centered on the built-in 2024 dataset dashboard.

## Project Structure

```text
upi-shield-ai/
|-- app/
|   |-- app.py
|-- data/
|   |-- upi_transactions_2024.csv
|   |-- upi_transactions.csv
|   |-- generate_data.py
|-- models/
|   |-- logistic_regression_model.joblib
|   |-- svm_model.joblib
|   |-- preprocessor.joblib
|   |-- model_metrics.csv
|   |-- feature_coefficients.csv
|-- src/
|   |-- feature_engineering.py
|   |-- predict.py
|   |-- preprocessing.py
|   |-- train.py
|-- .streamlit/
|   |-- config.toml
|-- run_app.bat
|-- run_app.ps1
|-- README.md
```

## How to Run

From the project root:

```powershell
.\run_app.bat
```

Alternative:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

The app opens at:

- `http://localhost:8501`

## Main Files and Their Roles

- [app/app.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/app/app.py>)
  Main Streamlit dashboard

- [src/predict.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/src/predict.py>)
  Dataset normalization, feature preparation, prediction logic, processing summaries

- [src/feature_engineering.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/src/feature_engineering.py>)
  Fraud risk feature creation and fraud risk score calculation

- [src/preprocessing.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/src/preprocessing.py>)
  Model preprocessing pipeline and feature definitions

- [src/train.py](</d:/ALL SUB LABS/2ND SEM/Machine Learning/upi-shield-ai/src/train.py>)
  Training script for the original models

## Notes

- `data/upi_transactions.csv` and `data/generate_data.py` are legacy training artifacts from the earlier version of the project.
- The final user-facing app uses `data/upi_transactions_2024.csv`.
- Logistic Regression is recommended for daily use because it is much faster on the hardcoded dataset.
- SVM is best used when you specifically want to compare model output despite the longer runtime.

## Final Summary

This final project is a fraud analytics dashboard for a built-in 2024 UPI dataset.  
It predicts suspicious transactions using Logistic Regression and SVM, compares those predictions with the dataset's fraud label, and presents the results through a polished Streamlit interface with charts, metrics, and downloadable output.
