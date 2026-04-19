import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE

from src.feature_engineering import add_risk_score, add_time_and_risk_features
from src.preprocessing import build_preprocessing_pipeline, load_dataset, split_features_target, NUMERIC_FEATURES, CATEGORICAL_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DATA_PATH = PROJECT_ROOT / "data" / "upi_transactions.csv"


def train_models(csv_path: str = None):
    if csv_path is None:
        csv_path = DATA_PATH
    df = load_dataset(str(csv_path))
    df = add_time_and_risk_features(df)
    df = add_risk_score(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessing_pipeline()
    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)

    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_prep, y_train)

    lr = LogisticRegression(class_weight="balanced", max_iter=800, random_state=42)
    svm = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)

    lr.fit(X_train_balanced, y_train_balanced)
    svm.fit(X_train_balanced, y_train_balanced)

    models = {"Logistic Regression": lr, "SVM": svm}
    metrics = []
    for name, model in models.items():
        y_pred = model.predict(X_test_prep)
        y_proba = model.predict_proba(X_test_prep)[:, 1]
        metrics.append({
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba),
        })

    report_df = pd.DataFrame(metrics)
    report_df.to_csv(MODEL_DIR / "model_metrics.csv", index=False)
    print("\nModel comparison metrics:\n", report_df)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")
    joblib.dump(lr, MODEL_DIR / "logistic_regression_model.joblib")
    joblib.dump(svm, MODEL_DIR / "svm_model.joblib")

    feature_names = []
    numeric_names = NUMERIC_FEATURES
    cat_names = preprocessor.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    feature_names.extend(numeric_names)
    feature_names.extend(cat_names)

    coeffs = lr.coef_[0]
    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coeffs})
    coef_df = coef_df.reindex(coef_df.coefficient.abs().sort_values(ascending=False).index)
    coef_df.to_csv(MODEL_DIR / "feature_coefficients.csv", index=False)
    print("Saved trained models and feature coefficients.")

    return report_df


if __name__ == "__main__":
    train_models()
