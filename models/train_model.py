
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from xgboost import XGBClassifier


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT_DIR / "dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "typesense_xgb_model.pkl"
ENCODER_PATH = ROOT_DIR / "models" / "label_encoder.pkl"

FEATURE_IMPORTANCE_CSV = ROOT_DIR / "feature_importance.csv"
FEATURE_IMPORTANCE_PNG = ROOT_DIR / "feature_importance.png"

RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "WPM",
    "avg_hold",
    "avg_flight",
    "backspace_rate",
    "pause_rate",
    "hold_var",
    "flight_var",
    "wpm_var",
    "burst_speed",
    "pause_density",
    "error_density",
]


def print_section(title: str) -> None:
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)


# --------------------------------------------------
# Dataset loading and validation
# --------------------------------------------------

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)

    required_columns = FEATURE_COLUMNS + ["label"]
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing dataset columns: {sorted(missing_columns)}")

    df = df.dropna(subset=["label"]).copy()

    labels = df["label"].astype(str).str.strip().str.lower()

    if (labels == "").any():
        raise ValueError("Dataset contains empty labels.")

    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    missing_before = int(X.isna().sum().sum())

    X = X.fillna(X.median()).fillna(0)

    class_counts = labels.value_counts()

    if len(class_counts) < 2:
        raise ValueError("At least two label classes are required.")

    if class_counts.min() < 2:
        raise SystemExit(
            "Each label class needs at least 2 rows for stratified splitting. "
            f"Current counts: {class_counts.to_dict()}"
        )

    print_section("Dataset")
    print(f"Rows used: {len(X)}")
    print(f"Feature columns: {len(FEATURE_COLUMNS)}")
    print(f"Missing/invalid feature values imputed: {missing_before}")
    print("Class counts:")
    print(class_counts.to_string())

    return X, labels


# --------------------------------------------------
# Model creation and hyperparameter tuning
# --------------------------------------------------

def make_xgb_classifier(num_classes: int) -> XGBClassifier:
    objective = "multi:softprob" if num_classes > 2 else "binary:logistic"

    return XGBClassifier(
        objective=objective,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist",
    )


def tune_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    num_classes: int,
) -> GridSearchCV:

    smallest_class = int(pd.Series(y_train).value_counts().min())

    cv_folds = max(2, min(3, smallest_class))

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [2, 3],
        "learning_rate": [0.03, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    search = GridSearchCV(
        estimator=make_xgb_classifier(num_classes),
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        refit=True,
        verbose=0,
    )

    search.fit(X_train, y_train)

    return search


# --------------------------------------------------
# Feature importance
# --------------------------------------------------

def save_feature_importance(model: XGBClassifier) -> None:

    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(FEATURE_IMPORTANCE_CSV, index=False)

    plt.figure(figsize=(10, 6))

    bars = plt.barh(
        importance["feature"],
        importance["importance"],
        color="#14B8A6",
        edgecolor="#1E3A8A",
        linewidth=0.8,
    )

    plt.gca().invert_yaxis()

    plt.title(
        "TypeSense-AI XGBoost Feature Importance",
        color="#1E3A8A",
        pad=14,
    )

    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    plt.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
    plt.tight_layout()

    plt.savefig(FEATURE_IMPORTANCE_PNG, dpi=180)
    plt.close()


# --------------------------------------------------
# Main training pipeline
# --------------------------------------------------

def main() -> None:

    X, labels = load_dataset()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    class_names = list(label_encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print_section("Training")
    print("Running GridSearchCV with stratified folds...")

    search = tune_model(
        X_train,
        y_train,
        num_classes=len(class_names),
    )

    best_model = search.best_estimator_

    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    full_cv_folds = min(
        5,
        int(pd.Series(y).value_counts().min()),
    )

    full_cv = StratifiedKFold(
        n_splits=full_cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    cv_scores = cross_val_score(
        best_model,
        X,
        y,
        scoring="accuracy",
        cv=full_cv,
        n_jobs=1,
    )

    print_section("Results")

    print("Best parameters:")

    for key, value in search.best_params_.items():
        print(f"  {key}: {value}")

    print(f"\nBest GridSearchCV accuracy: {search.best_score_:.4f}")
    print(f"Holdout accuracy: {accuracy:.4f}")

    print(
        f"Cross-validation accuracy: "
        f"{cv_scores.mean():.4f} +/- {cv_scores.std():.4f}"
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0,
        )
    )

    print("Confusion matrix:")

    matrix = pd.DataFrame(
        confusion_matrix(
            y_test,
            y_pred,
            labels=np.arange(len(class_names)),
        ),
        index=[f"actual_{name}" for name in class_names],
        columns=[f"pred_{name}" for name in class_names],
    )

    print(matrix.to_string())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)

    save_feature_importance(best_model)

    print_section("Saved Artifacts")

    print(f"Model: {MODEL_PATH}")
    print(f"Label encoder: {ENCODER_PATH}")
    print(f"Feature importance CSV: {FEATURE_IMPORTANCE_CSV}")
    print(f"Feature importance PNG: {FEATURE_IMPORTANCE_PNG}")


if __name__ == "__main__":
    main()
