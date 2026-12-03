"""Training script for Students Performance & GradeClass prediction model."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Student_performance_data _.csv"
MODEL_PATH = BASE_DIR / "model_nilai.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

FEATURES = [
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "ParentalEducation",
    "Extracurricular",
]
TARGET = "GradeClass"
GRADE_LABELS = ["A (0)", "B (1)", "C (2)", "D (3)", "F (4)"]


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load dataset, drop StudentID & GPA to prevent leakage, and return X, y."""
    df = pd.read_csv(path)
    # Explicitly drop StudentID and GPA as specified
    df_clean = df.drop(columns=["StudentID", "GPA"], errors="ignore")
    X = df_clean[FEATURES].copy()
    y = df_clean[TARGET].astype(int).copy()
    return X, y


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, object, list[dict]]:
    """Train and compare candidate classifiers, returning the best model."""
    candidates = {
        "RandomForestClassifier (tuned)": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=42,
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    best_name = ""
    best_model = None
    best_score = -1.0

    for name, model in candidates.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)

        results.append(
            {
                "name": name,
                "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
                "cv_accuracy_std": round(float(cv_scores.std()), 4),
                "test_accuracy": round(float(test_acc), 4),
            }
        )

        # Select best model by CV mean accuracy (tie-breaker: test accuracy)
        score = float(cv_scores.mean())
        if score > best_score:
            best_score = score
            best_name = name
            best_model = model

    return best_name, best_model, results


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {DATA_PATH}")

    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    best_name, best_model, comparison = evaluate_models(X_train, X_test, y_train, y_test)
    y_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=GRADE_LABELS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    feature_importances = {}
    if hasattr(best_model, "feature_importances_"):
        feature_importances = {
            feat: round(float(imp), 4)
            for feat, imp in zip(FEATURES, best_model.feature_importances_)
        }

    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "best_model": best_name,
        "test_accuracy": round(float(test_acc), 4),
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURES,
        "model_comparison": comparison,
        "feature_importances": feature_importances,
        "classification_report": report,
        "confusion_matrix": cm,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Best model      : {best_name}")
    print(f"Test accuracy   : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Saved model to  : {MODEL_PATH}")
    print(f"Saved metadata  : {METADATA_PATH}")
    print("\nModel Comparison:")
    for item in comparison:
        print(
            f"  - {item['name']}: CV={item['cv_accuracy_mean']:.4f} "
            f"(+/- {item['cv_accuracy_std']:.4f}), Test={item['test_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
