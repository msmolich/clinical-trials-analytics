"""Leakage-guarded ML training, benchmarking, and inference for trial termination risk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.analytics import run_query

PRE_LAUNCH_FEATURES: List[str] = [
    "therapeutic_area",
    "phase",
    "study_type",
    "sponsor_class",
    "enrollment_count",
    "start_year",
    "num_sites",
    "has_nc_site",
    "num_interventions",
    "num_conditions",
]

CATEGORICAL_FEATURES: List[str] = [
    "therapeutic_area",
    "phase",
    "study_type",
    "sponsor_class",
]

NUMERIC_FEATURES: List[str] = [
    "enrollment_count",
    "start_year",
    "num_sites",
    "has_nc_site",
    "num_interventions",
    "num_conditions",
]

LEAKAGE_COLUMNS = frozenset(
    {"completion_date", "has_results", "overall_status", "why_stopped"}
)


def assert_no_leakage(columns: Iterable[str]) -> None:
    """Raise ValueError if any post-launch / target-leaking column is present."""
    leaked = sorted(
        {str(col) for col in columns if str(col).strip().lower() in LEAKAGE_COLUMNS}
    )
    if leaked:
        raise ValueError(
            f"Target leakage detected: forbidden post-launch columns present: {leaked}"
        )


def build_inference_record(
    therapeutic_area: str = "Oncology",
    phase: str = "PHASE2",
    study_type: str = "INTERVENTIONAL",
    sponsor_class: str = "INDUSTRY",
    enrollment_count: Optional[int] = 120,
    start_year: Optional[int] = 2024,
    num_sites: int = 5,
    has_nc_site: int | bool = 0,
    num_interventions: int = 2,
    num_conditions: int = 1,
) -> Dict[str, Any]:
    """Build a single pre-launch protocol feature dict for risk inference."""
    record: Dict[str, Any] = {
        "therapeutic_area": str(therapeutic_area),
        "phase": str(phase),
        "study_type": str(study_type),
        "sponsor_class": str(sponsor_class),
        "enrollment_count": None if enrollment_count is None else int(enrollment_count),
        "start_year": None if start_year is None else int(start_year),
        "num_sites": max(0, int(num_sites)),
        "has_nc_site": (
            1
            if (
                (
                    isinstance(has_nc_site, str)
                    and has_nc_site.strip().lower() in {"1", "true", "yes"}
                )
                or (not isinstance(has_nc_site, str) and bool(has_nc_site))
            )
            else 0
        ),
        "num_interventions": max(0, int(num_interventions)),
        "num_conditions": max(0, int(num_conditions)),
    }
    assert_no_leakage(record.keys())
    return record


def _build_preprocessor():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
            ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ]
    )


def train_and_benchmark(
    db_path: Path,
    artifacts_dir: Path,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train and benchmark 3 classifiers on pre-launch features and save the best model."""
    import joblib
    import pandas as pd
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.pipeline import Pipeline

    rows = run_query(Path(db_path), "ml_training_dataset")
    if not rows:
        raise ValueError("ml_training_dataset returned 0 rows; cannot train model.")

    df = pd.DataFrame(rows)
    assert_no_leakage(df.columns)

    missing_features = [c for c in PRE_LAUNCH_FEATURES if c not in df.columns]
    if missing_features or "target" not in df.columns:
        raise ValueError(
            f"ml_training_dataset missing required columns: {missing_features}"
        )

    X = df[PRE_LAUNCH_FEATURES].copy()
    y = df["target"].astype(int)

    if y.nunique() < 2:
        raise ValueError("Training dataset must contain both 0 and 1 target classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    min_class_count = int(y_train.value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError("Insufficient samples per class in training split for CV.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    candidates = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=random_state
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=random_state
        ),
    }

    benchmarks: List[Dict[str, Any]] = []
    best_name: Optional[str] = None
    best_score = (-1.0, -1.0)
    best_estimator = None

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc"
        )
        pipeline.fit(X_train, y_train)

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        precision = float(precision_score(y_test, y_pred, zero_division=0))
        recall = float(recall_score(y_test, y_pred, zero_division=0))
        accuracy = float(accuracy_score(y_test, y_pred))
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        entry = {
            "model": name,
            "cv_roc_auc_mean": round(cv_mean, 4),
            "cv_roc_auc_std": round(cv_std, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "f1": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "accuracy": round(accuracy, 4),
        }
        benchmarks.append(entry)

        rank_key = (roc_auc, cv_mean)
        if rank_key > best_score:
            best_score = rank_key
            best_name = name
            best_estimator = estimator

    # Refit winning pipeline architecture on all resolved trials for deployment
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            ("classifier", clone(best_estimator)),
        ]
    )
    final_pipeline.fit(X, y)

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "termination_risk_model.joblib"
    metrics_path = out_dir / "model_metrics.json"

    joblib.dump(final_pipeline, model_path)

    metrics_payload: Dict[str, Any] = {
        "best_model": best_name,
        "features": PRE_LAUNCH_FEATURES,
        "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS),
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_rate": round(float(y.mean()), 4),
            "cv_folds": n_splits,
        },
        "models": benchmarks,
        "model_path": str(model_path),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def predict_termination_risk(model_path: Path, record: Dict[str, Any]) -> float:
    """Predict probability of trial termination/withdrawal from pre-launch features."""
    import joblib
    import pandas as pd

    assert_no_leakage(record.keys())
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Trained model artifact not found: {path}")

    row = {col: record.get(col) for col in PRE_LAUNCH_FEATURES}
    df = pd.DataFrame([row])
    pipeline = joblib.load(path)
    prob = float(pipeline.predict_proba(df)[0, 1])
    return max(0.0, min(1.0, prob))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark clinical trial termination risk models."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/clinical_trials.db"),
        help="Path to SQLite clinical trials database.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts"),
        help="Output directory for model and metrics artifacts.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for CV and model reproducibility.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = train_and_benchmark(
        db_path=args.db,
        artifacts_dir=args.out,
        random_state=args.random_state,
    )
    print(json.dumps(result, indent=2))
