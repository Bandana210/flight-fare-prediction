import json
import logging
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.preprocessing import RAW_FEATURE_COLS, TARGET_COL, build_preprocessor

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/pipeline.log"), logging.StreamHandler()],
)


def tune_xgboost(
    train_df: pd.DataFrame,
    n_iter: int = 12,
    n_splits: int = 3,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """Tune XGBoost hyperparameters via stratified randomized search."""
    X_train = train_df[RAW_FEATURE_COLS].reset_index(drop=True)
    y_train = train_df[TARGET_COL].to_numpy()
    stratify_key = (train_df["airline"] + "_" + train_df["class"]).to_numpy()

    base_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                XGBRegressor(
                    tree_method="hist",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Bounded depth and estimators keep accuracy high while keeping artifact size small for Render
    param_distributions = {
        "model__n_estimators": [350, 500, 650],
        "model__learning_rate": [0.05, 0.08, 0.12],
        "model__max_depth": [7, 8, 9, 10],
        "model__min_child_weight": [1, 5, 10],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__reg_alpha": [0.0, 0.5, 2.0],
        "model__reg_lambda": [1.0, 3.0, 5.0],
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = list(skf.split(X_train, stratify_key))

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv_splits,
        random_state=random_state,
        n_jobs=1,  # XGBoost already uses all CPU threads internally
        verbose=2,
        refit=True,
    )

    logging.info(f"Starting RandomizedSearchCV ({n_iter} candidates x {n_splits} folds)...")
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    logging.info(f"Tuning completed in {elapsed:.1f}s | Best CV RMSE: {-search.best_score_:.2f}")
    logging.info(f"Best parameters: {search.best_params_}")
    return search


def evaluate_on_holdout(model: Pipeline, test_df: pd.DataFrame) -> dict:
    """Evaluate final tuned pipeline once on untouched holdout test data."""
    X_test = test_df[RAW_FEATURE_COLS]
    y_test = test_df[TARGET_COL].to_numpy()
    is_economy = (test_df["class"] == "Economy").to_numpy()

    preds = np.clip(model.predict(X_test), a_min=0, a_max=None)

    metrics = {
        "test_r2": round(float(r2_score(y_test, preds)), 5),
        "test_rmse": round(float(root_mean_squared_error(y_test, preds)), 2),
        "test_mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "test_economy_mae": round(float(mean_absolute_error(y_test[is_economy], preds[is_economy])), 2),
        "test_business_mae": round(float(mean_absolute_error(y_test[~is_economy], preds[~is_economy])), 2),
        "test_rows": int(len(test_df)),
    }
    return metrics


def main() -> None:
    train_df = pd.read_parquet("data/processed/train.parquet")
    test_df = pd.read_parquet("data/processed/test.parquet")

    search = tune_xgboost(train_df, n_iter=12, n_splits=3)
    best_pipeline = search.best_estimator_

    metrics = evaluate_on_holdout(best_pipeline, test_df)
    metrics["best_cv_rmse"] = round(float(-search.best_score_), 2)
    metrics["best_params"] = search.best_params_

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    model_path = artifacts_dir / "flight_fare_pipeline.joblib"
    joblib.dump(best_pipeline, model_path, compress=3)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    metrics["artifact_size_mb"] = round(size_mb, 2)

    metrics_path = artifacts_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n--- Final Holdout Test Evaluation ---")
    for k, v in metrics.items():
        if k != "best_params":
            print(f"{k}: {v}")
    logging.info(f"Saved compressed pipeline to {model_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()  