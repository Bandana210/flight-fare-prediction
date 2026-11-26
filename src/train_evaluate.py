import logging
import time
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.preprocessing import RAW_FEATURE_COLS, TARGET_COL, build_preprocessor

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/pipeline.log"), logging.StreamHandler()],
)


def get_candidate_models(random_state: int = 42) -> dict:
    """Define baseline linear, single-tree, and gradient-boosted candidate models."""
    return {
        "Ridge_LogTarget": TransformedTargetRegressor(
            regressor=Ridge(alpha=1.0),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=14,
            min_samples_leaf=20,
            random_state=random_state,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=400,
            learning_rate=0.08,
            num_leaves=63,
            subsample_for_bin=50000,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.08,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def evaluate_models_cv(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run stratified 5-fold CV and compute overall + class-specific error metrics."""
    X = train_df[RAW_FEATURE_COLS].reset_index(drop=True)
    y = train_df[TARGET_COL].to_numpy()
    is_economy = (train_df["class"] == "Economy").to_numpy()
    stratify_key = (train_df["airline"] + "_" + train_df["class"]).to_numpy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    models = get_candidate_models(random_state=random_state)
    results = []

    for name, estimator in models.items():
        logging.info(f"Running {n_splits}-fold CV for {name}...")
        oof_preds = np.zeros(len(train_df), dtype=np.float64)
        start_time = time.perf_counter()

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, stratify_key), start=1):
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("model", clone(estimator)),
                ]
            )
            pipe.fit(X.iloc[train_idx], y[train_idx])
            oof_preds[val_idx] = np.clip(pipe.predict(X.iloc[val_idx]), a_min=0, a_max=None)

        elapsed = time.perf_counter() - start_time

        r2 = r2_score(y, oof_preds)
        rmse = root_mean_squared_error(y, oof_preds)
        mae = mean_absolute_error(y, oof_preds)
        eco_mae = mean_absolute_error(y[is_economy], oof_preds[is_economy])
        biz_mae = mean_absolute_error(y[~is_economy], oof_preds[~is_economy])

        results.append(
            {
                "model": name,
                "r2": round(r2, 5),
                "rmse": round(rmse, 2),
                "mae": round(mae, 2),
                "economy_mae": round(eco_mae, 2),
                "business_mae": round(biz_mae, 2),
                "cv_time_sec": round(elapsed, 1),
            }
        )
        logging.info(
            f"{name} | R2: {r2:.5f} | RMSE: {rmse:.2f} | MAE: {mae:.2f} | "
            f"Eco MAE: {eco_mae:.2f} | Biz MAE: {biz_mae:.2f} ({elapsed:.1f}s)"
        )

    return pd.DataFrame(results).sort_values(by="rmse", ascending=True)


def main() -> None:
    train_path = Path("data/processed/train.parquet")
    if not train_path.exists():
        raise FileNotFoundError(f"Train split not found: {train_path}")

    train_df = pd.read_parquet(train_path)
    results_df = evaluate_models_cv(train_df, n_splits=5)

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    results_path = artifacts_dir / "cv_results.csv"
    results_df.to_csv(results_path, index=False)

    print("\n--- 5-Fold Cross-Validation Summary ---")
    print(results_df.to_string(index=False))
    logging.info(f"Saved CV benchmark results to {results_path}")


if __name__ == "__main__":
    main()