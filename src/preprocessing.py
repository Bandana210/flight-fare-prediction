import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/pipeline.log"), logging.StreamHandler()],
)

RAW_FEATURE_COLS = [
    "airline", "source_city", "departure_time", "stops",
    "arrival_time", "destination_city", "class", "duration", "days_left",
]
TARGET_COL = "price"


class FlightFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add directional route and lead-time regime features inside the sklearn pipeline."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["route"] = df["source_city"] + "_" + df["destination_city"]
        df["booking_window"] = np.select(
            [df["days_left"] <= 4, df["days_left"] <= 16],
            ["last_minute", "mid_term"],
            default="early_bird",
        )
        return df


def build_preprocessor() -> Pipeline:
    """Create full feature engineering + encoding pipeline."""
    ordinal_cols = ["stops", "class"]
    ordinal_categories = [
        ["zero", "one", "two_or_more"],
        ["Economy", "Business"],
    ]

    nominal_cols = [
        "airline", "source_city", "destination_city",
        "route", "departure_time", "arrival_time", "booking_window",
    ]
    numeric_cols = ["duration", "days_left"]

    encoder = ColumnTransformer(
        transformers=[
            (
                "ord",
                OrdinalEncoder(categories=ordinal_categories, dtype=np.float32),
                ordinal_cols,
            ),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                nominal_cols,
            ),
            ("num", StandardScaler(), numeric_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", FlightFeatureEngineer()),
            ("encoder", encoder),
        ]
    )


def create_train_test_splits(
    clean_path: Path = Path("data/processed/cleaned_flights.parquet"),
    output_dir: Path = Path("data/processed"),
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratify split on airline + class so rare carrier-cabin segments stay balanced."""
    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {clean_path}")

    df = pd.read_parquet(clean_path)
    stratify_key = df["airline"] + "_" + df["class"]

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_key,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.parquet"
    test_path = output_dir / "test.parquet"

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    logging.info(f"Saved train split: {train_path} ({train_df.shape})")
    logging.info(f"Saved test split:  {test_path} ({test_df.shape})")
    return train_df, test_df


def main() -> None:
    train_df, _ = create_train_test_splits()

    X_train = train_df[RAW_FEATURE_COLS]
    y_train = train_df[TARGET_COL]

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X_train, y_train)
    feature_names = preprocessor.named_steps["encoder"].get_feature_names_out()

    logging.info(f"Transformed training matrix shape: {X_transformed.shape} (dtype={X_transformed.dtype})")
    logging.info(f"Total engineered + encoded features: {len(feature_names)}")


if __name__ == "__main__":
    main()