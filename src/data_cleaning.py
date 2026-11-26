import logging
from pathlib import Path
import pandas as pd

Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/pipeline.log"), logging.StreamHandler()],
)

REQUIRED_COLS = [
    "airline", "flight", "source_city", "departure_time", "stops",
    "arrival_time", "destination_city", "class", "duration", "days_left", "price",
]

FEATURE_COLS = [
    "airline", "source_city", "departure_time", "stops",
    "arrival_time", "destination_city", "class", "duration", "days_left",
]


def load_raw_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing raw data file: {path}")

    df = pd.read_csv(path)
    logging.info(f"Loaded {path.name}: {df.shape}")

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def clean_flight_data(df: pd.DataFrame) -> pd.DataFrame:
    initial_len = len(df)

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    df = df.dropna().copy()
    df = df[
        (df["source_city"] != df["destination_city"])
        & (df["duration"] > 0)
        & (df["days_left"] >= 1)
        & (df["price"] > 0)
    ].copy()
    logging.info(f"Validated domain rules: {initial_len} -> {len(df)} rows")

    # Flight codes have 1,561 unique values and aren't known at inference time
    if "flight" in df.columns:
        df = df.drop(columns=["flight"])

    # Collapse identical itineraries with differing scraped prices using median fare
    pre_dedup = len(df)
    df = df.groupby(FEATURE_COLS, as_index=False, observed=True)["price"].median()
    df["price"] = df["price"].round(2)
    logging.info(f"Collapsed duplicate itineraries: {pre_dedup} -> {len(df)} rows")

    df["duration"] = df["duration"].astype("float32")
    df["days_left"] = df["days_left"].astype("int16")
    df["price"] = df["price"].astype("float32")

    return df


def main() -> None:
    raw_path = Path("data/raw/Indian Airlines.csv")
    out_path = Path("data/processed/cleaned_flights.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(raw_path)
    df = clean_flight_data(df)
    df.to_parquet(out_path, index=False)
    logging.info(f"Saved cleaned dataset to {out_path} ({df.shape})")


if __name__ == "__main__":
    main()