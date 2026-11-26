from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.preprocessing import RAW_FEATURE_COLS

VALID_AIRLINES = ["AirAsia", "Air_India", "GO_FIRST", "Indigo", "SpiceJet", "Vistara"]
BUSINESS_AIRLINES = {"Air_India", "Vistara"}
VALID_CITIES = ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
VALID_TIME_SLOTS = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
VALID_STOPS = ["zero", "one", "two_or_more"]
VALID_CLASSES = ["Economy", "Business"]


class FarePredictor:
    """Loads the trained fare pipeline and validates inputs before inference."""

    def __init__(self, model_path: str | Path = "artifacts/flight_fare_pipeline.joblib") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained pipeline not found at {self.model_path}")
        self.pipeline = joblib.load(self.model_path)

    @staticmethod
    def validate_records(records: pd.DataFrame) -> None:
        missing = set(RAW_FEATURE_COLS) - set(records.columns)
        if missing:
            raise ValueError(f"Missing required input fields: {sorted(missing)}")

        if (records["source_city"] == records["destination_city"]).any():
            raise ValueError("Source city and destination city must be different.")

        if (records["duration"] <= 0).any() or (records["days_left"] < 1).any():
            raise ValueError("Duration must be > 0 and days_left must be >= 1.")

        invalid_biz = (records["class"] == "Business") & (~records["airline"].isin(BUSINESS_AIRLINES))
        if invalid_biz.any():
            bad_carriers = sorted(records.loc[invalid_biz, "airline"].unique().tolist())
            raise ValueError(f"Business class is unavailable for: {bad_carriers}")

    def predict_batch(self, records: pd.DataFrame) -> np.ndarray:
        self.validate_records(records)
        ordered = records[RAW_FEATURE_COLS].copy()
        ordered["duration"] = ordered["duration"].astype(np.float32)
        ordered["days_left"] = ordered["days_left"].astype(np.int16)

        preds = self.pipeline.predict(ordered)
        return np.round(np.clip(preds, a_min=0.0, a_max=None), 2)

    def predict_one(self, payload: dict[str, Any]) -> float:
        df = pd.DataFrame([payload])
        return float(self.predict_batch(df)[0])