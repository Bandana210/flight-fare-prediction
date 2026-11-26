from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.preprocessing import RAW_FEATURE_COLS

VALID_AIRLINES = ["AirAsia", "Air_India", "GO_FIRST", "Indigo", "SpiceJet", "Vistara"]
BUSINESS_AIRLINES = {"Air_India", "Vistara"}
NO_MULTI_STOP_AIRLINES = {"SpiceJet"}
NO_LATE_NIGHT_AIRLINES = {"SpiceJet", "Vistara"}

VALID_CITIES = ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
VALID_TIME_SLOTS = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
VALID_STOPS = ["zero", "one", "two_or_more"]
VALID_CLASSES = ["Economy", "Business"]

# Realistic minimum non-stop block durations (hours) across all 15 undirected metro corridors
_UNDIRECTED_MIN_HOURS: dict[frozenset[str], float] = {
    frozenset({"Bangalore", "Chennai"}): 0.85,
    frozenset({"Bangalore", "Hyderabad"}): 1.00,
    frozenset({"Chennai", "Hyderabad"}): 1.15,
    frozenset({"Bangalore", "Mumbai"}): 1.50,
    frozenset({"Hyderabad", "Mumbai"}): 1.25,
    frozenset({"Chennai", "Mumbai"}): 1.75,
    frozenset({"Delhi", "Mumbai"}): 2.00,
    frozenset({"Delhi", "Hyderabad"}): 2.00,
    frozenset({"Delhi", "Kolkata"}): 2.00,
    frozenset({"Kolkata", "Hyderabad"}): 2.00,
    frozenset({"Kolkata", "Chennai"}): 2.25,
    frozenset({"Bangalore", "Kolkata"}): 2.35,
    frozenset({"Bangalore", "Delhi"}): 2.50,
    frozenset({"Kolkata", "Mumbai"}): 2.50,
    frozenset({"Chennai", "Delhi"}): 2.50,
}


def get_duration_bounds(source_city: str, destination_city: str, stops: str) -> tuple[float, float]:
    """Return realistic (min_hours, max_hours) for a given city pair and stop count."""
    if source_city == destination_city:
        raise ValueError("Source city and destination city must be different.")

    base_min = _UNDIRECTED_MIN_HOURS.get(frozenset({source_city, destination_city}), 1.50)

    if stops == "zero":
        return round(base_min, 2), round(base_min + 2.50, 2)
    if stops == "one":
        return round(base_min + 1.75, 2), 36.0
    if stops == "two_or_more":
        return round(base_min + 3.50, 2), 50.0
    raise ValueError(f"Invalid stops value: {stops}")


def get_valid_arrival_slots(departure_time: str, stops: str) -> list[str]:
    """For non-stop flights, arrival must occur in the same or next time slot."""
    if stops != "zero":
        return VALID_TIME_SLOTS
    idx = VALID_TIME_SLOTS.index(departure_time)
    next_idx = (idx + 1) % len(VALID_TIME_SLOTS)
    return [VALID_TIME_SLOTS[idx], VALID_TIME_SLOTS[next_idx]]


class FarePredictor:
    """Loads the trained fare pipeline and enforces domain-realistic input bounds."""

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

        if (records["days_left"] < 1).any() or (records["days_left"] > 49).any():
            raise ValueError("days_left must be between 1 and 49.")

        invalid_biz = (records["class"] == "Business") & (~records["airline"].isin(BUSINESS_AIRLINES))
        if invalid_biz.any():
            bad = sorted(records.loc[invalid_biz, "airline"].unique().tolist())
            raise ValueError(f"Business class is unavailable for: {bad}")

        invalid_stops = (records["stops"] == "two_or_more") & (records["airline"].isin(NO_MULTI_STOP_AIRLINES))
        if invalid_stops.any():
            raise ValueError("SpiceJet does not operate 2+ stop itineraries on these routes.")

        invalid_late = (records["departure_time"] == "Late_Night") & (records["airline"].isin(NO_LATE_NIGHT_AIRLINES))
        if invalid_late.any():
            bad = sorted(records.loc[invalid_late, "airline"].unique().tolist())
            raise ValueError(f"Late_Night departures are unavailable for: {bad}")

        for idx, row in records.iterrows():
            min_h, max_h = get_duration_bounds(row["source_city"], row["destination_city"], row["stops"])
            if not (min_h <= float(row["duration"]) <= max_h):
                raise ValueError(
                    f"Unrealistic duration {row['duration']}h for {row['source_city']} → "
                    f"{row['destination_city']} ({row['stops']} stops). Expected {min_h}h–{max_h}h."
                )

            valid_arrivals = get_valid_arrival_slots(row["departure_time"], row["stops"])
            if row["arrival_time"] not in valid_arrivals:
                raise ValueError(
                    f"Non-stop flight departing {row['departure_time']} must arrive in {valid_arrivals}."
                )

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