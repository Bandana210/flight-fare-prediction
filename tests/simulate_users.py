import json
import logging
import time
import tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd

from src.predict import (
    BUSINESS_AIRLINES,
    NO_LATE_NIGHT_AIRLINES,
    NO_MULTI_STOP_AIRLINES,
    VALID_AIRLINES,
    VALID_CITIES,
    VALID_STOPS,
    VALID_TIME_SLOTS,
    FarePredictor,
    get_duration_bounds,
    get_valid_arrival_slots,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def generate_simulated_users(n_users: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Create domain-valid synthetic booking requests across all corridors and edge cases."""
    rng = np.random.default_rng(seed)

    airlines = rng.choice(VALID_AIRLINES, size=n_users, p=[0.10, 0.25, 0.10, 0.18, 0.07, 0.30])
    sources = rng.choice(VALID_CITIES, size=n_users)
    destinations = np.array([rng.choice([c for c in VALID_CITIES if c != src]) for src in sources])

    classes = np.array([
        rng.choice(["Economy", "Business"], p=[0.65, 0.35]) if a in BUSINESS_AIRLINES else "Economy"
        for a in airlines
    ])

    stops = np.array([
        rng.choice(["zero", "one"], p=[0.30, 0.70])
        if a in NO_MULTI_STOP_AIRLINES
        else rng.choice(VALID_STOPS, p=[0.25, 0.60, 0.15])
        for a in airlines
    ])

    dep_times = np.array([
        rng.choice([t for t in VALID_TIME_SLOTS if t != "Late_Night"])
        if a in NO_LATE_NIGHT_AIRLINES
        else rng.choice(VALID_TIME_SLOTS, p=[0.20, 0.22, 0.16, 0.20, 0.14, 0.08])
        for a in airlines
    ])

    arr_times = np.array([
        rng.choice(get_valid_arrival_slots(dep, stp))
        for dep, stp in zip(dep_times, stops)
    ])

    durations = np.array([
        round(float(rng.uniform(*get_duration_bounds(src, dst, stp))), 2)
        for src, dst, stp in zip(sources, destinations, stops)
    ])

    days_left = rng.integers(1, 50, size=n_users)

    return pd.DataFrame({
        "airline": airlines,
        "source_city": sources,
        "departure_time": dep_times,
        "stops": stops,
        "arrival_time": arr_times,
        "destination_city": destinations,
        "class": classes,
        "duration": durations,
        "days_left": days_left,
    })


def run_metamorphic_checks(predictor: FarePredictor, base_df: pd.DataFrame) -> dict[str, float]:
    """Verify predictions obey domain pricing invariants on paired counterfactual queries."""
    fs_sample = base_df[base_df["airline"].isin(BUSINESS_AIRLINES)].head(300).copy()
    eco_variant = fs_sample.assign(**{"class": "Economy"})
    biz_variant = fs_sample.assign(**{"class": "Business"})
    cabin_pass_rate = float((predictor.predict_batch(biz_variant) > predictor.predict_batch(eco_variant)).mean())

    eco_sample = base_df[base_df["class"] == "Economy"].head(300).copy()
    early_variant = eco_sample.assign(days_left=40)
    urgent_variant = eco_sample.assign(days_left=1)
    urgency_pass_rate = float((predictor.predict_batch(urgent_variant) > predictor.predict_batch(early_variant)).mean())

    # Filter out Late_Night and two_or_more stops before comparing Vistara vs AirAsia
    tier_sample = eco_sample[
        (eco_sample["departure_time"] != "Late_Night") & (eco_sample["stops"] != "two_or_more")
    ].head(300).copy()
    airasia_variant = tier_sample.assign(airline="AirAsia")
    vistara_variant = tier_sample.assign(airline="Vistara")
    carrier_pass_rate = float((predictor.predict_batch(vistara_variant) > predictor.predict_batch(airasia_variant)).mean())

    return {
        "cabin_business_gt_economy_pct": round(cabin_pass_rate * 100, 2),
        "urgency_1d_gt_40d_economy_pct": round(urgency_pass_rate * 100, 2),
        "carrier_vistara_gt_airasia_pct": round(carrier_pass_rate * 100, 2),
    }


def main() -> None:
    tracemalloc.start()
    predictor = FarePredictor()
    users_df = generate_simulated_users(n_users=1200)

    t0 = time.perf_counter()
    preds = predictor.predict_batch(users_df)
    batch_ms = (time.perf_counter() - t0) * 1000

    sample_records = users_df.head(100).to_dict(orient="records")
    t1 = time.perf_counter()
    for rec in sample_records:
        predictor.predict_one(rec)
    single_avg_ms = ((time.perf_counter() - t1) * 1000) / len(sample_records)

    assert not np.isnan(preds).any(), "NaN predictions detected!"
    assert (preds > 0).all(), "Non-positive fare predictions detected!"

    invariants = run_metamorphic_checks(predictor, users_df)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    eco_mask = users_df["class"] == "Economy"
    report = {
        "simulated_users": int(len(users_df)),
        "batch_total_ms": round(batch_ms, 2),
        "single_request_avg_ms": round(single_avg_ms, 2),
        "peak_python_tracemalloc_mb": round(peak_bytes / (1024 * 1024), 2),
        "predicted_economy_median_inr": round(float(np.median(preds[eco_mask])), 2),
        "predicted_business_median_inr": round(float(np.median(preds[~eco_mask])), 2),
        "domain_invariants": invariants,
    }

    report_path = Path("artifacts/simulation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Simulated User Validation Report ---")
    print(json.dumps(report, indent=2))
    logging.info(f"Saved simulation validation report to {report_path}")


if __name__ == "__main__":
    main()