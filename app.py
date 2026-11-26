import json
from pathlib import Path
import pandas as pd
import streamlit as st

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

st.set_page_config(
    page_title="Indian Domestic Flight Fare Predictor",
    page_icon="✈️",
    layout="wide",
)

STOP_LABELS = {
    "zero": "Non-stop (0 stops)",
    "one": "1 Stop",
    "two_or_more": "2+ Stops",
}


@st.cache_resource
def load_predictor() -> FarePredictor:
    return FarePredictor("artifacts/flight_fare_pipeline.joblib")


def load_json_artifact(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.title("Indian Domestic Flight Fare Predictor")
    st.caption(
        "End-to-end XGBoost pricing pipeline trained on 293,045 deduplicated domestic itineraries "
        "across six major Indian metro hubs."
    )

    predictor = load_predictor()
    tab_predict, tab_metrics = st.tabs(["Fare Estimator", "Model & Validation Metrics"])

    with tab_predict:
        col_left, col_right = st.columns([1.2, 1.0], gap="large")

        with col_left:
            st.subheader("Itinerary Details")

            # 1. City Pair Selection
            r1_c1, r1_c2 = st.columns(2)
            source_city = r1_c1.selectbox("Source City", VALID_CITIES, index=2)  # Delhi
            dest_options = [c for c in VALID_CITIES if c != source_city]
            destination_city = r1_c2.selectbox("Destination City", dest_options, index=4)  # Mumbai

            # 2. Carrier & Cabin Class Guardrails
            r2_c1, r2_c2 = st.columns(2)
            airline = r2_c1.selectbox("Airline", VALID_AIRLINES, index=5)  # Vistara
            available_classes = ["Economy", "Business"] if airline in BUSINESS_AIRLINES else ["Economy"]
            cabin_class = r2_c2.selectbox(
                "Cabin Class",
                available_classes,
                help="Only Vistara and Air India operate Business cabins on these domestic routes.",
            )

            # 3. Carrier-Aware Stops & Route-Calibrated Duration Bounds
            r3_c1, r3_c2 = st.columns(2)
            available_stops = (
                [s for s in VALID_STOPS if s != "two_or_more"]
                if airline in NO_MULTI_STOP_AIRLINES
                else VALID_STOPS
            )
            stops = r3_c1.selectbox(
                "Stops",
                available_stops,
                index=0,
                format_func=lambda s: STOP_LABELS[s],
            )

            min_dur, max_dur = get_duration_bounds(source_city, destination_city, stops)
            default_dur = round(min_dur + 0.25, 2) if stops == "zero" else round(min_dur + 2.50, 2)
            default_dur = min(max(default_dur, min_dur), max_dur)

            duration = r3_c2.number_input(
                f"Total Duration (Hours · {min_dur}h–{max_dur}h)",
                min_value=float(min_dur),
                max_value=float(max_dur),
                value=float(default_dur),
                step=0.25,
                key=f"dur_{source_city}_{destination_city}_{stops}",
                help="Automatically bounded to realistic flight + layover durations for this corridor.",
            )

            # 4. Carrier & Stop-Aware Departure and Arrival Windows
            r4_c1, r4_c2 = st.columns(2)
            available_dep_slots = (
                [t for t in VALID_TIME_SLOTS if t != "Late_Night"]
                if airline in NO_LATE_NIGHT_AIRLINES
                else VALID_TIME_SLOTS
            )
            departure_time = r4_c1.selectbox("Departure Window", available_dep_slots, index=1)

            available_arr_slots = get_valid_arrival_slots(departure_time, stops)
            arrival_time = r4_c2.selectbox(
                "Arrival Window",
                available_arr_slots,
                index=min(1, len(available_arr_slots) - 1),
                help="Non-stop flights arrive in the same or immediately following time window.",
            )

            days_left = st.slider(
                "Days Left Until Departure",
                min_value=1,
                max_value=49,
                value=15,
            )

        with col_right:
            st.subheader("Estimated Fare")

            payload = {
                "airline": airline,
                "source_city": source_city,
                "departure_time": departure_time,
                "stops": stops,
                "arrival_time": arrival_time,
                "destination_city": destination_city,
                "class": cabin_class,
                "duration": float(duration),
                "days_left": int(days_left),
            }

            try:
                predicted_fare = predictor.predict_one(payload)
                st.metric(
                    label=f"{source_city} → {destination_city} ({airline} · {cabin_class})",
                    value=f"₹{predicted_fare:,.2f}",
                )

                lead_days = [1, 3, 7, 14, 21, 30, 45]
                curve_df = pd.DataFrame([{**payload, "days_left": d} for d in lead_days])
                curve_df["Estimated Fare (INR)"] = predictor.predict_batch(curve_df)
                curve_df = curve_df.rename(columns={"days_left": "Days Left"})

                st.markdown("**Lead-Time Price Sensitivity (Same Itinerary)**")
                st.line_chart(curve_df.set_index("Days Left")["Estimated Fare (INR)"], height=230)

                if days_left <= 4:
                    st.warning("Last-minute window (≤4 days): Economy fares typically surge 130%–200% above baseline.")
                elif days_left <= 16:
                    st.info("Mid-term window (5–16 days): Fares sit in the intermediate pricing tier.")
                else:
                    st.success("Early-bird window (17+ days): Captures the lowest baseline fare tier.")

            except ValueError as err:
                st.error(str(err))

    with tab_metrics:
        st.subheader("Holdout Test Performance & Simulation Validation")
        test_metrics = load_json_artifact("artifacts/test_metrics.json")
        sim_report = load_json_artifact("artifacts/simulation_report.json")

        if test_metrics:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Holdout R²", f"{test_metrics['test_r2']:.5f}")
            m2.metric("Overall RMSE", f"₹{test_metrics['test_rmse']:,.2f}")
            m3.metric("Economy MAE", f"₹{test_metrics['test_economy_mae']:,.2f}")
            m4.metric("Business MAE", f"₹{test_metrics['test_business_mae']:,.2f}")
            st.caption(
                f"Evaluated on {test_metrics['test_rows']:,} unseen holdout flights | "
                f"Pipeline artifact size: {test_metrics['artifact_size_mb']} MB"
            )

        if sim_report:
            st.markdown("---")
            st.markdown(f"**Synthetic Traffic Validation ({sim_report['simulated_users']:,} Simulated Users)**")
            s1, s2, s3 = st.columns(3)
            s1.metric("Avg Single-Query Latency", f"{sim_report['single_request_avg_ms']} ms")
            s2.metric("Peak Python Heap", f"{sim_report['peak_python_tracemalloc_mb']} MB")
            invariants = sim_report["domain_invariants"]
            s3.metric("Cabin Ordering Pass Rate", f"{invariants['cabin_business_gt_economy_pct']}%")


if __name__ == "__main__":
    main()