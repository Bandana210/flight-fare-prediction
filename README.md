# Indian Domestic Airfare Pricing Engine

[![Deployment](https://img.shields.io/badge/Render-Live_Service-46E3B7?style=flat-square&logo=render&logoColor=white)](https://indian-flight-fare-predictor.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1-EC6B23?style=flat-square)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)

Low-memory machine learning pricing service and interactive fare simulator for Indian domestic trunk corridors across six metro hubs (**Bangalore, Chennai, Delhi, Hyderabad, Kolkata, Mumbai**). Designed for deterministic low-latency inference and constrained-memory cloud deployment (`<512 MB` RAM).

---

## System Overview & Architecture

```text
Raw EaseMyTrip Listings (300,261 rows)
       │
       ▼  src/data_cleaning.py (Schema validation, leakage removal, median deduplication)
Deduplicated Itineraries (293,045 rows · Parquet)
       │
       ▼  src/preprocessing.py (80/20 airline_class stratified split, FlightFeatureEngineer)
Feature Matrix (67 float32 features)
       │
       ▼  src/train_evaluate.py & src/tune_and_test.py (5-fold CV → Stratified RandomizedSearchCV)
Serialized Pipeline Artifact (artifacts/flight_fare_pipeline.joblib · 9.28 MB)
       │
       ├──► tests/simulate_users.py (1,200-query load, heap, & metamorphic audit)
       └──► src/predict.py + app.py (Domain guardrails + Streamlit UI on Render)