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


## Repository Layout

```text
flight-fare-prediction/
├── app.py                              # Streamlit web client & lead-time sensitivity visualizer
├── render.yaml                         # Render Blueprint infrastructure specification
├── requirements.txt                    # Minimal production runtime dependencies
├── artifacts/
│   ├── flight_fare_pipeline.joblib     # Production preprocessing + tuned XGBoost artifact (9.28 MB)
│   ├── cv_results.csv                  # 5-fold stratified CV comparison (Ridge, DecisionTree, LightGBM, XGBoost)
│   ├── test_metrics.json               # Holdout evaluation metrics (58,609 test records)
│   └── simulation_report.json          # Latency, heap memory, and metamorphic validation output
├── data/
│   ├── raw/                            # Raw EaseMyTrip CSV input (gitignored)
│   └── processed/                      # Deduplicated Parquet dataset (gitignored)
├── notebooks/
│   └── 01_eda_and_experiments.ipynb    # Empirical pricing regime & operational constraint analysis
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py                # Raw CSV schema validation, median deduplication, Parquet export
│   ├── preprocessing.py                # Stratified splitting, FlightFeatureEngineer, ColumnTransformer
│   ├── train_evaluate.py               # Multi-model 5-fold stratified CV benchmark runner
│   ├── tune_and_test.py                # Stratified RandomizedSearchCV & compressed artifact export
│   └── predict.py                      # Inference wrapper & corridor/carrier validation engine
└── tests/
    ├── __init__.py
    └── simulate_users.py               # Synthetic traffic generator, memory profiler, & invariant tests


## Local Setup & Quickstart

`artifacts/flight_fare_pipeline.joblib` is tracked directly in the repository, allowing validation tests, programmatic inference, and the web application to run immediately without raw training data.

```bash
# 1. Clone the repository
git clone [https://github.com/Bandana210/flight-fare-prediction.git](https://github.com/Bandana210/flight-fare-prediction.git)
cd flight-fare-prediction

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install runtime dependencies
pip install -r requirements.txt

# 4. Run the 1,200-query validation & memory audit
python -m tests.simulate_users

# 5. Launch the Streamlit application
streamlit run app.py