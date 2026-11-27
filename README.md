# Industrial Predictive Maintenance & Machine Health Monitoring

An end-to-end, **simulated** predictive-maintenance platform. It predicts machine failures, detects abnormal
sensor behaviour, models Remaining Useful Life (RUL), explains predictions with SHAP, turns model outputs
into transparent maintenance recommendations, and exposes everything through a REST API, a simulated
MQTT / Modbus TCP data path and a web dashboard.

**Stack:** Python · pandas · scikit-learn · XGBoost · PyTorch · SHAP · FastAPI · Pydantic · SQLite ·
MQTT (paho) · Modbus TCP (pymodbus) · MLflow · pytest · Docker · GitHub Actions · React / TanStack Start ·
Supabase (Postgres) · Recharts

## Contents
1. [Read this first](#1-read-this-first)
2. [Dashboard screenshots](#2-dashboard-screenshots)
3. [Architecture](#3-architecture)
4. [Datasets](#4-datasets)
5. [Methodology](#5-methodology)
6. [Results](#6-results)
7. [Web dashboard](#7-web-dashboard)
8. [REST API](#8-rest-api)
9. [Simulated industrial communication](#9-simulated-industrial-communication)
10. [Installation and usage](#10-installation-and-usage)
11. [Testing and CI](#11-testing-and-ci)
12. [Configuration](#12-configuration)
13. [Repository layout](#13-repository-layout)
14. [Limitations and future work](#14-limitations-and-future-work)
15. [References](#15-references)

---

## 1. Read this first

> * **Nothing here is connected to real equipment.** MQTT and Modbus TCP are *simulations*.
> * **AI4I 2020** (used for the failure model) is itself a *synthetic* benchmark dataset (per UCI), and
>   **NASA C-MAPSS** is simulated engine data.
> * **Vibration and pressure are invented signals.** They are used only for anomaly detection and the
>   dashboard; the failure model never sees them.
> * Anomaly-detection scores come from anomalies **we inject ourselves**, so they are circular and
>   optimistic. They show that the pipeline works, not how it would perform on a real plant.
> * The web dashboard scores readings with the trained models **only when it is connected to the FastAPI
>   service** (`PM_API_URL`). Otherwise it falls back to a transparent rule-based screening and says so on
>   screen.
> * An anomaly is **never** treated as a confirmed failure: it triggers an inspection, not a repair order.

---

## 2. Dashboard screenshots

<!-- Add these 7 files to docs/images/ before publishing (same names). -->

| Overview | Machine detail |
|---|---|
| ![Overview](docs/images/Machine-Overview.png)| ![](docs/images/Machine-Overview1.png) | ![Machine detail](docs/images/Machine_detail.png) |

| Anomalies | Maintenance queue |
|---|---|
| ![Anomalies](docs/images/Anomalies.png) | ![Maintenance](docs/images/Maintenance.png) |

| RUL replay (NASA C-MAPSS) | Explainability |
|---|---|
| ![RUL](docs/images/RUL-replay.png) | ![Explainability](docs/images/Explainability.png) |

| History |
|---|
| ![History](docs/images/Prediction_history.png) |

---

## 3. Architecture

```
                     SIMULATION (synthetic)                          INFERENCE SERVICE
 Machine simulator ──MQTT──────► Ingestion (subscriber) ──┐
 Machine simulator ──Modbus TCP─► Ingestion (poller)    ──┼─► validate ─► features ─► failure model ─┐
 Direct in-process mode ──────────────────────────────────┘     (Pydantic)   (rolling   + SHAP         │
                                                                            buffer)   anomaly model    ├─► recommendation rules ─► SQLite
 Web dashboard ──POST /predict──────────────────────────────────────────────────────────────────────────┘          │
        │                                                                                                          ▼
        └──► Supabase (Postgres) copy of readings/results                                                      FastAPI REST API

 Offline: training scripts ─► MLflow (optional) ─► models/ (saved artifacts) + artifacts/ (reports, figures)
```

| Component | Folder | Responsibility |
|---|---|---|
| Data layer | `src/data`, `src/preprocessing` | Loading, schema validation, cleaning, scaling, sliding windows, synthetic simulator |
| Features | `src/features` | AI4I physics features, time-series features (past and current rows only) |
| Models | `src/models` | Failure classifiers, calibration, Isolation Forest, Autoencoder, LSTM RUL, training scripts, inference service |
| Explainability | `src/explainability` | SHAP (TreeExplainer) |
| Recommendations | `src/recommendations` | Transparent rules |
| Evaluation | `src/evaluation` | Metrics, threshold selection, plots, EDA, MLflow wrapper |
| API | `api/` | FastAPI app, routes, Pydantic response schemas |
| Database | `database/` | SQLite schema, connection, repository (all SQL lives here) |
| Communication | `communication/` | Simulated machines, MQTT publisher / subscriber, Modbus server / client, ingestion |
| Web dashboard | `web/` | React dashboard with its own server routes and Supabase storage |

Two storage layers exist on purpose: the Python service stores everything in **SQLite**; the web
dashboard keeps its own copy in **Supabase** so it can be deployed without the Python machine.

---

## 4. Datasets

Three datasets, because each serves a different task. Their schemas and targets differ, so the pipelines
are kept separate.

| | AI4I 2020 | NASA C-MAPSS (FD001) | Synthetic sensor stream |
|---|---|---|---|
| Nature | Synthetic benchmark | Simulated turbofan run-to-failure | Generated by `src/data/synthetic_generator.py` |
| Size | 10,000 rows | 100 train + 100 test engines | 8 train / 3 validation / 5 test machines × 1,500 cycles |
| Time axis | No (independent rows) | Yes (cycles per engine) | Yes |
| Target | `Machine failure` (3.39% positives) | RUL (clipped at 125) | Injected anomaly episodes |
| Used for | EDA, failure classification, SHAP | LSTM RUL, windows, near-term failure | Anomaly detection, live simulation |

**AI4I 2020.** Columns: product type (L/M/H), air and process temperature [K], rotational speed [rpm],
torque [Nm], tool wear [min], the failure label and five failure-mode flags (TWF, HDF, PWF, OSF, RNF).
No missing values and no duplicates were found. Failure rate: 3.92% (L), 2.77% (M), 2.09% (H). The
identifier columns and the five failure-mode flags are **excluded from the features**, because the flags
are the causes of the label (target leakage).

| Feature | Mean | Std | Min | Max |
|---|---|---|---|---|
| Air temperature [K] | 300.00 | 2.00 | 295.3 | 304.5 |
| Process temperature [K] | 310.01 | 1.48 | 305.7 | 313.8 |
| Rotational speed [rpm] | 1538.8 | 179.3 | 1168 | 2886 |
| Torque [Nm] | 39.99 | 9.97 | 3.8 | 76.6 |
| Tool wear [min] | 107.95 | 63.65 | 0 | 253 |

| Feature distributions by failure | Correlation |
|---|---|
| ![EDA distributions](docs/images/eda_feature_distributions.png) | ![EDA correlation](docs/images/eda_correlation.png) |

Outliers are analysed (IQR report) but **not removed**: extreme values are often the failures we want to
detect.

**NASA C-MAPSS FD001.** 26 columns (unit, cycle, 3 operating settings, 21 sensors), one operating
condition and one fault mode (HPC degradation). Near-constant sensors are dropped using the training
engines only: 14 of 21 sensors remain (`s_2, s_3, s_4, s_7, s_8, s_9, s_11, s_12, s_13, s_14, s_15, s_17,
s_20, s_21`). RUL labels are `last_cycle - cycle`, clipped at 125.

**Synthetic stream.** Per machine and cycle: air/process temperature, rpm, torque, tool wear, vibration
[mm/s] and pressure [bar]. Four anomaly types are injected as ramping episodes: `bearing_wear`,
`pressure_drop`, `overheat`, `torque_spike`. A reading is labelled anomalous once the ramp reaches 50% of
its final magnitude. The test stream contains 7,500 readings (9.8% anomalous) in 16 episodes. Ground-truth
labels are used for evaluation only and are never published to the live pipeline.

---

## 5. Methodology

**No data leakage**
* Train / validation / test splits are made *before* anything is fitted (stratified 60/20/20 for AI4I,
  **by engine** for C-MAPSS).
* Scalers, sensor selection and the probability calibrator are fitted on training data only.
* Decision thresholds are chosen on validation data; the test set is used once at the end.
* Time-series features use only past and current rows. This is unit-tested by changing future values and
  checking that earlier features do not change. The inference rolling buffer is also tested to reproduce
  the training features exactly.

**Failure model (AI4I)**
* Two feature sets are compared for every model: `baseline` (product type + 5 raw sensors) and
  `engineered` (+ temperature difference, mechanical power = torque × angular speed, torque × tool wear).
  These encode the physical failure mechanisms described in the dataset documentation.
* Models: Logistic Regression (baseline), Random Forest, XGBoost. Class imbalance (3.4%) is handled with
  class weights / `scale_pos_weight` rather than resampling, so probabilities stay meaningful.
* Comparison uses 5-fold × 3-repeat stratified cross-validation on train + validation
  (`src/models/cv_failure.py`), followed by randomized hyper-parameter search scored by PR-AUC.
* The deployed model is the best tree model by validation PR-AUC (SHAP-compatible), wrapped in
  **out-of-fold Platt scaling** (fitted on train only) so that probabilities are calibrated.
* **Risk levels** come from validation data: *High* (failure predicted) = threshold maximising F2
  (recall weighted more than precision); *Medium* = threshold where validation recall reaches 95%.

| Risk level | Calibrated probability |
|---|---|
| Low | below 0.079 |
| Medium | 0.079 to 0.190 |
| High / failure predicted | 0.190 and above |

**Anomaly detection (synthetic stream)**
* Features per machine (20): five sensors (process temperature, vibration, pressure, rpm, torque), each as
  raw value, trailing rolling mean (window 10), trailing rolling std and first difference.
* Isolation Forest (300 trees) and a small PyTorch Autoencoder are trained on **normal data only**; the
  threshold is the 98th percentile of scores on held-out *normal* data.
* *Severity* = (score − normal median) / (threshold − normal median): 1.0 sits at the threshold. Sensors
  responsible for an alarm are ranked by per-feature z-score (Isolation Forest) or per-feature
  reconstruction error (Autoencoder).

**RUL (C-MAPSS)**
* 30-cycle sliding windows over 14 min-max-scaled sensors; the label of a window is the RUL at its last
  cycle (windows never cross engines).
* LSTM: 2 layers × 64 units, dropout 0.2, Adam (lr 1e-3), batch 256, early stopping on a validation split
  of engines. Baseline: XGBoost on window summary features (last value, mean, std, slope).
* Evaluation: MAE, RMSE, NASA asymmetric score, and near-term failure classification (RUL ≤ 30).

**Maintenance recommendation rules** (first match wins; `src/recommendations/rules.py`)

| Priority | Condition | Action | Health status |
|---|---|---|---|
| 1 | Anomalous and severity ≥ 1.5 | Immediate Inspection | Critical |
| 2 | Failure risk High | Prioritize Maintenance | Critical |
| 3 | Failure risk Medium, or any anomaly | Schedule Inspection | Warning |
| 4 | Otherwise | Continue Monitoring | Healthy |

---

## 6. Results

Everything below comes from my own runs (seed 42) and is stored in `docs/results/`.

### 6.1 Failure prediction (AI4I 2020)

Single split, thresholds from validation, test set used once (68 failures in the test split):

| Model | Features | Val PR-AUC | Test PR-AUC | Recall | Precision | F1 | FN | FP | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.367 | 0.395 | 0.618 | 0.294 | 0.398 | 26 | 101 | 0.1198 |
| Random Forest | baseline | 0.643 | 0.731 | 0.735 | 0.649 | 0.690 | 18 | 27 | 0.0170 |
| XGBoost | baseline | 0.722 | 0.779 | 0.779 | 0.602 | 0.679 | 15 | 35 | 0.0227 |
| Logistic Regression | engineered | 0.431 | 0.451 | 0.544 | 0.446 | 0.490 | 31 | 46 | 0.1046 |
| Random Forest (tuned) | engineered | 0.854 | 0.874 | 0.853 | 0.674 | 0.753 | 10 | 28 | 0.0191 |
| XGBoost | engineered | 0.837 | 0.880 | 0.809 | 0.917 | 0.859 | 13 | 5 | 0.0105 |

Cross-validation on train + validation (5 folds × 3 repeats, default threshold 0.5 for recall/precision):

| Model | Features | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|---|
| Random Forest | engineered | 0.899 ± 0.027 | 0.981 | 0.819 ± 0.062 | 0.950 ± 0.037 |
| XGBoost | engineered | 0.880 ± 0.031 | 0.980 | 0.845 ± 0.049 | 0.768 ± 0.043 |
| Random Forest | baseline | 0.757 ± 0.042 | 0.969 | 0.622 ± 0.071 | 0.751 ± 0.056 |
| XGBoost | baseline | 0.756 ± 0.053 | 0.973 | 0.808 ± 0.065 | 0.507 ± 0.033 |

**Deployed model:** Random Forest, engineered features, tuned (`n_estimators=200`, `max_depth=6`,
`min_samples_leaf=2`, `max_features=0.5`), Platt-calibrated.

| Test metric | Value |
|---|---|
| PR-AUC / ROC-AUC | 0.874 / 0.985 |
| Recall / precision / F1 | 0.853 / 0.674 / 0.753 |
| Confusion matrix | TP 58 · FN 10 · FP 28 · TN 1904 |
| Brier score | 0.0095 (0.0191 before calibration) |

| Confusion matrix (test) | Precision-recall curves (test) |
|---|---|
| ![Confusion matrix](docs/images/failure_confusion_matrix.png) | ![PR curves](docs/images/failure_pr_curves.png) |

How to read this:
* The physics-based engineered features matter most (about +0.14 PR-AUC in cross-validation). Logistic
  Regression stays weak because the failure rules are non-linear.
* Random Forest vs XGBoost is **not a clear win**: the CV gap (0.019) is smaller than the standard
  deviations, and the test split has only 68 failures.
* The failure threshold favours recall (F2). Compared with a more precise threshold it catches more
  failures at the price of more false alarms. That is a cost decision, not a modelling weakness.
* In an earlier iteration, most missed failures were tool-wear failures (TWF). The UCI description
  presents these as random, so they carry little signal in the sensors (my reading of the dataset
  description). An extra feature set that encoded the documented failure limits directly did not help in
  cross-validation and would mostly re-encode the data generator, so it was dropped.

### 6.2 Explainability (SHAP)

SHAP TreeExplainer on the deployed Random Forest (test split). Mean absolute SHAP value per feature:

| Feature | Mean \|SHAP\| |
|---|---|
| rotational_speed_rpm | 0.1018 |
| mechanical_power_w | 0.0918 |
| torque_nm | 0.0778 |
| tool_wear_min | 0.0715 |
| torque_wear_product | 0.0631 |
| temperature_difference_k | 0.0625 |
| air_temperature_k | 0.0300 |
| process_temperature_k | 0.0125 |
| product_type_encoded | 0.0047 |

| SHAP summary | Global importance |
|---|---|
| ![SHAP summary](docs/images/shap_summary.png) | ![SHAP importance](docs/images/shap_global_importance.png) |

Each API prediction also returns the top contributing features for that single reading.

### 6.3 Anomaly detection (synthetic stream)

| Metric (per reading) | Isolation Forest | Autoencoder |
|---|---|---|
| Precision | **0.831** | 0.514 |
| Recall | 0.712 | **0.758** |
| F1 | **0.767** | 0.612 |
| PR-AUC / ROC-AUC | **0.847 / 0.982** | 0.671 / 0.922 |
| Episodes detected | 15 of 16 | **16 of 16** |
| Mean detection delay | **2.3 cycles** | 3.5 cycles |

The Isolation Forest is more precise (and is the detector used for live scoring); the Autoencoder catches
every episode but raises more false alarms and reacts a little later. Detector settings were adjusted
during development and the anomalies are our own, so treat these numbers as a pipeline check and not as a
general ranking of the two methods. Precision also depends on how common anomalies are: the live
simulator uses a much lower anomaly rate than this test stream.

| Isolation Forest score distribution | Autoencoder score distribution |
|---|---|
| ![IF scores](docs/images/anomaly_scores_isolation_forest.png) | ![AE scores](docs/images/anomaly_scores_autoencoder.png) |

### 6.4 Remaining Useful Life (NASA C-MAPSS FD001)

Evaluated once on the 100 test engines at their last observed cycle (27 epochs, early stopping, CPU).
True RUL is clipped at 125 cycles, so these numbers are **not directly comparable** with papers that
evaluate against the unclipped RUL.

| Metric (test, 100 engines) | LSTM | XGBoost baseline |
|---|---|---|
| MAE (cycles) | 9.79 | **9.07** |
| RMSE (cycles) | 13.01 | **12.11** |
| NASA score (lower is better) | 276 | **227** |
| Near-term failure (RUL ≤ 30): precision / recall / F1 | 0.92 / **0.92** / **0.92** | **0.95** / 0.80 / 0.87 |

The LSTM did **not** beat the simple XGBoost baseline at predicting the RUL value. It missed fewer
near-term failures (2 vs 5 of 25), but with only 25 such engines that difference is small. Single seed,
one simulated sub-dataset (one operating condition, one fault mode).

![LSTM RUL: predicted vs true](docs/images/rul_scatter.png)

---

## 7. Web dashboard

`web/` is a React / TanStack Start application (Tailwind, Recharts, Supabase client).

| Page | Content |
|---|---|
| Overview | Number of machines, healthy / warning / critical counts, fleet risk trend, current recommendations |
| Machine detail | Sensor trends, risk score, rationale and recommendation per machine |
| Anomalies | Register of flagged readings with the sensors responsible |
| Maintenance | Queue of machines that need action, most urgent first |
| RUL replay | Saved LSTM predictions vs true RUL for the 100 C-MAPSS test engines |
| Explainability | Archived model evaluation, global SHAP importance and per-machine SHAP drivers |
| History | Stored prediction records |

**Where the scores come from**
* With `PM_API_URL` set, every simulated reading is sent to the FastAPI service (`POST /predict`) and
  the **trained models** produce the probability, anomaly score, SHAP values and recommendation. The
  sidebar shows "Trained models".
* Without it, a rule-based screening (`web/src/lib/maintenance-logic.ts`) is used and the sidebar shows
  "Rule-based only". Those "drivers" are screening weights, not SHAP values.
* The RUL page shows saved outputs (`web/public/data/rul_trajectories.csv`), not live inference.

Setup and the Supabase schema are described in [`web/README.md`](web/README.md).

---

## 8. REST API

Start it with `python -m uvicorn api.main:create_app --factory`; interactive docs at
`http://127.0.0.1:8000/docs`.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service, database and model availability |
| GET | `/machines` | Latest status of every machine |
| GET | `/machines/{machine_id}` | Latest status and recent history of one machine |
| POST | `/predict` | Score one reading, store it, return risk, anomaly and recommendation |
| GET | `/anomalies` | Readings flagged as anomalous (optional `machine_id`, `limit`) |
| GET | `/maintenance` | Machines that currently need action, most urgent first |
| GET | `/predictions` | Prediction history (optional `machine_id`, `limit`) |

Example request (PowerShell):

```powershell
$body = @{
  machine_id = "M001"; cycle = 1; product_type = "M"
  air_temperature_k = 300.0; process_temperature_k = 310.0
  rotational_speed_rpm = 1500; torque_nm = 40; tool_wear_min = 50
  vibration_mm_s = 2.3; pressure_bar = 6.0
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

The response contains `failure_probability`, `failure_predicted`, `risk_level`, `anomaly_score`,
`anomaly_severity`, `is_anomalous`, `anomalous_sensors`, `shap_contributions`, `action`, `priority`,
`health_status` and `rationale`. Inputs are validated with Pydantic (wide physical ranges that reject
corrupt data, not abnormal machines); invalid payloads return HTTP 422, and a missing model returns 503.

---

## 9. Simulated industrial communication

None of this talks to real devices.

**MQTT** (`paho-mqtt`): `communication/mqtt_publisher.py` publishes JSON readings (QoS 1) to
`plant/line1/<machine_id>/telemetry`; `python -m communication.ingestion mqtt` subscribes, validates,
scores and stores them. The bundled Mosquitto config allows anonymous access: **local use only**.

**Modbus TCP** (`pymodbus 3.6.x`): `communication/modbus_server_sim.py` exposes each machine as a unit id
(M001 → unit 1) with holding registers (unsigned 16-bit scaled integers); `modbus_client.py` polls them.

| Register | Value | Scale |
|---|---|---|
| 0 | Air temperature [K] | ×100 |
| 1 | Process temperature [K] | ×100 |
| 2 | Rotational speed [rpm] | ×1 |
| 3 | Torque [Nm] | ×100 |
| 4 | Tool wear [min] | ×10 |
| 5 | Vibration [mm/s] | ×1000 |
| 6 | Pressure [bar] | ×1000 |
| 7 | Cycle counter | mod 65536 |

A third mode, `python -m communication.ingestion direct`, runs simulator → models → SQLite in one process
without any broker.

---

## 10. Installation and usage

Requirements: Python 3.10 or 3.11, Node.js 20+ (web dashboard only). CPU only, no GPU needed (developed on
an 8 GB laptop).

**Python**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # for LSTM / Autoencoder
python scripts/download_ai4i.py          # or place ai4i2020.csv in data/raw/ (see data/README.md)
python -m pytest -q
```

**Datasets.** AI4I: UCI repository (script above). C-MAPSS: download `CMAPSSData.zip` from NASA's open
data portal and put `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` into `data/raw/` (a
`CMAPSSData/` sub-folder also works).

**Train (outputs go to `models/` and `artifacts/`)**
```powershell
python -m src.evaluation.eda                       # EDA figures and tables
python -m src.models.cv_failure --tune 25          # CV comparison + randomized search
python -m src.models.train_failure --no-mlflow     # train, calibrate, SHAP
python -m src.models.train_anomaly --no-mlflow     # add --skip-autoencoder without PyTorch
python -m src.models.train_rul --no-mlflow         # add --max-engines 30 --epochs 5 for a quick check
```
Recent MLflow versions refuse the old `./mlruns` file store, so the commands above use `--no-mlflow`
(tracking is optional).

**Run the system**
```powershell
python -m uvicorn api.main:create_app --factory          # terminal 1: API (trained models)
python -m communication.ingestion direct --steps 200     # fills the SQLite database
```
```powershell
cd web
copy .env.example .env      # fill in your Supabase URL / key, keep PM_API_URL
npm install
npm run dev                 # terminal 2: dashboard
```
Copy `artifacts/rul_trajectories.csv` to `web/public/data/` for the RUL page.

**Docker.** `docker compose -f docker/docker-compose.yml up --build` starts Mosquitto, the API, the MQTT
publisher and the ingestion service (train the models first; `./models` is mounted).

**Google Colab.** For longer LSTM / Autoencoder runs: upload the repo, `pip install -r requirements.txt
torch`, place C-MAPSS in `data/raw/`, run `python -m src.models.train_rul --device auto`.

---

## 11. Testing and CI

`python -m pytest -q` covers: configuration and logging, schema validation and cleaning, feature
engineering (including no-future-leakage checks), windowing and RUL labels, the synthetic generator,
metrics and threshold selection, recommendation rules, model training pipelines, the inference service,
the database layer, the API (FastAPI test client), communication helpers (fleet determinism, Modbus
encoding, invalid-payload rejection) and, when PyTorch is installed, the Autoencoder and LSTM.
`web/` has unit tests for the scoring logic and routing (`npm test`).

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff` and `pytest` for the Python code and
`npm test` for the web app. PyTorch tests are skipped in CI.

---

## 12. Configuration

All settings live in `configs/config.yaml` and are validated with Pydantic (`src/config.py`); paths are
resolved relative to the project root, so nothing is hardcoded. Key values:

| Section | Setting | Value |
|---|---|---|
| project | seed | 42 |
| ai4i | test / validation size | 0.2 / 0.2 |
| ai4i | threshold F-beta / medium recall target | 2.0 / 0.95 |
| cmapss | window / RUL clip / near-term horizon | 30 / 125 / 30 |
| synthetic | cycles per machine | 1500 |
| anomaly | rolling window / threshold percentile / critical severity | 10 / 98 / 1.5 |
| simulation | machines / interval | 6 / 2 s |

Environment overrides: `PM_MQTT_HOST`, `PM_MQTT_PORT`, `PM_MODBUS_HOST`, `PM_MODBUS_PORT`
(see `.env.example`).

---

## 13. Repository layout

```
.
├── src/                    data, preprocessing, features, models, explainability,
│                           recommendations, evaluation
├── api/                    FastAPI application
├── database/               SQLite schema and repository
├── communication/          simulated machines, MQTT, Modbus TCP, ingestion
├── web/                    React dashboard (+ db/schema.sql for Supabase, public/data/)
├── tests/                  pytest suite
├── configs/                config.yaml
├── docs/                   MODEL_CARDS.md, images/, results/
├── notebooks/              EDA notebook
├── scripts/                dataset download helper
├── docker/                 Dockerfile, docker-compose.yml, mosquitto.conf
├── data/                   raw / interim / processed (not committed, see data/README.md)
├── models/, artifacts/     generated by the training scripts (not committed)
└── .github/workflows/      CI
```

Per-model documentation (why selected, inputs / outputs, evaluation, limitations):
[`docs/MODEL_CARDS.md`](docs/MODEL_CARDS.md).

---

## 14. Limitations and future work

**Limitations**
* Synthetic or simulated data throughout; real plants have drift, missing data and unlabelled failures.
* Few positive examples in the AI4I test split (68 failures); small differences between models are noise.
* Tool-wear failures look random in AI4I and cannot be predicted from the sensors.
* Anomaly evaluation is circular (our own injected anomalies); precision depends on the anomaly rate.
* One seed per experiment; RUL evaluated on one sub-dataset (FD001) against clipped RUL.
* MQTT / Modbus are simulations without security; SQLite is single-node; SHAP explains the model, not
  physics; the web dashboard needs the Python API running to use the trained models.

**Future work**
* Alerting when failure probability crosses a threshold (events table, notifications).
* Real vibration data (for example bearing datasets) with frequency-domain features.
* Maintenance cost optimisation, drift monitoring and periodic retraining.
* Transformer / GRU comparison for RUL, other C-MAPSS subsets (FD002–FD004).
* Serving the RUL model through the API.

---

## 15. References

* S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", AI4I 2020
  dataset, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
* A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine
  Run-to-Failure Simulation", PHM08, Denver, 2008 (NASA C-MAPSS):
  https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
