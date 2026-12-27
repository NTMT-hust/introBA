# Real-Time Payment Fraud Detection

End-to-end business analytics pipeline for detecting fraudulent online payments while balancing fraud loss against customer friction. Built on the PaySim / Kaggle [Online Payments Fraud Detection Dataset](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset) (6,362,620 transactions across 743 hourly steps).

## Repository Structure

```text
introBA/
├── src/
│   ├── Module 1/   data_generation.py      # Raw streaming + label-free synthetic session context
│   ├── Module 2/   eda.py                  # Exploratory plots, rates, correlations, flag baseline
│   ├── Module 3/   data_cleaning.py        # Chunked quality audit, standardization, before/after logs
│   ├── Module 4/   feature_eng.py          # Point-in-time velocity/recency, encoding, train-only scaling & MI selection
│   ├── Module 5/   models.py, train.py     # Class-weighted classifiers & cost-sensitive threshold selection
│   ├── Module 6/   api.py, app.py, ...     # FastAPI scoring service, Streamlit analyst UI, Docker deployment
│   └── Module 7/   model_monitoring.py     # Offline 24h replay, volume floor, PSI drift & retraining trigger
├── output/                                 # Generated data, models, charts, deployment & monitoring artifacts
└── Report-source/  Report.tex, Report.pdf  # 5-page analytical report (XeLaTeX)
```

---

## Prerequisites

1. **Python 3.10–3.12** (64-bit).
2. Install dependencies:
   ```powershell
   python -m pip install -r "src/Module 6/requirements.txt" matplotlib
   ```
3. **Dataset:** Download `PS_20174392719_1491204439457_log.csv` from [Kaggle](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset) and place it at:
   ```text
   output/raw_data/PS_20174392719_1491204439457_log.csv
   ```

---

## How to Reproduce

Run each module in order from the repository root (`introBA/`):

```powershell
# Module 1: Generate full dataset with label-free synthetic session context -> output/Data/
python "src/Module 1/data_generation.py"

# Module 2: Exploratory data analysis tables and plots -> output/EDA/
python "src/Module 2/eda.py"

# Module 3: Data quality profiling, cleaning, and audit logs -> output/Cleaning/
python "src/Module 3/data_cleaning.py"

# Module 4: Point-in-time features, train-only scaling, class weights & MI selection -> output/Features/
python "src/Module 4/feature_eng.py"

# Module 5: Train 4 classifiers, tune cost-optimal threshold, evaluate on test -> output/Models/
python "src/Module 5/train.py"

# Module 7: Build reference/replay artifacts, run drift & retraining checks -> output/Deployment/ & output/Monitoring/
python "src/Module 7/model_monitoring.py"
```

### Run the Live App & API (Module 6)
From `src/Module 6/`:
- **Streamlit Analyst UI (local):**
  ```powershell
  streamlit run app.py --server.port 8501
  ```
- **FastAPI REST API & Swagger Docs (`/docs`):**
  ```powershell
  python -m uvicorn api:app --port 7860
  ```
  *(With `streamlit>=1.57.0` or Docker, `uvicorn api:app --port 7860` serves both the UI at `/` and API docs at `/docs`.)*
- **Docker (build from repository root):**
  ```powershell
  docker build -f "src/Module 6/Dockerfile" -t payment-fraud-review .
  docker run -p 7860:7860 payment-fraud-review
  ```


## How to Read the Results

### 1. Exploratory Analysis (`output/EDA/`)
- `class_balance.csv` / `.png`: Confirms extreme class imbalance (8,213 frauds out of 6,362,620 transactions; 0.129%).
- `fraud_by_type.csv` / `.png`: Shows fraud occurs only in `TRANSFER` (0.769%) and `CASH_OUT` (0.184%).
- `fraud_by_amount_quantile.png` & `fraud_by_time.png`: Fraud concentrates in top-decile amounts and hours `00–05`, with fraud rate rising sharply after day 17 as legitimate traffic declines.
- `existing_flag_metrics.csv`: Baseline performance of the raw dataset's built-in `isFlaggedFraud` rule.

### 2. Data Cleaning & Audit (`output/Cleaning/`)
- `cleansing_before_after.csv`: Confirms row count (`6,362,620`), fraud count (`8,213`), and total amount (`1.144T`) are preserved with `0` missing cells, `0` duplicates, and `0` invalid domains.
- `cleansing_audit.csv`: Documents retained anomalies—`6,363` extreme amounts above p99.9 (5.50% fraud rate) and `4,020,146` balance reconciliation mismatches (excluded from modeling to prevent PaySim target leakage). See `src/Module 3/cleaning_decisions.md` for full rationale.

### 3. Feature Engineering & Selection (`output/Features/`)
- `feature_scaling_parameters.csv`: Training-only z-score means/standard deviations and chronological split cutoff (`step <= 594`).
- `class_weights.json`: Balanced training class weights for severe imbalance.
- `feature_selection_ranking.csv` & `selected_features.json`: Training-only mutual-information ranking; top predictors are `amount_log1p`, `first_six`, `type_TRANSFER`, and `received_24h_log1p`, while synthetic binary flags (`new_device_flag`, `address_mismatch_flag`) score near zero and are dropped.

### 4. Model Evaluation & Business Trade-Off (`output/Models/`)
- `metrics.csv` & `best_model_summary.json`: Compares 4 classifiers on unsampled validation (`steps 476–594`) and held-out test (`steps 595–743`) under the asymmetric business cost:
  $$\text{Cost} = \text{TP} + 5\cdot\text{FP} + 100\cdot\text{FN} = R + 4F + 100M \quad \text{subject to } \text{FPR} \le 1.0\%$$
  - **Selected model:** `HistGradientBoosting` at cutoff **`0.957`** (lowest validation cost `69,020`; highest validation PR-AUC `0.3630`).
  - **Held-out test performance:** `43.7%` precision (`846` TP / `1,934` alerts), `51.1%` recall (`846 / 1,654` frauds), `0.89%` FPR, `0.5061` PR-AUC, `82.5%` of total fraud value captured, reducing business cost by `47.3%` (`87,086` vs. `165,400` approve-all).
- `thresholds.csv` / `thresholds.png`: Trade-off curve showing alert volume and business cost across thresholds `0.001–0.999`.
- `outcomes.png`: Test-period routing breakdown (Review vs. Approve).

### 5. Offline Monitoring & Retraining Policy (`output/Monitoring/`)
- `monitoring_report.json` & `monitoring_windows.csv`: Evaluates 12 overlapping 24-hour test windows (`steps 595–743`) against the training reference:
  - **Volume drop alert:** Triggers when 24h volume `< 25%` of training daily mean (`63,021` payments/day); all 12 test windows fall below this floor (starting step `618`).
  - **Input drift alert (PSI):** Triggers when `max_psi >= 0.20` (`n >= 200`); fires at step `743` (`type_psi = 3.62`, `amount_psi = 1.63`, 282 frauds and 0 legitimate payments).
  - **Performance & retraining trigger:** Flags precision `< 5%` (`>= 50` alerts) or recall `< 25%` (`>= 50` frauds) at `>= 90%` label coverage; retrains only if the same metric breaches in two successive non-overlapping 24h windows (`0/12` breaches → `retrain_recommended: false`).
- `monitoring_dashboard.png`: 3-panel plot of 24-hour payment volume, maximum PSI, and rolling precision/recall.

### 6. Live Simulator & API (`src/Module 6/`)
- **Simulator tab:** Score the 4 sample test transactions or custom inputs; cases with `score >= 0.957` enter the prioritized review queue for **Hold / Release** decisions and outcome feedback.
- **Monitoring tab & `GET /monitor`:** Tracks live PSI drift and confirmed-outcome precision/recall over the last 500 requests alongside the 24-hour historical replay charts.
