# Payment fraud: business framing, KPIs, synthetic context, and data dictionary

## 1. Business problem

An online payment platform needs to identify suspicious transfers and cash-outs quickly enough to stop or review them, while allowing legitimate payments to proceed. Missed fraud creates direct transaction loss and downstream recovery/support costs; unnecessary declines or reviews create customer friction and operational expense. The analysis should therefore support a decision policy that balances fraud capture, false alarms, intervention costs, and customer impact.

The current PaySim extract is simulated transaction data. Its `isFraud` field is the dataset's reference label, not independently verified production truth. Findings from it are useful for analytical development, not a claim of live business impact. The dataset records an hourly simulation step rather than event timestamps, and monetary units should be confirmed before reporting currency.

**Decision to evaluate:** for each payment, allow, review, or block it using information available at decision time. Compare candidate policies on a later chronological period, with the intervention and cost assumptions made explicit.

## 2. Key KPIs

Define the positive class as fraud (`isFraud = 1`) and a model alert/action as predicted positive. Calculate counts and rates on the same evaluation population and report the denominator.

| KPI | Definition | Use and cautions |
|---|---|---|
| Fraud rate (base rate) | `fraud transactions / all transactions` | Establishes prevalence and context. Also report fraud value / total transaction value. |
| Recall / fraud capture rate | `TP / (TP + FN)` | Share of labeled fraud detected. Pair with value-weighted capture. |
| False-positive rate (FPR) | `FP / (FP + TN)` | Share of legitimate transactions incorrectly alerted/blocked. State whether the action is alert, review, or decline; these have different customer impacts. |
| False discovery rate (FDR) | `FP / (TP + FP)` = `1 - precision` | Share of alerts that are legitimate; often easier to interpret for review workload. |
| Precision | `TP / (TP + FP)` | Share of alerts that are labeled fraud. Report with the base rate and the threshold. |
| Fraud value captured | `sum(amount for TP)` | Amount associated with detected fraud; it is not automatically money saved. |
| Financial loss avoided (estimated) | `sum(amount_i × capture_probability_i × intervention_effectiveness_i for actionable TP) − intervention_costs − customer_harm_costs` | Requires validated labels, currency, recovery/capture probability, intervention effectiveness, and cost assumptions. If these are unknown, report a scenario range and label it estimated. A transaction amount is not necessarily realized loss. |
| Review/decline rate | `transactions routed to review/decline / all transactions` | Capacity and customer-friction measure; split review from automatic decline. |

For the existing system flag in this extract, the supplied report records 16 true positives and 8,197 false negatives out of 8,213 fraud labels (recall about 0.195%). It records 0 false positives among 6,354,407 legitimate rows (observed FPR 0%). This baseline illustrates why accuracy is unsuitable as the primary fraud KPI. It does not establish model performance in production.

## 3. Supplementary contextual and behavioral data

Run from the project root after the cleaned Parquet file exists:

```powershell
python src/generate_supplementary_data.py
```

Optional paths and seed:

```powershell
python src/generate_supplementary_data.py --input data/processed/cleaned_transactions.parquet --output data/processed/supplementary_transactions.parquet --seed 42
```

The script retains the source rows and adds clearly named illustrative context (age band, tenure, region, device/channel, trust and IP-risk scores) plus origin-account activity during prior hourly steps. Synthetic attributes are deterministic for a given account/transaction and seed. Prior-24-hour behavior uses steps in `(current_step - 24, current_step)`; all events in the current hour are excluded because the source has no within-hour ordering. This avoids fabricating same-hour chronology.

The script retains the source rows and creates the contextual examples required by the project announcement: customer account age, device/browser fingerprint, shipping and billing mismatch, failed payment attempts, IP-to-billing-country distance, and time-of-day behavior. It also adds prior transaction velocity. The generator uses explicit business assumptions and a fixed seed; it does not use `isFraud` to generate supplementary features. Prior-24-hour behavior uses steps in `(current_step - 24, current_step)`; same-hour transactions are excluded because the source has no within-hour ordering.

The generated values are simulations for coursework, not observed customer facts or validated population distributions. Their assumptions and rates should be reviewed and justified in the report. They can demonstrate the pipeline and feature engineering, but cannot support claims of model lift or business savings. Replace them with governed production sources before real decisioning.

## 4. Complete data dictionary

### Supplied transaction fields (11)

| Field | Type | Definition |
|---|---|---|
| `step` | integer | Hourly simulation index (1–743 in this extract); not a calendar timestamp. |
| `type` | category/string | Transaction type: `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, or `TRANSFER`. |
| `amount` | numeric | Transaction amount in dataset units; currency is unspecified. |
| `nameOrig` | string | Pseudonymous origin/customer account ID. High-cardinality identifier; exclude from direct model predictors unless specifically justified and safely encoded. |
| `oldbalanceOrg` | numeric | Origin account balance before the transaction. |
| `newbalanceOrig` | numeric | Origin account balance after the transaction. |
| `nameDest` | string | Pseudonymous destination account/merchant ID. High-cardinality identifier. |
| `oldbalanceDest` | numeric | Destination balance before the transaction. |
| `newbalanceDest` | numeric | Destination balance after the transaction. |
| `isFraud` | binary integer | Dataset fraud label (1 fraud, 0 otherwise); target/ground-truth proxy. Never use as a predictor. |
| `isFlaggedFraud` | binary integer | Existing system flag; a baseline outcome/decision field, not a predictor for a model intended to reproduce independent risk. |

### Engineered transaction feature fields

`transaction_features.parquet` has one row per source transaction, with row order preserved, target `isFraud`, and a chronological `partition`. It contains point-in-time-safe predictors and does not include raw account IDs or `isFlaggedFraud`.

| Field / family | Type | Definition |
|---|---|---|
| `step` | integer | Original hourly simulation index. |
| `simulated_day`, `simulated_hour` | integer | Derived indices: `((step - 1) // 24) + 1` and `(step - 1) % 24`; not calendar time. |
| `amount`, `amount_log1p` | numeric | Transaction amount in dataset units and `log(1 + amount)`. |
| `origin_balance_before`, `destination_balance_before` | numeric | Origin and destination balances before the transaction. |
| `origin_balance_zero_before`, `destination_balance_zero_before` | binary integer | 1 when the corresponding pre-transaction balance is zero. |
| `origin_transactions_prev_24h` | integer | Count of origin-account transactions at earlier steps in `(step - 24, step)`. |
| `origin_amount_prev_24h` | numeric | Sum of origin-account transaction amounts over the same earlier-step window. |
| `time_since_last_origin_transaction_steps` | integer | Difference from the most recent earlier distinct step with an origin transaction; `-1` means no earlier transaction was observed. This is a purchase-recency proxy because purchase events are not identified. |
| `no_prior_origin_transaction` | binary integer | 1 when the recency feature is `-1`. |
| `address_mismatch_flag`, `new_device_flag` | binary integer | Copies of generated shipping/billing mismatch and new-device indicators. These are synthetic context. |
| `synthetic_account_age_days`, `synthetic_ip_billing_distance_km`, `synthetic_hour_distance_from_usual`, `synthetic_failed_attempts_prev_24h` | numeric | Generated context or behavior as described in the supplementary field dictionary; prior failure count excludes the current hour. |
| `type_{CASH_IN,CASH_OUT,DEBIT,PAYMENT,TRANSFER}` | binary integer | One-hot transaction-type encoding. |
| `channel_{mobile_app,web_checkout,merchant_api}` | binary integer | One-hot encoding of synthetic channel. |
| `device_type_{mobile,desktop,tablet}` | binary integer | One-hot encoding of synthetic device type. |
| `browser_{Chrome,Safari,Firefox,Edge}` | binary integer | One-hot encoding of synthetic browser. |
| `billing_country_*`, `shipping_country_*`, `ip_country_*` | binary integer | One-hot encodings for the generated country categories `{US, GB, FR, DE, SG, AU, IN, VN}`. |
| `{type,channel,device_type,browser,billing_country,shipping_country,ip_country}_unknown` | binary integer | 1 if the source category is missing or outside the explicit encoding schema. |
| `{step, simulated_day, simulated_hour, amount, amount_log1p, origin_balance_before, destination_balance_before, origin_transactions_prev_24h, origin_amount_prev_24h, time_since_last_origin_transaction_steps, synthetic_account_age_days, synthetic_ip_billing_distance_km, synthetic_hour_distance_from_usual, synthetic_failed_attempts_prev_24h}_z` | float | Standardized value using training-period mean and population standard deviation; training period only. Scaling parameters are saved separately. |
| `isFraud` | binary integer | Target label, not a predictor. |
| `partition` | category/string | `train_period` through 80% of max step; `test_period` for later steps. |

Post-transaction balances, balance changes/residuals, contemporaneous `synthetic_payment_failure_events`, raw account identifiers, `isFlaggedFraud`, and retrospective account-profile fields are excluded from model predictors to reduce information leakage. Balance diagnostics remain available in the source/supplementary dataset for descriptive analysis.
### Supplementary fields generated by `src/generate_supplementary_data.py`

The original 11 PaySim columns are preserved as supplied. The added fields have three provenance classes: **real-derived** (computed only from supplied transaction data), **seeded synthetic** (generated deterministically from hash-based draws and stated business rules), and **mixed** (combines generated values with real transaction timing/activity).

| Field | Type | Unit / valid range | Provenance | Generation logic / assumption |
|---|---|---|---|---|
| `simulated_hour` | integer | hours; 0-23 | Real-derived | `(step - 1) % 24`; the source step is hourly and has no calendar timestamp. |
| `synthetic_account_age_days` | integer | days; 1-3,650 | Mixed | A seeded account-specific tenure is right-skewed toward newer accounts; elapsed days are calculated from the real `step` relative to the extract's latest step. |
| `synthetic_billing_country` | category/string | `{US, GB, FR, DE, SG, AU, IN, VN}` | Seeded synthetic | Stable country assigned per origin account using a seeded hash draw. |
| `synthetic_shipping_country` | category/string | same country set | Seeded synthetic | Normally equals generated billing country; 2.5% of transaction rows are assigned another country using a seeded draw. |
| `synthetic_shipping_billing_mismatch` | binary integer | 0 or 1 | Seeded synthetic | Derived from the generated shipping and billing country values; 1 when they differ. |
| `synthetic_ip_country` | category/string | same country set | Seeded synthetic | Normally equals generated billing country; 5% of transaction rows are assigned another country using a seeded draw. |
| `synthetic_ip_billing_distance_km` | float | kilometers; 0-about 20,000 | Seeded synthetic | Haversine distance between generated IP and billing country centroids; a country-level proxy, not precise IP geolocation. |
| `synthetic_device_fingerprint` | string | `dev-` plus 12 hex characters | Seeded synthetic | Stable hash-based default fingerprint per origin account; 7% of rows receive a generated new-device fingerprint. |
| `synthetic_is_new_device` | binary integer | 0 or 1 | Seeded synthetic | Seeded event draw; 1 when a row is assigned a new fingerprint. |
| `synthetic_browser` | category/string | `{Chrome, Safari, Firefox, Edge}` | Seeded synthetic | Browser assigned per transaction by a seeded hash draw. |
| `synthetic_device_type` | category/string | `{mobile, desktop, tablet}` | Seeded synthetic | Device type assigned per transaction by a seeded hash draw. |
| `synthetic_channel` | category/string | `{mobile_app, web_checkout, merchant_api}` | Seeded synthetic | 10% assigned merchant API; otherwise mobile devices use mobile app and desktop/tablet use web checkout. |
| `synthetic_customer_typical_hour` | integer | hours; 0-23 | Seeded synthetic | Stable typical hour assigned per origin account using a seeded hash draw. |
| `synthetic_hour_distance_from_usual` | integer | hours; 0-12 | Mixed | Circular distance between real-derived `simulated_hour` and generated typical hour. |
| `synthetic_off_hours` | binary integer | 0 or 1 | Real-derived | 1 if the real-derived simulated hour is before 06:00 or at/after 23:00. |
| `synthetic_payment_failure_events` | integer | events per row; 0-2 | Seeded synthetic | Seeded draw: base chance 2%, plus 10 percentage points for generated new device, 8 for generated address mismatch, and 4 when hour distance from usual is at least 8; a small share of positive rows contain a second retry. Does not use `isFraud`. |
| `synthetic_failed_attempts_prev_24h` | integer | event count; 0 or more | Mixed | Sum of generated failure events over the real `step` window `(step - 24, step)` for the same origin account; current-hour transactions excluded. |
| `origin_transactions_prev_24h` | integer | transactions; 0 or more | Real-derived | Count of supplied transactions for the origin account in `(step - 24, step)`; current-hour transactions excluded. |
| `origin_amount_prev_24h` | float | dataset monetary units; 0 or more | Real-derived | Sum of supplied origin-account amounts in the same prior-step window. Currency is unspecified. |
| `supplementary_data_is_synthetic` | binary integer | always 1 | Generator metadata | Constant marker indicating that the row contains generated supplementary fields; it is not a customer-risk feature. |

The seeded synthetic values are repeatable pseudo-random assignments, not observed customer facts or validated population distributions. The real-derived fields reflect only this dataset. Neither category alone validates that a signal predicts fraud.
### Aggregated outputs already present

| Dataset | Grain | Fields |
|---|---|---|
| `daily_type_kpis.parquet` | One row per `simulated_day`, `type` | `transaction_count`, `fraud_count`, `total_amount`, `fraud_amount`, `fraud_rate_pct`. |
| `origin_account_profiles.parquet` | One row per `nameOrig` | `transaction_count`, `total_amount`, `mean_amount`, `max_amount`, `first_step`, `last_step`, `transaction_type_count`, `recency_steps_at_extract_end`, `active_span_steps`, `average_transactions_per_active_step`. Retrospective full-period summary; not point-in-time safe for transaction scoring. |

`transaction_features.parquet` contains the existing engineered transaction fields and target. It excludes raw account IDs and `isFlaggedFraud`; see the field groups above.
