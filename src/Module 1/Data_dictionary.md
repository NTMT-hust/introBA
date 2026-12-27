# Payment data dictionary

One row represents one simulated transaction. The source is [Rupak Roy, Online Payments Fraud Detection Dataset, version 1](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset). Money uses the simulation's unspecified unit. There is no calendar date or verified customer profile.

## Generated context

Each transaction receives three additional fields. The generator in `prepare.py` uses NumPy's default random generator with seed 42. For each hour, in original row order, it draws all channels, then all device flags, then all failure counts. It never reads fraud labels, system flags or closing balances.

| Column | Data type | Unit and valid values | Generation and assumption |
|---|---|---|---|
| `channel` | string | access channel, web or mobile | Web with probability 0.45 for transfers and 0.25 otherwise. Mobile is the complement. Transfers may involve more account management on a larger screen. |
| `new_device` | integer | flag, 0 known or 1 new | Bernoulli probability 0.18 on web and 0.08 on mobile. A browser may lose its saved identity more often than an installed app. |
| `failed_attempts` | integer | failures in the current session before this request, 0 through 5 | Poisson mean 0.04 plus 0.20 for a new device and 0.03 for web. Unfamiliar devices can prompt extra checks. Values at least five are recorded as five. |

These rates are assumptions. A new device is a simulated session state, independent across rows given channel. The transfer mix can change a channel's fraud rate even though no label enters the generator.

## Original columns

| Column | Data type | Unit and range | Meaning and use |
|---|---|---|---|
| `step` | integer | hours, 1 to 743 | Orders the data and defines history, evaluation periods and hour in a cycle. The absolute hour is excluded. |
| `type` | string | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER | Operation at request time. |
| `amount` | decimal | simulation units, at least 0 | Requested amount, including zero-value records. |
| `nameOrig` | string | source identifier | Excluded. |
| `oldbalanceOrg` | decimal | simulation units, at least 0 | Sender balance before the request. Excluded. |
| `newbalanceOrig` | decimal | simulation units, at least 0 | Sender balance after the request. Excluded. |
| `nameDest` | string | recipient identifier | Key for counting earlier receipts. No identifier enters the classifier. |
| `oldbalanceDest` | decimal | simulation units, at least 0 | Recipient balance before the request. Excluded. |
| `newbalanceDest` | decimal | simulation units, at least 0 | Recipient balance after the request. Excluded. |
| `isFraud` | integer | 0 legitimate, 1 fraud | Target, renamed `label`. Only an outcome can supply this field. |
| `isFlaggedFraud` | integer | 0 or 1 | Existing system flag. Excluded to keep the comparison independent. |

## Derived fields

| Field | Type and range | Construction |
|---|---|---|
| `received_24h` | nonnegative integer, transactions | Count records to this recipient in hours h−24 through h−1. Missing prior history contributes zero. Never include the current hour. The API caller supplies this count. |
| `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` | binary, 0 or 1 | One indicator per operation, with CASH_IN as the all-zero reference. |
| `amount`, `received_24h` in the model matrix | real, at least 0 | Natural log of one plus the corresponding raw value. The API accepts original units. |
| `no_receipts` | binary, 0 or 1 | One if there are no recorded receipts in the preceding 24 complete hours. |
| `first_six` | binary, 0 or 1 | One for the first six steps of each 24-step cycle. |
| `hour_sin`, `hour_cos` | real, −1 through 1 | Sine and cosine of 2π times the zero-based hour in the cycle divided by 24. |
| `whole_units` | binary, 0 or 1 | One if the amount rounded to hundredths has no fractional units. |
| `web` | binary, 0 or 1 | One for web. Only the extended XGBoost model uses this, new device and failed attempts. |
| `band` | integer, 0 to 6 | EDA amount intervals with lower limits 0, 10,000, 50,000, 100,000, 250,000, 500,000 and 1,000,000. The last is open above. |
| `phase` | integer, 0 to 3 | Six-hour block within a 24-step cycle, starting with hours 1 through 6. |
| `score`, `threshold` | real, 0 to 1 | Model ranking score and validation-selected cutoff. The score is uncalibrated. |
| `alert`, `action` | binary indicator and string | A score at or above the cutoff gives 1 and review. Otherwise it gives 0 and approve. |

The API assigns a random 32-character hexadecimal `case_id` to connect each request to one outcome. All four balances are excluded following the [PaySim data warning](https://www.kaggle.com/datasets/ealaxi/paysim1) about canceled fraudulent transactions.
