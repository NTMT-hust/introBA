# Data Cleaning Decisions

- **Input:** `output/Data/full_dataset.csv` (unchanged)
- **Outputs:**
  - `output/Cleaning/cleaned_transactions.csv` — cleaned dataset (chunk-processed CSV)
  - `output/Cleaning/cleansing_before_after.csv` — row, label, amount, validity, and outlier comparison
  - `output/Cleaning/cleansing_audit.csv` — rule check counts
- **Implementation:** `src/Module 3/data_cleaning.py`

## Cleaning Rules and Rationale

| Issue | Dimension | Treatment | Rationale |
|---|---|---|---|
| Missing values | Completeness | Count per column and per row; **retain** without imputation or row deletion. | Avoid introducing synthetic assumptions before confirming whether missingness is systematic or informative. |
| Exact duplicate rows | Uniqueness | Hash full rows (`uint64` fingerprints) and count duplicates; **retain** all rows. | The dataset has no transaction ID or true timestamp (`step` is an hourly index), so identical rows cannot be proven to be business duplicates. |
| Transaction `type` formatting | Validity | Trim whitespace and uppercase (`str.strip().str.upper()`); check against `{PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN}`. | Fixes harmless casing/whitespace noise while leaving unknown labels unmapped for review. |
| `channel` formatting | Validity | Trim whitespace and lowercase (`str.strip().str.lower()`); check against `{web, mobile}`. | Standardizes generated channel values without guessing unknown categories. |
| Numeric & domain bounds | Validity | Count `amount < 0`, `step <= 0`, negative balances, `received_24h < 0`, non-binary flags (`isFraud`, `isFlaggedFraud`, `new_device`), and `failed_attempts` outside `0..5`; **retain** for review. | Domain violations are audited rather than silently overwritten without source evidence. |
| Account ID format | Validity | Verify `nameOrig` starts with `C` and `nameDest` starts with `C` or `M`; **retain** failures for review. | Preserves raw identifiers while flagging schema drift. |
| Extreme amounts (`> p99.9`) | Anomaly review | Compute `p99.9` across the full dataset and count rows above it; **retain** original values. | High-value transactions are strong fraud signals and must not be clipped or dropped. |
| Balance reconciliation | Consistency | Check `|oldbalanceOrg - amount - newbalanceOrig| <= 0.01` (`TRANSFER`, `CASH_OUT`) and `|oldbalanceDest + amount - newbalanceDest| <= 0.01` (`TRANSFER`, `CASH_IN`); **retain** mismatches. | PaySim balance discrepancies frequently occur on fraudulent/canceled transactions and should not be overwritten or filtered out. |
| Schema & output format | Storage / Types | Enforce consistent numeric/string dtypes during chunked processing (`250,000` rows/chunk) and write directly to CSV. | Keeps memory bounded on ~6.36M rows and guarantees row count, fraud count, and total amount remain unchanged. |

## Before vs. After Comparison

Measured from `output/Cleaning/cleansing_before_after.csv` (`output/Data/full_dataset.csv` vs. `output/Cleaning/cleaned_transactions.csv`):

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Rows | 6,362,620 | 6,362,620 | 0 |
| Rows with missing cells | 0 | 0 | 0 |
| Missing cells | 0 | 0 | 0 |
| Duplicate fingerprints | 0 | 0 | 0 |
| Invalid types | 0 | 0 | 0 |
| Types normalized | 0 | 0 | 0 |
| Invalid channels | 0 | 0 | 0 |
| Channels normalized | 0 | 0 | 0 |
| Amounts > p99.9 (retained) | 6,363 | 6,363 | 0 |
| Fraud cases | 8,213 | 8,213 | 0 |
| Amount sum | 1,144,392,944,759.77 | 1,144,392,944,759.77 | 0.00 |

## Audit Check Summary

Measured from `output/Cleaning/cleansing_audit.csv`:

| Check | Count | Decision |
|---|---:|---|
| Missing cells | 0 | No imputation or row removal needed |
| Exact duplicate fingerprints | 0 | None observed |
| Transaction types normalized / invalid | 0 / 0 | Already canonical and valid |
| Channels normalized / invalid | 0 / 0 | Already canonical and valid |
| Negative amounts / nonpositive steps | 0 / 0 | All within valid range |
| Invalid flags, balances, or context fields | 0 | All within valid domain |
| Malformed account IDs | 0 | All match `C` / `M` prefixes |
| Amounts above p99.9 | 6,363 | Retained for anomaly/fraud review |
| Balance reconciliation mismatches | 4,020,146 | Retained; balances not overwritten |

