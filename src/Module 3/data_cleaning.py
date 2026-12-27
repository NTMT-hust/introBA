from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    "channel", "new_device", "failed_attempts", "address_mismatch_flag",
]
PROFILE_DTYPES = {
    "step": "int16", "type": "category", "amount": "float64", "nameOrig": "category",
    "oldbalanceOrg": "float64", "newbalanceOrig": "float64", "nameDest": "category",
    "oldbalanceDest": "float64", "newbalanceDest": "float64", "isFraud": "int8",
    "isFlaggedFraud": "int8", "channel": "category", "new_device": "int8",
    "failed_attempts": "int8", "address_mismatch_flag": "int8",
}
OUTPUT_DTYPES = {
    **PROFILE_DTYPES,
    "type": "string", "nameOrig": "string", "nameDest": "string", "channel": "string",
}
VALID_TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"}
VALID_CHANNELS = {"web", "mobile"}
TOLERANCE = 0.01
CHUNK_SIZE = 250_000


def clean(data_path, out_dir):
    data_path, out_dir = Path(data_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_path = out_dir / "cleaned_transactions.csv"

    n_rows = missing_rows = fraud_count = 0
    amount_total = 0.0
    missing = pd.Series(0, index=COLUMNS, dtype="int64")
    keys = [
        "amount_nonnegative", "step_positive", "type_raw_valid", "type_normalized", "type_valid",
        "channel_raw_valid", "channel_normalized", "channel_valid", "fraud_binary", "flag_binary",
        "new_device_binary", "mismatch_binary", "failed_attempts_valid", "balances_nonnegative",
        "origin_id_valid", "dest_id_valid", "origin_applicable", "origin_reconciled",
        "dest_applicable", "dest_reconciled",
    ]
    counts = {k: 0 for k in keys}
    hash_parts, amount_parts = [], []

    for chunk in pd.read_csv(data_path, usecols=COLUMNS, dtype=PROFILE_DTYPES, chunksize=CHUNK_SIZE):
        n_rows += len(chunk)
        missing_rows += int(chunk.isna().any(axis=1).sum())
        missing += chunk.isna().sum()

        fp = chunk.copy()
        for col in ("type", "nameOrig", "nameDest", "channel"):
            fp[col] = fp[col].astype("string")
        hash_parts.append(pd.util.hash_pandas_object(fp, index=False).to_numpy(dtype="uint64"))

        amount = chunk["amount"]
        amount_parts.append(amount.to_numpy(copy=True))
        counts["amount_nonnegative"] += int(amount.ge(0).sum())
        counts["step_positive"] += int(chunk["step"].gt(0).sum())

        raw_type = chunk["type"].astype("string")
        canon_type = raw_type.str.strip().str.upper()
        counts["type_raw_valid"] += int(raw_type.isin(VALID_TYPES).sum())
        counts["type_normalized"] += int(raw_type.ne(canon_type).sum())
        counts["type_valid"] += int(canon_type.isin(VALID_TYPES).sum())

        raw_ch = chunk["channel"].astype("string")
        canon_ch = raw_ch.str.strip().str.lower()
        counts["channel_raw_valid"] += int(raw_ch.isin(VALID_CHANNELS).sum())
        counts["channel_normalized"] += int(raw_ch.ne(canon_ch).sum())
        counts["channel_valid"] += int(canon_ch.isin(VALID_CHANNELS).sum())

        counts["fraud_binary"] += int(chunk["isFraud"].isin([0, 1]).sum())
        counts["flag_binary"] += int(chunk["isFlaggedFraud"].isin([0, 1]).sum())
        counts["new_device_binary"] += int(chunk["new_device"].isin([0, 1]).sum())
        counts["mismatch_binary"] += int(chunk["address_mismatch_flag"].isin([0, 1]).sum())
        counts["failed_attempts_valid"] += int(chunk["failed_attempts"].between(0, 5).sum())
        counts["balances_nonnegative"] += int(
            chunk[["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]].ge(0).all(axis=1).sum()
        )
        counts["origin_id_valid"] += int(chunk["nameOrig"].astype("string").str.startswith("C").sum())
        counts["dest_id_valid"] += int(chunk["nameDest"].astype("string").str.startswith(("C", "M")).sum())

        origin = canon_type.isin(["TRANSFER", "CASH_OUT"])
        counts["origin_applicable"] += int(origin.sum())
        counts["origin_reconciled"] += int(
            (origin & (chunk["oldbalanceOrg"] - amount - chunk["newbalanceOrig"]).abs().le(TOLERANCE)).sum()
        )
        dest = canon_type.isin(["TRANSFER", "CASH_IN"])
        counts["dest_applicable"] += int(dest.sum())
        counts["dest_reconciled"] += int(
            (dest & (chunk["oldbalanceDest"] + amount - chunk["newbalanceDest"]).abs().le(TOLERANCE)).sum()
        )

        fraud_count += int(chunk["isFraud"].sum())
        amount_total += float(amount.sum())

    dup_before = n_rows - int(np.unique(np.concatenate(hash_parts)).size)
    amount_all = np.concatenate(amount_parts)
    p999 = float(np.quantile(amount_all, 0.999))
    outliers_p999 = int((amount_all > p999).sum())

    if clean_path.exists():
        clean_path.unlink()
    write_header = True
    after_rows = missing_after = missing_rows_after = type_valid_after = ch_valid_after = fraud_after = 0
    amount_after = 0.0
    hash_after_parts = []

    for chunk in pd.read_csv(data_path, usecols=COLUMNS, dtype=OUTPUT_DTYPES, chunksize=CHUNK_SIZE):
        chunk["type"] = chunk["type"].str.strip().str.upper()
        chunk["channel"] = chunk["channel"].str.strip().str.lower()

        missing_after += int(chunk.isna().sum().sum())
        missing_rows_after += int(chunk.isna().any(axis=1).sum())
        type_valid_after += int(chunk["type"].isin(VALID_TYPES).sum())
        ch_valid_after += int(chunk["channel"].isin(VALID_CHANNELS).sum())
        hash_after_parts.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype="uint64"))

        chunk.to_csv(clean_path, mode="w" if write_header else "a", header=write_header, index=False)
        write_header = False

        after_rows += len(chunk)
        fraud_after += int(chunk["isFraud"].sum())
        amount_after += float(chunk["amount"].sum())

    dup_after = after_rows - int(np.unique(np.concatenate(hash_after_parts)).size)

    before_after = pd.DataFrame(
        [
            ["Rows", n_rows, after_rows],
            ["Rows with missing cells", missing_rows, missing_rows_after],
            ["Missing cells", int(missing.sum()), missing_after],
            ["Duplicate fingerprints", dup_before, dup_after],
            ["Invalid types", n_rows - counts["type_raw_valid"], n_rows - type_valid_after],
            ["Types normalized", counts["type_normalized"], 0],
            ["Invalid channels", n_rows - counts["channel_raw_valid"], n_rows - ch_valid_after],
            ["Channels normalized", counts["channel_normalized"], 0],
            ["Amounts > p99.9", outliers_p999, outliers_p999],
            ["Fraud cases", fraud_count, fraud_after],
            ["Amount sum", amount_total, amount_after],
        ],
        columns=["Metric", "Before", "After"],
    )
    before_after["Change"] = before_after["After"] - before_after["Before"]
    before_after.to_csv(out_dir / "cleansing_before_after.csv", index=False)

    audit = pd.DataFrame(
        [
            ["missing_cells", int(missing.sum())],
            ["duplicate_fingerprints", dup_before],
            ["type_normalized", counts["type_normalized"]],
            ["type_invalid", n_rows - counts["type_valid"]],
            ["channel_normalized", counts["channel_normalized"]],
            ["channel_invalid", n_rows - counts["channel_valid"]],
            ["negative_amounts", n_rows - counts["amount_nonnegative"]],
            ["nonpositive_steps", n_rows - counts["step_positive"]],
            ["invalid_flags_or_balances", (n_rows - counts["fraud_binary"]) + (n_rows - counts["flag_binary"])
             + (n_rows - counts["new_device_binary"]) + (n_rows - counts["mismatch_binary"])
             + (n_rows - counts["failed_attempts_valid"]) + (n_rows - counts["balances_nonnegative"])],
            ["malformed_ids", (n_rows - counts["origin_id_valid"]) + (n_rows - counts["dest_id_valid"])],
            ["amounts_above_p999", outliers_p999],
            ["balance_mismatches", (counts["origin_applicable"] - counts["origin_reconciled"])
             + (counts["dest_applicable"] - counts["dest_reconciled"])],
        ],
        columns=["check", "count"],
    )
    audit.to_csv(out_dir / "cleansing_audit.csv", index=False)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    clean(project_root / "output" / "Data" / "full_dataset.csv", project_root / "output" / "Cleaning")
