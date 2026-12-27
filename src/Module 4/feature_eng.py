import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

USE_COLS = [
    "step", "type", "amount", "nameOrig", "nameDest", "isFraud",
    "channel", "new_device", "failed_attempts", "address_mismatch_flag",
]
DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "nameDest": "string",
    "isFraud": "int8",
    "channel": "category",
    "new_device": "int8",
    "failed_attempts": "int8",
    "address_mismatch_flag": "int8",
}
TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
SCALE_COLS = [
    "amount_log1p", "received_24h_log1p", "origin_tx_24h", "origin_amount_24h_log1p",
    "time_since_last_tx_steps", "hour_sin", "hour_cos", "failed_attempts",
]
BINARY_COLS = [
    "first_six", "no_receipts", "whole_units", "no_prior_tx",
    "new_device_flag", "address_mismatch_flag", "channel_web",
]
ONEHOT_COLS = [f"type_{t}" for t in TYPES[1:]]


def build_features(data_path, out_dir):
    data_path, out_dir = Path(data_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, usecols=USE_COLS, dtype=DTYPES)
    n = len(df)

    received_24h = np.zeros(n, dtype=np.int32)
    origin_tx_24h = np.zeros(n, dtype=np.int32)
    origin_amount_24h = np.zeros(n, dtype=np.float64)
    time_since_last = np.full(n, -1, dtype=np.int16)

    history = deque()
    dest_counts = Counter()
    orig_counts = Counter()
    orig_amounts = Counter()
    last_step = {}

    for h, grp in df.groupby("step", sort=False):
        while history and history[0][0] < h - 24:
            _, old_dest, old_orig, old_amt = history.popleft()
            for k, v in old_dest.items():
                dest_counts[k] -= v
                if dest_counts[k] == 0:
                    del dest_counts[k]
            for k, v in old_orig.items():
                orig_counts[k] -= v
                if orig_counts[k] == 0:
                    del orig_counts[k]
            for k, v in old_amt.items():
                orig_amounts[k] -= v
                if orig_amounts[k] <= 0.0:
                    del orig_amounts[k]

        idx = grp.index.to_numpy()
        orig = grp["nameOrig"].to_numpy()
        dest = grp["nameDest"].to_numpy()
        amt = grp["amount"].to_numpy()

        received_24h[idx] = np.fromiter((dest_counts.get(k, 0) for k in dest), dtype=np.int32, count=len(idx))
        origin_tx_24h[idx] = np.fromiter((orig_counts.get(k, 0) for k in orig), dtype=np.int32, count=len(idx))
        origin_amount_24h[idx] = np.fromiter((orig_amounts.get(k, 0.0) for k in orig), dtype=np.float64, count=len(idx))
        time_since_last[idx] = np.fromiter(
            (h - last_step[k] if k in last_step else -1 for k in orig), dtype=np.int16, count=len(idx)
        )

        cur_dest = Counter(dest)
        cur_orig = Counter(orig)
        cur_amt = Counter()
        for k, a in zip(orig, amt):
            cur_amt[k] += float(a)
            last_step[k] = int(h)
        dest_counts.update(cur_dest)
        orig_counts.update(cur_orig)
        orig_amounts.update(cur_amt)
        history.append((int(h), cur_dest, cur_orig, cur_amt))

    phase = (df["step"].to_numpy(dtype=np.int16) - 1) % 24
    feat = pd.DataFrame(index=df.index)
    feat["step"] = df["step"].astype(np.int16)
    feat["amount_log1p"] = np.log1p(df["amount"].to_numpy()).astype(np.float32)
    feat["received_24h_log1p"] = np.log1p(received_24h).astype(np.float32)
    feat["origin_tx_24h"] = origin_tx_24h.astype(np.float32)
    feat["origin_amount_24h_log1p"] = np.log1p(origin_amount_24h).astype(np.float32)
    feat["time_since_last_tx_steps"] = time_since_last.astype(np.float32)
    feat["hour_sin"] = np.sin(phase * np.pi / 12).astype(np.float32)
    feat["hour_cos"] = np.cos(phase * np.pi / 12).astype(np.float32)
    feat["failed_attempts"] = df["failed_attempts"].astype(np.float32)

    feat["first_six"] = (phase < 6).astype(np.int8)
    feat["no_receipts"] = (received_24h == 0).astype(np.int8)
    feat["whole_units"] = (np.rint(df["amount"].to_numpy() * 100) % 100 == 0).astype(np.int8)
    feat["no_prior_tx"] = (time_since_last < 0).astype(np.int8)
    feat["new_device_flag"] = df["new_device"].to_numpy(dtype=np.int8)
    feat["address_mismatch_flag"] = df["address_mismatch_flag"].to_numpy(dtype=np.int8)
    feat["channel_web"] = df["channel"].astype("string").eq("web").to_numpy(dtype=np.int8)

    tx_type = df["type"].astype("string")
    for t in TYPES[1:]:
        feat[f"type_{t}"] = tx_type.eq(t).to_numpy(dtype=np.int8)

    feat["isFraud"] = df["isFraud"].to_numpy(dtype=np.int8)
    cutoff_step = int(np.floor(int(feat["step"].max()) * 0.8))
    train_mask = feat["step"].le(cutoff_step).to_numpy()
    feat["partition"] = np.where(train_mask, "train", "test")
    del df

    scaler_rows = []
    for col in SCALE_COLS:
        vals = feat.loc[train_mask, col].to_numpy(dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std(ddof=0))
        if not np.isfinite(std) or std == 0.0:
            std = 1.0
        feat[col] = ((feat[col].to_numpy(dtype=np.float64) - mean) / std).astype(np.float32)
        scaler_rows.append({"feature": col, "train_mean": mean, "train_std": std, "cutoff_step": cutoff_step})
    pd.DataFrame(scaler_rows).to_csv(out_dir / "feature_scaling_parameters.csv", index=False)

    y_all = feat["isFraud"].to_numpy(dtype=np.int8)
    train_idx = np.flatnonzero(train_mask)
    pos_idx = train_idx[y_all[train_idx] == 1]
    neg_idx = train_idx[y_all[train_idx] == 0]

    class_weights = {
        "0": float(len(train_idx) / (2 * len(neg_idx))),
        "1": float(len(train_idx) / (2 * len(pos_idx))),
    }
    (out_dir / "class_weights.json").write_text(json.dumps(class_weights, indent=2), encoding="utf-8")

    rng = np.random.default_rng(42)
    neg_sample = rng.choice(neg_idx, size=min(200_000, len(neg_idx)), replace=False)
    sample_idx = np.concatenate([pos_idx, neg_sample])
    rng.shuffle(sample_idx)

    predictors = SCALE_COLS + BINARY_COLS + ONEHOT_COLS
    discrete = np.array([c in BINARY_COLS or c in ONEHOT_COLS for c in predictors], dtype=bool)
    mi = mutual_info_classif(
        feat.iloc[sample_idx][predictors].to_numpy(dtype=np.float64),
        y_all[sample_idx],
        discrete_features=discrete,
        random_state=42,
    )
    ranking = pd.DataFrame({"feature": predictors, "mutual_information": mi}).sort_values(
        "mutual_information", ascending=False, ignore_index=True
    )
    ranking.to_csv(out_dir / "feature_selection_ranking.csv", index=False)

    selected = ranking.loc[ranking["mutual_information"] > 0, "feature"].head(15).tolist()
    (out_dir / "selected_features.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    feat.iloc[sample_idx][selected + ["isFraud"]].to_csv(out_dir / "train_undersampled.csv", index=False)

    out_csv = out_dir / "transaction_features.csv"
    if out_csv.exists():
        out_csv.unlink()
    keep_cols = ["step", "partition"] + selected + ["isFraud"]
    for start in range(0, n, 250_000):
        feat.iloc[start:start + 250_000][keep_cols].to_csv(
            out_csv, mode="w" if start == 0 else "a", header=(start == 0), index=False
        )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    build_features(
        project_root / "output" / "Cleaning" / "cleaned_transactions.csv",
        project_root / "output" / "Features",
    )
