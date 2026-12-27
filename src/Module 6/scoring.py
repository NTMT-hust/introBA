from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "output" / "Models" / "best_model.joblib"
SCALER_PATH = PROJECT_ROOT / "output" / "Features" / "feature_scaling_parameters.csv"
DEPLOY_DIR = PROJECT_ROOT / "output" / "Deployment"

TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
INPUTS = [
    "step", "type", "amount", "received_24h", "origin_tx_24h", "origin_amount_24h",
    "time_since_last_tx_steps", "channel", "new_device", "failed_attempts",
    "address_mismatch_flag",
]


@lru_cache(maxsize=1)
def bundle():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def scaler_params():
    df = pd.read_csv(SCALER_PATH)
    return {
        row["feature"]: (float(row["train_mean"]), float(row["train_std"]))
        for _, row in df.iterrows()
    }


def transform(df):
    params = scaler_params()
    phase = (df["step"].to_numpy(dtype=np.int16) - 1) % 24
    amt = df["amount"].to_numpy(dtype=np.float64)
    rec = df["received_24h"].to_numpy(dtype=np.float64)
    orig_amt = df["origin_amount_24h"].to_numpy(dtype=np.float64)
    tsl = df["time_since_last_tx_steps"].to_numpy(dtype=np.float64)

    x = pd.DataFrame(index=df.index)
    x["amount_log1p"] = np.log1p(amt)
    x["received_24h_log1p"] = np.log1p(rec)
    x["origin_tx_24h"] = df["origin_tx_24h"].to_numpy(dtype=np.float64)
    x["origin_amount_24h_log1p"] = np.log1p(orig_amt)
    x["time_since_last_tx_steps"] = tsl
    x["hour_sin"] = np.sin(phase * np.pi / 12)
    x["hour_cos"] = np.cos(phase * np.pi / 12)
    x["failed_attempts"] = df["failed_attempts"].to_numpy(dtype=np.float64)

    for col, (mean, std) in params.items():
        if col in x.columns:
            x[col] = (x[col] - mean) / (std if std else 1.0)

    x["first_six"] = (phase < 6).astype(np.float32)
    x["no_receipts"] = (rec == 0).astype(np.float32)
    x["whole_units"] = (np.rint(amt * 100) % 100 == 0).astype(np.float32)
    x["no_prior_tx"] = (tsl < 0).astype(np.float32)
    x["new_device_flag"] = df["new_device"].to_numpy(dtype=np.float32)
    x["address_mismatch_flag"] = df["address_mismatch_flag"].to_numpy(dtype=np.float32)
    x["channel_web"] = df["channel"].astype("string").eq("web").to_numpy(dtype=np.float32)

    tx_type = df["type"].astype("string")
    for t in TYPES[1:]:
        x[f"type_{t}"] = tx_type.eq(t).to_numpy(dtype=np.float32)

    return x.astype(np.float32)


def score(record):
    b = bundle()
    model, cols, threshold = b["model"], b["features"], float(b["threshold"])
    row = transform(pd.DataFrame([record], columns=INPUTS))[cols]
    value = float(model.predict_proba(row)[0, 1])
    return {
        "score": value,
        "threshold": threshold,
        "action": "review" if value >= threshold else "approve",
        "model": b.get("model_name", "model"),
    }
