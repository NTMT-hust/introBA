"""Generate the project's required synthetic e-commerce context features.

Usage from the project root:
    python src/generate_supplementary_data.py

All added fields are simulated. They demonstrate feature engineering and do not
represent real customers, measured fraud signals, or validated population data.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


COUNTRY_CENTROIDS = {
    "US": (39.0, -98.0), "GB": (55.0, -3.0), "FR": (46.0, 2.0),
    "DE": (51.0, 10.0), "SG": (1.35, 103.8), "AU": (-25.0, 133.0),
    "IN": (21.0, 78.0), "VN": (16.0, 108.0),
}
COUNTRIES = np.array(list(COUNTRY_CENTROIDS))
COUNTRY_COORDS = np.array(list(COUNTRY_CENTROIDS.values()), dtype="float64")


def _stable_uniform(values: pd.Series, salt: str, seed: int) -> np.ndarray:
    """Return deterministic uniform values in [0, 1), independent of row order."""
    salted = values.astype("string") + f"|{salt}|{seed}"
    hashed = pd.util.hash_pandas_object(salted, index=False).to_numpy(dtype="uint64")
    return (hashed >> np.uint64(11)).astype("float64") / float(1 << 53)


def _prior_24h_sum(df: pd.DataFrame, entity: str, value: str) -> np.ndarray:
    """Sum earlier-step values in (step - 24, step); current hour is excluded."""
    ids, _ = pd.factorize(df[entity], sort=False)
    steps = df["step"].to_numpy(dtype=np.int64)
    values = df[value].to_numpy(dtype=np.float64)
    stride = int(steps.max()) + 26
    keys = ids.astype(np.int64) * stride + steps
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    group_keys, starts = np.unique(sorted_keys, return_index=True)
    sums = np.add.reduceat(values[order], starts)
    prefix = np.concatenate(([0.0], np.cumsum(sums, dtype=np.float64)))
    lower_key = ids.astype(np.int64) * stride + (steps - 24)
    upper_key = ids.astype(np.int64) * stride + steps
    lower = np.searchsorted(group_keys, lower_key, side="right")
    upper = np.searchsorted(group_keys, upper_key, side="left")
    return prefix[upper] - prefix[lower]


def _haversine_km(origin: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """Great-circle distances between country-centroid latitude/longitude pairs."""
    lat1, lon1 = np.radians(origin[:, 0]), np.radians(origin[:, 1])
    lat2, lon2 = np.radians(destination[:, 0]), np.radians(destination[:, 1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0, 1 - a)))


def add_synthetic_context(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    required = {"step", "amount", "type", "nameOrig", "nameDest"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Input contains no transactions")
    out = df.copy()

    # The PaySim step is hourly; these are simulation hours, not clock timestamps.
    out["simulated_hour"] = ((out["step"].astype("int64") - 1) % 24).astype("int8")
    step = out["step"].astype("string")
    txn_key = (out["nameOrig"].astype("string") + "|" + step + "|" +
               out["type"].astype("string") + "|" + out["amount"].round(2).astype("string"))

    # Stable customer attributes. Tenure is right-skewed toward newer accounts,
    # with support bounded to 1-3650 days (a 10-year illustrative book).
    customer_u = _stable_uniform(out["nameOrig"], "customer", seed)
    tenure_at_end = 1 + np.floor(3649 * customer_u ** 1.8)
    elapsed_days = ((int(out["step"].max()) - out["step"].to_numpy(dtype="int64")) / 24)
    tenure_at_event = np.maximum(1, tenure_at_end - np.floor(elapsed_days))
    out["synthetic_account_age_days"] = tenure_at_event.astype("int16")
    country_u = _stable_uniform(out["nameOrig"], "billing-country", seed)
    customer_country_idx = np.minimum((country_u * len(COUNTRIES)).astype(int), len(COUNTRIES) - 1)
    billing_country = COUNTRIES[customer_country_idx]
    out["synthetic_billing_country"] = billing_country

    # Shipping country normally matches billing; a small, explicit share differs.
    ship_u = _stable_uniform(txn_key, "shipping-country", seed)
    ship_alt_idx = np.minimum((ship_u * (len(COUNTRIES) - 1)).astype(int), len(COUNTRIES) - 2)
    ship_alt_idx += ship_alt_idx >= customer_country_idx
    shipping_country = billing_country.copy()
    ship_mismatch = _stable_uniform(txn_key, "shipping-mismatch", seed) < 0.025
    shipping_country[ship_mismatch] = COUNTRIES[ship_alt_idx[ship_mismatch]]
    out["synthetic_shipping_country"] = shipping_country
    out["synthetic_shipping_billing_mismatch"] = ship_mismatch.astype("int8")

    # IP usually resolves to billing country; 5% of events use another country.
    ip_alt_idx = np.minimum((_stable_uniform(txn_key, "ip-country", seed) *
                            (len(COUNTRIES) - 1)).astype(int), len(COUNTRIES) - 2)
    ip_alt_idx += ip_alt_idx >= customer_country_idx
    ip_country = billing_country.copy()
    ip_mismatch = _stable_uniform(txn_key, "ip-mismatch", seed) < 0.05
    ip_country[ip_mismatch] = COUNTRIES[ip_alt_idx[ip_mismatch]]
    out["synthetic_ip_country"] = ip_country
    country_positions = {country: i for i, country in enumerate(COUNTRIES)}
    bill_coords = COUNTRY_COORDS[[country_positions[c] for c in billing_country]]
    ip_coords = COUNTRY_COORDS[[country_positions[c] for c in ip_country]]
    out["synthetic_ip_billing_distance_km"] = _haversine_km(ip_coords, bill_coords).round(1)

    # Each account has one usual device. 7% of transactions use a new fingerprint.
    device_u = _stable_uniform(txn_key, "new-device", seed)
    new_device = device_u < 0.07
    account_hash = out["nameOrig"].astype("string").map(
        lambda v: hashlib.sha256(f"{seed}|device|{v}".encode()).hexdigest()[:12]
    )
    txn_hash = txn_key.map(lambda v: hashlib.sha256(f"{seed}|new-device|{v}".encode()).hexdigest()[:12])
    out["synthetic_device_fingerprint"] = np.where(new_device, "dev-" + txn_hash, "dev-" + account_hash)
    out["synthetic_is_new_device"] = new_device.astype("int8")
    browser_values = np.array(["Chrome", "Safari", "Firefox", "Edge"])
    browser_idx = np.minimum((_stable_uniform(txn_key, "browser", seed) * 4).astype(int), 3)
    out["synthetic_browser"] = browser_values[browser_idx]
    device_values = np.array(["mobile", "desktop", "tablet"])
    device_idx = np.minimum((_stable_uniform(txn_key, "device-type", seed) * 3).astype(int), 2)
    out["synthetic_device_type"] = device_values[device_idx]
    channel_u = _stable_uniform(txn_key, "channel", seed)
    out["synthetic_channel"] = np.where(
        channel_u < 0.10, "merchant_api",
        np.where(device_values[device_idx] == "mobile", "mobile_app", "web_checkout"),
    )

    # Simulated account routine and time-of-day deviation.
    usual_hour = np.minimum((_stable_uniform(out["nameOrig"], "usual-hour", seed) * 24).astype(int), 23)
    hour = out["simulated_hour"].to_numpy(dtype=np.int16)
    hour_distance = np.abs(hour - usual_hour)
    hour_distance = np.minimum(hour_distance, 24 - hour_distance)
    out["synthetic_customer_typical_hour"] = usual_hour.astype("int8")
    out["synthetic_hour_distance_from_usual"] = hour_distance.astype("int8")
    out["synthetic_off_hours"] = ((hour < 6) | (hour >= 23)).astype("int8")

    # A synthetic failed-payment count is generated per event. New devices,
    # address mismatch, and unusual hours raise its probability by stated rules.
    failure_probability = (0.02 + 0.10 * new_device +
                           0.08 * ship_mismatch + 0.04 * (hour_distance >= 8))
    fail_u = _stable_uniform(txn_key, "payment-failure", seed)
    # A small fraction of failure-generating events contain a second retry.
    failure_events = np.where(fail_u < failure_probability,
                              1 + (fail_u < failure_probability * 0.10), 0).astype("int8")
    out["synthetic_payment_failure_events"] = failure_events
    out["synthetic_failed_attempts_prev_24h"] = _prior_24h_sum(
        out.assign(_failure_event=failure_events), "nameOrig", "_failure_event"
    ).astype("int16")

    # Behavioral velocity from observed rows, available before the current hour.
    out["origin_transactions_prev_24h"] = _prior_24h_sum(
        out.assign(_event_count=1), "nameOrig", "_event_count"
    ).astype("int32")
    out["origin_amount_prev_24h"] = _prior_24h_sum(out, "nameOrig", "amount")
    out["supplementary_data_is_synthetic"] = np.ones(len(out), dtype="int8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/cleaned_transactions.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/supplementary_transactions.parquet"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = pd.read_parquet(args.input)
    result = add_synthetic_context(frame, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False, compression="zstd")
    print(f"Wrote {len(result):,} rows and {result.shape[1]} columns to {args.output}")
    print("Generated context is simulated; replace it with governed production data before decision use.")


if __name__ == "__main__":
    main()
