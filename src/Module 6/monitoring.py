import json

import numpy as np
import pandas as pd

from scoring import DEPLOY_DIR, TYPES

CUTS = [1_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
FIELDS = {"amount": len(CUTS) + 1, "type": len(TYPES), "new_device": 2}


def counts(df):
    bins = {
        "amount": np.searchsorted(CUTS, df["amount"], side="right"),
        "type": pd.Categorical(df["type"], categories=TYPES).codes,
        "new_device": df["new_device"].to_numpy(dtype=int),
    }
    return {k: np.bincount(v, minlength=FIELDS[k]) for k, v in bins.items()}


def outcomes(df):
    known = df.loc[df["label"].notna()]
    pos = known["label"].eq(1)
    alert = known["alert"].eq(1)
    return np.array([len(known), pos.sum(), alert.sum(), (pos & alert).sum()], dtype=int)


def psi(ref, cur):
    p, q = np.asarray(ref, dtype=float) + 0.5, np.asarray(cur, dtype=float) + 0.5
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def report(ref, now, totals):
    n = int(now["amount"].sum())
    labeled, positives, alerts, tp = map(int, totals)
    precision = tp / alerts if alerts else None
    recall = tp / positives if positives else None
    shifts = {k + "_psi": psi(ref[k], now[k]) if n else None for k in FIELDS}
    drift = performance = "wait"
    if n >= 200:
        drift = "check" if max(shifts.values()) >= 0.20 else "ok"
    if n and labeled / n >= 0.90:
        if (alerts >= 50 and precision < 0.05) or (positives >= 50 and recall < 0.25):
            performance = "check"
        elif min(alerts, positives) >= 50:
            performance = "ok"
    return dict(
        n=n, labeled=labeled, positives=positives, alerts=alerts, tp=tp,
        fp=alerts - tp, fn=positives - tp, precision=precision, recall=recall,
        **shifts, drift=drift, performance=performance,
    )


def empty():
    return {k: np.zeros(size, dtype=int) for k, size in FIELDS.items()}


def read_reference():
    return json.loads((DEPLOY_DIR / "reference.json").read_text(encoding="utf-8"))


def read_replay():
    return pd.read_csv(DEPLOY_DIR / "replay.csv")


def live_report(df, reference):
    if df.empty:
        return report(reference, empty(), [0] * 4)
    window = df.tail(500)
    return report(reference, counts(window), outcomes(window))
