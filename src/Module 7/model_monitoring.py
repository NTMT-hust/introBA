import json
import sys
from collections import Counter, deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "Module 6"))

from monitoring import FIELDS, counts, empty, outcomes, report
from scoring import DEPLOY_DIR, INPUTS, bundle, transform

PSI_LIMIT = 0.20
PRECISION_FLOOR = 0.05
RECALL_FLOOR = 0.25
MIN_COVERAGE = 0.90
MIN_SAMPLES = 50


def build_replay_artifacts(cleaned_csv, cutoff_step, deploy_dir):
    deploy_dir = Path(deploy_dir)
    deploy_dir.mkdir(parents=True, exist_ok=True)

    b = bundle()
    model, cols, threshold = b["model"], b["features"], float(b["threshold"])

    use_cols = [
        "step", "type", "amount", "nameOrig", "nameDest", "isFraud",
        "channel", "new_device", "failed_attempts", "address_mismatch_flag",
    ]
    dtypes = {
        "step": "int16", "type": "category", "amount": "float64", "nameOrig": "string",
        "nameDest": "string", "isFraud": "int8", "channel": "category",
        "new_device": "int8", "failed_attempts": "int8", "address_mismatch_flag": "int8",
    }

    df = pd.read_csv(cleaned_csv, usecols=use_cols, dtype=dtypes)
    ref, hist, labels = empty(), {}, {}
    test_rows = []

    history = deque()
    dest_counts, orig_counts, orig_amounts = Counter(), Counter(), Counter()
    last_step = {}

    for h, grp in df.groupby("step", sort=False):
        h = int(h)
        while history and history[0][0] < h - 24:
            _, old_d, old_o, old_a = history.popleft()
            for k, v in old_d.items():
                dest_counts[k] -= v
                if dest_counts[k] == 0:
                    del dest_counts[k]
            for k, v in old_o.items():
                orig_counts[k] -= v
                if orig_counts[k] == 0:
                    del orig_counts[k]
            for k, v in old_a.items():
                orig_amounts[k] -= v
                if orig_amounts[k] <= 0.0:
                    del orig_amounts[k]

        orig = grp["nameOrig"].to_numpy()
        dest = grp["nameDest"].to_numpy()
        amt = grp["amount"].to_numpy()

        if h <= cutoff_step:
            for k, v in counts(grp).items():
                ref[k] += v
        else:
            rec = np.fromiter((dest_counts.get(k, 0) for k in dest), dtype=np.int32, count=len(grp))
            otx = np.fromiter((orig_counts.get(k, 0) for k in orig), dtype=np.int32, count=len(grp))
            oamt = np.fromiter((orig_amounts.get(k, 0.0) for k in orig), dtype=np.float64, count=len(grp))
            tsl = np.fromiter((h - last_step[k] if k in last_step else -1 for k in orig), dtype=np.int16, count=len(grp))

            part = grp.assign(
                received_24h=rec,
                origin_tx_24h=otx,
                origin_amount_24h=oamt,
                time_since_last_tx_steps=tsl,
                label=grp["isFraud"].to_numpy(dtype=np.int8),
            )
            scores = model.predict_proba(transform(part)[cols])[:, 1]
            part["alert"] = (scores >= threshold).astype(np.int8)

            hist[h] = counts(part)
            labels[h] = outcomes(part)
            test_rows.append(part[INPUTS + ["label", "alert"]])

        cur_d, cur_o, cur_a = Counter(dest), Counter(orig), Counter()
        for k, a in zip(orig, amt):
            cur_a[k] += float(a)
            last_step[k] = h
        dest_counts.update(cur_d)
        orig_counts.update(cur_o)
        orig_amounts.update(cur_a)
        history.append((h, cur_d, cur_o, cur_a))

    min_test, max_test = min(hist), max(hist)
    ends = list(range(min_test + 23, max_test + 1, 12))
    if not ends or ends[-1] != max_test:
        ends.append(max_test)

    replay_rows = []
    for end in ends:
        hours = [h for h in range(end - 23, end + 1) if h in hist]
        now = {k: sum(hist[h][k] for h in hours) for k in FIELDS}
        totals = sum(labels[h] for h in hours)
        replay_rows.append(dict(start=end - 23, end=end, **report(ref, now, totals)))

    ref_out = {k: v.tolist() for k, v in ref.items()}
    replay_df = pd.DataFrame(replay_rows)
    (deploy_dir / "reference.json").write_text(json.dumps(ref_out) + "\n", encoding="utf-8")
    replay_df.to_csv(deploy_dir / "replay.csv", index=False)

    test_df = pd.concat(test_rows, ignore_index=True)
    fraud, alert = test_df["label"].eq(1), test_df["alert"].eq(1)
    masks = [
        test_df["type"].eq("PAYMENT") & ~fraud & test_df["amount"].between(200, 2000),
        test_df["type"].eq("TRANSFER") & fraud & alert & (test_df["amount"] > 100),
        test_df["type"].eq("CASH_OUT") & fraud & alert & (test_df["amount"] > 100),
        test_df["type"].eq("TRANSFER") & ~fraud & alert,
    ]
    ex_df = pd.DataFrame([test_df.loc[m.idxmax()] for m in masks if m.any()])
    ex_records = json.loads(ex_df[INPUTS].to_json(orient="records", double_precision=2))
    (deploy_dir / "examples.json").write_text(json.dumps(ex_records, indent=2), encoding="utf-8")
    (deploy_dir / "outcomes.json").write_text(json.dumps(ex_df["label"].astype(int).tolist()), encoding="utf-8")
    return ref_out, replay_df


def run_monitoring(cleaned_csv, deploy_dir, features_dir, models_dir, out_dir, rebuild=False):
    deploy_dir, features_dir, models_dir, out_dir = (
        Path(deploy_dir), Path(features_dir), Path(models_dir), Path(out_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    cutoff_step = int(pd.read_csv(features_dir / "feature_scaling_parameters.csv")["cutoff_step"].iloc[0])
    model_info = json.loads((models_dir / "best_model_summary.json").read_text(encoding="utf-8"))

    if rebuild or not (deploy_dir / "reference.json").exists() or not (deploy_dir / "replay.csv").exists():
        ref, w = build_replay_artifacts(cleaned_csv, cutoff_step, deploy_dir)
    else:
        ref = json.loads((deploy_dir / "reference.json").read_text(encoding="utf-8"))
        w = pd.read_csv(deploy_dir / "replay.csv")

    assert (w["tp"] + w["fp"] == w["alerts"]).all() and (w["tp"] + w["fn"] == w["positives"]).all()

    train_daily_mean = int(sum(ref["amount"])) / (cutoff_step / 24.0)
    volume_floor = train_daily_mean / 4.0

    w["max_psi"] = w.filter(regex="_psi$").max(axis=1)
    w["low_volume"] = w["n"] < volume_floor

    covered = w["labeled"] >= MIN_COVERAGE * w["n"]
    w["precision_breach"] = covered & (w["alerts"] >= MIN_SAMPLES) & (w["precision"] < PRECISION_FLOOR)
    w["recall_breach"] = covered & (w["positives"] >= MIN_SAMPLES) & (w["recall"] < RECALL_FLOOR)

    prec_ends = w.loc[w["precision_breach"], "end"]
    rec_ends = w.loc[w["recall_breach"], "end"]
    prec_repeat = bool(prec_ends.isin(prec_ends + 24).any())
    rec_repeat = bool(rec_ends.isin(rec_ends + 24).any())

    low_vol_first = w.loc[w["low_volume"], "end"].min()
    drift_first = w.loc[w["drift"] == "check", "end"].min()

    summary = {
        "model": model_info["selected_model"],
        "threshold": model_info["operating_threshold"],
        "windows_evaluated": int(len(w)),
        "train_daily_mean_volume": round(train_daily_mean, 2),
        "volume_alert_floor": round(volume_floor, 2),
        "low_volume_windows": int(w["low_volume"].sum()),
        "first_low_volume_step": None if pd.isna(low_vol_first) else int(low_vol_first),
        "drift_windows": int((w["drift"] == "check").sum()),
        "first_drift_step": None if pd.isna(drift_first) else int(drift_first),
        "max_psi_observed": float(w["max_psi"].max()),
        "precision_breach_windows": int(len(prec_ends)),
        "recall_breach_windows": int(len(rec_ends)),
        "precision_retrain_trigger": prec_repeat,
        "recall_retrain_trigger": rec_repeat,
        "retrain_recommended": bool(prec_repeat or rec_repeat),
    }

    w.to_csv(out_dir / "monitoring_windows.csv", index=False)
    (out_dir / "monitoring_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.edgecolor": "#0C0C0D",
        "axes.linewidth": 0.8,
        "xtick.color": "#61696C",
        "ytick.color": "#61696C",
    })
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.8), dpi=130, sharex=True, layout="constrained")
    panels = [
        ("a)  Payments volume (24 h window)", w["n"], volume_floor, "o", "#A0D9D3", "#317F79"),
        ("b)  Largest PSI", w["max_psi"], PSI_LIMIT, "s", "#D18362", "#793E28"),
    ]
    for ax, (title, y, limit, mark, fill, edge) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(limit, lw=0.9, ls="--", color="#424B4F")
        ax.plot(w["end"], y, marker=mark, ms=5, mfc=fill, mec=edge, mew=0.8, color=edge, lw=1.15)
        ax.tick_params(length=3)

    ax = axes[2]
    ax.set_title("c)  Review performance (%)", loc="left", fontsize=11.5)
    ax.plot(w["end"], 100 * w["precision"], "o-", ms=5, mfc="#A0D9D3", color="#317F79", lw=1.15, label="Precision")
    ax.plot(w["end"], 100 * w["recall"], "s-", ms=5, mfc="#D18362", color="#793E28", lw=1.15, label="Recall")
    ax.axhline(100 * PRECISION_FLOOR, lw=0.8, ls=":", color="#317F79")
    ax.axhline(100 * RECALL_FLOOR, lw=0.8, ls=":", color="#793E28")
    ax.set(ylim=(0, 107), yticks=[0, 25, 50, 75, 100], xlabel="Final hour of 24-hour window")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0, frameon=False, ncol=2)

    fig.savefig(out_dir / "monitoring_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_monitoring(
        PROJECT_ROOT / "output" / "Cleaning" / "cleaned_transactions.csv",
        DEPLOY_DIR,
        PROJECT_ROOT / "output" / "Features",
        PROJECT_ROOT / "output" / "Models",
        PROJECT_ROOT / "output" / "Monitoring",
    )
