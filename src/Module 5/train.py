import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from models import (
    COST_FN,
    COST_FP,
    COST_TP,
    evaluate,
    get_models,
    operating_points,
    predict_proba_batched,
    select_threshold,
)


def load_splits(features_dir, feature_cols, max_train_neg=200_000, chunk_size=250_000):
    csv_path = features_dir / "transaction_features.csv"
    use_cols = ["step", "partition"] + feature_cols + ["isFraud"]
    dtypes = {c: "float32" for c in feature_cols}
    dtypes.update({"step": "int16", "partition": "category", "isFraud": "int8"})

    max_train_step = 0
    for chunk in pd.read_csv(csv_path, usecols=["step", "partition"], dtype={"step": "int16", "partition": "category"}, chunksize=chunk_size):
        tr = chunk.loc[chunk["partition"].eq("train"), "step"]
        if not tr.empty:
            max_train_step = max(max_train_step, int(tr.max()))

    val_cutoff = int(np.floor(max_train_step * 0.8))

    train_pos, train_neg, val_parts, test_parts = [], [], [], []
    for chunk in pd.read_csv(csv_path, usecols=use_cols, dtype=dtypes, chunksize=chunk_size):
        is_train_part = chunk["partition"].eq("train")
        tr = chunk.loc[is_train_part & chunk["step"].le(val_cutoff), feature_cols + ["isFraud"]]
        va = chunk.loc[is_train_part & chunk["step"].gt(val_cutoff), feature_cols + ["isFraud"]]
        te = chunk.loc[~is_train_part, feature_cols + ["isFraud"]]

        if not tr.empty:
            pos = tr.loc[tr["isFraud"].eq(1)]
            neg = tr.loc[tr["isFraud"].eq(0)]
            if not pos.empty:
                train_pos.append(pos)
            if not neg.empty:
                train_neg.append(neg)
        if not va.empty:
            val_parts.append(va)
        if not te.empty:
            test_parts.append(te)

    rng = np.random.default_rng(42)
    pos_df = pd.concat(train_pos, ignore_index=True)
    neg_df = pd.concat(train_neg, ignore_index=True)
    if len(neg_df) > max_train_neg:
        neg_idx = rng.choice(len(neg_df), size=max_train_neg, replace=False)
        neg_df = neg_df.iloc[neg_idx]

    train_df = pd.concat([pos_df, neg_df], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, val_df, test_df, val_cutoff


def train_and_evaluate(features_dir, out_dir, max_fpr=0.01):
    features_dir, out_dir = Path(features_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = json.loads((features_dir / "selected_features.json").read_text(encoding="utf-8"))
    train_df, val_df, test_df, val_cutoff = load_splits(features_dir, feature_cols)

    X_train, y_train = train_df[feature_cols], train_df["isFraud"].to_numpy(dtype=np.int8)
    X_val, y_val = val_df[feature_cols], val_df["isFraud"].to_numpy(dtype=np.int8)
    X_test, y_test = test_df[feature_cols], test_df["isFraud"].to_numpy(dtype=np.int8)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    pos_weight = n_neg / max(1, n_pos)

    rows = []
    fitted = {}

    for name, model in get_models(pos_weight=pos_weight):
        model.fit(X_train, y_train)
        val_scores = predict_proba_batched(model, X_val)
        points = operating_points(y_val, val_scores, COST_TP, COST_FP, COST_FN)
        threshold = select_threshold(points, max_fpr=max_fpr)

        val_metrics = evaluate(name, "validation", y_val, val_scores, threshold, COST_TP, COST_FP, COST_FN)
        rows.append(val_metrics)
        fitted[name] = (model, threshold, points, val_metrics)

    winner_name = min(
        fitted,
        key=lambda k: (fitted[k][3]["business_cost"], fitted[k][3]["fp"], -fitted[k][3]["pr_auc"]),
    )
    winner_model, winner_threshold, winner_points, winner_val = fitted[winner_name]

    for name, (model, threshold, _, _) in fitted.items():
        test_scores = predict_proba_batched(model, X_test)
        test_metrics = evaluate(name, "test", y_test, test_scores, threshold, COST_TP, COST_FP, COST_FN)
        rows.append(test_metrics)
        if name == winner_name:
            winner_test = test_metrics

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)
    winner_points.to_csv(out_dir / "thresholds.csv", index=False)

    joblib.dump(
        {
            "model": winner_model,
            "model_name": winner_name,
            "features": feature_cols,
            "threshold": winner_threshold,
            "cost_weights": {"tp": COST_TP, "fp": COST_FP, "fn": COST_FN, "max_fpr": max_fpr},
            "val_cutoff_step": val_cutoff,
        },
        out_dir / "best_model.joblib",
        compress=3,
    )

    summary = {
        "selected_model": winner_name,
        "operating_threshold": winner_threshold,
        "cost_weights": {"tp": COST_TP, "fp": COST_FP, "fn": COST_FN, "max_fpr": max_fpr},
        "validation": winner_val,
        "test": winner_test,
    }
    (out_dir / "best_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(metrics_df[["model", "split", "threshold", "precision", "recall", "f1", "fpr", "pr_auc", "business_cost"]].to_string(index=False))


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    train_and_evaluate(project_root / "output" / "Features", project_root / "output" / "Models")
