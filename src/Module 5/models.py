import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

COST_TP = 1.0
COST_FP = 5.0
COST_FN = 100.0


def get_models(pos_weight=1.0):
    cw = {0: 1.0, 1: float(pos_weight)}
    return [
        ("Logistic Regression", LogisticRegression(max_iter=500, class_weight=cw, random_state=42)),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=3,
                class_weight=cw,
                n_jobs=-1,
                random_state=42,
            ),
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=6,
                learning_rate=0.10,
                class_weight=cw,
                random_state=42,
            ),
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.10,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=float(pos_weight),
                tree_method="hist",
                eval_metric="aucpr",
                n_jobs=-1,
                random_state=42,
            ),
        ),
    ]


def predict_proba_batched(model, X, batch_size=100_000):
    parts = [
        model.predict_proba(X.iloc[i:i + batch_size])[:, 1]
        for i in range(0, len(X), batch_size)
    ]
    return np.concatenate(parts).astype(np.float64)


def operating_points(y_true, scores, cost_tp=COST_TP, cost_fp=COST_FP, cost_fn=COST_FN):
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    cut = np.arange(1, 1000) / 1000.0

    pos = np.sort(s[y == 1])
    neg = np.sort(s[y == 0])
    n_pos = len(pos)
    n_neg = len(neg)

    tp = n_pos - np.searchsorted(pos, cut, side="left")
    fp = n_neg - np.searchsorted(neg, cut, side="left")
    fn = n_pos - tp
    tn = n_neg - fp

    alerts = tp + fp
    precision = np.divide(tp, alerts, out=np.zeros_like(tp, dtype=float), where=alerts > 0)
    recall = np.divide(tp, n_pos, out=np.zeros_like(tp, dtype=float), where=n_pos > 0)
    fpr = np.divide(fp, n_neg, out=np.zeros_like(fp, dtype=float), where=n_neg > 0)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    cost = cost_tp * tp + cost_fp * fp + cost_fn * fn

    return pd.DataFrame(
        {
            "threshold": cut,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "fpr": fpr,
            "f1": f1,
            "business_cost": cost,
        }
    )


def select_threshold(points, max_fpr=None):
    candidates = points.loc[points["fpr"] <= max_fpr] if max_fpr is not None else points
    if candidates.empty:
        candidates = points
    best = candidates.sort_values(
        ["business_cost", "fp", "threshold"], ascending=[True, True, False]
    ).iloc[0]
    return float(best["threshold"])


def evaluate(name, split, y_true, scores, threshold, cost_tp=COST_TP, cost_fp=COST_FP, cost_fn=COST_FN):
    y = np.asarray(y_true, dtype=np.int8) == 1
    s = np.asarray(scores, dtype=np.float64)
    alert = s >= threshold

    tp = int((y & alert).sum())
    fp = int((~y & alert).sum())
    fn = int((y & ~alert).sum())
    tn = int((~y & ~alert).sum())

    return {
        "model": name,
        "split": split,
        "threshold": float(threshold),
        "n": int(len(y)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": (2 * tp) / max(1, 2 * tp + fp + fn),
        "fpr": fp / max(1, fp + tn),
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "business_cost": float(cost_tp * tp + cost_fp * fp + cost_fn * fn),
    }
