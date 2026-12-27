import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE_COLUMNS = [
    "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]
CONTINUOUS = [
    "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
    "newbalanceDest", "origin_balance_change", "destination_balance_change",
    "origin_balance_residual", "destination_balance_residual",
]


def rate_table(data, group_col):
    result = data.groupby(group_col, observed=True)["isFraud"].agg(
        transaction_count="size", fraud_count="sum", fraud_rate="mean"
    )
    result["fraud_rate_pct"] = result["fraud_rate"] * 100
    return result.sort_values("fraud_rate", ascending=False)


def save_plot(fig, output, name):
    fig.savefig(output / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze(data_path, output):
    path = data_path
    output = Path(output)
    df = pd.read_csv(path, usecols=SOURCE_COLUMNS)
    output.mkdir(parents=True, exist_ok=True)

    df["origin_balance_change"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
    df["destination_balance_change"] = df["newbalanceDest"] - df["oldbalanceDest"]
    df["origin_balance_residual"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["destination_balance_residual"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["simulated_day"] = ((df["step"] - 1) // 24 + 1).astype("int32")
    df["hour_of_day"] = ((df["step"] - 1) % 24).astype("int8")

    print(f"Rows: {len(df):,}; columns loaded: {len(SOURCE_COLUMNS)}")
    print(f"Steps: {df.step.min()}–{df.step.max()} (hourly simulation index)")
    print(f"Memory: {df.memory_usage(deep=True).sum() / 1024**2:,.1f} MiB")

    class_summary = df["isFraud"].value_counts().reindex([0, 1], fill_value=0)
    class_summary.index = ["Legitimate", "Fraud"]
    class_summary = class_summary.rename("transactions").to_frame()
    class_summary["share_pct"] = class_summary["transactions"] / len(df) * 100
    class_summary.to_csv(output / "class_balance.csv")
    fraud_rate = df["isFraud"].mean()
    legitimate = int(class_summary.loc["Legitimate", "transactions"])
    frauds = int(class_summary.loc["Fraud", "transactions"])
    print(f"Fraud prevalence: {fraud_rate:.4%}")
    print(f"Legitimate-to-fraud ratio: {legitimate / max(frauds, 1):,.1f}:1")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["#4C78A8", "#E45756"]
    axes[0].bar(class_summary.index, class_summary["transactions"], color=colors)
    axes[0].set_yscale("log")
    axes[0].set(title="Transactions by label (log scale)", ylabel="Transactions")
    axes[1].bar(class_summary.index, class_summary["share_pct"], color=colors)
    axes[1].set(title="Share of transactions", ylabel="Percent")
    for bar, value in zip(axes[1].patches, class_summary["share_pct"]):
        axes[1].annotate(f"{value:.4f}%", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                         ha="center", va="bottom")
    fig.tight_layout()
    save_plot(fig, output, "class_balance.png")

    summary_rows = []
    for col in CONTINUOUS:
        x = df[col].dropna()
        q1, median, q3 = x.quantile([.25, .50, .75])
        iqr = q3 - q1
        outlier = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
        summary_rows.append({
            "feature": col, "zero_pct": x.eq(0).mean() * 100,
            "p50": median, "p90": x.quantile(.90), "p99": x.quantile(.99),
            "IQR_outlier_count": int(outlier.sum()),
            "IQR_outlier_pct": float(outlier.mean() * 100),
        })
    distribution = pd.DataFrame(summary_rows).set_index("feature")
    distribution.to_csv(output / "distributions.csv")

    sample = df.sample(n=min(50_000, len(df)), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(np.log1p(sample["amount"]), bins=60, color="#4C78A8")
    axes[0, 0].set(title="Transaction amount distribution (log1p)", xlabel="log(1 + amount)")
    axes[0, 1].boxplot(
        [np.log1p(sample.loc[sample.isFraud.eq(y), "amount"]) for y in (0, 1)],
        tick_labels=["Legitimate", "Fraud"], showfliers=False,
    )
    axes[0, 1].set(title="Amount by label (log1p; outliers hidden)", ylabel="log(1 + amount)")
    for ax, col, title in [
        (axes[1, 0], "origin_balance_change", "Origin balance change"),
        (axes[1, 1], "origin_balance_residual", "Origin balance residual"),
    ]:
        vals = sample[col]
        ax.hist(np.sign(vals) * np.log1p(np.abs(vals)), bins=60, color="#F2A541")
        ax.set(title=title + " (signed log)", xlabel="sign(x) * log(1 + abs(x))")
    fig.suptitle("Transaction and balance distributions; deterministic sample")
    fig.tight_layout()
    save_plot(fig, output, "distributions.png")

    type_rates = rate_table(df, "type")
    type_rates.to_csv(output / "fraud_by_type.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ordered = type_rates.sort_values("fraud_rate_pct")
    ax.barh(ordered.index.astype(str), ordered["fraud_rate_pct"], color="#4C78A8")
    ax.set(title="Fraud rate by transaction type", xlabel="Fraud rate (%)")
    fig.tight_layout()
    save_plot(fig, output, "fraud_by_type.png")

    hour_labels = ["00-05", "06-11", "12-17", "18-23"]
    df["time_window"] = pd.cut(
        df["hour_of_day"], bins=[-1, 5, 11, 17, 23], labels=hour_labels
    )
    time_rates = rate_table(df, "time_window").reindex(hour_labels)
    daily_rates = df.groupby("simulated_day", observed=True)["isFraud"].agg(
        transaction_count="size", fraud_count="sum", fraud_rate="mean"
    )
    daily_rates["fraud_rate_pct"] = daily_rates["fraud_rate"] * 100
    time_rates.to_csv(output / "fraud_by_time_window.csv")
    daily_rates.to_csv(output / "fraud_by_day.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(time_rates.index.astype(str), time_rates["fraud_rate_pct"], color="#E45756")
    axes[0].set(title="Fraud rate by simulated hour window", ylabel="Fraud rate (%)")
    axes[1].plot(daily_rates.index, daily_rates["fraud_rate_pct"], marker="o", color="#4C78A8")
    axes[1].set(title="Fraud rate by simulated day", xlabel="Simulated day (24 steps)",
                ylabel="Fraud rate (%)")
    fig.tight_layout()
    save_plot(fig, output, "fraud_by_time.png")

    df["amount_quantile"] = pd.qcut(df["amount"], q=10, duplicates="drop")
    amount_rates = df.groupby("amount_quantile", observed=True)["isFraud"].agg(
        transaction_count="size", fraud_count="sum", fraud_rate="mean"
    )
    amount_rates["fraud_rate_pct"] = amount_rates["fraud_rate"] * 100
    amount_rates.to_csv(output / "fraud_by_amount_quantile.csv")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(range(len(amount_rates)), amount_rates["fraud_rate_pct"], marker="o", color="#E45756")
    ax.set_xticks(range(len(amount_rates)))
    ax.set_xticklabels([str(value) for value in amount_rates.index], rotation=35, ha="right")
    ax.set(title="Observed fraud rate by transaction-amount quantile",
           xlabel="Amount quantile (dataset units)", ylabel="Fraud rate (%)")
    fig.tight_layout()
    save_plot(fig, output, "fraud_by_amount_quantile.png")

    correlation_columns = [
        "isFraud", "amount", "step", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "origin_balance_change",
        "destination_balance_change", "origin_balance_residual",
        "destination_balance_residual", "isFlaggedFraud",
    ]
    corr_sample = df[correlation_columns].sample(n=min(100_000, len(df)), random_state=42)
    corr = corr_sample.corr(method="pearson")
    corr.to_csv(output / "correlations.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.index)), corr.index)
    ax.set_title("Numeric feature correlations (deterministic sample)")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    save_plot(fig, output, "correlations.png")
    corr["isFraud"].drop("isFraud").abs().sort_values(ascending=False).head(10).rename(
        "abs_correlation_with_fraud"
    ).to_csv(output / "top_fraud_correlations.csv")

    actual = df["isFraud"].eq(1)
    flagged = df["isFlaggedFraud"].eq(1)
    tp = int((actual & flagged).sum())
    fp = int((~actual & flagged).sum())
    fn = int((actual & ~flagged).sum())
    tn = int((~actual & ~flagged).sum())
    confusion = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual legitimate", "Actual fraud"],
        columns=["Not flagged", "Flagged"],
    )
    confusion.to_csv(output / "existing_flag_confusion.csv")
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    pd.DataFrame([{
        "precision": precision, "recall": recall, "false_positive_rate": fpr,
        "frauds_missed": fn, "false_alerts": fp,
    }]).to_csv(output / "existing_flag_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(confusion.to_numpy(), cmap="Blues")
    ax.set_xticks([0, 1], confusion.columns)
    ax.set_yticks([0, 1], confusion.index)
    ax.set_title("Dataset label versus existing system flag")
    for (row, col), value in np.ndenumerate(confusion.to_numpy()):
        ax.text(col, row, f"{value:,}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Transactions")
    fig.tight_layout()
    save_plot(fig, output, "existing_flag_confusion.png")
    print(f"EDA tables and plots saved to {output}")

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]

    DATA_PATH = project_root / "output" / "Data" / "full_dataset.csv"
    WORK_PATH = project_root / "output" / "EDA"
    analyze(DATA_PATH, WORK_PATH)