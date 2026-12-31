"""Draw the five report figures from the saved pipeline results."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "output"
FIGURES = ROOT / "figures"
SEA, GREEN = "#A0D9D3", "#317F79"
CLAY, BROWN = "#D18362", "#793E28"
BLUE, NAVY = "#AEC3CF", "#46697C"
INK, GUIDE, LABEL = "#0C0C0D", "#424B4F", "#61696C"
WIDTH = 166


def style():
    for font in (ROOT / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(font))
    mpl.rcParams.update({
        "font.family": "Source Sans 3", "font.size": 10.6, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 2.5,
        "xtick.color": LABEL, "ytick.color": LABEL, "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "pay", "path.simplify": False, "lines.solid_capstyle": "round"
    })


def canvas(height):
    return plt.figure(figsize=(WIDTH / 25.4, height / 25.4))


def panel(fig, x, letter, title, left, width, bottom=14, top=9):
    height = fig.get_figheight() * 25.4
    fig.text(x / WIDTH, 1 - 3 / height, letter + ")", va="center", fontsize=12.6)
    fig.text((x + 7) / WIDTH, 1 - 3 / height, title, va="center", weight="semibold")
    ax = fig.add_axes([(x + left) / WIDTH, bottom / height, width / WIDTH,
                       1 - (top + bottom) / height])
    ax.tick_params(length=2.6, width=.67, pad=2.1, color=INK)
    return ax


def guide(ax, value, vertical=False):
    line = ax.axvline if vertical else ax.axhline
    line(value, color=GUIDE, lw=.82, dashes=(3, 2), zorder=1)


def outcomes(summary):
    r = summary["test"]
    fig = canvas(54)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(54, 0))
    ax.set_axis_off()

    def label(x, y, text, size=10.7, **kw):
        ax.text(x, y, text, va="center", fontsize=size, **kw)

    def arrow(x, y, end):
        ax.annotate("", (end, y), (x, y), arrowprops=dict(
            arrowstyle="-|>", shrinkA=0, shrinkB=0, lw=.8, color=INK, mutation_scale=9))

    label(14, 24.3, f'{r["n"]:,}', 13, ha="center", weight="semibold")
    label(14, 29.7, "payments", ha="center")
    ax.plot([28, 34], [27, 27], color=INK, lw=.8)
    ax.plot([34, 34], [13, 41], color=INK, lw=.8)
    for y, sign, action, cases, genuine, fill, edge in [
        (13, "≥", "Review", r["tp"], r["fp"], SEA, GREEN),
        (41, "<", "Approve", r["fn"], r["tn"], BLUE, NAVY),
    ]:
        arrow(34, y, 67)
        label(50.5, y - 3.7, f'Score {sign} {r["threshold"]:.3f}', 10, ha="center")
        ax.add_patch(Rectangle((68, y - 8), 33, 16, fc=fill, ec=edge, lw=.82))
        label(84.5, y - 2.8, action, ha="center")
        label(84.5, y + 2.7, f"{cases + genuine:,}", 12, ha="center", weight="semibold")
        ax.plot([101, 108], [y, y], color=INK, lw=.8)
        ax.plot([108, 108], [y - 5.6, y + 5.6], color=INK, lw=.8)
        for dy, count, kind, marker, face, outline in [
            (-5.6, cases, "fraud", "o", CLAY, BROWN),
            (5.6, genuine, "legitimate", "s", BLUE, NAVY),
        ]:
            arrow(108, y + dy, 115)
            ax.plot(119, y + dy, marker, ms=8, mfc=face, mec=outline, mew=.8)
            label(123.5, y + dy, f"{count:,} {kind}", 11)
    return fig


def profile():
    amounts = pd.read_csv(DATA / "EDA/fraud_by_amount_quantile.csv")
    fig = canvas(59)
    ax = fig.add_axes([.093, .235, .893, .72])
    ax.tick_params(length=2.6, width=.67, pad=2.1, color=INK)
    rates = amounts.fraud_rate_pct
    deciles = np.arange(1, len(rates) + 1)
    ax.plot(deciles, rates, color=GREEN, lw=1.35, marker="o", ms=5.5, mfc=SEA, mec=GREEN, mew=.8)
    ax.set(xlim=(.6, 10.45), ylim=(0, .8), xticks=deciles, ylabel="Fraud rate (%)",
           yticks=[0, .2, .4, .6, .8], xlabel="Payment amount decile (smallest to largest)")
    for i, rate in zip(deciles, rates):
        ax.annotate(f"{rate:.3f}", (i, rate), xytext=(-10 if i == 9 else 0, 6), textcoords="offset points",
                    ha="center", fontsize=9.6, color=GREEN)
    return fig


def activity():
    periods = pd.read_csv(DATA / "EDA/fraud_by_time_window.csv")
    daily = pd.read_csv(DATA / "EDA/fraud_by_day.csv")
    fig = canvas(45)
    ax = panel(fig, 1, "a", "Fraud rate by time of day (%)", 9, 66, bottom=12, top=8)
    ax.bar(periods.time_window.str.replace("-", "–"), periods.fraud_rate_pct,
           width=.62, color=CLAY, edgecolor=BROWN, lw=.7)
    ax.set(ylim=(0, 5.9), yticks=range(6), xlabel="Hour of day")
    for j, rate in enumerate(periods.fraud_rate_pct):
        ax.text(j, rate + .15, f"{rate:.3f}", ha="center", fontsize=9.6, color=BROWN)
    ax = panel(fig, 84, "b", "Daily fraud rate (%, log scale)", 12, 66, bottom=12, top=8)
    ax.set(yscale="log", xlim=(0, 32), ylim=(.025, 175), xticks=[1, 6, 11, 17, 24, 31],
           yticks=[.1, 1, 10, 100], yticklabels=["0.1", "1", "10", "100"],
           xlabel="Simulation day")
    ax.minorticks_off()
    ax.plot(daily.simulated_day, daily.fraud_rate_pct, lw=1.1, color=NAVY, marker="o",
            mfc=BLUE, mec=NAVY, mew=.7, ms=4.1)
    return fig


def thresholds(summary):
    curve = pd.read_csv(DATA / "Models/thresholds.csv")
    cap = summary["cost_weights"]["max_fpr"]
    allowed = curve.loc[curve.fpr <= cap]
    best = allowed.sort_values(["business_cost", "fp", "threshold"],
                               ascending=[True, True, False]).iloc[0]
    if not np.isclose(best.threshold, summary["operating_threshold"]):
        raise ValueError("Validation curve and model summary disagree on the cutoff")
    fig = canvas(56)
    start, stop = .5, 1.0
    z = curve.loc[curve.threshold.between(start, stop)]
    for x, letter, title, values, ticks, limits, color, offset in [
        (1, "a", "Reviews (thousands, log scale)", (z.tp + z.fp) / 1000, [.3, 1, 3, 10, 30],
         (.2, 40), NAVY, (-10, -4)),
        (84, "b", "Cost (thousand units)", z.business_cost / 1000, range(70, 161, 30),
         (55, 160), GREEN, (-10, -4)),
    ]:
        ax = panel(fig, x, letter, title, 15.5, 62.5)
        if letter == "a":
            ax.set_yscale("log")
            ax.minorticks_off()
        ax.plot(z.threshold, values, color=color, lw=1.35)
        ticks_x = np.arange(.5, 1.01, .1)
        ax.set(xlim=(start, stop), ylim=limits, xticks=ticks_x,
               xticklabels=[f"{v:.1f}" for v in ticks_x],
               yticks=ticks, yticklabels=[f"{v:g}" for v in ticks], xlabel="Review cutoff")
        guide(ax, best.threshold, vertical=True)
        ax.text(best.threshold - .01, .93, f"{best.threshold:.3f}", va="center", ha="right",
                transform=ax.get_xaxis_transform(), fontsize=9.6, color=GUIDE)
        value = values.loc[best.name]
        ax.plot(best.threshold, value, "o", mfc=CLAY, mec=BROWN, ms=6, mew=.85)
        ax.annotate(f"{value:.2f}", (best.threshold, value), xytext=offset,
                    textcoords="offset points", ha="right", color=BROWN, weight="semibold", va="center")
    return fig


def monitoring():
    windows = pd.read_csv(DATA / "Monitoring/monitoring_windows.csv")
    stats = json.loads((DATA / "Monitoring/monitoring_report.json").read_text())
    fig = canvas(64)
    volume = panel(fig, .6, "a", "Payments (thousands)", 10.5, 39, top=15)
    drift = panel(fig, 53, "b", "Largest PSI", 13, 40.5, top=15)
    scores = panel(fig, 110, "c", "Review results (%)", 11, 42, top=15)
    for ax in (volume, drift, scores):
        ax.set(xlim=(612, 750), xticks=[618, 678, 743], xlabel="Window end (hour)")

    def line(ax, values, marker, fill, edge, label=None):
        ax.plot(windows.end, values, marker=marker, ms=4.1, mfc=fill, mec=edge,
                mew=.7, color=edge, lw=1.1, label=label)

    floor = stats["volume_alert_floor"] / 1000
    volume.set(yscale="log", ylim=(.18, 150), yticks=[.2, 1, 10, 100],
               yticklabels=["0.2", "1", "10", "100"])
    volume.minorticks_off()
    guide(volume, floor)
    line(volume, windows.n / 1000, "o", SEA, GREEN)
    volume.text(620, floor * 1.24, f"Floor {floor:.1f}", color=GUIDE, fontsize=9.6)
    drift.set(yscale="log", ylim=(.002, 6), yticks=[.01, .1, 1], yticklabels=["0.01", "0.1", "1"])
    drift.minorticks_off()
    guide(drift, .20)
    drift.text(620, .27, "Limit 0.20", color=GUIDE, fontsize=9.6)
    line(drift, windows.max_psi, "s", CLAY, BROWN)
    scores.set(ylim=(0, 106), yticks=[0, 25, 50, 75, 100])
    line(scores, windows.precision * 100, "o", SEA, GREEN, "Precision")
    line(scores, windows.recall * 100, "s", CLAY, BROWN, "Recall")
    scores.axhline(5, color=GREEN, lw=.85, ls=":", zorder=1)
    scores.axhline(25, color=BROWN, lw=.85, ls=":", zorder=1)
    scores.legend(loc="lower center", bbox_to_anchor=(.42, 1.01), ncol=2, frameon=False,
                  fontsize=9.5, handlelength=1, handletextpad=.35, columnspacing=.8, borderpad=.18)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", action="store_true", help="also save editable SVG files")
    args = parser.parse_args()
    style()
    FIGURES.mkdir(exist_ok=True)
    summary = json.loads((DATA / "Models/best_model_summary.json").read_text())
    for draw in (outcomes, profile, activity, thresholds, monitoring):
        fig = draw(summary) if draw in (outcomes, thresholds) else draw()
        fig.savefig(FIGURES / f"{draw.__name__}.pdf", metadata={"CreationDate": None})
        if args.svg:
            fig.savefig(FIGURES / f"{draw.__name__}.svg", metadata={"Date": None})
        plt.close(fig)
