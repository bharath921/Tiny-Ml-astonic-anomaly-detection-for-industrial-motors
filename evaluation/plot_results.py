"""Draw the Phase 7 figures from the saved tables. Run evaluate.py first."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
TABLES, OUT = ROOT / "evaluation" / "metrics", ROOT / "evaluation" / "plots"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "axes.titlesize": 10.5,
                     "axes.titlelocation": "left", "figure.dpi": 130})
# One representative experiment per sensor.
PANELS = [("prepared", "mic", "main", "Acoustic, 0 Nm"),
          ("all_loads", "vibration", "main", "Vibration, all loads"),
          ("all_loads", "current", "main", "Current, all loads"),
          ("all_loads", "temperature", "main", "Temperature, all loads"),
          ("prepared", "12V_DC", "main", "12 V DC (synthetic)"),
          ("prepared", "415V_AC", "main", "415 V AC (synthetic)")]
GROUPS = {"prepared": "cross-load", "no_dominant": "cross-load, no dominant Hz",
          "matched": "same load", "all_loads": "all loads"}


def pick(table, group, sensor, fold, method=None):
    rows = table[(table.group == group) & (table.sensor == sensor) & (table.fold == fold)]
    return rows if method is None else rows[rows.method == method]


def save(figure, name, title):
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    figure.tight_layout()
    figure.savefig(OUT / name, facecolor="white")
    plt.close(figure)


def grid(draw, name, title, legend=True):
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, (group, sensor, fold, label) in zip(axes.flat, PANELS):
        draw(axis, group, sensor, fold)
        axis.set_title(label)
    if legend:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, frameon=False, loc="upper right", ncols=len(labels))
    save(figure, name, title)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(TABLES / "test_scores.csv.gz")
    metrics = pd.read_csv(TABLES / "window_metrics.csv").query("percentile == 95")
    conditions = pd.read_csv(TABLES / "condition_metrics.csv")

    def losses(axis, group, sensor, fold):
        folder = ROOT / "models" / "float32" / group / sensor / fold
        card = json.loads((folder / "model_card.json").read_text(encoding="utf8"))
        run = next(r for r in json.loads((folder / "history.json").read_text(encoding="utf8"))
                   if r["candidate"] == card["candidate"] and r["seed"] == card["seed"])
        axis.plot(run["loss"], color=BLUE, label="Training")
        axis.plot(run["val_loss"], color=ORANGE, label="Held-back healthy training windows")
        axis.set(xlabel="Epoch", ylabel="MSE", yscale="log")

    def errors(axis, group, sensor, fold):
        rows = pick(scores, group, sensor, fold, "autoencoder")
        bins = np.geomspace(rows.error.min() * 0.8, rows.error.max() * 1.2, 45)
        for label, color, name in ((0, BLUE, "Healthy"), (1, ORANGE, "Faulty")):
            values = rows.error[rows.anomaly == label]
            axis.hist(values, bins, weights=np.full(len(values), 100 / len(values)),
                      color=color, alpha=0.75, label=name)
        axis.axvline(rows.threshold.iloc[0], color=INK, linestyle="--", linewidth=1.5, label="Threshold")
        axis.set(xscale="log", xlabel="Reconstruction error", ylabel="% of windows")

    def confusion(axis, group, sensor, fold):
        row = pick(metrics, group, sensor, fold, "autoencoder").iloc[0]
        counts = np.array([[row.TN, row.FP], [row.FN, row.TP]])
        share = counts / counts.sum(1, keepdims=True)
        axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                axis.text(j, i, f"{counts[i, j]:.0f}\n{share[i, j]:.0%}", ha="center", va="center",
                          color="white" if share[i, j] > 0.45 else INK)
        axis.set_xticks([0, 1], ["Normal", "Anomaly"])
        axis.set_yticks([0, 1], ["Healthy", "Faulty"])
        axis.set(xlabel="Decision", ylabel="Actual")
        axis.grid(False)

    def curves(kind):
        def draw(axis, group, sensor, fold):
            for method, color, name in (("autoencoder", BLUE, "Autoencoder"), ("pca", ORANGE, "PCA")):
                rows = pick(scores, group, sensor, fold, method)
                if kind == "roc":
                    x, y, _ = roc_curve(rows.anomaly, rows.error)
                else:
                    y, x, _ = precision_recall_curve(rows.anomaly, rows.error)
                axis.plot(x, y, color=color, label=name)
            if kind == "roc":
                axis.plot([0, 1], [0, 1], color="#c2c2c2", linestyle=":", linewidth=1.5)
                axis.set(xlabel="False positive rate", ylabel="Recall")
            else:
                axis.axhline(rows.anomaly.mean(), color="#c2c2c2", linestyle=":", linewidth=1.5)
                axis.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
        return draw

    grid(losses, "1_training_curves.png", "Training and held-back healthy loss (selected models)")
    grid(errors, "2_error_distributions.png", "Autoencoder test errors and 95th percentile threshold")
    grid(confusion, "3_confusion_matrices.png", "Autoencoder confusion matrices, one-second test windows", False)
    grid(curves("roc"), "4_roc_curves.png", "ROC curves: autoencoder and PCA")
    grid(curves("pr"), "5_precision_recall.png", "Precision-recall curves (dotted: fault share of test windows)")

    figure, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True)
    motor = metrics[metrics.sensor.isin(["vibration", "current", "temperature"])]
    keys = motor[["sensor", "group", "fold"]].drop_duplicates()
    keys = keys.sort_values("sensor", key=lambda s: s.map({"vibration": 0, "current": 1, "temperature": 2}),
                            kind="stable").to_numpy()
    fold_names = {"train_0Nm": "0 → 4 Nm", "train_2Nm": "2 → 0 Nm", "train_4Nm": "4 → 2 Nm",
                  "at_0Nm": "0 Nm", "at_2Nm": "2 Nm", "at_4Nm": "4 Nm", "main": "0, 2, 4 Nm"}
    for axis, column, label in ((axes[0], "roc_auc", "ROC-AUC (0.5 = guessing)"),
                                (axes[1], "false_positive_rate", "False alarm rate on healthy test windows")):
        for method, color, name, size in (("pca", ORANGE, "PCA", 130), ("autoencoder", BLUE, "Autoencoder", 45)):
            values = [pick(motor, g, s, f, method)[column].iloc[0] for s, g, f in keys]
            axis.scatter(values, range(len(keys)), s=size, color=color, edgecolor="white", label=name, zorder=3)
        axis.set(xlabel=label, xlim=(-0.04, 1.04))
    axes[0].axvline(0.5, color=MUTED, linestyle=":", linewidth=1.5)
    axes[0].set_yticks(range(len(keys)), [f"{s.title()}: {GROUPS[g]}, {fold_names[f]}" for s, g, f in keys])
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, loc="lower left")
    save(figure, "6_load_comparison.png", "Training load matters more than the choice of model")

    rows = conditions[(conditions.group == "all_loads") & (conditions.method == "autoencoder")]
    figure, axes = plt.subplots(1, 3, figsize=(12, 6.5), sharey=True)
    for axis, sensor in zip(axes, ("vibration", "current", "temperature")):
        table = rows[rows.sensor == sensor].pivot(index="condition", columns="load_Nm", values="flagged_rate")
        table = table.reindex(["Normal"] + [c for c in table.index if c != "Normal"])
        axis.imshow(table, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i, line in enumerate(table.to_numpy()):
            for j, value in enumerate(line):
                axis.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > 0.45 else INK)
        axis.set_xticks(range(3), [f"{load} Nm" for load in table.columns])
        axis.set_yticks(range(len(table)), table.index)
        axis.set_title(sensor.title())
        axis.grid(False)
    save(figure, "7_fault_type_detection.png",
         "Windows flagged by condition, autoencoder trained on all loads (Normal row = false alarms)")


if __name__ == "__main__":
    main()
