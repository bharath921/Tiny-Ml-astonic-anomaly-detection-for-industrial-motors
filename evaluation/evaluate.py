"""Score every trained autoencoder and compare it with simpler methods.

    python evaluation/evaluate.py

Writes CSV tables to evaluation/metrics/. Thresholds come only from healthy validation
windows. Windows from one recording are correlated, so a count of windows is not a count
of independent tests.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments import CONFIG, load_all

OUT = ROOT / "evaluation" / "metrics"
MODELS = ROOT / "models" / "float32"


def pca_errors(X, components):
    """Reconstruction MSE after keeping the leading healthy principal components."""
    basis = np.linalg.svd(X["train"], full_matrices=False)[2][:components]
    return {part: np.mean((x - (x @ basis.T) @ basis) ** 2, axis=1) for part, x in X.items()}


def zscore_errors(X):
    """Mean squared z-score: what an autoencoder that only outputs the mean would give."""
    return {part: np.mean(x.astype(float) ** 2, axis=1) for part, x in X.items()}


def mahalanobis_errors(X):
    """Squared distance from healthy data, allowing for correlated features."""
    model = LedoitWolf().fit(X["train"].astype(float))
    return {part: model.mahalanobis(x.astype(float)) for part, x in X.items()}


def window_metrics(labels, errors, threshold):
    """Window-level metrics. An error above the threshold counts as an anomaly."""
    flagged = errors > threshold
    fault = labels == 1
    tp, fn = int((flagged & fault).sum()), int((~flagged & fault).sum())
    fp, tn = int((flagged & ~fault).sum()), int((~flagged & ~fault).sum())
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else float("nan")
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "accuracy": (tp + tn) / len(labels), "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn), "specificity": specificity,
            "false_positive_rate": 1 - specificity, "false_negative_rate": 1 - recall,
            "balanced_accuracy": (recall + specificity) / 2,
            "roc_auc": roc_auc_score(labels, errors), "pr_auc": average_precision_score(labels, errors)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, conditions, recordings, scores, ranges = [], [], [], [], []
    for e in load_all():
        card = json.loads((MODELS / e.name / "model_card.json").read_text(encoding="utf8"))
        with np.load(MODELS / e.name / "errors.npz") as saved:
            by_seed = {s: {p: saved[f"{p}_seed{s}"] for p in e.X} for s in CONFIG["random_seeds"]}
        methods = {"autoencoder": by_seed[card["seed"]], "pca": pca_errors(e.X, card["bottleneck"]),
                   "mean_z2": zscore_errors(e.X), "mahalanobis": mahalanobis_errors(e.X)}
        labels, healthy = e.labels("test"), e.labels("validation") == 0
        seed_auc = [roc_auc_score(labels, s["test"]) for s in by_seed.values()]
        base = {"group": e.group, "sensor": e.sensor, "fold": e.fold}
        for method, errors in methods.items():
            calibration = errors["validation"][healthy]
            for percentile in CONFIG["threshold_percentiles"]:
                threshold = float(np.percentile(calibration, percentile))
                row = {**base, "method": method, "percentile": percentile, "threshold": threshold,
                       "healthy_validation_windows": int(healthy.sum()),
                       "healthy_test_windows": int((labels == 0).sum()),
                       "healthy_test_recordings": e.meta["test"].query("anomaly == 0")["recording"].nunique(),
                       **window_metrics(labels, errors["test"], threshold)}
                if method == "autoencoder":
                    row.update(roc_auc_seed_mean=np.mean(seed_auc), roc_auc_seed_sd=np.std(seed_auc, ddof=1))
                metrics.append(row)
            threshold = float(np.percentile(calibration, CONFIG["primary_percentile"]))
            test = e.meta["test"].assign(error=errors["test"], flagged=errors["test"] > threshold)
            for (load, condition), rows in test.groupby(["load_Nm", "condition"]):
                conditions.append({**base, "method": method, "load_Nm": load, "condition": condition,
                                   "windows": len(rows), "flagged_rate": rows["flagged"].mean(),
                                   "median_error_over_threshold": rows["error"].median() / threshold})
            for (name, condition), rows in test.groupby(["recording", "condition"]):
                recordings.append({**base, "method": method, "recording": name, "condition": condition,
                                   "anomaly": int(rows["anomaly"].iloc[0]), "windows": len(rows),
                                   "flagged_rate": rows["flagged"].mean(),
                                   "recording_flagged": bool(rows["flagged"].mean() > 0.5)})
            if method in ("autoencoder", "pca"):
                scores.append(test.assign(**base, method=method, threshold=threshold))
        limit = card["input_abs_max_train"]
        for part in ("validation", "test"):
            for label, kind in ((0, "healthy"), (1, "fault")):
                x = np.abs(e.X[part][e.labels(part) == label])
                if len(x):
                    ranges.append({**base, "split": part, "kind": kind, "train_abs_max": limit,
                                   "abs_max": x.max(), "windows_outside_train_range": (x.max(1) > limit).mean()})
    tables = {"window_metrics": metrics, "condition_metrics": conditions,
              "recording_metrics": recordings, "input_ranges": ranges}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.5g")
    pd.concat(scores).to_csv(OUT / "test_scores.csv.gz", index=False, float_format="%.5g")
    table = pd.DataFrame(metrics).query("percentile == @CONFIG['primary_percentile']")
    for value in ("roc_auc", "recall", "false_positive_rate"):
        print("\n" + value)
        print(table.pivot_table(index=["group", "sensor", "fold"], columns="method", values=value,
                                sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
