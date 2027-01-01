"""Load every train/validation/test experiment as plain NumPy arrays.

prepared     the 12 published configurations in normalized/, unchanged
no_dominant  the 3 prepared vibration configurations without the dominant-frequency features
matched      train, calibrate and test at the SAME motor load (supplementary)
all_loads    one model trained on healthy data from all three loads (supplementary)

The supplementary experiments divide each healthy recording by time. Their healthy
test windows therefore come from the same recording as the training windows, so they
give an optimistic estimate of the false alarm rate.
"""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((Path(__file__).parent / "training_config.json").read_text(encoding="utf8"))
LOADS = (0, 2, 4)
SOURCES = {"current": ("current.csv", "current_"), "temperature": ("current.csv", "temp"),
           "vibration": ("vibration.csv", "v")}


@dataclass
class Experiment:
    name: str            # unique name, also used as the output folder
    group: str           # prepared, no_dominant, matched or all_loads
    sensor: str
    fold: str
    features: list
    mean: np.ndarray
    scale: np.ndarray
    X: dict              # "train", "validation", "test" -> standardized inputs
    meta: dict           # the same keys -> recording, condition, load and label per row

    def labels(self, part):
        return self.meta[part]["anomaly"].to_numpy()


def clean_condition(names):
    """Correct the 'Unbalalnce' spelling in the source filenames."""
    return names.str.replace("Unbalalnce", "Unbalance")


def _tidy(meta):
    """Give motor and simulated rows the same metadata columns."""
    meta = meta.rename(columns={"run_id": "recording", "second": "window"}).copy()
    if "load_Nm" not in meta:
        meta["load_Nm"] = -1     # not applicable to the voltage simulations
    meta["condition"] = clean_condition(meta["condition"].astype(str))
    return meta[["recording", "window", "load_Nm", "condition", "anomaly"]].reset_index(drop=True)


def load_prepared(sensor, fold, exclude_suffix=None):
    folder = ROOT / "normalized" / sensor / fold
    scaler = json.loads((folder / "scaler.json").read_text(encoding="utf8"))
    manifest = pd.read_csv(folder / "manifest.csv")
    keep = [i for i, name in enumerate(scaler["features"])
            if not (exclude_suffix and name.endswith(exclude_suffix))]
    X, meta = {}, {}
    with np.load(folder / "data.npz") as data:
        for part in ("train", "validation", "test"):
            X[part] = data["X_" + part][:, keep]
            meta[part] = _tidy(manifest[manifest["split"] == part])
            np.testing.assert_array_equal(meta[part]["anomaly"], data["y_" + part])
    group = "no_dominant" if exclude_suffix else "prepared"
    return Experiment(f"{group}/{sensor}/{fold}", group, sensor, fold,
                      [scaler["features"][i] for i in keep],
                      np.array(scaler["mean"])[keep], np.array(scaler["scale"])[keep], X, meta)


def load_supplementary(sensor, loads, group, fold):
    """Chronological 60/20/20 split of each healthy recording; all faults go to test."""
    filename, prefix = SOURCES[sensor]
    table = pd.read_csv(ROOT / "processed" / filename)
    table = table[table["load_Nm"].isin(loads)].reset_index(drop=True)
    features = [c for c in table.columns[6:] if c.startswith(prefix)
                and not (sensor == "vibration" and c.endswith(CONFIG["excluded_vibration_suffix"]))]
    split = pd.Series("test", index=table.index)
    fractions = CONFIG["matched_split"]
    for _, rows in table[table["anomaly"] == 0].groupby("recording"):
        rows = rows.sort_values("window")
        first = round(len(rows) * fractions["train"])
        second = round(len(rows) * (fractions["train"] + fractions["validation"]))
        split[rows.index[:first]] = "train"
        split[rows.index[first:second]] = "validation"
    train = table.loc[split == "train", features]
    mean, scale = train.mean(), train.std(ddof=0)
    # The same near-constant rule as prepare_splits.py.
    features = scale.index[scale > 1e-10 * np.maximum(1, mean.abs())].tolist()
    mean, scale = mean[features].to_numpy(), scale[features].to_numpy()
    X, meta = {}, {}
    for part in ("train", "validation", "test"):
        rows = table[split == part]
        X[part] = ((rows[features].to_numpy() - mean) / scale).astype(np.float32)
        meta[part] = _tidy(rows)
    return Experiment(f"{group}/{sensor}/{fold}", group, sensor, fold, features, mean, scale, X, meta)


def load_all():
    """Return every experiment in a fixed order."""
    folders = sorted((ROOT / "normalized").glob("*/*/data.npz"))
    found = [load_prepared(p.parent.parent.name, p.parent.name) for p in folders]
    suffix = CONFIG["excluded_vibration_suffix"]
    found += [load_prepared("vibration", f"train_{load}Nm", suffix) for load in LOADS]
    for sensor in SOURCES:
        found += [load_supplementary(sensor, [load], "matched", f"at_{load}Nm") for load in LOADS]
        found.append(load_supplementary(sensor, LOADS, "all_loads", "main"))
    return found


def early_stopping_mask(experiment):
    """Mark the healthy TRAINING rows that are held back to decide when to stop.

    Motor data: the last 20% of each recording. Voltage: the last 20% of whole runs.
    The official validation split is kept untouched for threshold calibration. In the
    cross-load folds it has a different load, so its loss measures load change, not fit.
    """
    meta = experiment.meta["train"]
    fraction = CONFIG["early_stopping_fraction"]
    if experiment.sensor in ("12V_DC", "415V_AC"):
        runs = sorted(meta["recording"].unique())
        return meta["recording"].isin(runs[-round(len(runs) * fraction):]).to_numpy()
    position = meta.groupby("recording").cumcount()
    size = meta.groupby("recording")["window"].transform("size")
    return (position >= size - (size * fraction).round()).to_numpy()
