"""Convert the trained models and replay data to small NumPy files for the dashboard.

Run once in the training environment after training and quantization:
    python dashboard/export_runtime.py
The dashboard itself then runs without TensorFlow.
"""
from pathlib import Path
import json
import os
import shutil
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import keras
import numpy as np
import pandas as pd

from experiments import load_all

OUT = ROOT / "dashboard" / "runtime"
CHOSEN = {"vibration": "all_loads/vibration/main", "current": "all_loads/current/main",
          "sound": "prepared/mic/main"}


def main():
    OUT.mkdir(exist_ok=True)
    experiments = {e.name: e for e in load_all()}
    models, replay, cards = {}, {}, {}
    limits = json.loads((ROOT / "models/limits.json").read_text(encoding="utf8"))
    table = pd.read_csv(ROOT / "evaluation/metrics/quantization.csv")
    for sensor, name in CHOSEN.items():
        e = experiments[name]
        folder = ROOT / "models" / "float32" / name
        card = json.loads((folder / "model_card.json").read_text(encoding="utf8"))
        model = keras.models.load_model(folder / "model.keras")
        for i, layer in enumerate(model.layers):
            models[f"{sensor}/w{i}"], models[f"{sensor}/b{i}"] = layer.get_weights()
        models[f"{sensor}/mean"], models[f"{sensor}/scale"] = e.mean, e.scale
        rows = table[table.model == sensor].set_index("version")
        shutil.copy(ROOT / "models/int8" / f"{sensor}.tflite", OUT / f"{sensor}.tflite")
        cards[sensor] = {"model": name, "layers": card["layers"], "parameters": card["parameters"],
                         "activations": [layer.activation.__name__ for layer in model.layers],
                         "features": e.features, "limits": limits[sensor],
                         "test": {version: {"recall": float(r.recall), "false_alarms": int(r.FP),
                                            "healthy": int(r.FP + r.TN)} for version, r in rows.iterrows()}}
        # Healthy replay uses only windows that the model never trained on.
        for part in ("validation", "test"):
            meta = e.meta[part]
            for (load, condition), rows in meta.groupby(["load_Nm", "condition"]):
                if condition == "Normal" and part == "validation":
                    continue
                raw = e.X[part][rows.index] * e.scale + e.mean
                replay[f"{sensor}|{load}|{condition}"] = raw.astype(np.float32)
    table = pd.read_csv(ROOT / "processed/current.csv")
    table["condition"] = table["condition"].str.replace("Unbalalnce", "Unbalance")
    for (load, condition), rows in table.groupby(["load_Nm", "condition"]):
        if condition == "Normal":
            rows = rows.iloc[round(len(rows) * 0.8):]
        replay[f"temperature|{load}|{condition}"] = rows[["temp1_C_mean"]].to_numpy(np.float32)
    table = pd.read_csv(ROOT / "voltage_simulation/synthetic_voltage_12V_DC_1s.csv").query("split == 'test'")
    for condition, rows in table.groupby("condition"):
        replay[f"voltage|{condition}"] = rows[["mean_V", "std_V"]].to_numpy(np.float32)
    np.savez_compressed(OUT / "models.npz", **models)
    np.savez_compressed(OUT / "replay.npz", **replay)
    (OUT / "models.json").write_text(json.dumps(cards, indent=2), encoding="utf8")
    print(f"Wrote {len(cards)} models and {len(replay)} replay streams to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
