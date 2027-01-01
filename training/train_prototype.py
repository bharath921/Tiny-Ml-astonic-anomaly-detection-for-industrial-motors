"""Train INT8 autoencoders for sound and vibration on YOUR motor's healthy readings.

1. On the Raspberry Pi, calibrate for 10 minutes in live mode.
2. Copy data/prototype/healthy_baseline.npz to the same folder on your PC.
3. On the PC:  python training/train_prototype.py
4. Copy data/prototype/models/ back to the Pi and restart the dashboard.

Until then the Pi uses the simpler healthy baseline, which needs no training.
"""
from pathlib import Path
import argparse
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from dashboard.baseline_store import LEARNED
from experiments import CONFIG, Experiment
from quantization.tflite_tools import TFLiteModel, convert
from thresholds import healthy_limit
from train_autoencoder import train_once

SHAPE = {"sound": "mic", "vibration": "vibration"}     # which bottleneck size to borrow
MINIMUM_SECONDS = 300


def train(folder, minimum=MINIMUM_SECONDS, seeds=None):
    """Returns sensor -> summary. Fits on the first 70% and sets the limit on the last 30%."""
    folder = Path(folder)
    with np.load(folder / "healthy_baseline.npz") as data:
        data = dict(data)
    results = {}
    for sensor, shape in SHAPE.items():
        if sensor not in data or len(data[sensor]) < minimum:
            print(f"{sensor}: skipped. It needs at least {minimum} healthy seconds and has {len(data.get(sensor, []))}.")
            continue
        names, floor = LEARNED[sensor]
        cut = round(len(data[sensor]) * 0.7)
        mean = data[sensor][:cut].mean(0)
        scale = np.maximum(data[sensor][:cut].std(0), floor)
        z = ((data[sensor] - mean) / scale).astype(np.float32)
        meta = pd.DataFrame({"recording": "healthy", "window": range(cut), "load_Nm": -1,
                             "condition": "Normal", "anomaly": 0})
        experiment = Experiment(f"prototype/{sensor}", "prototype", shape, "main", names, mean, scale,
                                {"train": z[:cut]}, {"train": meta})
        runs = [train_once(experiment, "compact_tanh", seed) for seed in seeds or CONFIG["random_seeds"]]
        model, history = min(runs, key=lambda run: min(run[1]["val_loss"]))
        content = convert(model, z[:cut])
        runner = TFLiteModel(content)
        held_back = np.array([np.mean((x - runner.run(x)) ** 2) for x in z[cut:]])
        output = folder / "models"
        output.mkdir(exist_ok=True)
        (output / f"{sensor}.tflite").write_bytes(content)
        card = {"baseline_id": str(data["baseline_id"]), "features": names, "mean": mean.tolist(),
                "scale": scale.tolist(), "limit": healthy_limit(held_back), "training_seconds": cut,
                "limit_seconds": len(held_back), "parameters": model.count_params()}
        (output / f"{sensor}.json").write_text(json.dumps(card), encoding="utf8")
        results[sensor] = {"KB": len(content) / 1024, "held_back_loss": min(history["val_loss"]),
                           "healthy_seconds_over_limit": int((held_back > card["limit"]).sum())}
        print(f"{sensor}: trained on {cut} s, limit from {len(held_back)} s, {len(content) / 1024:.1f} KB INT8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default=ROOT / "data" / "prototype")
    train(parser.parse_args().folder)
