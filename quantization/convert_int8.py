"""Convert the chosen models to INT8 and compare them with float32.

    python quantization/convert_int8.py

Calibration inputs come only from healthy training windows. Errors are always computed
against the original standardized input, so a fault that saturates the INT8 input still
gives a large error. Thresholds come from healthy validation errors of the same version.
"""
from pathlib import Path
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "evaluation"), str(ROOT)]

import numpy as np
import pandas as pd

from evaluate import window_metrics
from experiments import load_all
from quantization.tflite_tools import TFLiteModel, convert
from thresholds import healthy_limit
from train_sound_cnn import load_recording, patches, second_errors

MODELS = ROOT / "models"
CHOSEN = {"sound": "prepared/mic/main", "vibration": "all_loads/vibration/main", "current": "all_loads/current/main"}


def dense_case(name):
    e = next(e for e in load_all() if e.name == name)
    healthy = e.labels("validation") == 0
    return {"folder": name, "calibration": e.X["train"], "validation": e.X["validation"][healthy],
            "test": e.X["test"], "labels": e.labels("test"), "errors": lambda x, y: ((x - y) ** 2).mean(1)}


def cnn_case():
    with np.load(MODELS / "float32/sound_cnn/scaler.npz") as s:
        scale = lambda x: (x - s["mean"]) / s["scale"]
        normal = scale(load_recording("Normal"))
        faults = [scale(load_recording(n)) for n in ("BPFI_10", "BPFO_10")]
    test = np.concatenate([normal[50:]] + faults)
    return {"folder": "sound_cnn", "calibration": patches(normal[:35]), "validation": patches(normal[35:50]),
            "test": patches(test), "labels": np.r_[np.zeros(10, int), np.ones(120, int)], "errors": second_errors}


def main():
    import keras
    rows, limits = [], {}
    for folder in ("tflite_float32", "int8"):
        (MODELS / folder).mkdir(exist_ok=True)
    cases = {name: dense_case(path) for name, path in CHOSEN.items()}
    cases["sound_cnn"] = cnn_case()
    for name, case in cases.items():
        model = keras.models.load_model(MODELS / "float32" / case["folder"] / "model.keras")
        files = {"float32": convert(model), "int8": convert(model, case["calibration"])}
        edge = {}
        for version, content in files.items():
            path = MODELS / ("int8" if version == "int8" else "tflite_float32") / f"{name}.tflite"
            path.write_bytes(content)
            runner = TFLiteModel(content)
            started = time.perf_counter()
            outputs = {part: np.stack([runner.run(x) for x in case[part]]) for part in ("validation", "test")}
            latency = (time.perf_counter() - started) / (len(case["validation"]) + len(case["test"])) * 1e6
            errors = {part: case["errors"](case[part], outputs[part]) for part in outputs}
            limit = healthy_limit(errors["validation"])
            limits.setdefault(name, {})[version] = limit
            edge[version] = errors["test"]
            m = window_metrics(case["labels"], errors["test"], limit)
            rows.append({"model": name, "version": version, "parameters": model.count_params(),
                         "size_KB": len(content) / 1024, "this_computer_us_per_inference": latency, "threshold": limit,
                         **{k: m[k] for k in ("TP", "FN", "FP", "TN", "accuracy", "precision", "recall", "f1",
                                              "false_positive_rate", "roc_auc")}})
        rows[-1]["compression_ratio"] = rows[-2]["size_KB"] / rows[-1]["size_KB"]
        rows[-1]["median_error_change_percent"] = float(np.median(np.abs(edge["int8"] / edge["float32"] - 1)) * 100)
        x = np.abs(case["test"]).reshape(len(case["test"]), -1).max(1)
        rows[-1]["test_inputs_saturated"] = float((x > np.abs(case["calibration"]).max()).mean())
    (MODELS / "limits.json").write_text(json.dumps(limits, indent=2), encoding="utf8")
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "evaluation/metrics/quantization.csv", index=False, float_format="%.5g")
    print(table.drop(columns=["accuracy", "f1", "precision"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
