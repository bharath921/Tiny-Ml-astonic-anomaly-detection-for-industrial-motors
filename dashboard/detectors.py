"""Score one second of data from each sensor. Every score is a ratio to a limit."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from thresholds import healthy_limit

ACTIVATIONS = {"tanh": np.tanh, "relu": lambda x: np.maximum(x, 0), "linear": lambda x: x}


def _reasons(squared, names):
    top, total = np.argsort(-squared)[:3], max(squared.sum(), 1e-12)
    return [{"feature": names[i], "share": float(squared[i] / total)} for i in top]


def load_score(raw, reference, names):
    """Distance from the healthy current signature at a known replay load."""
    if names != reference["features"]:
        raise ValueError("Rebuild the current reference after changing the feature order.")
    squared = ((np.asarray(raw, float) - reference["mean"]) / reference["scale"]) ** 2
    return float(squared.mean() / reference["limit"]), _reasons(squared, names)


class Autoencoder:
    """A trained autoencoder: INT8 when LiteRT is installed, otherwise float32 in NumPy."""

    def __init__(self, sensor, card, arrays, folder, engine="auto"):
        self.names = card["features"]
        self.mean, self.scale = arrays[f"{sensor}/mean"], arrays[f"{sensor}/scale"]
        self.layers = [(arrays[f"{sensor}/w{i}"], arrays[f"{sensor}/b{i}"], ACTIVATIONS[name])
                       for i, name in enumerate(card["activations"])]
        self.engine, self.interpreter = "float32", None
        if engine in ("auto", "int8"):
            try:
                from quantization.tflite_tools import TFLiteModel
                self.interpreter = TFLiteModel(Path(folder) / f"{sensor}.tflite")
                self.engine = "int8"
            except (ImportError, ValueError, OSError):
                if engine == "int8":
                    raise
        self.limit = card["limits"][self.engine]
        self.float_limit = card["limits"]["float32"]
        self.fallback = False

    def score(self, raw, guard=False):
        z = (np.asarray(raw, float) - self.mean) / self.scale
        self.fallback = bool(guard and self.interpreter and self.interpreter.outside_range(z))
        if self.interpreter and not self.fallback:
            output = self.interpreter.run(z)
        else:
            output = z
            for weights, bias, activation in self.layers:
                output = activation(output @ weights + bias)
        squared = (z - output) ** 2
        limit = self.float_limit if self.fallback else self.limit
        return float(squared.mean() / limit), _reasons(squared, self.names)


class HealthyBaseline:
    """Distance from this machine's own healthy readings, learned by calibration."""
    engine = "healthy baseline"

    def __init__(self, samples, floor, names, margin):
        samples = np.asarray(samples, float)
        cut = max(2, round(len(samples) * 0.7))
        self.names, self.mean = names, samples[:cut].mean(0)
        self.scale = np.maximum(samples[:cut].std(0), floor)
        # The last 30% was not used for the mean and spread, so it gives an honest limit.
        held_back = (((samples[cut:] - self.mean) / self.scale) ** 2).mean(1)
        self.limit = healthy_limit(held_back) * margin

    def score(self, features):
        squared = ((np.asarray(features, float) - self.mean) / self.scale) ** 2
        return float(squared.mean() / self.limit), _reasons(squared, self.names)


class PrototypeAutoencoder:
    """An INT8 autoencoder trained on this machine's own data by training/train_prototype.py."""
    engine = "int8 autoencoder"

    def __init__(self, folder, sensor, baseline_id, margin, baseline=None):
        from quantization.tflite_tools import TFLiteModel
        card = json.loads((Path(folder) / f"{sensor}.json").read_text(encoding="utf8"))
        if card["baseline_id"] != baseline_id:
            raise ValueError("This model belongs to an older calibration.")
        self.names, self.mean, self.scale = card["features"], np.array(card["mean"]), np.array(card["scale"])
        self.limit = card["limit"] * margin
        self.model = TFLiteModel(Path(folder) / f"{sensor}.tflite")
        self.baseline = baseline
        self.fallback = False

    def score(self, features):
        z = (np.asarray(features, float) - self.mean) / self.scale
        self.fallback = self.baseline is not None and self.model.outside_range(z)
        if self.fallback:
            return self.baseline.score(features)
        squared = (z - self.model.run(z)) ** 2
        return float(squared.mean() / self.limit), _reasons(squared, self.names)


def _two_limits(value, warning, anomaly, ratio):
    """1.0 at the warning limit, rising to `ratio` at the anomaly limit."""
    if value <= warning:
        return max(value, 0) / warning
    return 1 + (ratio - 1) * (value - warning) / (anomaly - warning)


def temperature_score(celsius, config):
    limits = config["temperature_limits_C"]
    return _two_limits(float(celsius), limits["warning"], limits["anomaly"], config["anomaly_ratio"])


def voltage_score(mean, ripple, config):
    limits = config["voltage_tolerance_percent"]
    deviation = abs(float(mean) / config["nominal_voltage_V"] - 1) * 100
    return max(_two_limits(deviation, limits["warning"], limits["anomaly"], config["anomaly_ratio"]),
               float(ripple) / config["voltage_ripple_limit_V"])
