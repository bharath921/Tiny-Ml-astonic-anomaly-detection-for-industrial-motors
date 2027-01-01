"""Checks the saved INT8 files and the threshold rule."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import numpy as np
import pandas as pd
import pytest

from quantization.tflite_tools import TFLiteModel
from thresholds import healthy_limit


def test_threshold_rule():
    errors = np.exp(np.random.default_rng(0).normal(1, 0.2, 100000))
    assert healthy_limit(errors) == pytest.approx(np.exp(1.6), rel=0.01)


@pytest.mark.parametrize("name", ["sound", "vibration", "current", "sound_cnn"])
def test_int8_files_are_fully_integer_and_keep_detection(name):
    model = TFLiteModel(ROOT / "models/int8" / f"{name}.tflite")
    assert model.is_int8 and model.output["dtype"] == np.int8
    table = pd.read_csv(ROOT / "evaluation/metrics/quantization.csv").query("model == @name").set_index("version")
    assert abs(table.roc_auc["int8"] - table.roc_auc["float32"]) < 0.02
    limits = json.loads((ROOT / "models/limits.json").read_text())[name]
    assert limits["int8"] == pytest.approx(table.threshold["int8"], rel=1e-3)
