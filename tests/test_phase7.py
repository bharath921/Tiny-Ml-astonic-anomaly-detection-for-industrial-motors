"""Run from the repository root with: python -m pytest tests"""
from pathlib import Path
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "evaluation")]

import numpy as np
import pandas as pd
import pytest

from evaluate import window_metrics
from experiments import early_stopping_mask, load_all
from train_autoencoder import MODELS, choose_candidate, train_once

EXPERIMENTS = load_all()
IDS = [e.name for e in EXPERIMENTS]


@pytest.mark.parametrize("e", EXPERIMENTS, ids=IDS)
def test_no_faults_or_shared_windows_in_training(e):
    assert (e.labels("train") == 0).all()
    used = pd.concat([e.meta[p] for p in e.meta])
    assert not used.duplicated(["recording", "window"]).any()
    np.testing.assert_allclose(e.X["train"].mean(0), 0, atol=1e-4)
    np.testing.assert_allclose(e.X["train"].std(0), 1, atol=1e-4)


@pytest.mark.parametrize("e", EXPERIMENTS, ids=IDS)
def test_early_stopping_rows_are_held_back(e):
    held = early_stopping_mask(e)
    assert 0 < held.sum() < 0.3 * len(held)
    if e.sensor in ("12V_DC", "415V_AC"):       # whole simulated runs stay together
        runs = e.meta["train"]["recording"]
        assert set(runs[held]).isdisjoint(runs[~held])


@pytest.mark.parametrize("e", EXPERIMENTS, ids=IDS)
def test_saved_model_reproduces_saved_errors(e):
    import keras
    card = json.loads((MODELS / e.name / "model_card.json").read_text(encoding="utf8"))
    assert card["scaler"]["features"] == e.features
    model = keras.models.load_model(MODELS / e.name / "model.keras")
    with np.load(MODELS / e.name / "errors.npz") as saved:
        expected = saved[f"test_seed{card['seed']}"]
    x = e.X["test"]
    np.testing.assert_allclose(np.mean((x - model(x).numpy()) ** 2, axis=1), expected, rtol=1e-3)


def test_training_is_repeatable():
    e = next(e for e in EXPERIMENTS if e.name == "prepared/mic/main")
    first, second = (train_once(e, "compact_tanh", 0)[1]["val_loss"] for _ in range(2))
    np.testing.assert_allclose(first, second, rtol=1e-5)


def test_metrics_by_hand():
    m = window_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.9, 0.8, 0.2]), 0.5)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (1, 1, 1, 1)
    assert m["recall"] == m["false_positive_rate"] == 0.5


def test_smallest_adequate_candidate_wins():
    runs = [{"candidate": "big", "parameters": 100, "best_loss": 1.0},
            {"candidate": "small", "parameters": 10, "best_loss": 1.05}]
    assert choose_candidate(runs, 0.10)[0] == "small"
    assert choose_candidate(runs, 0.01)[0] == "big"
