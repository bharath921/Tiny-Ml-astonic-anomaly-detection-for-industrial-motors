from types import SimpleNamespace
import numpy as np
from dashboard.detectors import Autoencoder, PrototypeAutoencoder, load_score
from dashboard.monitor import Monitor
from dashboard.app import create_app
import pytest


def test_nonfinite_blocks():
    assert Monitor._extract({"voltage": np.array([np.nan]), "sound": np.array([])}) == {}


def test_bad_limit_order():
    with pytest.raises(ValueError, match="temperature_limits"):
        Monitor(config={"temperature_limits_C": {"warning": 60, "anomaly": 40}})


def test_bad_calibration_body():
    assert create_app(Monitor()).test_client().post("/api/calibrate", json=[]).status_code == 400


def test_out_of_range_uses_float_threshold():
    monitor = Monitor()
    model = monitor.models["current"]
    raw = model.mean + 500 * model.scale
    fp = Autoencoder("current",monitor.cards["current"],
                     np.load("dashboard/runtime/models.npz"),".","float32")
    assert model.score(raw, guard=True)[0] == pytest.approx(fp.score(raw)[0])
    assert model.fallback
    model.score(model.mean, guard=True)
    assert not model.fallback


def test_prototype_range_guard():
    detector = PrototypeAutoencoder.__new__(PrototypeAutoencoder)
    detector.mean, detector.scale = np.zeros(1), np.ones(1)
    detector.model = SimpleNamespace(outside_range=lambda x: True)
    detector.baseline = SimpleNamespace(score=lambda x: (4, []))
    assert detector.score([500]) == (4, [])
    assert detector.fallback


def test_known_load_score():
    monitor = Monitor()
    model = monitor.models["current"]
    for load, ref in monitor.references.items():
        assert load_score(ref["mean"], ref, model.names)[0] == 0
        monitor.configure({"mode":"replay","load":load,"condition":"BPFI_03"})
        row = monitor.replay[f"current|{load}|BPFI_03"][0]
        result = monitor._read_replay()["current"]
        assert result[1] == max(model.score(row,guard=True)[0],load_score(row,ref,model.names)[0])


def test_invalid_measurement_cancels_calibration():
    monitor = Monitor(seed=0)
    monitor.configure({"mode":"simulation"})
    monitor.tick()
    before = monitor.detectors
    monitor.start_calibration(60)
    with pytest.raises(ValueError, match="already"):
        monitor.start_calibration(60)
    blocks,_ = monitor.device.read()
    blocks["voltage"] = np.array([np.nan])
    monitor.device.read = lambda: (blocks,{})
    monitor.tick()
    assert monitor.calibration is None and monitor.detectors is before
    assert monitor.last["sensors"]["voltage"]["state"] == "SENSOR ERROR"


def test_simulation_switch_does_not_mix_calibration_windows():
    monitor = Monitor(seed=1)
    monitor.configure({"mode":"simulation"})
    monitor.tick()
    monitor.start_calibration(60)
    monitor.configure({"mode":"simulation","fault":"motor overload"})
    assert monitor.calibration is None


def test_worker_accepts_stop_event():
    import threading
    stop = threading.Event()
    monitor = Monitor()
    stop.set()
    monitor.run(stop)
    assert monitor.second == 0


def test_unseen_windows_do_not_change_reference():
    from evaluation.check_replay import fit_reference
    import pandas as pd
    rows = pd.DataFrame({"window": range(100), "current": np.arange(100,dtype=float)})
    before = fit_reference(rows, ["current"])
    rows.loc[80:, "current"] = 1e6
    assert fit_reference(rows, ["current"]) == before
