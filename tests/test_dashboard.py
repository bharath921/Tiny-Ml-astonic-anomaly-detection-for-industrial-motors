"""Checks the web application: models, decisions, routes and the browser preview."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from dashboard.app import create_app
from dashboard.build_preview import preview_data
from dashboard.detectors import temperature_score, voltage_score
from dashboard.monitor import Monitor
from fusion.decision_engine import SensorState, machine_state


@pytest.fixture
def monitor(tmp_path):
    return Monitor(seed=0, data_folder=tmp_path)


def run(monitor, seconds, **choice):
    if choice:
        monitor.configure(choice)
    for _ in range(seconds):
        monitor.tick()
    return monitor.snapshot()


@pytest.mark.parametrize("engine,tolerance", [("float32", 5e-3), ("int8", 0.35)])
@pytest.mark.parametrize("sensor,folder", [("vibration", "all_loads/vibration/main"),
                                           ("current", "all_loads/current/main"), ("sound", "prepared/mic/main")])
def test_runtime_model_matches_keras_errors(sensor, folder, engine, tolerance):
    sys.path.insert(0, str(ROOT / "training"))
    from experiments import load_all
    config = json.loads((ROOT / "dashboard/config.json").read_text(encoding="utf8"))
    model = Monitor(config={**config, "engine": engine}).models[sensor]
    assert model.engine == engine
    e = next(e for e in load_all() if e.name == folder)
    card = json.loads((ROOT / "models/float32" / folder / "model_card.json").read_text(encoding="utf8"))
    with np.load(ROOT / "models/float32" / folder / "errors.npz") as saved:
        expected = saved[f"test_seed{card['seed']}"]
    picks = range(0, len(expected), max(1, len(expected) // 40))
    scores = [model.score(e.X["test"][i] * e.scale + e.mean)[0] * model.limit for i in picks]
    # INT8 is compared by its median change, since single small errors move more.
    change = np.abs(np.array(scores) / expected[list(picks)] - 1)
    assert (change.max() if engine == "float32" else np.median(change)) < tolerance


def test_one_odd_second_is_ignored_and_clearing_takes_time(monitor):
    sensor = SensorState(monitor.config)
    assert [sensor.update(r) for r in (0.5, 9, 0.5, 0.5, 0.5)][-1] == "NORMAL"
    assert [sensor.update(2) for _ in range(3)][-1] == "WARNING"
    assert [sensor.update(0.5) for _ in range(4)][-1] == "WARNING"
    assert sensor.update(0.5) == "NORMAL"


def test_worst_sensor_sets_the_machine_state():
    assert machine_state({"a": "NORMAL", "b": "WARNING", "c": "ANOMALY"}) == "ANOMALY"
    assert machine_state({"a": "NORMAL", "b": "SENSOR ERROR"}) == "SENSOR ERROR"
    assert machine_state({"a": "NORMAL", "b": "NOT AVAILABLE"}) == "NORMAL"
    assert machine_state({"a": "NOT AVAILABLE"}) == "SENSOR ERROR"
    assert machine_state({"a": "NORMAL", "b": "NEEDS BASELINE"}) == "NEEDS BASELINE"
    assert machine_state({"a": "NORMAL", "b": "PAUSED"}) == "STOPPED"
    assert machine_state({"a": "ANOMALY", "b": "PAUSED"}) == "ANOMALY"


def test_fixed_limits(monitor):
    c = monitor.config
    assert temperature_score(50, c) == 1 and temperature_score(65, c) == pytest.approx(3)
    assert voltage_score(12, 0.03, c) < 1
    assert voltage_score(10.8, 0.03, c) == pytest.approx(1)
    assert voltage_score(0, 0, c) > 3 and voltage_score(12, 1.2, c) > 3


def test_bearing_fault_and_unplugged_sensor(monitor):
    fault = run(monitor, 10, mode="replay", load=2, condition="BPFI_30")
    assert fault["machine"] == "ANOMALY" and "vibration" in fault["causes"]
    assert fault["sensors"]["sound"]["state"] == "NOT AVAILABLE"
    assert run(monitor, 10, mode="simulation", fault="vibration sensor unplugged")["machine"] == "SENSOR ERROR"


def test_calibration_needs_a_healthy_running_motor(monitor):
    run(monitor, 5, mode="simulation")
    monitor.start_calibration(60)
    assert run(monitor, 60)["calibration"] is None
    assert monitor.events[0]["text"] == "Healthy baseline saved."
    run(monitor, 10, mode="simulation", fault="imbalance")
    with pytest.raises(ValueError, match="not normal"):
        monitor.start_calibration(60)
    monitor.start_calibration(60, confirmed=True)
    run(monitor, 3, mode="simulation", fault="motor stopped")
    with pytest.raises(ValueError, match="Start the motor"):
        monitor.start_calibration(60)
    with pytest.raises(ValueError, match="length"):
        monitor.start_calibration(7)


def test_stopped_motor_is_paused_and_start_surge_skipped(monitor):
    assert run(monitor, 3, mode="simulation", fault="motor stopped")["machine"] == "STOPPED"
    assert run(monitor, 3, mode="simulation", fault="normal")["machine"] == "STOPPED"
    result = run(monitor, 5)
    assert result["machine"] == "NORMAL" and result["running_seconds"] == 8 and result["second"] == 11


@pytest.mark.parametrize("fault,cause", [("imbalance", "vibration"), ("bearing knock", "sound"),
                                         ("motor overload", "current"), ("overheating", "temperature"),
                                         ("voltage drop", "voltage")])
def test_simulated_faults_are_found_through_the_real_pipeline(monitor, fault, cause):
    assert run(monitor, 60, mode="simulation")["machine"] == "NORMAL"
    result = run(monitor, 6, mode="simulation", fault=fault)
    assert result["machine"] == "ANOMALY" and cause in result["causes"]


def test_export_keeps_the_fault_that_was_active(monitor):
    run(monitor, 2, mode="simulation")
    run(monitor, 2, mode="simulation", fault="overheating")
    assert [row[2] for row in list(monitor.csv_rows())[1:]] == ["simulation normal"] * 2 + ["simulation overheating"] * 2


def test_signals_show_the_fault_and_the_healthy_shape(monitor):
    signals = run(monitor, 2, mode="replay", load=0, condition="BPFI_30")["signals"]
    bands = signals["vibration"]
    assert list(bands["now"]) == ["0 to 100 Hz", "100 to 500 Hz", "500 to 2000 Hz", "2000 to 12800 Hz"]
    assert sum(bands["now"].values()) > 5 * sum(bands["healthy"].values())
    assert "sound" not in signals
    signals = run(monitor, 2, mode="simulation")["signals"]
    assert len(signals["sound"]["now"]) == len(signals["sound"]["healthy"]) == 64
    assert signals["vibration"]["now"]["50 to 150 Hz"] == pytest.approx(signals["vibration"]["healthy"]["50 to 150 Hz"], rel=0.2)


def test_routes(monitor, monkeypatch):
    monkeypatch.setattr("dashboard.monitor.has_sensor_bus", lambda: False)
    client = create_app(monitor).test_client()
    assert client.get("/").status_code == 200
    run(monitor, 3)
    assert client.get("/api/state").get_json()["second"] == 3
    assert len(client.get("/api/trend").get_json()) == 3
    assert client.get("/api/export.csv").data.decode().count("\n") == 4
    assert client.get("/api/setup").get_json()["options"]["recordings"]["0"][0] == "Normal"
    for bad in ({"mode": "replay", "load": 9, "condition": "Normal"}, {"mode": "live"}, {"mode": "hardware"}, ["x"],
                {"mode": "replay", "load": 0, "condition": "../x"}):
        assert client.post("/api/source", json=bad).status_code == 400
    assert client.post("/api/source", json={"mode": "simulation", "fault": "overheating"}).status_code == 200
    assert client.post("/api/source", data="mode=simulation").status_code == 415


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is only needed for this check")
def test_preview_gives_the_same_states_as_python(monitor, tmp_path):
    content = preview_data()
    data = tmp_path / "data.json"
    data.write_text(json.dumps(content, default=float), encoding="utf8")
    cases = [{"mode": "replay", "load": load, "condition": condition, "voltage": voltage}
             for load, names in monitor.options()["recordings"].items() for condition in names
             for voltage in ("normal", "undervoltage")]
    cases += [{"mode": "simulation", "fault": fault} for fault in monitor.options()["simulated_faults"]]
    script = f"""const make = require({json.dumps(str(ROOT / 'dashboard/static/preview.js'))});
      const app = make(JSON.parse(require('fs').readFileSync({json.dumps(str(data))})));
      (async () => {{ const out = []; for (const c of {json.dumps(cases)}) {{ await app.request('source', c);
      const seen = [app.state().machine]; for (let i = 1; i < 60; i++) {{ app.tick(); seen.push(app.state().machine); }}
      out.push(seen); }} console.log(JSON.stringify(out)); }})()"""
    result = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    for case, seen in zip(cases, result):
        if case["mode"] == "simulation":        # the preview replays these recorded readings
            stream = iter(content["simulated"][case["fault"]])
            monitor._read_device = lambda: {n: r if isinstance(r, str) else tuple(r) for n, r in next(stream).items()}
            monitor.configure({"mode": "replay", "load": 2, "condition": "Normal"})     # start a new session
            if case["fault"] != "normal":
                continue
        monitor.configure(case)
        expected = []
        for _ in range(60):
            monitor.tick()
            expected.append(monitor.machine)
        assert seen == expected, case
