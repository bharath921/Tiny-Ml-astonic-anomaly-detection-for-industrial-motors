"""Login, saved history, watchdog, recorded tests and the INT8 default."""
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

import pytest

from dashboard.access import Access
from dashboard.app import create_app
from dashboard.history_store import HistoryStore
from dashboard.monitor import Monitor
from evaluate_prototype import summarize, wilson


def run(monitor, seconds, **choice):
    if choice:
        monitor.configure(choice)
    for _ in range(seconds):
        monitor.tick()
    return monitor.snapshot()


@pytest.fixture
def monitor(tmp_path):
    made = Monitor(seed=0, data_folder=tmp_path)
    yield made
    made.close_device()


def sensors(score, value=1.0):
    return {"vibration": {"score": score, "value": value}, "sound": {"score": None, "value": None}}


def test_login_protects_everything(monitor, tmp_path):
    access = Access(tmp_path)
    with pytest.raises(ValueError):
        access.set_password("short")
    access.set_password("correct horse")
    assert "correct" not in (tmp_path / "access.json").read_text()
    client = create_app(monitor, Access(tmp_path)).test_client()
    for path in ("/api/state", "/api/setup", "/api/trend", "/api/export.csv", "/api/past?hours=24"):
        assert client.get(path).status_code == 401
    for path in ("/api/source", "/api/calibrate", "/api/trial", "/api/silence"):
        assert client.post(path, json={}).status_code == 401
    assert client.get("/").headers["Location"] == "/login"
    assert client.post("/login", data={"password": "wrong"}).status_code == 401
    reply = client.post("/login", data={"password": "correct horse"})
    assert reply.headers["Location"] == "/" and "HttpOnly" in reply.headers["Set-Cookie"]
    state = client.get("/api/state")
    assert state.status_code == 200 and "Set-Cookie" not in state.headers     # cannot undo a sign-out
    client.post("/api/logout", json={})
    assert client.get("/api/state").status_code == 401


def test_wrong_passwords_are_slowed_down(monitor, tmp_path):
    Access(tmp_path).set_password("correct horse")
    client = create_app(monitor, Access(tmp_path)).test_client()
    codes = [client.post("/login", data={"password": "no"}).status_code for _ in range(5)]
    assert codes == [401, 401, 401, 401, 429]
    assert client.post("/login", data={"password": "correct horse"}).status_code == 429


def test_network_start_needs_a_password(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "dashboard/app.py"), "--host", "0.0.0.0", "--port", "5999"],
                            env={**os.environ, "MACHINE_MONITOR_DATA": str(tmp_path)}, capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and "Set a password first" in result.stdout


def test_history_keeps_the_worst_minute_and_old_rows_expire(tmp_path):
    store = HistoryStore(tmp_path / "h.db", days_kept=2)
    now = time.time() // 60 * 60 - 600
    store.add("hardware", "NORMAL", sensors(0.5), now - 3 * 86400)
    store.add("hardware", "NORMAL", sensors(0.5), now)
    store.add("hardware", "ANOMALY", sensors(7), now + 1)
    store.add("hardware", "NORMAL", sensors(0.4), now + 241)
    store.add("simulation", "NORMAL", sensors(99), now + 242)
    store.close()
    store = HistoryStore(tmp_path / "h.db", days_kept=2)
    assert [r["scores"]["vibration"] for r in store.trend("hardware", 24)["rows"]] == [7, 0.4]
    assert len(store.trend("hardware", 168)["rows"]) in (1, 2)
    assert [r[0] for r in store.db.execute("SELECT machine FROM minutes WHERE mode='hardware' ORDER BY start")] == ["ANOMALY", "NORMAL"]
    store.close()


def test_events_survive_a_restart(monitor, tmp_path):
    run(monitor, 3, mode="simulation")
    run(monitor, 6, mode="simulation", fault="overheating")
    monitor.close_device()
    again = Monitor(seed=0, data_folder=tmp_path)
    again.configure({"mode": "simulation"})
    assert any(e["text"] == "Cause: temperature." for e in again.snapshot()["events"])
    assert len(again.past_trend(24)["rows"]) >= 1
    again.configure({"mode": "replay", "load": 0, "condition": "Normal"})
    assert not again.snapshot()["events"]       # recordings never mix with saved history
    with pytest.raises(ValueError):
        again.past_trend(24)


def test_monitoring_continues_when_history_cannot_be_saved(monitor):
    run(monitor, 2, mode="simulation")
    monitor.store.db.close()
    result = run(monitor, 3, mode="simulation", fault="overheating")
    assert result["machine"] == "ANOMALY" and any("History is not being saved" in e["text"] for e in result["events"])


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX") or sys.platform == "win32", reason="systemd runs on Linux only")
def test_watchdog_hears_only_successful_seconds(monitor, tmp_path, monkeypatch):
    import threading
    path = str(tmp_path / "s")
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as link:
        link.bind(path)
        link.settimeout(3)
        monkeypatch.setenv("NOTIFY_SOCKET", path)
        monitor.config["update_seconds"] = 0.05
        stop = threading.Event()
        worker = threading.Thread(target=monitor.run, args=(stop,))
        worker.start()
        assert b"WATCHDOG=1" in link.recv(100)
        monitor.tick = lambda: 1 / 0
        time.sleep(0.2)
        link.setblocking(False)
        with pytest.raises(BlockingIOError):
            while True:
                link.recv(100)
        time.sleep(0.2)
        with pytest.raises(BlockingIOError):
            link.recv(100)
        stop.set()
        worker.join()


def test_recorded_tests_and_their_summary(monitor, tmp_path):
    with pytest.raises(ValueError, match="simulated motor or live"):
        monitor.start_trial("healthy running", 30)
    run(monitor, 2, mode="simulation")
    monitor.start_trial("healthy running", 30)
    with pytest.raises(ValueError, match="Wait"):
        monitor.start_trial("healthy running", 30)
    assert run(monitor, 30)["trial"] is None
    for _ in range(2):
        run(monitor, 5, mode="simulation", fault="imbalance")
        monitor.start_trial("imbalance weight", 30)
        run(monitor, 30)
    monitor.start_trial("imbalance weight", 60)
    run(monitor, 2, mode="simulation", fault="normal")          # ends this test early
    trials = [json.loads(p.read_text()) for p in sorted((tmp_path / "trials").glob("*.json"))]
    assert [t["complete"] for t in trials] == [True, True, True, False]
    rows, healthy = summarize(trials)
    assert rows[0]["tests"] == rows[0]["detected"] == 2 and rows[0]["median_delay_s"] == 3
    assert healthy["false_alarms"] == 0 and healthy["hours"] == pytest.approx(30 / 3600)


def test_wilson_interval():
    low, high = wilson(9, 10)
    assert low == pytest.approx(0.596, abs=0.002) and high == pytest.approx(0.982, abs=0.002)


def test_int8_runs_every_replay_reading_by_default(monitor):
    for condition in ("Normal", "BPFO_30"):
        result = run(monitor, 5, mode="replay", load=2, condition=condition)
        assert set(result["engines"].values()) == {"int8"} and not result["fallbacks"]
    monitor.config["int8_range_fallback"] = True
    assert run(monitor, 1)["fallbacks"] == ["vibration"]


def test_past_route(monitor):
    client = create_app(monitor).test_client()
    assert client.get("/api/past?hours=24").status_code == 400      # replay has no saved history
    monitor.configure({"mode": "simulation"})
    assert client.get("/api/past?hours=24").status_code == 200
    assert client.get("/api/past?hours=5").status_code == 400
    assert client.post("/api/trial", json={"label": "x", "seconds": 30}).status_code == 400
