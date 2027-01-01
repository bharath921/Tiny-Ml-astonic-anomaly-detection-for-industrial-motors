"""The monitoring loop: read a source, score it, decide a state, keep the history.

Three sources: replay (KAIST recordings and their trained models), simulation (virtual
motor) and hardware (real sensors). Simulation and hardware share one path: raw data,
hardware/features.py, then a healthy baseline or a model trained on it.
"""
from collections import deque
from datetime import datetime
from pathlib import Path
import json
import os
import re
import sqlite3
import sys
import threading
import time

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from dashboard import baseline_store
from dashboard.detectors import Autoencoder, temperature_score, voltage_score, load_score
from dashboard.disk_log import DiskLog
from dashboard.history_store import HistoryStore
from dashboard.trials import LABELS, LENGTHS, Trial
from dashboard.watchdog import notify
from fusion.decision_engine import (ANOMALY, NEEDS_BASELINE, NORMAL, NOT_AVAILABLE, PAUSED, SENSOR_ERROR,
                                    STOPPED, WARNING, SensorState, advice, machine_state)
from hardware import features
from hardware.virtual_motor import FAULTS, VirtualMotor

SENSORS = ("sound", "vibration", "current", "temperature", "voltage")
COLUMNS = ["time", "second", "source", "machine"] + [f"{s}_{k}" for s in SENSORS for k in ("value", "score", "state")]


def band_powers(vector, names):
    """Add up vibration power over all sensors or axes, for each frequency band."""
    totals = {}
    for value, name in zip(vector, names):
        band = re.search(r"power(?: at |_)(\d+)(?: to |_)(\d+)", name)
        if band:            # KAIST features hold power itself, prototype features its logarithm
            totals[band.groups()] = totals.get(band.groups(), 0) + (value if name.startswith("v") else np.exp(value))
    return {f"{low} to {high} Hz": float(f"{total:.4g}") for (low, high), total in totals.items()}


def has_sensor_bus():
    """True on a Raspberry Pi with I2C switched on."""
    return os.path.exists("/dev/i2c-1")


class Monitor:
    """Holds all live state. Every public method takes the lock."""

    def __init__(self, config=None, seed=None, live_factory=None, data_folder=None, alerts=None):
        self.config = config or json.loads((HERE / "config.json").read_text(encoding="utf8"))
        for field in ("temperature_limits_C", "voltage_tolerance_percent"):
            limits = self.config[field]
            if not 0 < limits["warning"] < limits["anomaly"] < float("inf"):
                raise ValueError(f"{field} requires positive, increasing limits.")
        for field in ("nominal_voltage_V", "voltage_ripple_limit_V", "baseline_margin"):
            if not 0 < self.config[field] < float("inf"):
                raise ValueError(f"Invalid {field}")
        if not all(type(self.config[key]) is int for key in ("confirm_windows", "confirm_out_of", "clear_windows")):
            raise ValueError("Use whole seconds for confirmation and clearing.")
        if not (1 <= self.config["confirm_windows"] <= self.config["confirm_out_of"]
                and self.config["clear_windows"] >= 1 and self.config["anomaly_ratio"] > 1):
            raise ValueError("Invalid alert confirmation settings.")
        self.references = json.loads((HERE / "runtime/current_reference.json").read_text())
        self.cards = json.loads((HERE / "runtime/models.json").read_text(encoding="utf8"))
        with np.load(HERE / "runtime/models.npz") as arrays:
            arrays = dict(arrays)
        with np.load(HERE / "runtime/replay.npz") as data:
            self.replay = dict(data)
        self.models = {name: Autoencoder(name, card, arrays, HERE / "runtime", self.config["engine"])
                       for name, card in self.cards.items()}
        self.seed, self.alerts, self.live_factory = seed, alerts, live_factory
        self.data_folder = Path(data_folder or os.environ.get("MACHINE_MONITOR_DATA") or ROOT / "data")
        self.lock = threading.RLock()
        self.process = psutil.Process()
        self.device = self.log = self.store = self.trial = None
        self.source = {}
        self.configure({"mode": "replay", "load": 2, "condition": "Normal", "voltage": "normal"})

    # ---- choices -----------------------------------------------------------------------
    @property
    def live_available(self):
        return self.live_factory is not None or has_sensor_bus()

    def options(self):
        recordings = {}
        for key in self.replay:
            if key.startswith("vibration|"):
                _, load, condition = key.split("|")
                recordings.setdefault(load, []).append(condition)
        for names in recordings.values():
            names.sort(key=lambda n: (n != "Normal", n))
        return {"recordings": recordings, "simulated_faults": list(FAULTS), "live_available": self.live_available,
                "trial_labels": LABELS, "trial_lengths": LENGTHS,
                "voltages": sorted((k.split("|")[1] for k in self.replay if k.startswith("voltage|")),
                                   key=lambda n: (n != "normal", n))}

    def _checked(self, choice):
        if not isinstance(choice, dict):
            raise ValueError("Send a JSON object.")
        mode, options = choice.get("mode"), self.options()
        if mode == "replay":
            source = {"mode": mode, "load": str(choice.get("load")), "condition": choice.get("condition"),
                      "voltage": choice.get("voltage", "normal")}
            if source["condition"] not in options["recordings"].get(source["load"], []):
                raise ValueError("That recording does not exist at this load.")
            if source["voltage"] not in options["voltages"]:
                raise ValueError("Unknown voltage condition.")
        elif mode == "simulation":
            source = {"mode": mode, "fault": choice.get("fault", "normal")}
            if source["fault"] not in options["simulated_faults"]:
                raise ValueError("Unknown simulated fault.")
        elif mode == "hardware":
            if not self.live_available:
                raise ValueError("Live sensors need the Raspberry Pi with I2C switched on.")
            source = {"mode": mode}
        else:
            raise ValueError("Mode must be replay, simulation or hardware.")
        return source

    def configure(self, choice):
        """Switch source and start a new session. Raises ValueError for an unknown choice."""
        source = self._checked(choice)
        with self.lock:
            if self.source.get("mode") == source["mode"] != "replay":
                if source["mode"] == "simulation":
                    if self.calibration and source["fault"] != self.device.fault:
                        self.calibration = None
                        self._event("INFO", "Calibration cancelled because the simulated condition changed.")
                    if self.trial and source["fault"] != self.device.fault:
                        self.stop_trial("The simulated condition changed during the test.")
                    self.device.fault = source["fault"]     # the same motor develops a fault
                self.source = source
                return
            self.close_device()
            self.source, self.calibration = source, None
            self.second = self.running_seconds = 0
            self.fallbacks = []
            self.settling = 0
            self.counters = {WARNING: 0, ANOMALY: 0}
            self.states = {s: SensorState(self.config) for s in SENSORS}
            self.history = deque(maxlen=self.config["history_rows"])
            self.events = deque(maxlen=200)
            self.machine, self.last, self.detectors, self.problems = NORMAL, None, {}, {}
            self.started = datetime.now()
            if source["mode"] != "replay":
                self._open_store()
            if source["mode"] == "simulation":
                self._start_simulation()
            elif source["mode"] == "hardware":
                self._start_hardware()

    def _open_store(self):
        try:
            self.store = HistoryStore(self.data_folder / "history.db", self.config["history_days_kept"])
            self.events.extend(self.store.events(self.source["mode"]))
        except (OSError, sqlite3.Error) as error:
            self._stop_storing(error)

    def _stop_storing(self, error):
        """Monitoring matters more than its history, so carry on without it."""
        self.store = None
        self._event(SENSOR_ERROR, f"History is not being saved: {error}")

    def _start_simulation(self):
        self.device = VirtualMotor(self.seed)
        samples = {name: [] for name in baseline_store.LEARNED}
        for _ in range(self.config["calibration_choices_seconds"][0]):
            for name, (_, vector) in self._extract(self.device.read()[0]).items():
                if vector is not None:
                    samples[name].append(vector)
        self._use_baseline(samples)
        self.device.fault = self.source["fault"]
        self._event("INFO", "The simulated motor was calibrated on 60 healthy seconds.")

    def _start_hardware(self):
        if self.live_factory:
            self.device = self.live_factory()
        else:
            from hardware.sensors import LiveSensors
            self.device = LiveSensors()
        self.log = DiskLog(ROOT / self.config["log_folder"] if self.data_folder == ROOT / "data"
                           else self.data_folder / "logs", self.config["log_days_kept"])
        self._load_hardware_baseline()
        if not self.detectors:
            self._event("INFO", "No healthy baseline yet. Run the motor normally, then calibrate.")

    @property
    def baseline_file(self):
        return self.data_folder / "prototype" / "healthy_baseline.npz"

    def _load_hardware_baseline(self):
        notes = []
        self.detectors = baseline_store.load(self.baseline_file, self.config["baseline_margin"], notes,
                                             self.config.get("int8_range_fallback", False))
        for note in notes:
            self._event("INFO", note)

    def _use_baseline(self, samples):
        self.detectors = baseline_store.build(samples, "", None, self.config["baseline_margin"], [])

    def start_calibration(self, seconds=None, confirmed=False):
        """Record healthy readings. An abnormal machine needs the person's confirmation."""
        choices = self.config["calibration_choices_seconds"]
        seconds = choices[0] if seconds is None else seconds
        with self.lock:
            if self.source["mode"] == "replay":
                raise ValueError("Replay uses the trained thresholds. Calibration is for the simulated or real motor.")
            if type(seconds) is not int or seconds not in choices:
                raise ValueError("Unknown calibration length.")
            if self.calibration:
                raise ValueError("Calibration is already running.")
            if self.machine == STOPPED or self.last is None or self.settling:
                raise ValueError("Start the motor before you calibrate.")
            if self.machine == SENSOR_ERROR:
                raise ValueError("Restore the missing sensor before calibration.")
            if self.machine in (WARNING, ANOMALY) and confirmed is not True:
                raise ValueError("The machine is not normal. Check it first, then confirm that it is healthy.")
            self.calibration = {"seconds": seconds, "samples": {name: [] for name in baseline_store.LEARNED}, "ticks": 0}
            self._event("INFO", f"Calibration started for {seconds} seconds.")

    def start_trial(self, label, seconds):
        """Record a labelled test. Alert confirmation starts afresh so that delays are comparable."""
        with self.lock:
            if self.source["mode"] == "replay":
                raise ValueError("Tests are recorded with the simulated motor or live sensors.")
            if label not in LABELS or type(seconds) is not int or seconds not in LENGTHS:
                raise ValueError("Unknown test or length.")
            if self.trial or self.calibration:
                raise ValueError("Wait until the running test or calibration ends.")
            if self.last is None or self.machine in (STOPPED, SENSOR_ERROR, NEEDS_BASELINE):
                raise ValueError("The motor must be running, calibrated and measured by every sensor.")
            self.states = {s: SensorState(self.config) for s in SENSORS}
            self.trial = Trial(self.data_folder / "trials", self.source["mode"], label, seconds, self.engines())
            self._event("INFO", f"Test started: {label}, {seconds} seconds.")

    def stop_trial(self, reason="Stopped by hand."):
        with self.lock:
            if self.trial:
                trial, self.trial = self.trial, None
                trial.save()
                self._event("INFO", f"Test ended early: {trial.data['label']}. {reason}")

    def _record_trial(self, machine, causes, sensors):
        try:
            if self.trial.add(machine, causes, sensors):
                trial, self.trial = self.trial, None
                trial.save(complete=True)
                self._event("INFO", f"Test saved: {trial.data['label']}, {trial.summary()}.")
        except OSError as error:
            self.trial = None
            self._event(SENSOR_ERROR, f"The test could not be saved: {error}")

    def _finish_calibration(self):
        seconds, samples = self.calibration["seconds"], self.calibration["samples"]
        self.calibration = None
        good = {name: rows for name, rows in samples.items() if len(rows) >= 0.9 * seconds}
        if not good:
            self._event(SENSOR_ERROR, "Calibration failed: too few readings. Check the sensors and the motor.")
            return
        if self.source["mode"] == "hardware":
            baseline_store.save(self.baseline_file, good)
            self._load_hardware_baseline()
        else:
            self._use_baseline(good)
        self.states = {s: SensorState(self.config) for s in SENSORS}
        missing = sorted(set(samples) - set(good))
        self._event("INFO", "Healthy baseline saved." + (f" Not included: {', '.join(missing)}." if missing else ""))

    # ---- reading -----------------------------------------------------------------------
    def _signals(self):
        """The newest sound spectrum and vibration bands beside their healthy averages."""
        used = self.models if self.source["mode"] == "replay" else self.detectors
        result = {}
        for name, shorten in (("sound", lambda v, _: [round(float(x), 2) for x in v]), ("vibration", band_powers)):
            if name in self.vectors:
                names = used[name].names if name in used else baseline_store.LEARNED[name][0]
                result[name] = {"now": shorten(self.vectors[name], names),
                                "healthy": shorten(used[name].mean, names) if name in used else None}
        return result

    def _read_replay(self):
        """Return sensor -> (value shown, score, reasons), or a state name if there is no reading."""
        readings, self.vectors, self.fallbacks = {}, {}, []
        for name in SENSORS:
            key = (f"voltage|{self.source['voltage']}" if name == "voltage"
                   else f"{name}|{self.source['load']}|{self.source['condition']}")
            stream = self.replay.get(key)
            if stream is None:
                readings[name] = NOT_AVAILABLE
                continue
            row = stream[self.second % len(stream)]
            if name == "voltage":
                readings[name] = (float(row[0]), voltage_score(row[0], row[1], self.config), [])
            elif name == "temperature":
                readings[name] = (float(row[0]), temperature_score(row[0], self.config), [])
            else:
                self.vectors[name] = row
                model = self.models[name]
                score, reasons = model.score(row, guard=self.config.get("int8_range_fallback", False))
                if model.fallback:
                    self.fallbacks.append(name)
                if name == "current":
                    local = load_score(row, self.references[self.source["load"]], model.names)
                    if local[0] > score:
                        score, reasons = local
                shown = None if name == "sound" else float(row[0])    # RMS is the first feature
                readings[name] = (shown, score, reasons)
        return readings

    @staticmethod
    def _extract(blocks):
        """Raw blocks -> sensor -> (value shown, feature vector or None)."""
        found = {}
        for name, block in blocks.items():
            if block is None or not np.size(block) or not np.isfinite(block).all():
                continue
            if name in baseline_store.LEARNED:
                found[name] = getattr(features, name)(block)
            else:
                found[name] = (float(np.mean(block)), None)
        return found

    def _read_device(self):
        """Read the virtual motor or the real sensors."""
        blocks, self.problems = self.device.read()
        self.fallbacks = []
        found = self._extract(blocks)
        if self.calibration and (not all(name in found for name in SENSORS) or
                found["current"][0] < self.config["motor_on_current_A"] or
                self.settling or features.is_clipped(blocks["vibration"]) or
                temperature_score(found["temperature"][0], self.config) > 1 or
                voltage_score(found["voltage"][0], np.std(blocks["voltage"]), self.config) > 1):
            self.calibration = None
            self._event(SENSOR_ERROR, "Calibration cancelled. Check sensors, motor operation and supply limits.")
        self.vectors = {name: vector for name, (_, vector) in found.items() if vector is not None}
        # Without a current sensor we cannot tell whether the motor runs, so keep monitoring.
        is_on = found["current"][0] >= self.config["motor_on_current_A"] if "current" in found else True
        if not is_on:
            self.settling = self.config["settle_seconds"]
        elif self.settling:
            self.settling -= 1              # skip the start-up surge after the motor turns on
        settled = is_on and not self.settling
        self.running_seconds += bool(is_on)
        readings = {}
        for name in SENSORS:
            if name not in found:
                readings[name] = SENSOR_ERROR
                continue
            value, vector = found[name]
            if name == "temperature":
                readings[name] = (value, temperature_score(value, self.config), [])
            elif name == "voltage":
                readings[name] = (value, voltage_score(value, np.std(blocks["voltage"]), self.config), [])
            elif not settled:
                readings[name] = (value, PAUSED)
            else:
                if self.calibration:
                    self.calibration["samples"][name].append(vector)
                if name not in self.detectors:
                    readings[name] = (value, NEEDS_BASELINE)
                    continue
                score, reasons = self.detectors[name].score(vector)
                if getattr(self.detectors[name], "fallback", False):
                    self.fallbacks.append(name)
                if name == "vibration" and features.is_clipped(blocks["vibration"]):
                    score = max(score, 2 * self.config["anomaly_ratio"])
                    reasons = [{"feature": "readings beyond the sensor's range", "share": 1.0}]
                readings[name] = (value, score, reasons)
        if self.calibration:
            self.calibration["ticks"] += 1
            if self.calibration["ticks"] >= self.calibration["seconds"]:
                self._finish_calibration()
        return readings

    def tick(self):
        """Process one second of data."""
        with self.lock:
            began = time.perf_counter()
            readings = self._read_replay() if self.source["mode"] == "replay" else self._read_device()
            sensors, states = {}, {}
            for name, reading in readings.items():
                value, score, reasons = None, None, []
                if isinstance(reading, str):
                    states[name] = reading
                elif len(reading) == 2:
                    value, states[name] = reading
                else:
                    value, score, reasons = reading
                if score is None:
                    self.states[name] = SensorState(self.config)
                else:
                    states[name] = self.states[name].update(score)
                sensors[name] = {"state": states[name], "value": value, "score": score, "reasons": reasons,
                                 "problem": self.problems.get(name)}
            causes, lines = advice(states)
            machine = machine_state(states)
            if machine != self.machine:
                self._event(machine, self._explain(machine, causes, states))
                if machine in self.counters:
                    self.counters[machine] += 1
                self.machine = machine
            self.second += 1
            if self.source["mode"] == "replay":
                self.running_seconds += 1
            self.last = {"second": self.second, "running_seconds": self.running_seconds, "machine": machine,
                         "causes": causes, "advice": lines, "sensors": sensors, "signals": self._signals(),
                         "processing_ms": (time.perf_counter() - began) * 1000}
            row = {"time": datetime.now().isoformat(timespec="seconds"), "second": self.second, "machine": machine,
                   "sensors": sensors, "source": " ".join(str(v) for v in self.source.values())}
            self.history.append(row)
            if self.log:
                try:
                    self.log.write(COLUMNS, self._cells(row))
                except OSError as error:
                    self._event(SENSOR_ERROR, f"The log could not be written: {error}")
                    self.log = None
            if self.store:
                try:
                    self.store.add(self.source["mode"], machine, sensors)
                except sqlite3.Error as error:
                    self._stop_storing(error)
            if self.trial:
                self._record_trial(machine, causes, sensors)
            if self.alerts and self.source["mode"] == "hardware":
                self.alerts.update(self.last)

    @staticmethod
    def _explain(machine, causes, states):
        if causes:
            return f"Cause: {', '.join(causes)}."
        if machine == SENSOR_ERROR:
            return f"Cause: {', '.join(n for n, s in states.items() if s == SENSOR_ERROR)}."
        return {STOPPED: "The motor is off or just starting, so sound, vibration and current are not judged.",
                NEEDS_BASELINE: "Sound, vibration or current still needs a healthy baseline."
                }.get(machine, "All available sensors are back to normal.")

    def _event(self, level, text):
        self.events.appendleft({"second": self.second + 1, "time": datetime.now().strftime("%H:%M:%S"),
                                "level": level, "text": text})
        if self.store:
            try:
                self.store.event(self.source["mode"], level, text)
            except sqlite3.Error as error:
                self._stop_storing(error)

    # ---- results -----------------------------------------------------------------------
    def engines(self):
        """How each learned sensor is judged right now."""
        used = self.models if self.source["mode"] == "replay" else self.detectors
        return {name: detector.engine for name, detector in used.items()}

    def snapshot(self):
        with self.lock:
            calibration = self.calibration and {k: self.calibration[k] for k in ("ticks", "seconds")}
            return {**(self.last or {}), "source": self.source, "counters": dict(self.counters),
                    "events": list(self.events)[:30], "calibration": calibration, "engines": self.engines(),
                    "trial": self.trial and {k: self.trial.data[k] for k in ("label", "seconds", "planned_seconds")},
                    "fallbacks": list(self.fallbacks),
                    "memory_MB": self.process.memory_info().rss / 1024 ** 2,
                    "dropped": self.device.dropped() if self.device else 0, "session": self.started.isoformat()}

    def trend(self, rows=300):
        with self.lock:
            return [{"second": r["second"], "scores": {n: s["score"] for n, s in r["sensors"].items()}}
                    for r in list(self.history)[-rows:]]

    def past_trend(self, hours):
        with self.lock:
            if not self.store:
                raise ValueError("Saved history exists for the simulated motor and live sensors only.")
            return self.store.trend(self.source["mode"], hours)

    @staticmethod
    def _cells(row):
        cells = [row["sensors"][s][k] for s in SENSORS for k in ("value", "score", "state")]
        return [row["time"], row["second"], row["source"], row["machine"]] + [
            round(c, 5) if isinstance(c, float) else c for c in cells]

    def csv_rows(self):
        with self.lock:
            rows = list(self.history)
        yield COLUMNS
        for row in rows:
            yield self._cells(row)

    def close_device(self):
        self.stop_trial("The data source was closed.")
        if self.store:
            self.store.close()
            self.store = None
        if self.device:
            self.device.stop()
        if self.log:
            self.log.close()
        self.device = self.log = None

    def run(self, stop=None):
        """Tick forever at the configured rate. A failed tick is reported, not hidden."""
        due = time.monotonic()
        stop = stop or threading.Event()
        while not stop.is_set():
            try:
                self.tick()
                notify("READY=1\nWATCHDOG=1")
            except Exception as error:
                with self.lock:
                    self.last = None        # the page then shows "No data", never an old "Normal"
                    self._event(SENSOR_ERROR, f"Processing failed: {type(error).__name__}: {error}")
            due = max(due + self.config["update_seconds"], time.monotonic())
            stop.wait(max(0, due - time.monotonic()))
