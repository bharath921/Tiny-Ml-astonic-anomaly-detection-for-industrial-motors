"""Turn per-second sensor scores into steady sensor states and one machine state.

A score is a ratio to the sensor's own limit: 1.0 is exactly at the limit. The limit is an
autoencoder threshold, a healthy-baseline band or a fixed engineering limit.
"""
from collections import deque

NORMAL, WARNING, ANOMALY = "NORMAL", "WARNING", "ANOMALY"
SENSOR_ERROR, NOT_AVAILABLE = "SENSOR ERROR", "NOT AVAILABLE"
NEEDS_BASELINE, PAUSED, STOPPED = "NEEDS BASELINE", "PAUSED", "STOPPED"

INSPECTION = {
    "sound": "Listen for knocking or rubbing, and check the bearings.",
    "vibration": "Check the mounting, balance, alignment and bearings.",
    "current": "Check the mechanical load and the motor supply wiring.",
    "temperature": "Check ventilation and load. Let the motor cool if it is hot.",
    "voltage": "Check the power supply and its connections.",
}


class SensorState:
    """Confirms a change over several windows so one odd second does not raise an alarm."""

    def __init__(self, config):
        self.config = config
        self.recent = deque(maxlen=config["confirm_out_of"])
        self.quiet = 0
        self.state = NORMAL

    def update(self, ratio):
        needed = self.config["confirm_windows"]
        self.recent.append(ratio)
        self.quiet = self.quiet + 1 if ratio <= 1 else 0
        if sum(r > self.config["anomaly_ratio"] for r in self.recent) >= needed:
            self.state = ANOMALY
        elif sum(r > 1 for r in self.recent) >= needed and self.state == NORMAL:
            self.state = WARNING
        elif self.quiet >= self.config["clear_windows"]:
            self.state = NORMAL     # hysteresis: several quiet windows are needed to clear
        return self.state


def machine_state(states):
    """The worst sensor decides. Sensors a recording never had are ignored.

    A machine is never called NORMAL while a sensor still needs its healthy baseline.
    """
    for level in (ANOMALY, WARNING, SENSOR_ERROR):
        if level in states.values():
            return level
    if PAUSED in states.values():
        return STOPPED
    if NEEDS_BASELINE in states.values():
        return NEEDS_BASELINE
    return NORMAL if NORMAL in states.values() else SENSOR_ERROR


def advice(states):
    """Name the sensors behind the state, without claiming an exact fault diagnosis."""
    causes = [name for name, state in states.items() if state in (WARNING, ANOMALY)]
    lost = [name for name, state in states.items() if state == SENSOR_ERROR]
    lines = [INSPECTION[name] for name in causes]
    lines += [f"No reading from the {name} sensor. Check its wiring." for name in lost]
    return causes, lines
