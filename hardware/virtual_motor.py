"""A software motor that produces raw sensor signals, for testing without hardware.

It rehearses the real pipeline: same sample rates, same features, same calibration. The
signals are invented, so results from it say nothing about a real motor.
"""
import numpy as np

from hardware.features import SOUND_RATE, VIBRATION_RATE

FAULTS = ("normal", "imbalance", "bearing knock", "motor overload", "overheating", "voltage drop",
          "vibration sensor unplugged", "motor stopped")
TURNS_PER_SECOND = 50


class VirtualMotor:
    label = "simulation"

    def __init__(self, seed=None):
        self.random = np.random.default_rng(seed)
        self.fault = "normal"

    def _knocks(self, rate, ring_hz, size):
        """Short decaying rings, 120 a second."""
        t = np.arange(rate) / rate
        since = np.mod(t + self.random.uniform(0, 1 / 120), 1 / 120)
        return size * np.exp(-since * 900) * np.sin(2 * np.pi * ring_hz * since)

    def read(self):
        noise, fault = self.random.normal, self.fault
        stopped = fault == "motor stopped"
        running = 0 if stopped else noise(1, 0.01)
        t = np.arange(VIBRATION_RATE) / VIBRATION_RATE
        turn = 2 * np.pi * TURNS_PER_SECOND * t + self.random.uniform(0, 2 * np.pi)
        size = running * (0.14 if fault != "imbalance" else 0.34)
        vibration = np.stack([size * np.sin(turn), 0.9 * size * np.cos(turn),
                              1 + running * 0.04 * np.sin(2 * turn)], axis=1)
        vibration += noise(0, 0.015, vibration.shape)
        s = np.arange(SOUND_RATE) / SOUND_RATE
        sound = running * (0.008 * np.sin(2 * np.pi * 100 * s) + noise(0, 0.006, SOUND_RATE)) + noise(0, 0.0006, SOUND_RATE)
        if fault == "bearing knock":
            vibration += self._knocks(VIBRATION_RATE, 330, 0.5)[:, None] * [1, 0.7, 0.4]
            sound += self._knocks(SOUND_RATE, 3000, 0.06)
        amperes = running * (1.07 if fault == "motor overload" else 0.62) + noise(0, 0.006, 50) + 0.001
        volts = (9.2 if fault == "voltage drop" else 12.05) + noise(0, 0.02, 50)
        celsius = {"motor overload": 55, "overheating": 70}.get(fault, 34) + noise(0, 0.1)
        blocks = {"sound": sound, "vibration": vibration, "current": amperes, "voltage": volts,
                  "temperature": np.array([celsius])}
        if fault == "vibration sensor unplugged":
            blocks["vibration"] = None
        return blocks, ({"vibration": "Unplugged in the simulation"} if blocks["vibration"] is None else {})

    def dropped(self):
        return 0

    def stop(self): ...
