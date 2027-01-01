"""Test each sensor after wiring it:  python hardware/check_sensors.py

Add --only vibration (or sound, electrical, temperature) to test one device.
"""
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hardware import features
from hardware.sensors import ADXL345, DS18B20, INA219, Microphone


def describe(name, data):
    """Return what was measured and a warning if it looks wrong."""
    if name == "sound":
        level, _ = features.sound(data)
        return f"level {level:.1f} dB", "Very quiet. Clap near the microphone: the level should jump." if level < -75 else None
    if name == "vibration":
        gravity = np.linalg.norm(data.mean(0))
        text = f"RMS {features.vibration(data)[0]:.3f} g, gravity {gravity:.2f} g"
        return text, "Gravity should read close to 1.0 g when the sensor is still." if abs(gravity - 1) > 0.15 else None
    if name == "electrical":
        volts, amperes = data.mean(0)
        warning = ("No motor voltage. Is the 12 V supply on?" if volts < 1 else
                   "Current is negative. Swap VIN+ and VIN-, or ignore it: the program uses its size only." if amperes < -0.02 else None)
        return f"{volts:.2f} V, {amperes:.3f} A", warning
    return f"{data[0]:.1f} C", "That is outside normal room or motor temperature." if not 5 < data[0] < 80 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    kinds = {"sound": Microphone, "vibration": ADXL345, "electrical": INA219, "temperature": DS18B20}
    parser.add_argument("--only", choices=kinds)
    args = parser.parse_args()
    failed = False
    for name, kind in kinds.items():
        if args.only and name != args.only:
            continue
        sensor = kind()
        sensor.start()
        deadline = time.monotonic() + 8
        while sensor.latest() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        data = sensor.latest()
        if data is None:
            failed = True
            print(f"FAIL  {name}: {sensor.problem or 'not enough samples arrived'}")
        else:
            text, warning = describe(name, data)
            print(f"OK    {name}: {text}" + (f"\n      Check: {warning}" if warning else ""))
        sensor.stop()
    sys.exit(failed)


if __name__ == "__main__":
    main()
