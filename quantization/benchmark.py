"""Measure speed and memory of each model on this device. Run it on the Raspberry Pi.

    python quantization/benchmark.py

Only numbers from the Raspberry Pi itself belong in the report as on-device results.
"""
from pathlib import Path
import csv
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil

from quantization.tflite_tools import TFLiteModel


def device_name():
    model = Path("/proc/device-tree/model")
    return model.read_text().strip("\0\n") if model.exists() else platform.platform()


def main(runs=1000):
    rows, process = [], psutil.Process()
    print("Device:", device_name())
    for version, folder in (("float32", "tflite_float32"), ("int8", "int8")):
        for path in sorted((ROOT / "models" / folder).glob("*.tflite")):
            model = TFLiteModel(path)
            x = np.random.default_rng(0).normal(size=model.input["shape"][1:])
            for _ in range(20):
                model.run(x)
            times = []
            for _ in range(runs):
                started = time.perf_counter()
                model.run(x)
                times.append((time.perf_counter() - started) * 1e3)
            rows.append({"device": device_name(), "model": path.stem, "version": version,
                         "size_KB": round(path.stat().st_size / 1024, 1), "median_ms": round(float(np.median(times)), 4),
                         "p95_ms": round(float(np.percentile(times, 95)), 4)})
            print(rows[-1])
    print(f"Memory used by this whole program: {process.memory_info().rss / 1024**2:.0f} MB")
    output = ROOT / "results" / "benchmark.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", output)


if __name__ == "__main__":
    main()
