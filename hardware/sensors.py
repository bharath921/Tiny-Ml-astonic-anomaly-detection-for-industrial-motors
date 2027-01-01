"""Drivers for the prototype sensors. Each runs in its own thread, so a slow or broken
sensor never blocks the others. After an error a driver waits and reconnects.

Every driver offers latest(): one second of data, or None when there is no fresh data.
"""
from collections import deque
from pathlib import Path
import json
import subprocess
import threading
import time

import numpy as np

CONFIG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf8"))


def open_i2c(bus):
    from smbus2 import SMBus        # imported here so the program also starts on a PC
    return SMBus(bus)


class Sensor(threading.Thread):
    """Common start, retry, freshness and stop behaviour."""

    def __init__(self, window, config, stale=CONFIG["stale_after_seconds"], retry=2.0):
        super().__init__(daemon=True, name=type(self).__name__)
        self.config, self.window, self.stale, self.retry = config, window, stale, retry
        self.data = deque(maxlen=window)
        self.guard = threading.Lock()
        self.halt = threading.Event()
        self.updated, self.problem, self.dropped = None, "Starting", 0

    def open(self): ...

    def step(self):
        """Read once and return a list of new samples."""
        raise NotImplementedError

    def close(self): ...

    def run(self):
        while not self.halt.is_set():
            try:
                self.open()
                while not self.halt.is_set():
                    new = self.step()
                    if len(new):
                        with self.guard:
                            self.data.extend(new)
                            self.updated, self.problem = time.monotonic(), None
            except Exception as error:
                with self.guard:
                    self.problem = f"{type(error).__name__}: {error}"
                    self.data.clear()       # never mix samples from before and after a gap
            finally:
                try:
                    self.close()
                except Exception:
                    pass
            self.halt.wait(self.retry)

    def latest(self):
        with self.guard:
            fresh = self.updated is not None and time.monotonic() - self.updated < self.stale
            return np.array(self.data) if fresh and len(self.data) == self.window else None

    def stop(self):
        self.halt.set()


class Microphone(Sensor):
    """INMP441 through ALSA. L/R tied to ground puts the microphone on the left channel."""

    def __init__(self, config=CONFIG["microphone"], command=None, **options):
        super().__init__(config["rate_Hz"], config, **options)
        self.command = command or ["arecord", "-q", "-D", config["device"], "-t", "raw",
                                   "-f", "S32_LE", "-r", str(config["rate_Hz"]), "-c", "2"]
        self.process = None

    def open(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._read(self.config["rate_Hz"] // 2)      # skip the microphone's start-up noise

    def _read(self, frames):
        raw = self.process.stdout.read(frames * 8)
        if len(raw) < frames * 8:
            reason = self.process.stderr.read().decode(errors="replace").strip()
            raise OSError(reason.splitlines()[-1] if reason else "arecord stopped")
        return np.frombuffer(raw, "<i4").reshape(-1, 2)[:, 0] / 2 ** 31

    def step(self):
        block = self._read(self.config["rate_Hz"] // 10)
        if not block.any():
            raise OSError("The microphone sends only zeros. Check SD, SCK, WS and L/R.")
        return block

    def close(self):
        if self.process:
            self.process.kill()
            self.process.wait()

    def stop(self):
        super().stop()
        if self.process:
            self.process.kill()             # unblocks a waiting read


class ADXL345(Sensor):
    """Three-axis accelerometer at +/-16 g, read through its 32-sample FIFO."""
    DEVICE_ID, RATE_CODES = 0xE5, {100: 0x0A, 200: 0x0B, 400: 0x0C, 800: 0x0D}
    G_PER_COUNT = 1 / 256                   # full resolution: 256 counts per g

    def __init__(self, config=CONFIG["adxl345"], bus_factory=open_i2c, **options):
        super().__init__(config["rate_Hz"], config, **options)
        self.address, self.bus_factory, self.bus = int(config["address"], 16), bus_factory, None

    def open(self):
        self.bus = self.bus_factory(self.config["bus"])
        found = self.bus.read_byte_data(self.address, 0x00)
        if found != self.DEVICE_ID:
            raise OSError(f"Expected an ADXL345 but read device ID {found:#04x}")
        for register, value in ((0x2D, 0x00),                                       # standby
                                (0x2C, self.RATE_CODES[self.config["rate_Hz"]]),    # output rate
                                (0x31, 0x0B),                                       # full resolution, 16 g
                                (0x38, 0x80 | 16),                                  # FIFO in stream mode
                                (0x2D, 0x08)):                                      # measure
            self.bus.write_byte_data(self.address, register, value)

    def step(self):
        waiting = self.bus.read_byte_data(self.address, 0x39) & 0x3F
        if waiting >= 32:
            self.dropped += 1               # the FIFO was full, so samples may be lost
        rows = []
        for _ in range(waiting):
            raw = bytes(self.bus.read_i2c_block_data(self.address, 0x32, 6))
            rows.append(np.frombuffer(raw, "<i2") * self.G_PER_COUNT)
        self.halt.wait(0.008)
        return rows

    def close(self):
        if self.bus:
            self.bus.close()


class INA219(Sensor):
    """Motor voltage and current. latest() gives rows of (volts, amperes)."""

    def __init__(self, config=CONFIG["ina219"], bus_factory=open_i2c, **options):
        super().__init__(config["rate_Hz"], config, **options)
        self.address, self.bus_factory, self.bus = int(config["address"], 16), bus_factory, None

    def _word(self, register):
        return int.from_bytes(bytes(self.bus.read_i2c_block_data(self.address, register, 2)), "big")

    def open(self):
        self.bus = self.bus_factory(self.config["bus"])
        # 0x399F: 32 V range, +/-320 mV shunt range, 12 bits, continuous.
        self.bus.write_i2c_block_data(self.address, 0x00, [0x39, 0x9F])
        if self._word(0x00) != 0x399F:
            raise OSError("The INA219 did not keep its settings")
        self.due = time.monotonic()

    def step(self):
        shunt, bus = self._word(0x01), self._word(0x02)
        shunt = shunt - 65536 if shunt & 0x8000 else shunt
        self.due = max(self.due + 1 / self.config["rate_Hz"], time.monotonic())
        self.halt.wait(self.due - time.monotonic())
        return [((bus >> 3) * 0.004, shunt * 1e-5 / self.config["shunt_ohm"])]

    def close(self):
        if self.bus:
            self.bus.close()


class DS18B20(Sensor):
    """One-wire thermometer. A reading takes about 0.75 s, which is why it has its own thread."""

    def __init__(self, config=CONFIG["ds18b20"], **options):
        super().__init__(1, config, **{"stale": 6, **options})
        self.first = True

    def open(self):
        found = sorted(Path(self.config["folder"]).glob("28-*/w1_slave"))
        if not found:
            raise OSError("No DS18B20 found. Check wiring, the 4.7 kilohm resistor and the w1-gpio setting.")
        self.file = found[0]

    def step(self):
        text = self.file.read_text()
        self.halt.wait(0.2)
        if "YES" not in text or "t=" not in text:
            self.dropped += 1               # checksum failed: ignore this reading
            return []
        celsius = int(text.rsplit("t=", 1)[1]) / 1000
        if celsius == 85.0 and self.first:  # the sensor's power-on value, not a measurement
            return []
        self.first = False
        return [celsius]


class LiveSensors:
    """All four devices together, in the same form as VirtualMotor."""
    label = "hardware"

    def __init__(self, devices=None):
        self.devices = devices or {"sound": Microphone(), "vibration": ADXL345(),
                                   "electrical": INA219(), "temperature": DS18B20()}
        for device in self.devices.values():
            device.start()

    def read(self):
        """Return sensor -> one second of raw data, or None, and sensor -> problem text."""
        blocks = {name: device.latest() for name, device in self.devices.items()}
        electrical = blocks.pop("electrical")
        blocks["voltage"] = None if electrical is None else electrical[:, 0]
        blocks["current"] = None if electrical is None else electrical[:, 1]
        problems = {name: device.problem or "No fresh data" for name, device in self.devices.items()}
        problems["voltage"] = problems["current"] = problems.pop("electrical")
        return blocks, {name: text for name, text in problems.items() if blocks[name] is None}

    def dropped(self):
        return sum(device.dropped for device in self.devices.values())

    def stop(self):
        for device in self.devices.values():
            device.stop()
