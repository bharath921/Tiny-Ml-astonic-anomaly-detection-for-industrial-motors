"""Drivers are tested against fake devices that answer like the real chips."""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import numpy as np
import pytest

from dashboard.monitor import Monitor
from hardware import features
from hardware.alerts import AlertPanel
from hardware.sensors import ADXL345, DS18B20, INA219, LiveSensors, Microphone
from hardware.virtual_motor import VirtualMotor


class FakeBus:
    """An ADXL345 at 0x53 and an INA219 at 0x40 on one I2C bus."""

    def __init__(self, number=1):
        self.registers, self.started, self.sent, self.broken = {}, time.monotonic(), 0, False

    def _alive(self):
        if self.broken:
            raise OSError(121, "Remote I/O error")

    def read_byte_data(self, address, register):
        self._alive()
        if register == 0x00:
            return 0xE5
        if register == 0x39:
            return min(32, int((time.monotonic() - self.started) * 800) - self.sent)
        return self.registers[register]

    def write_byte_data(self, address, register, value):
        self._alive()
        self.registers[register] = value

    def write_i2c_block_data(self, address, register, data):
        self._alive()
        self.registers["ina"] = data

    def read_i2c_block_data(self, address, register, length):
        self._alive()
        if address == 0x53:
            self.sent += 1
            x = round(64 * np.sin(2 * np.pi * 50 * self.sent / 800))      # 0.25 g at 50 Hz
            return list(np.array([x, -x, 256], "<i2").tobytes())
        if register == 0x00:
            return self.registers["ina"]
        value = {0x01: -6200 & 0xFFFF, 0x02: (3000 << 3) | 2}[register]     # -62 mV, 12.000 V
        return list(value.to_bytes(2, "big"))

    def close(self): ...


FAKE_RECORDER = """
import sys, time
import numpy as np
t, started = 0, time.monotonic()
while True:
    s = (np.arange(1600) + t) / 16000
    left = (0.1 * np.sin(2 * np.pi * 1000 * s) * 2 ** 31).astype('<i4')
    sys.stdout.buffer.write(np.stack([left, np.zeros_like(left)], 1).tobytes()); sys.stdout.flush()
    t += 1600
    time.sleep(max(0, started + t / 16000 - time.monotonic() - 1))
"""


def wait_for(sensor, seconds=6):
    end = time.monotonic() + seconds
    while sensor.latest() is None and time.monotonic() < end:
        time.sleep(0.05)
    return sensor.latest()


@pytest.fixture
def thermometer(tmp_path):
    folder = tmp_path / "w1" / "28-0001"
    folder.mkdir(parents=True)
    (folder / "w1_slave").write_text("aa : crc=aa YES\naa t=31250\n")
    return {"folder": str(tmp_path / "w1")}


def test_adxl345_settings_units_and_reconnect():
    buses = []
    sensor = ADXL345(bus_factory=lambda n: buses.append(FakeBus()) or buses[-1], stale=0.3, retry=0.2)
    sensor.start()
    data = wait_for(sensor)
    assert data.shape == (800, 3)
    assert data[:, 2].mean() == pytest.approx(1.0) and np.abs(data[:, 0]).max() == pytest.approx(0.25)
    assert buses[0].registers == {0x2D: 0x08, 0x2C: 0x0D, 0x31: 0x0B, 0x38: 0x90}
    buses[0].broken = True                      # a wire comes loose
    time.sleep(0.1)
    assert sensor.latest() is None and "Remote I/O" in sensor.problem
    assert wait_for(sensor) is not None and len(buses) == 2     # and is plugged back in
    sensor.stop()


def test_adxl345_rejects_another_chip():
    bus = FakeBus()
    bus.read_byte_data = lambda *_: 0x00
    sensor = ADXL345(bus_factory=lambda n: bus)
    sensor.start()
    time.sleep(0.2)
    assert sensor.latest() is None and "Expected an ADXL345" in sensor.problem
    sensor.stop()


def test_ina219_units():
    sensor = INA219(bus_factory=FakeBus)
    sensor.start()
    volts, amperes = wait_for(sensor).mean(0)
    sensor.stop()
    assert volts == pytest.approx(12.0) and amperes == pytest.approx(-0.62)
    assert features.current([amperes] * 50)[0] == pytest.approx(0.62)


def test_ds18b20_good_bad_and_power_on_values(thermometer):
    file = Path(thermometer["folder"]) / "28-0001" / "w1_slave"
    sensor = DS18B20(thermometer, stale=0.5)
    file.write_text("aa YES\naa t=85000\n")
    sensor.start()
    time.sleep(0.4)
    assert sensor.latest() is None              # 85.0 is the power-on value
    file.write_text("aa YES\naa t=31250\n")
    assert wait_for(sensor)[0] == 31.25
    file.write_text("aa NO\naa t=99000\n")
    time.sleep(1)
    assert sensor.latest() is None and sensor.dropped > 0
    sensor.stop()


def test_microphone_reads_the_left_channel():
    sensor = Microphone(command=[sys.executable, "-c", FAKE_RECORDER])
    sensor.start()
    data = wait_for(sensor, 15)
    sensor.stop()
    assert data.shape == (16000,) and features.sound(data)[0] == pytest.approx(-23.0, abs=0.1)


def test_microphone_reports_a_missing_recorder():
    sensor = Microphone(command=[sys.executable, "-c", "import sys; sys.exit('no soundcard')"])
    sensor.start()
    time.sleep(1)
    assert sensor.latest() is None and "no soundcard" in sensor.problem
    sensor.stop()


def test_log_mel_matches_the_kaist_pipeline(tmp_path):
    from scipy.io import savemat
    from scipy.signal import resample_poly
    from baseline import features as kaist
    audio = np.random.default_rng(0).normal(0, 0.1, 60 * 51200)
    savemat(tmp_path / "x.mat", {"Signal": {"x_values": {"increment": 1 / 51200}, "y_values": {"values": audio}}})
    expected = kaist(tmp_path / "x.mat")[3]
    np.testing.assert_allclose(features.log_mel(resample_poly(audio[3 * 51200:4 * 51200], 5, 16)), expected, rtol=1e-6)


def test_vibration_band_power_and_clipping():
    t = np.arange(800) / 800
    wave = np.stack([np.sin(2 * np.pi * 100 * t), 0 * t, 1 + 0 * t], 1)
    shown, vector = features.vibration(wave)
    assert shown == pytest.approx(2 ** -0.5, rel=1e-3)
    bands = np.exp(vector[3:6])                 # X axis
    assert bands[1] > 100 * max(bands[0], bands[2])
    assert not features.is_clipped(wave) and features.is_clipped(wave * 20)


def live_devices(thermometer, bus=FakeBus):
    return LiveSensors({"sound": Microphone(command=[sys.executable, "-c", FAKE_RECORDER]),
                        "vibration": ADXL345(bus_factory=bus), "electrical": INA219(bus_factory=bus),
                        "temperature": DS18B20(thermometer)})


def test_live_mode_from_first_start_to_saved_baseline(tmp_path, thermometer):
    monitor = Monitor(live_factory=lambda: live_devices(thermometer), data_folder=tmp_path)
    monitor.config.update(calibration_choices_seconds=[10], settle_seconds=0)
    monitor.configure({"mode": "hardware"})
    end = time.monotonic() + 15
    while monitor.machine != "NEEDS BASELINE" and time.monotonic() < end:
        monitor.tick()
        time.sleep(0.1)
    assert monitor.machine == "NEEDS BASELINE"  # never NORMAL before calibration
    monitor.start_calibration(10)
    for _ in range(14):
        monitor.tick()
        time.sleep(0.05)
    assert monitor.machine == "NORMAL" and set(monitor.detectors) == {"sound", "vibration", "current"}
    monitor.close_device()
    log = next((tmp_path / "logs").glob("machine_*.csv")).read_text().splitlines()
    assert log[0].startswith("time,second") and len(log) > 14
    again = Monitor(live_factory=lambda: live_devices(thermometer), data_folder=tmp_path)
    again.configure({"mode": "hardware"})       # the baseline survives a restart
    assert set(again.detectors) == {"sound", "vibration", "current"}
    again.close_device()


def test_trained_prototype_model_is_used_and_expires(tmp_path):
    from dashboard import baseline_store
    from train_prototype import train
    motor, samples = VirtualMotor(0), {name: [] for name in baseline_store.LEARNED}
    for _ in range(300):
        for name, (_, vector) in Monitor._extract(motor.read()[0]).items():
            if vector is not None:
                samples[name].append(vector)
    file = tmp_path / "healthy_baseline.npz"
    baseline_store.save(file, samples)
    assert set(train(tmp_path, seeds=[0])) == {"sound", "vibration"}
    notes = []
    detectors = baseline_store.load(file, 1.5, notes)
    assert detectors["vibration"].engine == "int8 autoencoder" and not notes
    healthy = features.vibration(motor.read()[0]["vibration"])[1]
    motor.fault = "imbalance"
    faulty = features.vibration(motor.read()[0]["vibration"])[1]
    assert detectors["vibration"].score(healthy)[0] < 1 < 3 < detectors["vibration"].score(faulty)[0]
    time.sleep(1.1)
    baseline_store.save(file, samples)          # calibrated again: the old model must not be used
    detectors = baseline_store.load(file, 1.5, notes)
    assert detectors["vibration"].engine == "healthy baseline" and "older calibration" in notes[0]
    assert len(list(tmp_path.glob("healthy_baseline_until_*.npz"))) == 1


def test_alert_panel(monkeypatch):
    panel = AlertPanel()                        # no GPIO here: it must start and report that
    assert len(panel.problems) == 2
    calls = []

    class Part:
        def __init__(self, name): self.name = name
        def __getattr__(self, action): return lambda *a, **k: calls.append((self.name, action))
    panel.leds, panel.buzzer = {c: Part(c) for c in ("green", "yellow", "red")}, Part("buzzer")
    state = lambda machine: {"machine": machine, "sensors": {}, "causes": []}
    panel.show(state("ANOMALY"))
    assert ("red", "on") in calls and ("green", "off") in calls and ("buzzer", "beep") in calls
    calls.clear()
    panel.silenced = "ANOMALY"
    panel.show(state("ANOMALY"))
    assert ("buzzer", "off") in calls and ("buzzer", "beep") not in calls
    calls.clear()
    panel.show(state("WARNING"))
    assert ("buzzer", "beep") in calls and ("yellow", "on") in calls
