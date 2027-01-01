"""Turn one second of raw prototype data into features.

Live sensors and the virtual motor both pass through these functions. The features are made
for the affordable sensors, so they differ from the KAIST features in processed/.

Each function returns (value to show, feature vector). The *_NAMES lists give the order, and
the *_FLOOR arrays give the smallest spread that counts as real variation in each feature.
"""
import numpy as np

SOUND_RATE, VIBRATION_RATE = 16000, 800
BANDS = ((5, 50), (50, 150), (150, 390))        # Hz. ADXL345 bandwidth is half its output rate.
AXES = ("X", "Y", "Z")
ADXL_LIMIT_G = 15.9

SOUND_NAMES = [f"mel_{i:02}" for i in range(64)]
VIBRATION_NAMES = [f"{axis} axis {name}" for axis in AXES for name in
                   ("RMS", "crest factor", "kurtosis", *(f"power at {lo} to {hi} Hz" for lo, hi in BANDS))]
CURRENT_NAMES = ["average current", "current variation"]
SOUND_FLOOR = np.full(64, 0.10)
VIBRATION_FLOOR = np.tile([0.05, 0.15, 0.15, 0.15, 0.15, 0.15], 3)
CURRENT_FLOOR = np.array([0.01, 0.005])


def _mel_bank():
    """The same 64 triangular filters as baseline.py."""
    f = np.fft.rfftfreq(512, 1 / SOUND_RATE)[:, None]
    edges = 700 * np.expm1(np.linspace(0, np.log1p(8000 / 700), 66))
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    return np.maximum(0, np.minimum((f - left) / (center - left), (right - f) / (right - center)))


_BANK, _WINDOW = _mel_bank(), np.hanning(400)


def log_mel(audio):
    """One second at 16 kHz -> (98 frames, 64 bands)."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160]
    return np.log(np.abs(np.fft.rfft(frames * _WINDOW, 512)) ** 2 @ _BANK + 1e-12)


def sound(audio):
    """audio: 16,000 samples from -1 to 1. Shows level in dB relative to full scale."""
    audio = np.asarray(audio, float)
    audio = audio - audio.mean()                # MEMS microphones have a constant offset
    level = 20 * np.log10(max(np.sqrt(np.mean(audio ** 2)), 1e-9))
    return float(level), log_mel(audio).mean(0)


def vibration(samples, rate=VIBRATION_RATE):
    """samples: (n, 3) in g. Shows the combined RMS of the three axes without gravity."""
    moving = np.asarray(samples, float) - np.mean(samples, axis=0)
    window = np.hanning(len(moving))[:, None]
    power = np.abs(np.fft.rfft(moving * window, axis=0)) ** 2 * 2 / (rate * (window ** 2).sum())
    f = np.fft.rfftfreq(len(moving), 1 / rate)
    values = []
    for axis in range(3):
        x = moving[:, axis]
        rms = max(x.std(), 1e-6)
        bands = [np.log(power[(f >= lo) & (f < hi), axis].sum() + 1e-9) for lo, hi in BANDS]
        values += [np.log(rms), np.abs(x).max() / rms, np.mean(x ** 4) / rms ** 4, *bands]
    return float(np.sqrt(moving.var(axis=0).sum())), np.array(values)


def is_clipped(samples):
    """True when more than 0.5% of readings sit at the sensor's range limit."""
    return bool((np.abs(samples) >= ADXL_LIMIT_G).any(axis=1).mean() > 0.005)


def current(samples):
    """samples: amperes. The sign only shows which way round the INA219 is wired."""
    return float(abs(np.mean(samples))), np.array([abs(np.mean(samples)), np.std(samples)])
