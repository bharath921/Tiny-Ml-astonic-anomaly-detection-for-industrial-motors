"""Exploratory linear reconstruction baseline. Run with python baseline.py."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

def features(path):
    signal = loadmat(path, simplify_cells=True)["Signal"]
    fs = round(1 / signal["x_values"]["increment"])
    samples = np.asarray(signal["y_values"]["values"]).squeeze()
    assert fs == 51200 and samples.shape == (60 * fs,) and np.isfinite(samples).all()
    # Resample each second independently to keep splits separate.
    audio = resample_poly(samples.reshape(60, fs), 5, 16, axis=1)
    frames = np.lib.stride_tricks.sliding_window_view(audio, 400, axis=1)[:, ::160]
    power = abs(np.fft.rfft(frames * np.hanning(400), 512)) ** 2
    f = np.fft.rfftfreq(512, 1/16000)[:, None]
    edges = 700 * np.expm1(np.linspace(0, np.log1p(8000/700), 66))
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    bank = np.maximum(0, np.minimum((f-left)/(center-left), (right-f)/(right-center)))
    return np.log(power @ bank + 1e-12)

if __name__ == "__main__":
    folder = Path(__file__).parent / "mic"
    normal = features(folder / "0Nm_Normal.mat")
    train = normal[:35].reshape(-1, 64)
    mean, scale = train.mean(0), train.std(0).clip(min=1e-6)
    basis = np.linalg.svd((train-mean)/scale, full_matrices=False)[2][:8]

    def score(x):
        z = (x-mean)/scale
        return np.mean((z - (z @ basis.T) @ basis)**2, axis=(1,2))

    threshold = np.quantile(score(normal[35:50]), .95)
    print("Exploratory threshold", threshold)
    def report(name, x):
        errors = score(x)
        print(name, "median", round(np.median(errors), 4), "flagged seconds", sum(errors > threshold), "/", len(errors))

    report("Normal (same recording)", normal[50:])
    for path in sorted(folder.glob("0Nm_BP*.mat")):
        report(path.stem, features(path))
