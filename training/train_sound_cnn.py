"""Train a convolutional autoencoder on the full Log-Mel spectrograms.

    python training/train_sound_cnn.py

It uses the same seconds as the dense sound model: 0-27 to fit, 28-34 to stop early, 35-49
for the threshold, 50-59 as healthy test. Each second (98 frames) gives three 32-frame patches.
"""
from pathlib import Path
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "float32" / "sound_cnn"
FRAMES, STARTS, SEEDS = 32, (0, 33, 66), (0, 1, 2)


def load_recording(name):
    return np.load(ROOT / "processed" / f"0Nm_{name}_logmel.npy").astype(np.float32)


def patches(seconds):
    """(n, 98, 64) -> (3n, 32, 64, 1). Rows i, n+i and 2n+i belong to second i."""
    return np.concatenate([seconds[:, s:s + FRAMES] for s in STARTS])[..., None]


def second_errors(x, output):
    """Mean squared error per second from patches ordered as in patches()."""
    return ((x - output) ** 2).mean(axis=(1, 2, 3)).reshape(len(STARTS), -1).mean(0)


def build():
    import keras
    conv = lambda filters, stride=1: keras.layers.Conv2D(filters, 3, strides=stride, padding="same", activation="relu")
    return keras.Sequential([keras.Input((FRAMES, 64, 1)), conv(16, 2), conv(32, 2), conv(32, 2),
                             keras.layers.Conv2D(8, 1, activation="relu", name="bottleneck"),
                             keras.layers.UpSampling2D(), conv(32), keras.layers.UpSampling2D(), conv(16),
                             keras.layers.UpSampling2D(), keras.layers.Conv2D(1, 3, padding="same")])


def main():
    import keras
    normal = load_recording("Normal")
    mean, scale = normal[:35].mean((0, 1)), normal[:35].std((0, 1))
    z = (normal - mean) / scale
    # Overlapping crops from the fitting seconds only.
    fit = np.concatenate([z[:28, s:s + FRAMES] for s in range(0, 98 - FRAMES + 1, 3)])[..., None]
    stop = patches(z[28:35])
    best, histories = None, []
    for seed in SEEDS:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build()
        model.compile(keras.optimizers.Adam(0.001), "mse")
        history = model.fit(fit, fit, validation_data=(stop, stop), epochs=120, batch_size=32, verbose=0,
                            callbacks=[keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True)]).history
        loss = min(history["val_loss"])
        histories.append({"seed": seed, "loss": history["loss"], "val_loss": history["val_loss"]})
        print(f"seed {seed}: {len(history['loss'])} epochs, held-back loss {loss:.4f}", flush=True)
        if best is None or loss < best[0]:
            best = (loss, seed, model)
    OUT.mkdir(parents=True, exist_ok=True)
    best[2].save(OUT / "model.keras", include_optimizer=False)
    np.savez(OUT / "scaler.npz", mean=mean, scale=scale)
    (OUT / "history.json").write_text(json.dumps(histories), encoding="utf8")
    (OUT / "model_card.json").write_text(json.dumps({"seed": best[1], "held_back_loss": best[0],
        "parameters": best[2].count_params(), "input": [FRAMES, 64, 1]}, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
