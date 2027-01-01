"""Train every autoencoder. Only healthy training windows are ever used here.

    python training/train_autoencoder.py                 all experiments
    python training/train_autoencoder.py --only mic      names containing "mic"
    python training/train_autoencoder.py --workers 2     use two processes
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

from experiments import CONFIG, ROOT, early_stopping_mask, load_all

MODELS = ROOT / "models" / "float32"


def train_once(experiment, candidate, seed):
    """Train one candidate with one seed. Returns the model and its loss history.

    The epoch is one compiled TensorFlow function. On these tiny datasets that is about
    20 times faster than keras.Model.fit, whose per-epoch overhead dominates.
    """
    import keras
    import tensorflow as tf
    from model_architecture import build_autoencoder

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    assert (experiment.labels("train") == 0).all(), "Faulty data reached training"
    held_back = early_stopping_mask(experiment)
    fit = tf.constant(experiment.X["train"][~held_back])
    stop = tf.constant(experiment.X["train"][held_back])
    model = build_autoencoder(fit.shape[1], CONFIG["hidden_layers"][experiment.sensor], candidate)
    optimizer = keras.optimizers.Adam(CONFIG["learning_rate"])
    optimizer.build(model.trainable_variables)
    batch_size = CONFIG["batch_size"]

    @tf.function
    def run_epoch(order):
        for start in tf.range(0, len(order), batch_size):
            batch = tf.gather(fit, order[start:start + batch_size])
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((model(batch, training=True) - batch) ** 2)
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return (tf.reduce_mean((model(fit) - fit) ** 2), tf.reduce_mean((model(stop) - stop) ** 2))

    shuffle = np.random.default_rng(seed)
    history, best, best_weights, waited = {"loss": [], "val_loss": []}, np.inf, None, 0
    for _ in range(CONFIG["max_epochs"]):
        loss, val_loss = run_epoch(tf.constant(shuffle.permutation(len(fit)), tf.int32))
        history["loss"].append(float(loss))
        history["val_loss"].append(float(val_loss))
        if history["val_loss"][-1] < best:
            best, best_weights, waited = history["val_loss"][-1], model.get_weights(), 0
        else:
            waited += 1
            if waited >= CONFIG["early_stopping_patience"]:
                break
    model.set_weights(best_weights)
    return model, history


def choose_candidate(runs, tolerance):
    """Pick the smallest candidate whose mean held-back loss is within tolerance of the best.

    Uses healthy training data only, so no fault or test information affects the choice.
    """
    summary = {}
    for run in runs:
        entry = summary.setdefault(run["candidate"], {"parameters": run["parameters"], "losses": []})
        entry["losses"].append(run["best_loss"])
    means = {name: float(np.mean(e["losses"])) for name, e in summary.items()}
    limit = min(means.values()) * (1 + tolerance)
    eligible = [name for name in means if means[name] <= limit]
    return min(eligible, key=lambda name: (summary[name]["parameters"], means[name])), means


def train_experiment(name):
    from model_architecture import CANDIDATES
    experiment = next(e for e in load_all() if e.name == name)
    started = time.time()
    folder = MODELS / name
    folder.mkdir(parents=True, exist_ok=True)
    runs, models = [], {}
    for candidate in CANDIDATES:
        for seed in CONFIG["random_seeds"]:
            model, history = train_once(experiment, candidate, seed)
            models[candidate, seed] = model
            runs.append({"candidate": candidate, "seed": seed, "parameters": model.count_params(),
                         "epochs": len(history["loss"]),
                         "best_loss": float(min(history["val_loss"])),
                         "loss": [round(v, 6) for v in history["loss"]],
                         "val_loss": [round(v, 6) for v in history["val_loss"]]})
    chosen, means = choose_candidate(runs, CONFIG["selection_tolerance"])
    chosen_runs = [r for r in runs if r["candidate"] == chosen]
    best_seed = min(chosen_runs, key=lambda r: r["best_loss"])["seed"]

    models[chosen, best_seed].save(folder / "model.keras")
    # Reconstructions from every seed let evaluate.py report the seed-to-seed spread.
    errors = {}
    for run in chosen_runs:
        for part, inputs in experiment.X.items():
            output = models[chosen, run["seed"]](inputs).numpy()
            errors[f"{part}_seed{run['seed']}"] = np.mean((inputs - output) ** 2, axis=1)
    np.savez_compressed(folder / "errors.npz", **errors)
    (folder / "history.json").write_text(json.dumps(runs), encoding="utf8")
    layers = [layer.units for layer in models[chosen, best_seed].layers]
    card = {"experiment": name, "sensor": experiment.sensor, "group": experiment.group,
            "candidate": chosen, "seed": best_seed,
            "layers": [len(experiment.features)] + layers, "bottleneck": min(layers),
            "parameters": chosen_runs[0]["parameters"], "held_back_loss": means,
            "train_windows": int((~early_stopping_mask(experiment)).sum()),
            "early_stopping_windows": int(early_stopping_mask(experiment).sum()),
            "input_abs_max_train": float(np.abs(experiment.X["train"]).max()),
            "scaler": {"features": experiment.features, "mean": experiment.mean.tolist(),
                       "scale": experiment.scale.tolist()}}
    if experiment.group == "prepared":
        card["scaler_source"] = f"normalized/{experiment.sensor}/{experiment.fold}/scaler.json"
    (folder / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf8")
    return f"{name}: {chosen}, seed {best_seed}, {card['parameters']} parameters, {time.time() - started:.0f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="train only experiments whose name contains this")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    names = [e.name for e in load_all() if args.only in e.name]
    if not names:
        parser.error("no experiment matches --only")
    print(f"Training {len(names)} experiments", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for message in pool.map(train_experiment, names):
            print(message, flush=True)


if __name__ == "__main__":
    main()
