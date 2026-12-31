# Normalized inputs for anomaly detection

Run python prepare_splits.py followed by python verify_splits.py from the repository root. See summary.csv for window counts. Each folder contains data.npz (float32 X and binary y, 0 healthy and 1 fault), scaler.json (ordered feature names, means, population standard deviations and exclusions), and manifest.csv (source order and split). Filter the manifest by split to recover the order of rows in each array.

    import numpy as np
    with np.load("normalized/current/train_0Nm/data.npz") as batch:
        X = batch["X_train"]
        healthy_calibration = batch["X_validation"][batch["y_validation"] == 0]

Fit a separate model per folder. Transform new features in the saved order using (x - mean) / scale. Near-constant training features are excluded separately in each fold. Keep metadata out of inputs. Never concatenate folds as new observations.

| Training load | Validation load | Test load |
| --- | --- | --- |
| 0 Nm | 2 Nm | 4 Nm |
| 2 Nm | 4 Nm | 0 Nm |
| 4 Nm | 0 Nm | 2 Nm |

Current, temperature and vibration use these three independent experiments. Current and temperature share source windows. Training-load faults stay excluded in that fold. Each load has only one healthy recording. Cross-load errors can reflect load changes alone. Use healthy validation windows for threshold calibration and report false alarms by load.

Audio uses mean log-Mel features per second. The sole normal recording uses seconds [0,35), [35,50), [50,60) for train, validation and test. Both _03 fault recordings are validation and both _10 recordings are test. This reuses PCA data and is exploratory only.

Both voltage simulations preserve original run assignments. Training-run anomalies are excluded. The AC deviation percentage is undefined during interruptions and is replaced with the training mean (z=0). The three zero-voltage RMS inputs still identify the interruption. Simulations have no time alignment with real signals.

Healthy-only scaling can give very large scores on shifted inputs. Values remain unclipped. Before INT8 deployment assess saturation on validation data, compare float and quantized outputs and evaluate fresh independent recordings. The existing data was already inspected during EDA.
