# Industrial motor anomaly detection

This project monitors machine sound, vibration, current, temperature and supply voltage. The desktop dashboard supports recorded data and a simulated motor. Raspberry Pi drivers and calibration tools are included. Physical performance and alert limits still require validation on the prototype.

## Windows quick start

From PowerShell in the project root, use Python 3.11. Skip the first two commands when the project environment is already installed.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r deploy/windows-py311.lock.txt
    .\.venv\Scripts\python.exe dashboard/app.py

Open http://127.0.0.1:5000 and select recorded data or the simulated motor. To check the installation, run `.\.venv\Scripts\python.exe -m pytest tests -q`. The [version list](deploy/windows-py311.lock.txt) captures the Windows environment, including the web server and LiteRT. A dashboard-only installation can use `requirements-dashboard.txt`. Use the separate Pi installer for Raspberry Pi OS.

## Dashboard results and limitations

The sound, vibration and current autoencoders run in INT8. Current is also compared with healthy readings at the selected motor load, and the higher of the two scores counts.

| Replayed signal | Fault windows detected by INT8 alone | Fault windows detected by the dashboard | Healthy windows flagged by the dashboard |
| --- | ---: | ---: | ---: |
| Current | 2,061 / 3,960 (52.0%) | 2,622 / 3,960 (66.2%) | 2 / 108 |
| Vibration | 3,455 / 3,960 (87.2%) | 3,455 / 3,960 (87.2%) | 1 / 108 |
| Sound | 240 / 240 | 240 / 240 | 0 / 10 |

These counts describe individual seconds before alert confirmation. The recordings were reused during development, and sound has only one healthy recording. Small rotor imbalances still caused missed alerts. See the [replay analysis](evaluation/README.md#dashboard-replay-check), [per-load results](evaluation/metrics/replay_checks.csv) and [confirmed alerts by recording](evaluation/metrics/replay_alerts.csv).

Readings outside the INT8 input range stay in INT8, because the error is measured against the original reading. An optional switch to float32 (`int8_range_fallback` in the settings) would move 82% of vibration and 98% of sound windows to float32, and it detected 24 fewer vibration windows.

The dashboard also has a password, 90 days of saved history and a recorder for labelled hardware tests. See the [dashboard notes](dashboard/README.md).

Calibration cancels if sensor readings are missing or invalid, vibration clips, the motor stops or the supply or temperature exceeds a warning limit. Review the [demo limits](dashboard/config.json) against the actual motor and power supply before live use. See the [hardware guide](documentation/hardware_setup.md) for the remaining Raspberry Pi checks.

## Reproduce the checks

Use Python 3.11 from the repository root. The processed files are included, so verification works without the raw dataset.

    python -m pip install -r requirements.txt
    python verify_processed.py

| File | Recordings | One-second windows | Features |
| --- | ---: | ---: | ---: |
| [Current and temperature](processed/current.csv) | 45 | 4,500 | 14 |
| [Vibration](processed/vibration.csv) | 45 | 4,500 | 40 |
| [Microphone](processed/mic.csv) | 5 | 300 | 64 |

See the [processing notes](processed/README.md) and [channel audit](sensor_audit.csv). These tables are separate. Matching filenames do not establish synchronization. Nine outer bearing fault files have two empty current channels. Only the common current channel was used. Exclude all metadata from training.

## Exploratory data analysis

[Download the HTML report](https://github.com/bharath921/Tiny-Ml-astonic-anomaly-detection-for-industrial-motors/raw/refs/heads/main/eda/report.html) and open it in a browser to view all five charts offline. The [EDA folder](eda/) also contains median values by condition, Pearson correlation matrices and a [125-feature audit](eda/feature_audit.csv).

At 2 Nm, the first accelerometer's median RMS was 1.65 g for healthy operation, 1.64 g for rotor imbalance and 10.24 g for inner bearing faults. RMS alone could miss imbalance. Healthy median current rose from 2.20 A at 0 Nm to 2.70 A at 4 Nm, so compare current at matching loads.

The report covers 9,300 one-second windows from motor recordings and 1,200 from separate voltage simulations. Windows from the same recording are correlated. The analysis includes all synthetic splits. Use independent runs to evaluate future models.

To regenerate the report and CSVs from the included data, run the [analysis script](eda.py) from the repository root.

    python -m pip install -r requirements.txt
    python eda.py

## Normalized datasets and splits

Browse the [12 configurations](normalized/), [window counts](normalized/summary.csv) and [split documentation](normalized/README.md). Each folder contains model inputs and labels in `data.npz`, feature order and scaling statistics in `scaler.json`, and source assignments in `manifest.csv`.

The [preparation script](prepare_splits.py) fits each Z-score scaler on healthy training windows only and drops features that are constant or nearly constant in training. Run the [verifier](verify_splits.py) directly to check the published files. To rebuild and verify them from the repository root, run

    python prepare_splits.py
    python verify_splits.py

Current, temperature and vibration each rotate 0, 2 and 4 Nm through training, validation and testing. Evaluate each configuration separately because a new load can trigger false alarms. Audio uses consecutive segments of one healthy recording, so its results are exploratory. Both synthetic voltage datasets keep whole runs together and remain separate from the motor recordings.

Extreme standardized values are preserved. Check for saturation before INT8 deployment.

## Autoencoder training and evaluation

See the [Phase 7 results](evaluation/README.md) for findings, figures and limits. Use Python 3.11 in a virtual environment, from the repository root.

    python -m pip install -r requirements-training.txt
    python training/train_autoencoder.py --workers 2
    python evaluation/evaluate.py
    python evaluation/plot_results.py
    python training/train_sound_cnn.py
    python quantization/convert_int8.py
    python dashboard/export_runtime.py
    python evaluation/check_replay.py
    python -m pytest tests

Settings are in [training_config.json](training/training_config.json). Each folder under `models/float32/` holds the model, its loss histories, its test errors and a model card with the scaler.

## Dashboard web application

The [dashboard](dashboard/) runs locally, without internet or TensorFlow. See its [notes](dashboard/README.md).

    python -m pip install -r requirements-dashboard.txt
    python dashboard/app.py

Open http://127.0.0.1:5000. It replays the recordings through the trained models, runs a simulated motor, or reads live sensors on a Raspberry Pi.

## Hardware

Follow the [hardware setup guide](documentation/hardware_setup.md) for wiring, installation, calibration and on-device measurements.

## Synthetic voltage datasets

Each simulation contains 60 ten-second runs sampled at 1 kHz. Start with the one-second summaries for a quick look at the 600 windows per supply.

| Supply | Raw samples (600,000 rows each) | One-second summaries |
| --- | --- | --- |
| 12 V DC prototype | [DC voltage](voltage_simulation/synthetic_voltage_12V_DC.csv) | [RMS, mean and standard deviation](voltage_simulation/synthetic_voltage_12V_DC_1s.csv) |
| 415 V three-phase AC, 50 Hz | [Instantaneous line voltages](voltage_simulation/synthetic_voltage_415V_AC.csv) | [Line RMS and imbalance](voltage_simulation/synthetic_voltage_415V_AC_1s.csv) |

Both datasets cover normal operation, undervoltage, overvoltage, interruptions and recurring sags. The sixth scenario is fluctuation for DC and phase imbalance for AC. Each dataset has 300 normal and 300 anomalous windows. Use the supplied split to keep entire runs together. Exclude identifiers, timestamps, split and labels from model inputs.

These simulations are independent of the KAIST recordings. Do not pair rows across sources or use the simulated fault levels as hardware protection settings.

Run the [verifier](voltage_simulation/verify.py) from the repository root. The optional [generator](voltage_simulation/generate.py) overwrites all four voltage CSVs using fixed seeds. See the [simulation notes](voltage_simulation/README.md) for timing, labels and assumptions.

    python voltage_simulation/verify.py
    python voltage_simulation/generate.py
    python voltage_simulation/verify.py

## Rebuild from recordings

The local recordings match the [KAIST rotating machine dataset](https://doi.org/10.17632/ztmf3m7h5x.5). See the [dataset paper](https://doi.org/10.1016/j.dib.2023.109049). The included features and audit were derived from those local recordings. Raw recordings are excluded.

Place the 45 TDMS files in current/, 45 vibration MAT files in vibration/ and five 0 Nm microphone MAT files in mic/. Use the filenames in the audit. Run these commands from the project root.

    python audit.py
    python preprocess.py
    python verify_processed.py
    python baseline.py

## Exploratory audio results

The PCA baseline used eight components on 64 log-Mel bands. One healthy recording provided 35 seconds for fitting, 15 for setting the threshold and 10 for testing. At a reconstruction error threshold of 0.67295, the model flagged 240 of 240 fault seconds and 3 of 10 healthy test seconds. This result covers only four fault recordings and one healthy recording at zero load. Independent healthy runs are needed to assess false alarms on new machines.
