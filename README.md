# Industrial motor anomaly detection

This project explores machine condition monitoring with audio, vibration, current and temperature. The planned prototype will run on a Raspberry Pi 3 and monitor voltage separately. Neural autoencoder training, INT8 conversion and hardware validation are pending.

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

## Rebuild from recordings

The local recordings match the [KAIST rotating machine dataset](https://doi.org/10.17632/ztmf3m7h5x.5). See the [dataset paper](https://doi.org/10.1016/j.dib.2023.109049). The included features and audit were derived from those local recordings. Raw recordings are excluded.

Place the 45 TDMS files in current/, 45 vibration MAT files in vibration/ and five 0 Nm microphone MAT files in mic/. Use the filenames in the audit. Run these commands from the project root.

    python audit.py
    python preprocess.py
    python verify_processed.py
    python baseline.py

## Exploratory audio results

The PCA baseline used eight components on 64 log-Mel bands. One healthy recording provided 35 seconds for fitting, 15 for setting the threshold and 10 for testing. At a reconstruction error threshold of 0.67295, the model flagged 240 of 240 fault seconds and 3 of 10 healthy test seconds. This result covers only four fault recordings and one healthy recording at zero load. Independent healthy runs are needed to assess false alarms on new machines.
