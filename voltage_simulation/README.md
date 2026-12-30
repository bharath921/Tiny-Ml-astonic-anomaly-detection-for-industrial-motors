# Synthetic voltage experiments

Run python generate.py and then python verify.py with Python and NumPy (tested with 1.26.4). Seeds 12 and 416 reproduce the two simulations. Generation overwrites the four CSVs in this directory.

Each supply has 60 independent 10-second simulations at 1000 samples/s. time_ms starts at zero per run. The _1s tables contain 1-second summaries. RY, YB and BR are instantaneous signed line differences in raw files and RMS magnitudes in summaries. AC max_deviation_pct is 100 times the largest absolute deviation of line RMS from their mean divided by that mean. It is undefined and blank during interruption. DC std_V uses population standard deviation.

Every group of six runs covers normal, undervoltage, overvoltage, interruption, recurring sag, and either DC fluctuation or AC imbalance. Events run from 2 seconds inclusive to 8 exclusive. Sag labels describe the entire recurring episode including recovery between dips. Anomaly 1 denotes an event, 0 normal. No real sensor measurements or mechanical fault labels are included. Runs are independent of KAIST.

Use only voltage measurements or derived features as inputs. Run IDs and time reveal scenario scheduling. Split by whole run using split (36 training, 12 validation, 12 test). For normal-only fitting filter training to anomaly 0. Synthetic performance cannot establish real hardware accuracy or protection thresholds. The simple source model excludes motor dynamics, instrument response and switching transients.
