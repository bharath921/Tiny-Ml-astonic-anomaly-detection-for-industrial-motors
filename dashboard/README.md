# Dashboard

Run `python dashboard/app.py` from the repository root and open http://127.0.0.1:5000. Stop it with Ctrl+C.

To open it from other devices, set a password once and then allow network access:

    python dashboard/app.py --set-password
    python dashboard/app.py --host 0.0.0.0

The app refuses network access without a password. Five wrong passwords cause a 60-second wait. Traffic is plain HTTP, so use it only on a network you trust, never on the open internet.

## Data sources

| Source | What it shows | How sound, vibration and current are judged |
| --- | --- | --- |
| Recorded data | The KAIST recordings, one window per second | Autoencoders plus a healthy current reference for the selected load |
| Simulated motor | A virtual motor that produces raw sensor signals | Distance from a healthy baseline |
| Live sensors | The real prototype, on the Raspberry Pi only | The healthy baseline, or an INT8 autoencoder trained on your motor |

Temperature and voltage always use fixed limits. Simulated and live data share one path: raw signal, `hardware/features.py`, baseline, decision. The KAIST models are never used on prototype sensors.

Healthy replay uses only windows that the models never trained on. Recordings are played side by side and were not all captured at the same time. Replay voltage is synthetic.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Web routes and start-up options |
| `monitor.py` | One-second loop, sources, calibration, history |
| `detectors.py` | Autoencoders, healthy baseline and fixed limits |
| `baseline_store.py`, `disk_log.py` | Saved calibration and daily log files |
| `../fusion/decision_engine.py` | Confirmation, hysteresis and machine state |
| `../hardware/` | Sensor drivers, features, virtual motor, alerts, sensor check |
| `config.json` | All limits and timings |
| `export_runtime.py` | Rebuilds `runtime/` after training. Needs TensorFlow |
| `build_preview.py` | Builds a one-file browser preview |
| `access.py` | Password login |
| `history_store.py` | Saved events and one row a minute, in SQLite |
| `trials.py` | Recorder for labelled tests |
| `watchdog.py` | Tells systemd that monitoring is alive |

## Saved data

Everything is in `data/`, which is not uploaded to GitHub.

| Where | What | Kept for |
| --- | --- | --- |
| `data/history.db` | Events and the highest score of each minute, for the 24-hour and 7-day trends | 90 days |
| `data/logs/` | Every second of live readings, one CSV a day | 30 days |
| `data/trials/` | Recorded tests | Until you delete them |
| `data/prototype/` | Healthy baseline and models trained on your motor | Until you delete them |

## Record a test

Use this for your experiments with the simulated motor or live sensors.

1. Calibrate, and wait for Normal.
2. Make the safe change, for example fix the small weight, then start the motor and wait until the page stops showing "Motor stopped".
3. Choose the matching test and length, and press **Start test**. Alert confirmation restarts, so the delay counts from that moment.
4. Repeat each change about 10 times. Also record long healthy runs.
5. Run `python evaluation/evaluate_prototype.py`. It gives the detection rate with a 95% interval, the delay, and the false alarms per hour.

## Limits to know

- Small imbalances can escape detection. See the [per-stream alert results](../evaluation/metrics/replay_alerts.csv).
- Temperature and voltage limits in config.json are demonstration settings. Verify the actual motor and supply specifications before changing them and marking limits_reviewed true. This flag only acknowledges review. It does not certify the limits or provide electrical protection.
- With the motor off, sound, vibration and current are paused. A motor that stalls draws high current and is still judged. A broken motor wire looks the same as a stopped motor.
- The simulated motor is invented. Its results say nothing about real detection.
- Nothing has been tested on a Raspberry Pi or with real sensors.

## Runtime checks

The default auto engine runs every window in INT8 when LiteRT is installed, and in float32 otherwise. `int8_range_fallback` switches out-of-range windows to float32 (replay) or the healthy baseline (prototype). It is off, because it detected fewer vibration faults. The page reports any sensor that uses it.

For current replay, the higher of the autoencoder and load-specific distance ratios is used. Run `python evaluation/check_replay.py` after rebuilding the runtime bundle. The simulator and prototype do not use the industrial load references. Recalibrate at each change of operating regime.

Calibration stops on missing or invalid readings, stopped motor, clipped vibration, temperature or supply warnings, or a changed simulation. Confirm that the machine is healthy before starting. Digital microphone levels are relative to full scale (dBFS).
