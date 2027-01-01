# Dashboard

Run `python dashboard/app.py` from the repository root and open http://127.0.0.1:5000. Stop it with Ctrl+C.

On the Raspberry Pi, `python dashboard/app.py --host 0.0.0.0` lets other devices on the same network open it. There is no login, so use this only on a network you trust.

## Data sources

| Source | What it shows | How sound, vibration and current are judged |
| --- | --- | --- |
| Recorded data | The KAIST recordings, one window per second | The trained autoencoders, INT8 when LiteRT is installed |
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

Live mode writes one CSV a day to `data/logs/` and keeps 30 days.

## Limits to know

- At 2 Nm the two smallest imbalances (583 and 1169 mg) read as Normal. This is the cost of fewer false alarms.
- Temperature and voltage limits are placeholders. Set them from the ratings of your motor and supply.
- With the motor off, sound, vibration and current are paused. A motor that stalls draws high current and is still judged. A broken motor wire looks the same as a stopped motor.
- The simulated motor is invented. Its results say nothing about real detection.
- Nothing has been tested on a Raspberry Pi or with real sensors.
