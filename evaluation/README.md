# Model results

## Dashboard replay check

Run `python evaluation/check_replay.py` from the repository root. It builds the [current references](../dashboard/runtime/current_reference.json), [per-load comparison](metrics/replay_checks.csv) and [confirmed alerts](metrics/replay_alerts.csv). All original benchmark files remain separate.

| Sensor | INT8 autoencoder alone | Dashboard (INT8, plus the load reference for current) | Healthy windows flagged by the dashboard |
| --- | ---: | ---: | ---: |
| Current | 2,061 / 3,960 | 2,622 / 3,960 | 2 / 108 |
| Vibration | 3,455 / 3,960 | 3,455 / 3,960 | 1 / 108 |
| Sound | 240 / 240 | 240 / 240 | 0 / 10 |

These are exploratory one-second replay counts. Audio includes validation faults. The same recordings informed previous design decisions. None of these numbers measure performance on a new motor.

The dashboard runs every window in INT8. The `guarded` rows show an optional setting, `int8_range_fallback`, which switches out-of-range windows to float32: 49 current, 3,354 vibration and 245 sound windows. It lost 24 vibration detections, so it is off by default. Current uses the larger of two scores, the INT8 autoencoder and the mean squared standardized distance for the known load. Each load uses the first 60% of its normal recording to fit the distance and the next 20% to calibrate the log-error threshold. The final 20% supplies the healthy replay. This cannot establish transfer to unknown loads.

After three exceedances in five seconds, 38 of 42 faulty current streams and 39 of 42 faulty vibration streams raised at least one alert. No normal excerpts raised a confirmed alert. Each stream starts from a reset state and plays once, without looping. These are individual sensor checks. The separate sources do not support a synchronized accuracy estimate.

[Phase 7: autoencoders](#phase-7-autoencoder-results) · [Phase 9: final thresholds](#phase-9-final-thresholds) · [Phase 10: INT8](#phase-10-int8-quantization)

## Phase 7: autoencoder results

Every model was trained on healthy windows only. Thresholds are the 95th percentile of healthy validation errors. Full tables are in [metrics/](metrics/), including the 97th and 99th percentiles.

## Experiments

| Group | What it tests | Healthy test data |
| --- | --- | --- |
| `prepared` | The 12 published configurations, unchanged | A different load for motor data |
| `no_dominant` | Cross-load vibration without the dominant-frequency features | A different load |
| `matched` | Train, calibrate and test at one load (supplementary) | Last 20% of the training recording |
| `all_loads` | One model for 0, 2 and 4 Nm (supplementary) | Last 20% of each training recording |

The supplementary groups were added because a cross-load test mixes two effects, a new load and a fault. They reuse the healthy recordings, so their false alarm rates are optimistic. They do not replace the cross-load results.

## Main results

AE is the autoencoder. PCA keeps as many components as the AE bottleneck. Mahalanobis is a healthy-data distance that allows for correlated features.

| Experiment | AE ROC-AUC | PCA ROC-AUC | Mahalanobis ROC-AUC | AE recall | AE false alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Acoustic, 0 Nm | 1.000 | 1.000 | 1.000 | 100% | 3 of 10 |
| Vibration, all loads | 0.987 | 0.980 | 0.992 | 97.2% | 12 of 108 |
| Current, all loads | 0.894 | 0.833 | 0.826 | 73.6% | 13 of 108 |
| Temperature, all loads | 0.798 | 0.687 | 0.848 | 53.4% | 3 of 108 |
| 12 V DC, synthetic | 1.000 | 0.809 | 1.000 | 100% | 1 of 60 |
| 415 V AC, synthetic | 1.000 | 0.879 | 1.000 | 100% | 12 of 60 |

Cross-load AE results, with a new load in validation and another in test:

| Sensor | Train 0, test 4 Nm | Train 2, test 0 Nm | Train 4, test 2 Nm |
| --- | --- | --- | --- |
| Vibration | AUC 0.450, 100% false alarms | AUC 0.548, 100% false alarms | AUC 0.919, 0% recall |
| Current | AUC 0.971, 100% false alarms | AUC 0.037, 0% recall | AUC 0.350, 0% recall |
| Temperature | AUC 0.999, 1% false alarms | AUC 0.269, 82% false alarms | AUC 0.533, 45% recall |

![Load comparison](plots/6_load_comparison.png)
![Detection by fault type](plots/7_fault_type_detection.png)

## Findings

1. A model trained at one load does not transfer to another. A new load moves healthy readings about as far as a fault does.
2. Training on all three loads fixes most of this. The AE's clearest gain is for current, where healthy data forms three separate groups that one linear model describes poorly.
3. Elsewhere the AE is close to, or behind, simpler methods. In the acoustic test, PCA on the same averaged features gave 1 of 10 false alarms and the AE gave 3 of 10. The earlier frame-level PCA also gave 3 of 10.
4. The smallest network (input, bottleneck, output) was selected in 25 of 27 experiments. The deeper proposed networks did not fit held-back healthy data better.
5. Dominant-frequency vibration features jump between spectral peaks and barely vary within a recording. With 2 Nm training they made up almost all of the healthy test error. They are excluded from the supplementary models.
6. The smallest rotor imbalance (583 mg) is the weak point. At 2 Nm the all-loads vibration AE flagged 20% of its windows.
7. Healthy vibration drifts within a recording. At 4 Nm, sensor 1 RMS ended about 6 training standard deviations below its starting level, which caused 79% false alarms in the matched test.

## Limits

- There is one healthy recording per load. Healthy and faulty recordings also differ in session, so some of the separation may come from the session and not the fault.
- Temperature is the clearest case. At 0 Nm the misalignment recordings start near 31 C and the healthy one at 25 C.
- Windows from one recording are correlated. 108 healthy windows come from 3 recordings and are not 108 independent tests.
- Precision, accuracy and F1 look high because about 97% of all-loads test windows are faulty. Use recall with the false alarm rate.
- Acoustic thresholds rest on 15 healthy windows, so the 95th, 97th and 99th percentiles are almost the same.
- The voltage data is simulated. The source data was inspected before these models were designed.
- None of these models can be used directly on the prototype's ADXL345, INA219 or INMP441 readings. The prototype needs its own features and healthy baseline.

## Method choices

- Early stopping uses the last 20% of healthy training windows, or whole runs for voltage. Cross-load validation loss measures the load change and not the fit, so that split is used only for thresholds.
- Three candidates were trained with five seeds each. The smallest within 10% of the best held-back healthy loss was kept, then its best seed. No fault or test data was used.
- PCA, mean squared z-score and Mahalanobis use all healthy training windows. The AE fits on 80% of them.
- Errors are computed on unclipped inputs.

## Phase 9: final thresholds

The dashboard uses one rule for every model: mean + 3 standard deviations of the logarithm of healthy validation errors. The 95th percentile gave too many false alarms and rests on very few windows. The rule uses healthy validation data only, but it was chosen after the Phase 7 test results were known, so these numbers are not a fresh test.

| Model (float32) | False alarms, 95th percentile | False alarms, final rule | Recall, 95th percentile | Recall, final rule |
| --- | ---: | ---: | ---: | ---: |
| Sound | 3 of 10 | 0 of 10 | 100% | 100% |
| Vibration | 12 of 108 | 1 of 108 | 97.2% | 86.6% |
| Current | 13 of 108 | 1 of 108 | 73.6% | 50.0% |

Fewer false alarms cost some detection. In the dashboard at 2 Nm, the 583 mg and 1169 mg imbalances now read as Normal. ROC-AUC does not depend on the threshold and is unchanged.

## Phase 10: INT8 quantization

Calibration used healthy training windows only. Full table: [quantization.csv](metrics/quantization.csv).

| Model | Parameters | Float32 KB | INT8 KB | Smaller by | Recall, float32 to INT8 | False alarms, float32 to INT8 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Sound, dense | 1,096 | 5.9 | 4.8 | 1.2x | 100% to 100% | 0 to 0 of 10 |
| Sound, convolutional | 21,417 | 95.4 | 37.4 | 2.6x | 100% to 100% | 1 to 1 of 10 |
| Vibration | 474 | 3.5 | 3.4 | 1.0x | 86.6% to 87.2% | 1 to 1 of 108 |
| Current | 168 | 3.3 | 3.9 | 0.8x | 50.0% to 52.0% | 1 to 2 of 108 |

- INT8 helps the convolutional model clearly. In the three small models, file overhead outweighs the saving, and INT8 ran slower than float32 on the development computer.
- Fault inputs often exceed the INT8 input range. Errors are therefore computed against the original input, and detection is kept.
- The convolutional model did not detect faults better than the dense one. It shows the effect of quantization and is not used in the dashboard.
- Speed on the Raspberry Pi is not measured yet. Run `python quantization/benchmark.py` there.
