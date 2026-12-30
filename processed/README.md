# Motor data preprocessing

From the project directory run python preprocess.py then python verify_processed.py.
Dependencies are NumPy, SciPy and npTDMS. The local .checklibs folder contains npTDMS. Keep baseline.py alongside preprocess.py for its acoustic feature function.

Each CSV row represents a non-overlapping one-second window. The first six columns are metadata. Never use them as model inputs. In particular, empty_channels reveals BPFO labels. Window numbers start at zero within each recording and are not shared timestamps. Do not join files by row, filename or window number.

- current.csv uses Mod2/ai0 in amps for every file. The other two channels are empty for nine BPFO files and are excluded throughout. Mod1/ai0 and ai1 supply temperature mean and range in degrees Celsius. The TDMS sample interval is read from metadata. Windows start at rounded second boundaries with a fixed sample count per file, discarding at most one sample per second. Temperature values may repeat between sensor updates.
- vibration.csv preserves four separate accelerometers in g. Extreme impacts are retained. Inspect before deciding to clip.
- Current and vibration features include uncentered RMS, standard deviation, absolute centered peak, crest factor, Pearson kurtosis, dominant nonzero frequency and integrated Hann periodogram power in four bands (Hz, upper endpoint excluded).
- mic.csv contains time averages of 64 natural-log Mel power bands. Each companion NPY contains seconds x 98 frames x 64 bands, resampled to 16 kHz, 25 ms Hann frames with 10 ms hop and 512-point FFT.
- No voltage is available. No synthetic values or global scaling were applied.

Anomaly 0 means Normal and 1 means a fault label from the filename. Split by recording before scaling, and fit scalers only on healthy training data. For current and vibration there is only one normal recording per load. A held-out load tests a change in load as well as a change in recording. For audio there is only one normal recording total. A within-recording split can support a demo only. Window counts do not represent independent experiments.
