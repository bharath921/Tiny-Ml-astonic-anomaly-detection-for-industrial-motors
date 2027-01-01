"""Save and load the healthy readings recorded during calibration."""
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.detectors import HealthyBaseline, PrototypeAutoencoder
from hardware import features

LEARNED = {"sound": (features.SOUND_NAMES, features.SOUND_FLOOR),
           "vibration": (features.VIBRATION_NAMES, features.VIBRATION_FLOOR),
           "current": (features.CURRENT_NAMES, features.CURRENT_FLOOR)}


def save(path, samples):
    """samples: sensor -> list of feature vectors. An earlier file is kept as a dated copy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    if path.exists():
        path.replace(path.with_name(f"{path.stem}_until_{now:%Y%m%d_%H%M%S}.npz"))
    np.savez_compressed(path, baseline_id=now.isoformat(), **{k: np.array(v) for k, v in samples.items()})


def load(path, margin, notes, range_fallback=False):
    """Return sensor -> detector. Trained prototype models are used when they match."""
    path = Path(path)
    if not path.exists():
        return {}
    with np.load(path) as data:
        data = dict(data)
    return build(data, str(data.pop("baseline_id")), path.parent / "models", margin, notes, range_fallback)


def build(samples, baseline_id, models, margin, notes, range_fallback=False):
    detectors = {}
    for sensor, (names, floor) in LEARNED.items():
        if sensor not in samples:
            continue
        detectors[sensor] = HealthyBaseline(samples[sensor], floor, names, margin)
        if models and (Path(models) / f"{sensor}.json").exists():
            try:
                detectors[sensor] = PrototypeAutoencoder(models, sensor, baseline_id, margin,
                                                         detectors[sensor] if range_fallback else None)
            except (ImportError, ValueError, OSError) as error:
                notes.append(f"The trained {sensor} model was not used: {error}")
    return detectors
