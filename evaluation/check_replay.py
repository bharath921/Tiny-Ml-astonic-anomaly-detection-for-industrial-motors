"""Build per-load reference scores and audit replay without overwriting original metrics."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard.monitor import Monitor
from dashboard.detectors import load_score
from training.thresholds import healthy_limit
from fusion.decision_engine import SensorState, NORMAL


def fit_reference(healthy, names):
    # Same chronological 60/20/20 boundaries as the all-load experiment.
    x = healthy.sort_values("window")[names].to_numpy()
    train = x[:round(.6 * len(x))]
    val = x[len(train):round(.8 * len(x))]
    mean, sd = train.mean(0), train.std(0)
    if (sd < 1e-10).any():
        raise ValueError("Constant reference feature")
    errors = np.mean(((val-mean)/sd)**2, axis=1)
    return dict(features=names, mean=mean.tolist(), scale=sd.tolist(), limit=healthy_limit(errors))


def main():
    runtime = ROOT / "dashboard/runtime"
    metrics = ROOT / "evaluation/metrics"
    d = pd.read_csv(ROOT / "processed/current.csv")
    names = json.loads((runtime / "models.json").read_text())["current"]["features"]
    refs = {str(k): fit_reference(g, names) for k, g in d[d.anomaly == 0].groupby("load_Nm")}
    if set(refs) != {"0", "2", "4"}:
        raise ValueError("Missing healthy current recording for a supported load")
    (runtime / "current_reference.json").write_text(json.dumps(refs, indent=2) + "\n")
    config = json.loads((ROOT / "dashboard/config.json").read_text())
    monitor = Monitor(config={**config, "engine": "int8"})
    records, decisions = [], []
    for key, stream in monitor.replay.items():
        name = key.split("|", 1)[0]
        if name not in monitor.models:
            continue
        _, load, condition = key.split("|")
        model = monitor.models[name]
        state = SensorState(monitor.config)
        confirmed = []
        for row in stream:
            original = model.score(row)[0]
            guarded = model.score(row, guard=True)[0]
            local = load_score(row, refs[load], names)[0] if name == "current" else 0.
            combined = max(local, original)     # what the dashboard uses by default
            confirmed.append(state.update(combined) != NORMAL)
            records.append((name, load, condition != "Normal", model.fallback, original, guarded, combined))
        decisions.append(dict(sensor=name, load=load, condition=condition, seconds=len(stream),
                              alerted_seconds=sum(confirmed),
                              first_alert_s=confirmed.index(True)+1 if any(confirmed) else None))
    pd.DataFrame(decisions).to_csv(metrics / "replay_alerts.csv", index=False)
    table = pd.DataFrame(records, columns=["sensor", "load", "fault", "fallback", "int8", "guarded", "combined"])
    results = []
    for (name,load), group in table.groupby(["sensor","load"]):
        for method in ("int8","guarded","combined"):
            alarm = group[method] > 1
            y = group.fault
            results.append(dict(sensor=name,load=load,method=method,normal=sum(~y),fault=sum(y),
                                detected=sum(y & alarm),false_alarms=sum(~y & alarm),
                                out_of_range=sum(group.fallback)))
    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))
    summary.to_csv(metrics / "replay_checks.csv", index=False)


if __name__ == "__main__":
    main()
