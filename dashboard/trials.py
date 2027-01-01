"""Record labelled tests of the prototype, for evaluation/evaluate_prototype.py.

Each test is one JSON file in data/trials/. It is saved every minute, so a power cut loses
little of a long run.
"""
from datetime import datetime
from pathlib import Path
import json

HEALTHY = "healthy running"
LABELS = (HEALTHY, "imbalance weight", "loosened sensor mount", "low supply voltage", "added motor load", "other change")
LENGTHS = (30, 60, 600, 3600, 28800)


class Trial:
    def __init__(self, folder, mode, label, seconds, engines):
        started = datetime.now()
        self.seconds, self.active = seconds, False
        self.path = Path(folder) / f"{started:%Y%m%d_%H%M%S_%f}.json"
        self.data = {"mode": mode, "label": label, "planned_seconds": seconds, "started": started.isoformat(timespec="seconds"),
                     "complete": False, "seconds": 0, "judged_seconds": 0, "alert_seconds": 0, "alerts": 0,
                     "first_alert_second": None, "causes": [], "highest_scores": {}, "engines": engines}
        self.save()

    def add(self, machine, causes, sensors):
        """Count one second. Returns True when the planned length is reached."""
        d = self.data
        d["seconds"] += 1
        alert = machine in ("WARNING", "ANOMALY")
        d["judged_seconds"] += alert or machine == "NORMAL"
        d["alert_seconds"] += alert
        if alert and not self.active:
            d["alerts"] += 1
            d["first_alert_second"] = d["first_alert_second"] or d["seconds"]
        self.active = alert
        d["causes"] = sorted(set(d["causes"]) | set(causes))
        for name, sensor in sensors.items():
            if sensor["score"] is not None:
                d["highest_scores"][name] = round(max(d["highest_scores"].get(name, 0), sensor["score"]), 3)
        if d["seconds"] % 60 == 0:
            self.save()
        return d["seconds"] >= self.seconds

    def save(self, complete=False):
        self.data["complete"] = complete
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps(self.data, indent=2), encoding="utf8")
        part.replace(self.path)

    def summary(self):
        first = self.data["first_alert_second"]
        return "no alert" if first is None else f"{self.data['alerts']} alert(s), the first after {first} s"
