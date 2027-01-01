"""Keep events and one summary row a minute in SQLite, so they survive a restart.

The daily CSV files hold every second. This database holds what the page needs to draw a
day or a week. Simulated and live rows are stored apart and never shown together.
"""
from datetime import datetime
from pathlib import Path
import json
import sqlite3
import time

ORDER = ("NORMAL", "NEEDS BASELINE", "STOPPED", "SENSOR ERROR", "WARNING", "ANOMALY")


class HistoryStore:
    """Used only while the monitor holds its lock."""

    def __init__(self, path, days_kept):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.days_kept, self.minute = days_kept, None
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS minutes(start INTEGER, mode TEXT, machine TEXT, "
                        "scores TEXT, averages TEXT, PRIMARY KEY(start, mode))")
        self.db.execute("CREATE TABLE IF NOT EXISTS events(time REAL, mode TEXT, level TEXT, text TEXT)")
        self.db.commit()

    def add(self, mode, machine, sensors, now=None):
        """Collect one second. A finished minute is written in one go."""
        start = int((now or time.time()) // 60 * 60)
        if self.minute and (self.minute["start"], self.minute["mode"]) != (start, mode):
            self.flush()
        if not self.minute:
            self.minute = {"start": start, "mode": mode, "machine": machine, "scores": {}, "values": {}}
        minute = self.minute
        minute["machine"] = max(minute["machine"], machine, key=ORDER.index)
        for name, sensor in sensors.items():
            if sensor["score"] is not None:
                minute["scores"][name] = max(minute["scores"].get(name, 0), round(sensor["score"], 4))
            if sensor["value"] is not None:
                minute["values"].setdefault(name, []).append(sensor["value"])

    def flush(self):
        minute, self.minute = self.minute, None
        if not minute:
            return
        averages = {name: round(sum(v) / len(v), 4) for name, v in minute["values"].items()}
        self.db.execute("INSERT OR REPLACE INTO minutes VALUES(?,?,?,?,?)",
                        (minute["start"], minute["mode"], minute["machine"], json.dumps(minute["scores"]),
                         json.dumps(averages)))
        oldest = minute["start"] - self.days_kept * 86400
        self.db.execute("DELETE FROM minutes WHERE start < ?", (oldest,))
        self.db.execute("DELETE FROM events WHERE time < ?", (oldest,))
        self.db.commit()

    def event(self, mode, level, text):
        self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (time.time(), mode, level, text))
        self.db.commit()

    def events(self, mode, limit=100):
        """Newest first, in the form the page shows."""
        rows = self.db.execute("SELECT time, level, text FROM events WHERE mode=? ORDER BY time DESC LIMIT ?", (mode, limit))
        today, found = datetime.now().date(), []
        for stamp, level, text in rows:
            when = datetime.fromtimestamp(stamp)
            found.append({"second": 0, "level": level, "text": text,
                          "time": when.strftime("%H:%M:%S" if when.date() == today else "%d %b %H:%M")})
        return found

    def trend(self, mode, hours, points=720):
        """Highest score of each sensor per time step, oldest first."""
        now = int(time.time())
        step = max(60, -(-hours * 3600 // points) // 60 * 60)
        steps = {}
        for start, scores in self.db.execute("SELECT start, scores FROM minutes WHERE mode=? AND start>=? ORDER BY start",
                                             (mode, now - hours * 3600)):
            found = steps.setdefault(start // step * step, {})
            for name, score in json.loads(scores).items():
                found[name] = max(found.get(name, 0), score)
        return {"now": now, "step": step, "rows": [{"second": s, "scores": v} for s, v in steps.items()]}

    def close(self):
        self.flush()
        self.db.close()
