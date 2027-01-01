"""One CSV file per day for live monitoring. Old files are removed after a set time."""
from datetime import date, timedelta
from pathlib import Path
import csv


class DiskLog:
    def __init__(self, folder, days_kept):
        self.folder, self.days_kept, self.day, self.file, self.pending = Path(folder), days_kept, None, None, 0

    def write(self, header, row):
        if self.day != date.today():
            self.close()
            self.folder.mkdir(parents=True, exist_ok=True)
            self.day = date.today()
            path = self.folder / f"machine_{self.day}.csv"
            new = not path.exists()
            self.file = path.open("a", newline="", encoding="utf8")
            self.writer = csv.writer(self.file)
            if new:
                self.writer.writerow(header)
            oldest = f"machine_{self.day - timedelta(days=self.days_kept)}.csv"
            for old in self.folder.glob("machine_????-??-??.csv"):
                if old.name < oldest:
                    old.unlink()
        self.writer.writerow(row)
        self.pending += 1
        if self.pending >= 15:              # fewer writes make an SD card last longer
            self.file.flush()
            self.pending = 0

    def close(self):
        if self.file:
            self.file.close()
            self.file, self.day = None, None
