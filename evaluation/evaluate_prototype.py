"""Summarize the tests recorded with "Record a test" in the dashboard.

    python evaluation/evaluate_prototype.py                    live hardware tests
    python evaluation/evaluate_prototype.py --mode simulation  rehearsals with the virtual motor

Only live hardware results describe the prototype. Tests stopped early are left out of the
detection rates, but their healthy running time still counts.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.trials import HEALTHY


def wilson(found, total, z=1.96):
    """95% interval for a proportion. It stays honest when there are few tests."""
    p, n = found / total, total
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, middle - half), min(1.0, middle + half)


def summarize(trials):
    """Return one row per fault label, and one dictionary for healthy running."""
    rows = []
    for label in sorted({t["label"] for t in trials} - {HEALTHY}):
        used = [t for t in trials if t["label"] == label and t["complete"]]
        if not used:
            continue
        delays = [t["first_alert_second"] for t in used if t["first_alert_second"]]
        low, high = wilson(len(delays), len(used))
        rows.append({"test": label, "tests": len(used), "detected": len(delays), "detection_rate": len(delays) / len(used),
                     "low_95": low, "high_95": high, "median_delay_s": statistics.median(delays) if delays else None})
    healthy = [t for t in trials if t["label"] == HEALTHY]
    hours = sum(t["judged_seconds"] for t in healthy) / 3600
    alerts = sum(t["alerts"] for t in healthy)
    return rows, {"runs": len(healthy), "hours": hours, "false_alarms": alerts,
                  "false_alarms_per_hour": alerts / hours if hours else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=ROOT / "data" / "trials")
    parser.add_argument("--mode", choices=("hardware", "simulation"), default="hardware")
    args = parser.parse_args()
    trials = [json.loads(p.read_text(encoding="utf8")) for p in sorted(args.folder.glob("*.json"))]
    trials = [t for t in trials if t["mode"] == args.mode]
    if not trials:
        sys.exit(f"No {args.mode} tests found in {args.folder}")
    rows, healthy = summarize(trials)
    if args.mode == "simulation":
        print("SIMULATED MOTOR: a rehearsal, not evidence about a real motor.\n")
    for r in rows:
        delay = "" if r["median_delay_s"] is None else f", median delay {r['median_delay_s']:.0f} s"
        print(f"{r['test']}: {r['detected']} of {r['tests']} detected "
              f"(95% interval {r['low_95']:.0%} to {r['high_95']:.0%}){delay}")
    if healthy["hours"]:
        print(f"{HEALTHY}: {healthy['false_alarms']} false alarm(s) in {healthy['hours']:.2f} hours of {healthy['runs']} run(s)")
        if not healthy["false_alarms"]:
            print(f"  With none seen, the true rate could still be up to about {3 / healthy['hours']:.2g} an hour.")
    output = ROOT / "results" / f"prototype_tests_{args.mode}.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, ["test", "tests", "detected", "detection_rate", "low_95", "high_95", "median_delay_s",
                                       "hours", "false_alarms", "false_alarms_per_hour"])
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"test": HEALTHY, "tests": healthy.pop("runs"), **healthy})
    print("Saved", output)


if __name__ == "__main__":
    main()
