"""Build a one-file browser preview of the dashboard:  python dashboard/build_preview.py OUTPUT.html

The preview holds scores already computed by the trained models for the first 60 seconds of
each recording. preview.js repeats only the decision rules, and tests/test_dashboard.py
checks that it gives the same states as the Python version.
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dashboard.app import create_app
from dashboard.monitor import Monitor
from hardware.virtual_motor import FAULTS

INTRO = ("Browser preview. The scores were computed beforehand by your trained models. "
         "The installed app computes them live, and adds calibration, live sensors and CSV export.")


def pack(reading):
    """Shorten one reading: a state name, [value, state name] or [value, score, reasons]."""
    if isinstance(reading, str):
        return reading
    value = None if reading[0] is None else round(reading[0], 3)
    if len(reading) == 2:
        return [value, reading[1]]
    return [value, float(f"{reading[1]:.4g}"),
            [[r["feature"], round(r["share"], 2)] for r in reading[2]] if reading[1] > 1 else []]


def preview_data():
    monitor = Monitor(seed=0)
    setup = create_app(monitor).test_client().get("/api/setup").get_json()
    streams, signals, healthy = {}, {}, {}
    for key in monitor.replay:
        name = key.split("|")[0]
        if name == "voltage":
            monitor.source = {"mode": "replay", "load": "2", "condition": "Normal", "voltage": key.split("|")[1]}
        else:
            _, load, condition = key.split("|")
            monitor.source = {"mode": "replay", "load": load, "condition": condition, "voltage": "normal"}
        rows, shapes = [], []
        for monitor.second in range(min(60, len(monitor.replay[key]))):
            rows.append(pack(monitor._read_replay()[name]))
            if name in ("sound", "vibration"):
                signal = monitor._signals()[name]
                shapes.append(signal["now"])
                healthy.setdefault("replay", {})[name] = signal["healthy"]
        streams[key] = rows
        if shapes:
            signals[key] = shapes
    setup["options"]["live_available"] = False
    engines = {"replay": monitor.engines()}
    monitor.configure({"mode": "simulation"})
    engines["simulation"] = monitor.engines()
    simulated = {}
    for fault in FAULTS:
        monitor.device.fault, monitor.settling = fault, 0
        simulated[fault], signals[fault] = [], []
        for _ in range(60):
            simulated[fault].append({name: pack(r) for name, r in monitor._read_device().items()})
            shown = monitor._signals()
            signals[fault].append({name: s["now"] for name, s in shown.items()})
            healthy.setdefault("simulation", {}).update({name: s["healthy"] for name, s in shown.items()})
    return {"setup": setup, "streams": streams, "simulated": simulated, "engines": engines,
            "signals": signals, "healthy": healthy}


def main(output):
    data = json.dumps(preview_data(), separators=(",", ":"), default=float).replace("<", "\\u003c")
    page = (HERE / "templates/index.html").read_text(encoding="utf8")
    read = lambda name: (HERE / "static" / name).read_text(encoding="utf8")
    description = ("A machine monitoring dashboard with one large status, five sensor trend strips and an event "
                   "history. Choose a recorded motor fault or a simulated one and watch which sensors react.")
    page = page.replace('<label id="rangeLabel">', '<label id="rangeLabel" hidden>')
    replacements = {
        "</title>": f'</title>\n<meta name="claude:search" content="{description}">',
        '<link rel="stylesheet" href="/static/style.css">': f"<style>{read('style.css')}</style>",
        "</header>": f'</header>\n<p id="previewNote" style="padding:0 max(16px,calc((100% - 1240px)/2)) 14px">{INTRO}</p>',
        '<a id="export" href="/api/export.csv">Export CSV</a>': "",
        '<script src="/static/app.js"></script>':
            f"<script>const PREVIEW={data};</script>\n<script>{read('preview.js')}</script>\n<script>{read('app.js')}</script>"}
    for old, new in replacements.items():
        assert page.count(old) == 1, old
        page = page.replace(old, new)
    Path(output).write_text(page, encoding="utf8")
    print(f"Wrote {output} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main(sys.argv[1])
