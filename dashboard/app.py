"""Start the dashboard:  python dashboard/app.py   then open http://127.0.0.1:5000

On the Raspberry Pi with sensors:  python dashboard/app.py --mode hardware --host 0.0.0.0

Use --host 0.0.0.0 on the Raspberry Pi to open it from another device on the same network.
There is no login, so do that only on a network you trust.
"""
from pathlib import Path
import argparse
import csv
import io
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, Response, jsonify, render_template, request
from waitress import serve

from dashboard.monitor import Monitor, has_sensor_bus


def create_app(monitor):
    app = Flask(__name__)

    @app.get("/")
    def page():
        return render_template("index.html")

    @app.get("/api/setup")
    def setup():
        models = {name: {k: v for k, v in card.items() if k not in ("features", "activations", "limits")}
                  for name, card in monitor.cards.items()}
        return jsonify(options=monitor.options(), models=models, limits=monitor.config)

    @app.get("/api/state")
    def state():
        return jsonify(monitor.snapshot())

    @app.get("/api/trend")
    def trend():
        return jsonify(monitor.trend())

    @app.post("/api/source")
    def source():
        monitor.configure(request.get_json())
        return jsonify(monitor.snapshot())

    @app.post("/api/calibrate")
    def calibrate():
        body = request.get_json()
        if not isinstance(body, dict):
            raise ValueError("Send a JSON object.")
        monitor.start_calibration(body.get("seconds"), body.get("confirmed"))
        return jsonify(monitor.snapshot())

    @app.post("/api/silence")
    def silence():
        request.get_json()
        if monitor.alerts:
            monitor.alerts.silence()
        return jsonify(monitor.snapshot())

    @app.get("/api/export.csv")
    def export():
        text = io.StringIO()
        csv.writer(text).writerows(monitor.csv_rows())
        return Response(text.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=machine_history.csv"})

    @app.errorhandler(ValueError)
    def refused(error):
        return jsonify(error=str(error)), 400

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--mode", choices=("replay", "simulation", "hardware"), default="replay")
    args = parser.parse_args()
    alerts = None
    if has_sensor_bus():
        from hardware.alerts import AlertPanel
        alerts = AlertPanel()
        for problem in alerts.problems:
            print(problem)
    monitor = Monitor(alerts=alerts)
    if args.mode != "replay":
        monitor.configure({"mode": args.mode})
    stop = threading.Event()
    worker = threading.Thread(target=monitor.run, args=(stop,), daemon=True)
    worker.start()
    print(f"Open http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}")
    try:
        serve(create_app(monitor), host=args.host, port=args.port, threads=4)
    finally:
        stop.set()
        worker.join()
        monitor.close_device()
