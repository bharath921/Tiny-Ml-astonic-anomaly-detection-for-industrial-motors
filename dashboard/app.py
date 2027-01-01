"""Start the dashboard:  python dashboard/app.py   then open http://127.0.0.1:5000

On the Raspberry Pi with sensors:  python dashboard/app.py --mode hardware --host 0.0.0.0

Use --host 0.0.0.0 on the Raspberry Pi to open it from another device on the same network.
Set a password first:  python dashboard/app.py --set-password
"""
from pathlib import Path
import argparse
from datetime import timedelta
import csv
import getpass
import io
import signal
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, Response, jsonify, redirect, render_template, request, session
from waitress import serve

from dashboard.access import Access
from dashboard.monitor import Monitor, has_sensor_bus


def json_object():
    body = request.get_json()
    if not isinstance(body, dict):
        raise ValueError("Send a JSON object.")
    return body


def create_app(monitor, access=None):
    app = Flask(__name__)
    access = access or Access(monitor.data_folder)
    if access.enabled:
        app.secret_key = access.data["secret"]
        app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict",
                          PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
                          # Otherwise a refresh that overlaps with signing out signs the person in again.
                          SESSION_REFRESH_EACH_REQUEST=False)

    @app.before_request
    def require_login():
        if not access.enabled or session.get("signed_in") or request.endpoint in ("login", "static"):
            return None
        return (jsonify(error="Sign in first."), 401) if request.path.startswith("/api/") else redirect("/login")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if not access.enabled or session.get("signed_in"):
            return redirect("/")
        if request.method == "GET":
            return render_template("login.html")
        if access.check(request.remote_addr, request.form.get("password", "")):
            session.permanent = True
            session["signed_in"] = True
            return redirect("/")
        wait = access.wait(request.remote_addr)
        message = f"Too many wrong passwords. Try again in {wait} seconds." if wait else "That password is not correct."
        return render_template("login.html", message=message), 429 if wait else 401

    @app.post("/api/logout")
    def logout():
        json_object()
        session.clear()
        return jsonify(signed_out=True)

    @app.get("/")
    def page():
        return render_template("index.html")

    @app.get("/api/setup")
    def setup():
        models = {name: {k: v for k, v in card.items() if k not in ("features", "activations", "limits")}
                  for name, card in monitor.cards.items()}
        return jsonify(options=monitor.options(), models=models, limits=monitor.config, login=access.enabled)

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
        body = json_object()
        monitor.start_calibration(body.get("seconds"), body.get("confirmed"))
        return jsonify(monitor.snapshot())

    @app.post("/api/trial")
    def trial():
        body = json_object()
        monitor.stop_trial() if body.get("stop") is True else monitor.start_trial(body.get("label"), body.get("seconds"))
        return jsonify(monitor.snapshot())

    @app.get("/api/past")
    def past():
        hours = request.args.get("hours", type=int)
        if hours not in (24, 168):
            raise ValueError("Choose 24 or 168 hours.")
        return jsonify(monitor.past_trend(hours))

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
    parser.add_argument("--set-password", action="store_true", help="choose the dashboard password, then exit")
    args = parser.parse_args()
    monitor = Monitor()
    access = Access(monitor.data_folder)
    if args.set_password:
        password = getpass.getpass("New dashboard password: ")
        if password != getpass.getpass("Type it again: "):
            sys.exit("The passwords do not match. Nothing was changed.")
        try:
            access.set_password(password)
        except ValueError as error:
            sys.exit(str(error))
        print("Password saved. Restart the dashboard to use it.")
        sys.exit(0)
    if args.host not in ("127.0.0.1", "localhost", "::1") and not access.enabled:
        print("Other devices could open this dashboard. Set a password first: python dashboard/app.py --set-password")
        sys.exit(2)
    if has_sensor_bus():
        from hardware.alerts import AlertPanel
        monitor.alerts = AlertPanel()
        for problem in monitor.alerts.problems:
            print(problem)
    if args.mode != "replay":
        monitor.configure({"mode": args.mode})
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))    # lets systemd stop it cleanly
    stop = threading.Event()
    worker = threading.Thread(target=monitor.run, args=(stop,), daemon=True)
    worker.start()
    print(f"Open http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}")
    try:
        serve(create_app(monitor, access), host=args.host, port=args.port, threads=4)
    finally:
        stop.set()
        worker.join()
        monitor.close_device()
