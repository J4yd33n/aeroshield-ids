#!/usr/bin/env python3
"""
api.py - AeroShield Flask API + live engine.

    python api.py            # dashboard at http://127.0.0.1:5000

Only dashboard.html, compliance.html and the alarm sound are served.
(The old version served the whole project folder, including api.py and alert logs.)
"""
from __future__ import annotations

import html
import json
import logging
import os
import time
from typing import Any, Dict, Optional

from flask import (Flask, Response, abort, jsonify, request, send_from_directory,
                   stream_with_context)

from adsb_sim import ATTACK_TYPES
from ids_engine import Engine
from store import AlertStore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOUNDS = {"alert.wav", "cyber-alarms.mp3"}


def create_app(config: Optional[Dict[str, Any]] = None) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.setdefault("DB_FILE", os.path.join(BASE_DIR, "aeroshield.db"))
    app.config.setdefault("START_ENGINE", True)
    app.config.setdefault("AUTO_ATTACKS", os.environ.get("AEROSHIELD_AUTO_ATTACKS", "1") != "0")
    app.config.setdefault("SEED", None)
    if config:
        app.config.update(config)

    store = AlertStore(app.config["DB_FILE"])
    engine = Engine(store, auto_attacks=app.config["AUTO_ATTACKS"], seed=app.config["SEED"])
    app.extensions["engine"] = engine
    app.extensions["store"] = store
    if app.config["START_ENGINE"]:
        engine.start()

    register_routes(app, engine, store)
    register_error_handlers(app)

    @app.after_request
    def no_cache(resp):
        # the dashboard was once shown stale from cache; never cache pages or API data
        resp.headers["Cache-Control"] = "no-store"
        return resp

    return app


def register_routes(app: Flask, engine: Engine, store: AlertStore) -> None:

    @app.get("/")
    def dashboard():
        return send_from_directory(BASE_DIR, "dashboard.html")

    @app.get("/compliance.html")
    def compliance():
        if not os.path.exists(os.path.join(BASE_DIR, "compliance.html")):
            abort(404)
        return send_from_directory(BASE_DIR, "compliance.html")

    @app.get("/sounds/<name>")
    def sounds(name: str):
        if name not in SOUNDS or not os.path.exists(os.path.join(BASE_DIR, name)):
            abort(404)
        return send_from_directory(BASE_DIR, name)

    @app.get("/alerts")
    def alerts():
        """Last N alerts, oldest first. ?limit=N (default 100, max 1000)."""
        try:
            limit = max(1, min(int(request.args.get("limit", 100)), 1000))
        except ValueError:
            limit = 100
        return jsonify(store.recent(limit))

    @app.get("/alerts/stream")
    def alerts_stream():
        """Server-Sent Events: the latest alerts whenever a new one arrives."""
        def gen():
            last = -1
            while True:
                cur = store.max_id()
                if cur != last:
                    last = cur
                    yield f"data: {json.dumps(store.recent(100))}\n\n"
                time.sleep(1.0)
        return Response(stream_with_context(gen()), mimetype="text/event-stream")

    @app.get("/security/incidents")
    def security_incidents():
        """Consolidated security incidents, oldest first."""
        try:
            limit = max(1, min(int(request.args.get("limit", 100)), 1000))
        except ValueError:
            limit = 100
        return jsonify(store.recent_incidents(limit))

    @app.get("/security/incidents/<int:incident_id>/evidence")
    def security_incident_evidence(incident_id: int):
        """Original detections associated with a security incident."""
        return jsonify(store.incident_evidence(incident_id))

    @app.get("/security/incidents/stream")
    def security_incidents_stream():
        """Send incident updates whenever an incident changes."""
        def gen():
            last = -1
            while True:
                cur = store.change_version()
                if cur != last:
                    last = cur
                    payload = {
                        "version": cur,
                        "incidents": store.recent_incidents(100)
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                time.sleep(1.0)

        return Response(
            stream_with_context(gen()),
            mimetype="text/event-stream"
        )

    @app.get("/aircraft")
    def aircraft():
        """Live tracks as the receiver sees them (including any ghosts or spoofed positions)."""
        return jsonify(engine.aircraft())

    @app.get("/metrics")
    def metrics():
        return jsonify(engine.metrics())

    @app.get("/incidents")
    def incidents():
        return jsonify(engine.incidents())

    @app.post("/attack")
    def attack():
        """Inject a labelled attack scenario into the simulated traffic.
        Body: {"type": "GHOST_AIRCRAFT", "icao": "optional victim ICAO"}"""
        if not request.is_json:
            abort(400, description="Request must be JSON")
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            abort(400, description="Invalid JSON payload")
        atype = str(body.get("type", "")).strip().upper()
        if atype not in ATTACK_TYPES:
            abort(400, description=f"'type' must be one of {', '.join(ATTACK_TYPES)}")
        icao = body.get("icao")
        if icao is not None and not isinstance(icao, str):
            abort(400, description="'icao' must be a string")
        res = engine.inject(atype, icao.strip() or None if isinstance(icao, str) else None)
        if res is None:
            abort(400, description="Could not start that scenario right now (no eligible aircraft)")
        return jsonify({"status": "injected", **res})

    @app.post("/reset")
    def reset():
        engine.reset()
        return jsonify({"status": "cleared"})

    @app.get("/health")
    def health():
        return jsonify(engine.health())

    @app.get("/report")
    def report():
        """Printable incident report (use the browser's Print > Save as PDF)."""
        m = engine.metrics()
        rows = engine.incidents()
        recent = store.recent(60)[::-1]
        e = html.escape

        def pct(v):
            return "n/a" if v is None else f"{v * 100:.0f}%"

        att = "".join(
            f"<tr><td>{e(r['id'])}</td><td>{e(r['type'])}</td><td>{e(r['icao'])}</td>"
            f"<td>{'yes' if r['detected'] else 'NO'}</td>"
            f"<td>{'' if r['delay_s'] is None else str(r['delay_s']) + ' s'}</td>"
            f"<td>{'yes' if r['classified'] else 'no'}</td></tr>" for r in rows)
        al = "".join(
            f"<tr><td>{e(a['timestamp'])}</td><td>{e(str(a['icao']))}</td><td>{e(a['attack'])}</td>"
            f"<td>{e(a['severity'])}</td><td>{a['ml_score']:.2f}</td><td>{e(a.get('reason') or '')}</td></tr>"
            for a in recent)
        page = f"""<!doctype html><meta charset="utf-8"><title>AeroShield incident report</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;margin:32px;color:#111}}h1{{margin:0}}
table{{border-collapse:collapse;width:100%;margin:8px 0 24px}}td,th{{border:1px solid #bbb;padding:4px 8px;text-align:left;font-size:12px}}
th{{background:#eee}}.k{{display:inline-block;margin:0 24px 8px 0}}.k b{{display:block;font-size:22px}}
button{{padding:6px 14px;margin-bottom:16px}}@media print{{button{{display:none}}}}</style>
<button onclick="print()">Print / Save as PDF</button>
<h1>AeroShield ADS-B IDS: incident report</h1>
<p>Site DNMM Lagos &middot; generated {e(time.strftime('%Y-%m-%d %H:%M:%S'))} &middot; simulated traffic</p>
<div><span class="k"><b>{m['detected']}/{m['attacks']}</b>attacks detected ({pct(m['recall'])})</span>
<span class="k"><b>{pct(m['precision'])}</b>alert precision</span>
<span class="k"><b>{m['median_delay_s'] if m['median_delay_s'] is not None else 'n/a'} s</b>median delay</span>
<span class="k"><b>{pct(m['classification_acc'])}</b>correctly classified</span></div>
<p>Scored against simulator ground truth for this session. Results on synthetic traffic only.</p>
<h2>Injected attacks</h2><table><tr><th>ID</th><th>Type</th><th>ICAO</th><th>Detected</th><th>Delay</th><th>Type correct</th></tr>{att}</table>
<h2>Latest alerts</h2><table><tr><th>Time</th><th>ICAO</th><th>Attack</th><th>Severity</th><th>Score</th><th>Why</th></tr>{al}</table>"""
        return Response(page, mimetype="text/html")


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(400)
    def h400(err):
        return jsonify({"error": "bad_request", "message": getattr(err, "description", "Bad request")}), 400

    @app.errorhandler(404)
    def h404(err):
        return jsonify({"error": "not_found", "message": "Resource not found"}), 404

    @app.errorhandler(500)
    def h500(err):
        return jsonify({"error": "internal_error", "message": "Internal server error"}), 500


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app = create_app()
    print(f"\n  AeroShield running at http://{host}:{port}\n")
    app.run(host=host, port=port, debug=False, threaded=True)
