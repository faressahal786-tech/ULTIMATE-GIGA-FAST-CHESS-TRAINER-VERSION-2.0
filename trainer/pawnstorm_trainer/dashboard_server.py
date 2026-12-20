"""Pawnstorm training dashboard server.

Pure Python standard library. Serves the static dashboard in
``trainer/dashboard`` plus a small JSON API backed by a run directory:

    python -m pawnstorm_trainer.dashboard_server --run-dir runs/run1
    python -m pawnstorm_trainer.dashboard_server --run-dir runs/run1 --port 8000
    python -m pawnstorm_trainer.dashboard_server --run-dir runs/run1 --demo

Endpoints
---------
GET  /api/state              merged state.json + latest metrics line
GET  /api/metrics?limit=N     last N parsed metric objects
GET  /api/control            current control.json (read-only convenience)
POST /api/control            {"action": "pause"|"resume"|"save"|"stop"}

``--demo`` is read-only: control requests are acknowledged but never
persisted, and when the run directory holds no usable data the API serves
synthetic in-memory metrics marked ``"demo": true``. Demo data is never
written to ``metrics.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

try:  # normal use: python -m pawnstorm_trainer.dashboard_server
    from . import metrics
except ImportError:  # direct execution: python dashboard_server.py
    import metrics  # type: ignore[no-redef]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_METRICS_LIMIT = 300
MAX_METRICS_LIMIT = 5000
MAX_BODY_BYTES = 64 * 1024

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    # inline styles are needed for the JS-driven meters; scripts stay strict
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
}


def content_type_for(path: Path) -> str:
    return CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")


# --------------------------------------------------------------------------
# Synthetic demo data
# --------------------------------------------------------------------------

class DemoFeed:
    """Synthetic metrics that evolve with wall-clock time.

    Purely in-memory - nothing here ever touches the run directory.
    """

    def __init__(self, interval: float = 2.0, max_points: int = 600) -> None:
        self.interval = interval
        self.max_points = max_points
        # Pretend the run started a while ago so the dashboard has history.
        self.started = time.time() - 1800.0

    def _generate(self, count: int) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        games_total = 1500.0
        positions_total = 900_000.0
        best_elo = 0.0
        for i in range(count):
            games_per_sec = max(
                0.4, 6.0 + 1.8 * math.sin(i / 9.0) + 0.5 * math.sin(i / 2.7)
            )
            positions_per_sec = games_per_sec * (640.0 + 40.0 * math.sin(i / 11.0))
            samples_per_sec = positions_per_sec * 3.1
            games_total += games_per_sec * self.interval
            positions_total += positions_per_sec * self.interval
            iteration = 1 + i // 40
            gen = iteration
            loss = 0.20 + 0.75 * math.exp(-i / 110.0) + 0.015 * math.sin(i / 4.0)
            win_rate = min(
                0.92,
                max(0.08, 0.5 + 0.16 * math.tanh(i / 260.0) + 0.01 * math.sin(i / 7.0)),
            )
            elo = 25.0 + 150.0 * (1.0 - math.exp(-i / 150.0)) + 6.0 * math.sin(i / 12.0)
            best_elo = max(best_elo, elo)
            cpu = 62.0 + 18.0 * math.sin(i / 8.0) + 4.0 * math.sin(i / 1.7)
            ram_mb = (
                1800.0 + 500.0 * (1.0 - math.exp(-i / 200.0)) + 40.0 * math.sin(i / 15.0)
            )
            points.append(
                {
                    "ts": round(self.started + i * self.interval, 3),
                    "iteration": iteration,
                    "gen": gen,
                    "model": f"gen{gen:03d}",
                    "games_total": int(games_total),
                    "games_per_sec": round(games_per_sec, 2),
                    "positions_total": int(positions_total),
                    "positions_per_sec": round(positions_per_sec, 1),
                    "samples_per_sec": round(samples_per_sec, 1),
                    "loss": round(loss, 4),
                    "value_loss": round(loss * 0.62, 4),
                    "policy_loss": round(loss * 1.9 + 0.05 * math.sin(i / 6.0), 4),
                    "win_rate": round(win_rate, 4),
                    "elo": round(elo, 1),
                    "best_elo": round(best_elo, 1),
                    "gpu_util": 0.0,
                    "cpu_util": round(min(99.0, max(1.0, cpu)), 1),
                    "ram_mb": int(round(ram_mb)),
                    "vram_mb": 0,
                    "eval_games": 200,
                    "eval_score": round(win_rate, 4),
                    "demo": True,
                }
            )
        return points

    def points(self) -> list[dict[str, Any]]:
        count = int((time.time() - self.started) / self.interval) + 1
        generated = self._generate(count)
        return generated[max(0, count - self.max_points):]

    def state(self, latest: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "running",
            "iteration": latest["iteration"],
            "gen": latest["gen"],
            "best_gen": max(1, latest["gen"] - 1),
            "best_elo": latest["best_elo"],
            "started_at": round(self.started, 3),
            "updated_at": time.time(),
            "device": "cpu",
            "selfplay_workers": 10,
            "hash_mb": 64,
            "demo": True,
        }


# --------------------------------------------------------------------------
# Per-server configuration
# --------------------------------------------------------------------------

class AppConfig:
    """Everything the request handler needs to serve one dashboard."""

    def __init__(
        self, run_dir: Path, dashboard_dir: Path, demo: bool = False
    ) -> None:
        self.run_dir = Path(run_dir)
        self.dashboard_dir = Path(dashboard_dir)
        self.demo = demo
        self.demo_feed = DemoFeed()

    # -- data --------------------------------------------------------
    def using_demo_data(self) -> bool:
        """True when demo mode is on and the run dir has nothing readable."""
        if not self.demo:
            return False
        return not (
            metrics.read_metrics_tail(self.run_dir, 1)
            or metrics.read_state(self.run_dir)
        )

    def metrics_tail(self, limit: int) -> list[dict[str, Any]]:
        if self.using_demo_data():
            points = self.demo_feed.points()
            return points[-limit:] if limit > 0 else points
        return metrics.read_metrics_tail(self.run_dir, limit)

    def merged_state(self) -> dict[str, Any]:
        if self.using_demo_data():
            points = self.demo_feed.points()
            latest = points[-1]
            state = self.demo_feed.state(latest)
            return {**latest, **state, "demo": True}
        latest = metrics.latest_metric(self.run_dir)
        state = metrics.read_state(self.run_dir)
        return {**latest, **state}


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------

class DashboardRequestHandler(BaseHTTPRequestHandler):
    server_version = "PawnstormDashboard/1.0"
    protocol_version = "HTTP/1.1"
    config: AppConfig  # set by make_handler()

    # -- plumbing ----------------------------------------------------
    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except OSError:  # client went away
                pass

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_text(self, status: int, text: str) -> None:
        self._send_bytes(
            status,
            (text.rstrip("\n") + "\n").encode("utf-8"),
            "text/plain; charset=utf-8",
        )

    # -- routes ------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        query = parse_qs(parsed.query)

        if route == "/api/state":
            self._send_json(200, self.config.merged_state())
            return
        if route == "/api/metrics":
            limit = parse_limit(query)
            self._send_json(200, self.config.metrics_tail(limit))
            return
        if route == "/api/control":
            self._send_json(200, metrics.read_control(self.config.run_dir))
            return
        if route.startswith("/api/"):
            self._send_json(404, {"error": f"unknown endpoint {route}"})
            return
        self._serve_static(route)

    do_HEAD = do_GET

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        if route != "/api/control":
            if route.startswith("/api/"):
                self._send_json(404, {"error": f"unknown endpoint {route}"})
            else:
                self._send_text(405, "method not allowed")
            return

        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        action = payload.get("action")
        if not isinstance(action, str) or action not in metrics.CONTROL_ACTIONS:
            self._send_json(
                400,
                {
                    "error": "action must be one of: "
                    + ", ".join(metrics.CONTROL_ACTIONS)
                },
            )
            return

        control = metrics.make_control(action)
        if self.config.demo:
            # Demo mode is read-only: never touch a real run directory.
            self._send_json(200, {**control, "demo": True, "persisted": False})
            return
        self._send_json(200, metrics.write_control(self.config.run_dir, control))

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length or 0)
        except ValueError:
            length = 0
        if length <= 0:
            raise ValueError("request body must be JSON")
        if length > MAX_BODY_BYTES:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ValueError("invalid JSON body") from None
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    # -- static files ------------------------------------------------
    def _serve_static(self, route: str) -> None:
        rel = route.lstrip("/")
        if not rel or rel.endswith("/"):
            rel += "index.html"
        base = self.config.dashboard_dir.resolve()
        try:
            target = (base / rel).resolve()
            target.relative_to(base)  # reject directory traversal
        except (OSError, ValueError):
            self._send_text(404, "not found")
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            self._send_text(404, "not found")
            return
        try:
            body = target.read_bytes()
        except OSError:
            self._send_text(500, "could not read dashboard file")
            return
        self._send_bytes(200, body, content_type_for(target))


def parse_limit(query: dict[str, list[str]]) -> int:
    raw = (query.get("limit") or [""])[0]
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_METRICS_LIMIT
    return max(1, min(value, MAX_METRICS_LIMIT))


def make_handler(config: AppConfig) -> type[DashboardRequestHandler]:
    class BoundDashboardHandler(DashboardRequestHandler):
        pass

    BoundDashboardHandler.config = config
    return BoundDashboardHandler


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("port must be an integer") from None
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 0 and 65535")
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pawnstorm_trainer.dashboard_server",
        description="Serve the Pawnstorm training dashboard and its JSON API.",
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="run directory containing metrics.jsonl / state.json / control.json",
    )
    parser.add_argument(
        "--port", type=_port, default=DEFAULT_PORT, help=f"HTTP port (default {DEFAULT_PORT})"
    )
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"bind address (default {DEFAULT_HOST})"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="serve synthetic data when the run dir is empty; never writes",
    )
    parser.add_argument(
        "--dashboard-dir",
        default=None,
        help="static dashboard directory (default: trainer/dashboard)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir).expanduser().resolve()
    dashboard_dir = (
        Path(args.dashboard_dir).expanduser().resolve()
        if args.dashboard_dir
        else DASHBOARD_DIR
    )
    config = AppConfig(run_dir=run_dir, dashboard_dir=dashboard_dir, demo=args.demo)

    try:
        server = DashboardServer((args.host, args.port), make_handler(config))
    except OSError as exc:
        print(f"error: cannot bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1

    host, port = server.server_address[:2]
    mode = " [demo]" if args.demo else ""
    print(
        f"Pawnstorm dashboard{mode} on http://{host}:{port}/  (run dir: {run_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
