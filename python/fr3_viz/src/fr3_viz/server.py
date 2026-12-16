"""Web index of the runs, with replays in Rerun's web viewer.

    pixi run -e humble fr3-viz serve [ROOT ...] [--port 8000] [--viewer-port 9090]

Two local HTTP servers: this one (index page, ``/rrd/<id>.rrd`` converted on first request and
cached), and Rerun's web viewer (same version as the SDK, so recordings always open). A run's
link opens ``http://<host>:<viewer-port>/?url=http://<host>:<port>/rrd/<id>.rrd``. Links use the
host the page was requested from, so it also works from another machine on the network
(``--host 0.0.0.0``); nothing is sent anywhere else.
"""

from __future__ import annotations

import base64
import socket
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .index import cache_dir, cache_key, render_index, summaries


def run_id(path: str) -> str:
    return base64.urlsafe_b64encode(str(path).encode()).decode().rstrip("=")


def run_path(ident: str) -> Path:
    return Path(base64.urlsafe_b64decode(ident + "=" * (-len(ident) % 4)).decode())


class RunServer:
    def __init__(self, roots, viewer_port: int = 9090, sim=None):
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        self.viewer_port = viewer_port
        self.sim = sim  # None: per-task default, False: none, path: this one
        self._rows: list[dict] = []
        self._lock = threading.Lock()
        self._convert_locks: dict[Path, threading.Lock] = {}

    def rows(self, refresh: bool = False) -> list[dict]:
        with self._lock:
            if refresh or not self._rows:
                self._rows = summaries(self.roots, refresh=False)
            return self._rows

    def known(self, path: Path) -> bool:
        return any(str(path) == r["path"] for r in self.rows())

    def rrd(self, run_dir: Path) -> Path:
        """The run's replay, converted if missing or out of date."""
        from .replay import convert

        lock = self._convert_locks.setdefault(run_dir, threading.Lock())
        with lock:
            sim = self.sim
            if sim is None:  # the task's default, found when the run was summarized
                row = next((r for r in self.rows() if r["path"] == str(run_dir)), {})
                sim = Path(row["default_sim"]) if row.get("default_sim") else None
            key = cache_key(run_dir, sim or None)
            d = cache_dir(run_dir)
            out, keyfile = d / "replay.rrd", d / "replay.key"
            if out.is_file() and keyfile.is_file() and keyfile.read_text() == key:
                return out
            convert(run_dir, out, sim=sim if sim else False)
            keyfile.write_text(key)
            return out


def make_handler(server: RunServer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter: only errors
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _host(self) -> str:
            return (self.headers.get("Host") or "localhost").rsplit(":", 1)[0]

        def _send(self, status, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server API
            url = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(url.query)
            host, port = self._host(), self.server.server_address[1]
            if url.path in ("/", "/index.html"):
                rows = server.rows(refresh="refresh" in query)

                def rrd_url(row):
                    return f"http://{host}:{port}/rrd/{run_id(row['path'])}.rrd"

                def viewer_url(row):
                    return f"http://{host}:{server.viewer_port}/?url={urllib.parse.quote(rrd_url(row), safe='')}"

                page = render_index(rows, server.roots, viewer_url, rrd_url).encode()
                return self._send(HTTPStatus.OK, page, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
            if url.path.startswith("/rrd/") and url.path.endswith(".rrd"):
                ident = url.path[len("/rrd/") : -len(".rrd")]
                try:
                    run_dir = run_path(ident)
                except Exception:  # noqa: BLE001
                    return self._send(HTTPStatus.BAD_REQUEST, b"bad run id", "text/plain")
                if not server.known(run_dir):
                    return self._send(HTTPStatus.NOT_FOUND, b"unknown run", "text/plain")
                try:
                    path = server.rrd(run_dir)
                except Exception as e:  # noqa: BLE001 - report the conversion error to the browser
                    return self._send(HTTPStatus.INTERNAL_SERVER_ERROR, f"conversion failed: {e}".encode(), "text/plain")
                return self._send(
                    HTTPStatus.OK, path.read_bytes(), "application/octet-stream", {"Content-Disposition": f'attachment; filename="{run_dir.name}.rrd"', "Cache-Control": "no-store"}
                )
            return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_OPTIONS(self):  # noqa: N802 - CORS preflight from the viewer
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.end_headers()

    return Handler


def port_free(port: int, host: str = "") -> bool:
    """Whether `port` can be listened on (`host` "": all interfaces, as Rerun's web viewer does)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def next_free_port(port: int, host: str = "", avoid: tuple[int, ...] = (), tries: int = 100) -> int | None:
    for p in range(port + 1, port + 1 + tries):
        if p not in avoid and port_free(p, host):
            return p
    return None


def serve(roots, host: str = "localhost", port: int = 8000, viewer_port: int = 9090, sim=None, open_browser: bool = False) -> None:
    import rerun as rr

    server = RunServer(roots, viewer_port=viewer_port, sim=sim)
    print(f"[fr3_viz] scanning {', '.join(map(str, server.roots))} ...", flush=True)
    rows = server.rows()
    print(f"[fr3_viz] {len(rows)} runs", flush=True)
    rr.serve_web_viewer(web_port=viewer_port, open_browser=False)
    httpd = ThreadingHTTPServer((host, port), make_handler(server))
    shown = "localhost" if host in ("0.0.0.0", "") else host
    print(f"[fr3_viz] index: http://{shown}:{port}/   (Rerun web viewer on port {viewer_port}; Ctrl-C to stop)", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(f"http://{shown}:{port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
