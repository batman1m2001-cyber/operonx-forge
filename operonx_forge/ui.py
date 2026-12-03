"""`forge ui`: a local web page over the same library the CLI uses (D8). Python stdlib only.

It watches runs, pods, the registry and endpoints, and can do what stops spending: cancel a run, run the
reconciler, take an endpoint down. Starting things that cost money (`forge run`, `resume`, `serve up`)
stays in the CLI, which shows the worst case first. `warm` is the one exception: the page states its cost
and asks before sending it.

Only 127.0.0.1 is served. Actions need the `X-Forge-UI` header (a page on another site can't send it
without a CORS preflight, which this server never approves) and a Host of 127.0.0.1/localhost (DNS
rebinding).
"""
from __future__ import annotations

import json
import re
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .core import Forge
from .serving import DEFAULT_IDLE_S
from .spec import SpecError

PAGE = Path(__file__).with_name("ui.html")
SYNC_EVERY_S = 60  # the reconciler runs at most this often from the page (it is cost-safety layer 4)
LOG_CHUNK = 256 * 1024


class Api:
    """The page's JSON API: thin wrappers over Forge, returning plain data."""

    def __init__(self, forge: Forge):
        self.forge = forge
        self._sync_at = 0.0
        self._sync_lock = threading.Lock()
        self.last_sync: dict = {}

    def _maybe_sync(self) -> None:
        """Start the safety pass in the background (it takes seconds); the page shows the last finished one."""
        with self._sync_lock:
            if time.time() - self._sync_at < SYNC_EVERY_S:
                return
            self._sync_at = time.time()
        threading.Thread(target=self._sync_now, daemon=True).start()

    def _sync_now(self) -> None:
        try:
            self.last_sync = self.forge.sync() | {"at": time.time()}
        except Exception as e:  # never let the safety pass break the page; show it instead
            self.last_sync = {"error": str(e), "at": time.time()}

    # --- GET

    def summary(self) -> dict:
        self._maybe_sync()

        def balance():
            try:
                return self.forge.compute.balance().get("balanceAmount")
            except Exception:
                return None
        with ThreadPoolExecutor(2) as ex:  # two RunPod calls that do not depend on each other
            bal = ex.submit(balance) if hasattr(self.forge.compute, "balance") else None
            pods = self.forge.pods()
        return {"pods": pods, "burn_per_h": round(sum(p["pod"].get("cost_per_hr") or 0 for p in pods), 3),
                "sync": self.last_sync, "local": not self.forge.can_serve, "balance": bal.result() if bal else None}

    def runs(self, n: int = 50) -> list[dict]:
        self._maybe_sync()
        return [i.to_dict() for i in self.forge.list_runs(n)]

    def run(self, run_id: str) -> dict:
        info = self.forge.status(run_id)
        return {"info": info.to_dict(), "spec": self.forge.run_spec(run_id), "metrics": self.forge.metrics(run_id)[-2000:]}

    def log(self, run_id: str, offset: int) -> dict:
        text, end = self.forge.read_log(run_id, offset)
        if len(text) > LOG_CHUNK and offset == 0:  # a first look at a huge log: only its end
            text = "[... earlier lines cut; `forge logs` has them all]\n" + text[-LOG_CHUNK:]
        return {"text": text, "offset": end}

    def models(self) -> list[dict]:
        return self.forge.models()

    def model(self, name: str) -> dict:
        reg = self.forge.registry
        vs = reg.versions(name)
        if not vs:
            raise SpecError(f"no model or dataset {name!r}")
        with ThreadPoolExecutor(8) as ex:
            ms = list(ex.map(lambda v: reg.manifest(name, v), reversed(vs)))
        for m in ms:
            m["file_count"] = len(m.get("files") or [])
            m["files"] = (m.get("files") or [])[:200]
        return {"name": name, "aliases": reg.aliases(name), "versions": ms}

    def endpoints(self) -> dict:
        if not self.forge.can_serve:
            return {"available": False, "deployments": []}
        s = self.forge.serving
        deps = [d.to_dict() for d in s.list()]

        def health(d):
            if d["endpoint_id"] and d["status"] != "down":
                d["health"] = s.api.health(d["endpoint_id"])
                d["resources_yaml"] = s.get(d["name"]).resources_yaml()
            return d
        with ThreadPoolExecutor(8) as ex:
            deps = list(ex.map(health, deps))
        return {"available": True, "deployments": deps, "idle_default_s": DEFAULT_IDLE_S}

    # --- POST (only things that stop spending, plus warm)

    def cancel(self, run_id: str) -> dict:
        return self.forge.cancel(run_id).to_dict()

    def sync(self) -> dict:
        with self._sync_lock:
            self._sync_at = time.time()
        self.last_sync = self.forge.sync() | {"at": time.time()}
        return self.last_sync

    def down(self, name: str) -> dict:
        return self.forge.serving.down(name).to_dict()

    def warm(self, name: str) -> dict:
        return {"seconds": self.forge.serving.warm(name)}


ROUTES_GET = [
    (re.compile(r"^/api/summary$"), lambda a, m, q: a.summary()),
    (re.compile(r"^/api/runs$"), lambda a, m, q: a.runs(int(q.get("n", ["50"])[0]))),
    (re.compile(r"^/api/runs/([\w.-]+)$"), lambda a, m, q: a.run(m[1])),
    (re.compile(r"^/api/runs/([\w.-]+)/log$"), lambda a, m, q: a.log(m[1], int(q.get("offset", ["0"])[0]))),
    (re.compile(r"^/api/models$"), lambda a, m, q: a.models()),
    (re.compile(r"^/api/models/([\w.-]+)$"), lambda a, m, q: a.model(m[1])),
    (re.compile(r"^/api/endpoints$"), lambda a, m, q: a.endpoints()),
]
ROUTES_POST = [
    (re.compile(r"^/api/runs/([\w.-]+)/cancel$"), lambda a, m: a.cancel(m[1])),
    (re.compile(r"^/api/sync$"), lambda a, m: a.sync()),
    (re.compile(r"^/api/endpoints/([\w.-]+)/down$"), lambda a, m: a.down(m[1])),
    (re.compile(r"^/api/endpoints/([\w.-]+)/warm$"), lambda a, m: a.warm(m[1])),
]


def make_handler(api: Api, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "forge-ui"

        def log_message(self, fmt, *args):  # quiet: the terminal shows errors only
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data) -> None:
            self._send(code, json.dumps(data, default=str).encode(), "application/json")

        def _dispatch(self, routes, call) -> None:
            if self.headers.get("Host") not in hosts:
                return self._json(403, {"error": "wrong Host"})
            url = urlparse(self.path)
            path = unquote(url.path)
            for rx, fn in routes:
                m = rx.match(path)
                if m:
                    try:
                        return self._json(200, call(fn, m, parse_qs(url.query)))
                    except SpecError as e:
                        return self._json(400, {"error": str(e)})
                    except Exception as e:
                        traceback.print_exc()
                        return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            self._json(404, {"error": "not found"})

        def do_GET(self):
            if urlparse(self.path).path in ("/", "/index.html"):
                if self.headers.get("Host") not in hosts:
                    return self._send(403, b"wrong Host", "text/plain")
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            self._dispatch(ROUTES_GET, lambda fn, m, q: fn(api, m, q))

        def do_POST(self):
            if self.headers.get("X-Forge-UI") != "1":
                return self._json(403, {"error": "missing X-Forge-UI header"})
            self._dispatch(ROUTES_POST, lambda fn, m, q: fn(api, m))

    return Handler


def serve(forge: Forge, port: int = 8765, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Api(forge), port))
    url = f"http://127.0.0.1:{port}/"
    print(f"Forge UI on {url}  (Ctrl+C stops it; runs and pods keep going)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
