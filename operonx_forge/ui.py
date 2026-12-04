"""`forge ui`: a web page over the same library the CLI uses (D8). Python stdlib only, no build step (PD5).

It holds projects cloned from git (docs/PLATFORM_PLAN.md U1), watches runs, pods, the registry and
endpoints, and can do what stops spending: cancel a run, run the reconciler, take an endpoint down. `warm`
states its cost and asks first. Starting a run (U2) goes through launcher.py: worst case confirmed, hard
ceilings, a daily cap, `forge check` first, every start written to the store (PD3).
The page itself is static/: index.html, one CSS file and ES modules.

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
from .launcher import Launcher, daily_cap
from .sessions import Sessions
from .projects import Projects
from .serving import DEFAULT_IDLE_S
from .spec import SpecError

STATIC = Path(__file__).with_name("static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp"}
KEYS = ("RUNPOD_API_KEY", "R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET", "HF_TOKEN",
        "HF_TOKEN_READ", "RUNPOD_SERVE_KEY", "GITHUB_TOKEN")
SYNC_EVERY_S = 60  # the reconciler runs at most this often from the page (it is cost-safety layer 4)
LOG_CHUNK = 256 * 1024


class Cache:
    """Stale-while-revalidate for the page's list reads, which take ~1 s against a far R2.

    A read younger than `fresh_s` is served as is. An older one (up to its `stale_s`) is served at once and
    refreshed in the background, so the page never waits on R2 for a list it has seen. While the page is in
    use (a read in the last `idle_s`), a warmer keeps every list it has asked for fresh, so switching tabs is
    instant too; after that nothing is read, so an idle dashboard costs no R2 operations. Older than
    `stale_s`, the read is made in the request. Any action (cancel, sync, down, warm) clears it all.
    """

    def __init__(self, fresh_s: float = 5, stale_s: float = 600, idle_s: float = 600, warm_every_s: float = 8):
        self.fresh_s, self.stale_s, self.idle_s, self.warm_every_s = fresh_s, stale_s, idle_s, warm_every_s
        self._d: dict[str, dict] = {}  # key -> {value, at, fn, stale_s, asked}
        self._lock = threading.Lock()
        self._busy: set[str] = set()
        self._gen = 0
        self._warmer: threading.Thread | None = None

    def get(self, key: str, fn, stale_s: float | None = None):
        now = time.time()
        with self._lock:
            e = self._d.get(key)
            if e:
                e["asked"] = now
            self._start_warmer()
        if e and now - e["at"] < e["stale_s"]:
            value = e["value"]  # taken before the refresh can replace it
            if now - e["at"] >= self.fresh_s:
                threading.Thread(target=self._refresh, args=(key,), daemon=True).start()
            return value
        with self._lock:
            gen = self._gen
        value = fn()
        with self._lock:
            if gen == self._gen:
                self._d[key] = {"value": value, "at": time.time(), "fn": fn, "asked": now,
                                "stale_s": self.stale_s if stale_s is None else stale_s}
        return value

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._gen += 1

    def _refresh(self, key: str) -> None:
        with self._lock:
            e = self._d.get(key)
            if not e or key in self._busy:
                return
            self._busy.add(key)
            gen, fn = self._gen, e["fn"]
        try:
            value = fn()
            with self._lock:
                if gen == self._gen and key in self._d:  # an action in between made this read out of date
                    self._d[key].update(value=value, at=time.time())
        except Exception:
            traceback.print_exc()  # keep serving the last good read; the next refresh tries again
        finally:
            with self._lock:
                self._busy.discard(key)

    def _start_warmer(self) -> None:  # under the lock
        if self._warmer is None:
            self._warmer = threading.Thread(target=self._warm, daemon=True)
            self._warmer.start()

    def _warm(self) -> None:
        while True:
            time.sleep(self.warm_every_s)
            now = time.time()
            with self._lock:
                due = [k for k, e in self._d.items() if now - e["asked"] < self.idle_s and now - e["at"] >= self.fresh_s]
            if due:
                with ThreadPoolExecutor(len(due)) as ex:
                    list(ex.map(self._refresh, due))


class Api:
    """The page's JSON API: thin wrappers over Forge, returning plain data."""

    def __init__(self, forge: Forge, projects: Projects | None = None):
        self.forge = forge
        self.projects = projects or Projects.from_settings(forge.settings)
        self._sync_at = 0.0
        self._sync_lock = threading.Lock()
        self.last_sync: dict = {}
        self.cache = Cache()
        self.launcher = Launcher(forge, self.projects.path, on_change=self.cache.clear)
        self.sessions = Sessions(forge, self.projects.path, reserve_lock=self.launcher._lock, today=self.launcher.today,
                                 on_change=self.cache.clear)
        self.launcher.sessions = self.sessions   # pod sessions count toward the same daily cap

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
            reaped = self.sessions.reap()
            if reaped:
                self.last_sync["sessions"] = reaped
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

    def gpus(self) -> list[dict]:
        """In-stock GPU types at their lowest price, for the GPU hints ("a smaller card fits, at $x/h")."""
        out = []
        for g in self.forge.gpus():
            prices = [g.price[c] for c in g.price if g.stock.get(c) not in (None, "NONE")]
            if prices:
                out.append({"name": g.name, "vram_gb": g.vram_gb, "price": min(prices)})
        return sorted(out, key=lambda g: g["price"])

    def run(self, run_id: str) -> dict:
        info = self.forge.status(run_id)
        return {"info": info.to_dict(), "spec": self.forge.run_spec(run_id), "metrics": self.forge.metrics(run_id)[-2000:],
                "gpu": self.forge.gpu(run_id)[-6000:]}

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

    def settings(self) -> dict:
        st = self.forge.settings
        return {"keys": {k: bool(st.get(k)) for k in KEYS}, "store": self.forge.store.name, "compute": self.forge.compute.name,
                "daily_cap_usd": daily_cap(st),
                "projects_dir": str(self.projects.root), "local": not self.forge.can_serve}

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

    # --- POST: projects (free: git on this box), then only things that stop spending, plus warm

    def add_project(self, body: dict) -> dict:
        return self.projects.add(body.get("url", ""), body.get("branch") or "main", body.get("subdir", ""), body.get("name", ""))

    def cancel(self, run_id: str) -> dict:
        try:
            return self.forge.cancel(run_id).to_dict()
        finally:
            self.cache.clear()

    def sync(self) -> dict:
        with self._sync_lock:
            self._sync_at = time.time()
        try:
            self.last_sync = self.forge.sync() | {"at": time.time()}
            reaped = self.sessions.reap()
            if reaped:
                self.last_sync["sessions"] = reaped
        finally:
            self.cache.clear()
        return self.last_sync

    def down(self, name: str) -> dict:
        try:
            return self.forge.serving.down(name).to_dict()
        finally:
            self.cache.clear()

    def warm(self, name: str) -> dict:
        try:
            return {"seconds": self.forge.serving.warm(name)}
        finally:
            self.cache.clear()


ROUTES_GET = [
    # money on screen (pods, burn, balance) is never more than a minute old; the lists may be up to 10
    (re.compile(r"^/api/summary$"), lambda a, m, q: a.cache.get("summary", a.summary, stale_s=60)),
    (re.compile(r"^/api/runs$"), lambda a, m, q: (lambda n: a.cache.get(f"runs:{n}", lambda: a.runs(n)))(
        int(q.get("n", ["50"])[0]))),
    (re.compile(r"^/api/runs/([\w.-]+)$"), lambda a, m, q: a.run(m[1])),
    (re.compile(r"^/api/runs/([\w.-]+)/log$"), lambda a, m, q: a.log(m[1], int(q.get("offset", ["0"])[0]))),
    (re.compile(r"^/api/models$"), lambda a, m, q: a.cache.get("models", a.models)),
    (re.compile(r"^/api/models/([\w.-]+)$"), lambda a, m, q: a.cache.get(f"model:{m[1]}", lambda: a.model(m[1]))),
    (re.compile(r"^/api/endpoints$"), lambda a, m, q: a.cache.get("endpoints", a.endpoints)),
    (re.compile(r"^/api/projects$"), lambda a, m, q: a.projects.list()),
    (re.compile(r"^/api/projects/([\w.-]+)$"), lambda a, m, q: a.projects.get(m[1])),
    (re.compile(r"^/api/settings$"), lambda a, m, q: a.settings()),
    (re.compile(r"^/api/projects/([\w.-]+)/jobs/([\w.-]+)/options$"), lambda a, m, q: a.launcher.options(
        m[1], m[2], gpu=_q(q, "gpu"), max_price=_qf(q, "max_price"), max_hours=_qf(q, "max_hours"))),
    (re.compile(r"^/api/launches/([\w.-]+)$"), lambda a, m, q: a.launcher.get(m[1])),
    (re.compile(r"^/api/gpus$"), lambda a, m, q: a.cache.get("gpus", a.gpus, stale_s=300)),
    (re.compile(r"^/api/today$"), lambda a, m, q: a.launcher.today()),
    (re.compile(r"^/api/sessions$"), lambda a, m, q: a.sessions.all()),
    (re.compile(r"^/api/sessions/([\w.-]+)$"), lambda a, m, q: a.sessions.get(m[1])),
    (re.compile(r"^/api/sessions/([\w.-]+)/exec/(\d+)$"), lambda a, m, q: a.sessions.output(m[1], m[2], int(_qf(q, "offset") or 0))),
    (re.compile(r"^/api/sessions/([\w.-]+)/gpu$"), lambda a, m, q: a.sessions.gpu_samples(m[1], _qf(q, "since") or 0)),
    (re.compile(r"^/api/projects/([\w.-]+)/session-options$"), lambda a, m, q: a.sessions.options(
        m[1], gpu=_q(q, "gpu"), max_price=_qf(q, "max_price"), hours=_qf(q, "hours"))),
]
ROUTES_POST = [
    (re.compile(r"^/api/projects$"), lambda a, m, b: a.add_project(b)),
    (re.compile(r"^/api/projects/([\w.-]+)/pull$"), lambda a, m, b: a.projects.pull(m[1])),
    (re.compile(r"^/api/projects/([\w.-]+)/remove$"), lambda a, m, b: a.projects.remove(m[1])),
    (re.compile(r"^/api/projects/([\w.-]+)/jobs/([\w.-]+)/run$"), lambda a, m, b: a.launcher.start(m[1], m[2], b)),
    (re.compile(r"^/api/runs/([\w.-]+)/cancel$"), lambda a, m, b: a.cancel(m[1])),
    (re.compile(r"^/api/sync$"), lambda a, m, b: a.sync()),
    (re.compile(r"^/api/endpoints/([\w.-]+)/down$"), lambda a, m, b: a.down(m[1])),
    (re.compile(r"^/api/endpoints/([\w.-]+)/warm$"), lambda a, m, b: a.warm(m[1])),
    (re.compile(r"^/api/projects/([\w.-]+)/sessions$"), lambda a, m, b: a.sessions.open(m[1], b)),
    (re.compile(r"^/api/sessions/([\w.-]+)/exec$"), lambda a, m, b: a.sessions.exec(m[1], str(b.get("cmd") or ""))),
    (re.compile(r"^/api/sessions/([\w.-]+)/exec/(\d+)/stop$"), lambda a, m, b: a.sessions.stop_cmd(m[1], m[2])),
    (re.compile(r"^/api/sessions/([\w.-]+)/push$"), lambda a, m, b: a.sessions.push(
        m[1], (lambda p: (lambda x: f"pulled {p}: " + ("new commit " if x["changed"] else "no change, ")
                                      + ((x.get("commit") or {}).get("sha") or "")[:8])(a.projects.pull(p))) if b.get("pull") else None)),
    (re.compile(r"^/api/sessions/([\w.-]+)/test$"), lambda a, m, b: a.sessions.test(m[1], b)),
    (re.compile(r"^/api/sessions/([\w.-]+)/stop$"), lambda a, m, b: a.sessions.stop(m[1])),
]


def _q(q: dict, key: str) -> str | None:
    return (q.get(key) or [""])[0].strip() or None


def _qf(q: dict, key: str) -> float | None:
    v = _q(q, key)
    try:
        return None if v is None else float(v)
    except ValueError:
        raise SpecError(f"{key} must be a number") from None


def make_handler(api: Api, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "forge-ui"

        def log_message(self, fmt, *args):  # quiet: the terminal shows errors only
            pass

        def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'")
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

        def _static(self, path: str) -> None:
            if self.headers.get("Host") not in hosts:
                return self._send(403, b"wrong Host", "text/plain")
            rel = "index.html" if path in ("/", "/index.html") else path[len("/static/"):]
            f = (STATIC / rel).resolve()
            if not f.is_relative_to(STATIC.resolve()) or not f.is_file() or f.suffix not in TYPES:
                return self._send(404, b"not found", "text/plain")
            # pictures (the mark, the backdrop) are kept a day; code is never cached, so a deploy shows at once
            image = TYPES[f.suffix].startswith("image/")
            self._send(200, f.read_bytes(), TYPES[f.suffix], "public, max-age=86400" if image else "no-store")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html") or path.startswith("/static/"):
                return self._static(path)
            self._dispatch(ROUTES_GET, lambda fn, m, q: fn(api, m, q))

        def do_POST(self):
            if self.headers.get("X-Forge-UI") != "1":
                return self._json(403, {"error": "missing X-Forge-UI header"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > 64 * 1024:
                return self._json(413, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except ValueError:
                return self._json(400, {"error": "the body must be JSON"})
            if not isinstance(body, dict):
                return self._json(400, {"error": "the body must be a JSON object"})
            self._dispatch(ROUTES_POST, lambda fn, m, q: fn(api, m, body))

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
