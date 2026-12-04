"""Pod sessions: open a GPU pod with a project's code, use it from the page, let it go (docs/PLATFORM_PLAN.md U3).

A session pod runs bootstrap.sh -> agent.py (remote/agent.py) instead of the runner. The box talks to the
agent through RunPod's HTTP proxy with a per-pod token that never leaves the box: the page calls the box.

Limits, as for runs (PD3):
  - a hard deadline (hours), enforced in the pod by bootstrap.sh's timeout, and here by the reaper;
  - an idle stop: the agent exits when nobody has called it for idle_min (the open page polls it);
  - the daily cap counts every session (what it cost so far + what it can still cost before its deadline);
  - every session is a record in the store (sessions/<sid>.json, the token included: the store is the box's).
"""
from __future__ import annotations

import json
import secrets
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

import httpx

from .compute import NoCapacity
from .core import SESSION_PREFIX, Forge
from .spec import DEFAULT_IMAGE, SpecError

AGENT_PORT = 7070
GRACE_S = 120              # after the deadline: the agent's own exit and the pod's self-delete
MAX_HOURS = 8.0
MAX_PRICE = 10.0
MIN_IDLE_MIN = 1.0
DEFAULTS = {"hours": 2.0, "idle_min": 20, "max_price": 0.5, "ports": [8000], "disk_gb": 40}
ACTIVE = ("starting", "running")
SECRET_FIELDS = ("token",)


def public(x: dict) -> dict:
    """What the page may see: never the token."""
    return {k: v for k, v in x.items() if k not in SECRET_FIELDS}


class Sessions:
    def __init__(self, forge: Forge, project_path: Callable[[str], Path], *, reserve_lock: threading.Lock | None = None,
                 today: Callable[[], dict] | None = None, on_change=None):
        self.forge = forge
        self.project_path = project_path
        self.lock = reserve_lock or threading.Lock()   # shared with the launcher: one cap check at a time
        self.today = today
        self.on_change = on_change or (lambda: None)
        self.live: dict[str, dict] = {}                # sid -> record, for sessions this process opened or read
        self.logs: dict[str, list[str]] = {}
        self.gpu: dict[str, list] = {}                 # sid -> GPU samples seen through the box
        self.http = httpx.Client(timeout=httpx.Timeout(20, connect=10))
        self.opened: set[str] = set()                  # sessions this process started (their create thread lives here)
        self._mine = threading.RLock()

    # ------------------------------------------------------------------ reading

    def _load(self, sid: str) -> dict:
        with self._mine:
            if sid in self.live:
                return self.live[sid]
        raw = self.forge.store.get_bytes(f"sessions/{sid}.json")
        if not raw:
            raise SpecError(f"no pod session {sid!r}")
        x = json.loads(raw)
        with self._mine:
            self.live.setdefault(sid, x)
            return self.live[sid]

    def all(self, limit: int = 50) -> list[dict]:
        ids = sorted({k.rsplit("/", 1)[-1][:-5] for k, _ in self.forge.store.list("sessions/") if k.endswith(".json") and k.count("/") == 1},
                     reverse=True)[:limit]
        out = []
        for sid in ids:
            try:
                out.append(public(self._cost(self._load(sid))))
            except Exception:
                traceback.print_exc()
        return out

    def _cost(self, x: dict) -> dict:
        x = dict(x)
        if x.get("price") and x.get("created_at"):
            end = x.get("ended_at") or time.time()
            x["cost_usd"] = round(x["price"] * max(0.0, end - x["created_at"]) / 3600, 5)
        return x

    def committed(self) -> dict:
        """Today's sessions for the daily cap: their cost so far, and what live ones can still cost."""
        day, now, spent, live, n = time.strftime("%Y%m%d"), time.time(), 0.0, 0.0, 0
        for x in self.all(100):
            if not x["sid"].startswith(day):
                continue
            n += 1
            if x.get("state") == "starting" and not x.get("price"):
                live += x.get("worst_case_usd") or 0.0
                continue
            spent += x.get("cost_usd") or 0.0
            if x.get("state") in ACTIVE and x.get("deadline_at") and x.get("price"):
                live += x["price"] * max(0.0, x["deadline_at"] + GRACE_S - now) / 3600
        return {"spent_usd": round(spent, 4), "live_worst_usd": round(live, 4), "sessions": n}

    def options(self, project: str, *, gpu: str | None = None, max_price: float | None = None, hours: float | None = None) -> dict:
        self.project_path(project)  # it must exist
        cands, worst = self._candidates(gpu, max_price, hours)
        gpus = [{"gpu_id": g.id, "name": g.name, "vram_gb": g.vram_gb, "cloud": c, "price": g.price[c], "stock": g.stock.get(c, "?")}
                for g in self.forge.gpus() for c in g.price if g.stock.get(c) not in (None, "NONE")]
        gpus.sort(key=lambda g: g["price"])
        return {"defaults": DEFAULTS, "limits": {"max_hours": MAX_HOURS, "max_price": MAX_PRICE}, "gpus": gpus, "image": DEFAULT_IMAGE,
                "plan": {"candidates": cands, "worst_case_usd": worst} if cands else None,
                "plan_error": None if cands else "no GPU in stock at or under that price", "today": self.today() if self.today else None}

    def _candidates(self, gpu, max_price, hours) -> tuple[list[dict], float]:
        max_price = DEFAULTS["max_price"] if max_price is None else max_price
        hours = DEFAULTS["hours"] if hours is None else hours
        if not 0 < max_price <= MAX_PRICE:
            raise SpecError(f"max price must be above $0 and at most ${MAX_PRICE}/h")
        if not 0 < hours <= MAX_HOURS:
            raise SpecError(f"hours must be above 0 and at most {MAX_HOURS:g}")
        cands = [{"gpu_id": g.id, "gpu_name": g.name, "cloud": c, "price": g.price[c]}
                 for g in self.forge.gpus() for c in g.price
                 if g.stock.get(c) not in (None, "NONE") and g.price[c] <= max_price and (not gpu or g.id == gpu)]
        cands.sort(key=lambda c: c["price"])
        cands = cands[:5]
        worst = round(max((c["price"] for c in cands), default=0) * (hours + GRACE_S / 3600), 4)
        return cands, worst

    # ------------------------------------------------------------------ opening

    def open(self, project: str, body: dict) -> dict:
        num = lambda k: None if body.get(k) in (None, "") else _num(body[k], k)
        gpu = (body.get("gpu") or "").strip() or None
        hours, max_price = num("hours") or DEFAULTS["hours"], num("max_price") or DEFAULTS["max_price"]
        idle_min = num("idle_min") or DEFAULTS["idle_min"]
        if not MIN_IDLE_MIN <= idle_min <= 120:
            raise SpecError("idle stop must be between 1 and 120 minutes")
        ports = _ports(body.get("ports", DEFAULTS["ports"]))
        try:
            confirmed = float(body.get("confirm_usd"))
        except (TypeError, ValueError):
            raise SpecError("confirm_usd is missing: the page must show the worst case and send what it showed")
        cands, worst = self._candidates(gpu, max_price, hours)
        if not cands:
            raise SpecError("no GPU in stock at or under that price: raise the price or pick another GPU")
        if worst > confirmed + 1e-6:
            raise SpecError(f"the worst case is now ${worst:.3f}, more than the ${confirmed:.3f} you confirmed: look again")
        root = self.project_path(project)
        sid = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        local_port = getattr(self.forge.compute, "free_port", None)
        x = {"sid": sid, "project": project, "state": "starting", "created_at": time.time(), "hours": hours, "idle_min": idle_min,
             "ports": ports, "agent_port": local_port() if local_port else AGENT_PORT, "setup": (body.get("setup") or "").strip(),
             "image": (body.get("image") or "").strip() or DEFAULT_IMAGE, "worst_case_usd": worst, "candidates": cands,
             "token": secrets.token_urlsafe(32), "pod_id": None, "price": None, "error": None, "ended_at": None, "ended_reason": None}
        with self.lock:
            if self.today:
                t = self.today()
                if t["committed_usd"] + worst > t["cap_usd"] + 1e-9:
                    raise SpecError(f"over the daily cap: today is at ${t['committed_usd']:.3f} of ${t['cap_usd']:.2f} "
                                    f"(FORGE_DAILY_CAP_USD) and this pod could cost ${worst:.3f}. Fewer hours or a cheaper GPU.")
            with self._mine:
                self.live[sid] = x
                self.logs[sid] = []
                self.opened.add(sid)
            self._save(sid)  # recorded before anything is created; the cap now counts it
        threading.Thread(target=self._create, args=(sid, root), daemon=True).start()
        return self.get(sid, probe=False)

    def _say(self, sid: str, msg: str) -> None:
        with self._mine:
            self.logs.setdefault(sid, []).append(time.strftime("%H:%M:%S ") + msg)

    def _save(self, sid: str) -> None:
        with self._mine:
            x = dict(self.live[sid], log=self.logs.get(sid, [])[-200:])
        try:
            self.forge.store.put_bytes(f"sessions/{sid}.json", json.dumps(x, indent=1).encode())
        except Exception:
            traceback.print_exc()

    def _set(self, sid: str, **kw) -> None:
        with self._mine:
            self.live[sid].update(kw)
        self._save(sid)
        self.on_change()

    def _create(self, sid: str, root: Path) -> None:
        x = self.live[sid]
        say = lambda m: self._say(sid, m)
        f = self.forge
        try:
            code = f._upload_code(root, say)
            ttl = int(x["hours"] * 3600 + GRACE_S + 3600)
            idx = json.loads(f.store.get_bytes(f"code/{code}/index.json"))
            bins = f._bin_keys()
            plan = {"sid": sid, "project": x["project"], "setup": x["setup"], "runner_url": f.store.presign_get(bins["runner.py"], ttl),
                    "code": {"hash": code, "urls": [f.store.presign_get(f"code/{code}/part-{i:03d}", ttl) for i in range(idx["chunks"])]}}
            f.store.put_bytes(f"sessions/{sid}/plan.json", json.dumps(plan).encode())
            env = {"FORGE_SESSION_ID": sid, "FORGE_AGENT_TOKEN": x["token"], "FORGE_AGENT_PORT": str(x["agent_port"]),
                   "FORGE_IDLE_S": str(int(x["idle_min"] * 60)), "FORGE_GRACE_S": str(GRACE_S),
                   "FORGE_PLAN_URL": f.store.presign_get(f"sessions/{sid}/plan.json", ttl),
                   "FORGE_RUNNER_URL": f.store.presign_get(bins["agent.py"], ttl),
                   "FORGE_BOOT_URL": f.store.presign_get(bins["bootstrap.sh"], ttl)}
            if f.settings.pod_hf_token:
                env["HF_TOKEN"] = f.settings.pod_hf_token
            command = ('curl -fsS --retry 5 --retry-all-errors "$FORGE_BOOT_URL" -o /tmp/forge-boot.sh && exec bash /tmp/forge-boot.sh; '
                       'curl -s -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID"; sleep 120')
            for c in x["candidates"]:
                deadline_at = time.time() + x["hours"] * 3600
                env["FORGE_DEADLINE_AT"] = str(int(deadline_at))
                try:
                    pod = f.compute.create_pod(name=SESSION_PREFIX + sid, image=x["image"], gpu_id=c["gpu_id"], gpu_count=1, cloud=c["cloud"],
                                               disk_gb=DEFAULTS["disk_gb"], env=env, command=command, ports=[x["agent_port"], *x["ports"]])
                except NoCapacity:
                    say(f"{c['gpu_name']} ({c['cloud']}, ${c['price']}/h): no capacity")
                    continue
                say(f"pod {pod.id} created: {c['gpu_name']} ({c['cloud']}) at ${c['price']}/h; waiting for the agent")
                self._set(sid, pod_id=pod.id, gpu_name=c["gpu_name"], gpu_id=c["gpu_id"], cloud=c["cloud"], price=c["price"],
                          deadline_at=deadline_at, pod_created_at=time.time())
                return self._wait_agent(sid)
            self._set(sid, state="failed", error="no GPU could be had: nothing is running or billed", ended_at=time.time(), ended_reason="no capacity")
        except Exception as e:
            traceback.print_exc()
            say(f"{type(e).__name__}: {e}")
            self._set(sid, state="failed", error=f"{type(e).__name__}: {e}", ended_at=time.time(), ended_reason="failed to start")
            if x.get("pod_id"):
                f.compute.delete_pod(x["pod_id"])

    def _wait_agent(self, sid: str, timeout_s: float = 900) -> None:
        x = self.live[sid]
        t0 = time.time()
        while time.time() - t0 < timeout_s and x["state"] == "starting":
            try:
                r = self.http.get(self.agent_url(x) + "/health", timeout=10)
                if r.status_code == 200:
                    self._say(sid, f"agent answered after {time.time() - t0:.0f} s")
                    return self._set(sid, state="running", ready_at=time.time())
            except httpx.HTTPError:
                pass
            if self.forge.compute.get_pod(x["pod_id"]).status in ("GONE", "EXITED"):
                return self._end(sid, "the pod stopped before its agent answered", delete=True)
            time.sleep(5)
        if x["state"] == "starting":
            self._end(sid, f"the agent never answered in {timeout_s / 60:.0f} min", delete=True)

    # ------------------------------------------------------------------ using

    def agent_url(self, x: dict) -> str:
        return self.forge.compute.proxy_url(x["pod_id"], x["agent_port"]).rstrip("/")

    def port_url(self, x: dict, port: int) -> str:
        return self.forge.compute.proxy_url(x["pod_id"], port).rstrip("/")

    def get(self, sid: str, probe: bool = True) -> dict:
        x = self._load(sid)
        out = public(self._cost(x))
        out["log"] = list(self.logs.get(sid) or x.get("log") or [])
        out.pop("candidates", None)
        if x.get("pod_id") and x["state"] in ACTIVE:
            out["urls"] = {str(p): self.port_url(x, p) for p in x["ports"]}
        if probe and x["state"] == "running":
            try:
                out["agent"] = self.call(sid, "GET", "/state")
            except SpecError as e:
                out["agent_error"] = str(e)
        return out

    def call(self, sid: str, method: str, path: str, body: dict | None = None) -> dict:
        """The box -> agent hop. The token is added here and nowhere else."""
        x = self._load(sid)
        if x["state"] != "running":
            raise SpecError(f"the pod is {x['state']}")
        try:
            r = self.http.request(method, self.agent_url(x) + path, json=body, headers={"X-Forge-Token": x["token"]})
        except httpx.HTTPError as e:
            raise SpecError(f"the pod's agent did not answer: {type(e).__name__}")
        try:
            data = r.json()
        except ValueError:
            raise SpecError(f"the pod's agent answered HTTP {r.status_code} (not JSON): {r.text[:200]}")
        if r.status_code >= 400:
            raise SpecError(data.get("error") or f"agent: HTTP {r.status_code}")
        return data

    def exec(self, sid: str, cmd: str) -> dict:
        return self.call(sid, "POST", "/exec", {"cmd": cmd})

    def output(self, sid: str, cid: str, offset: int) -> dict:
        return self.call(sid, "GET", f"/exec/{_id(cid)}?offset={int(offset)}")

    def stop_cmd(self, sid: str, cid: str) -> dict:
        return self.call(sid, "POST", f"/exec/{_id(cid)}/stop")

    def gpu_samples(self, sid: str, since: float) -> dict:
        x = self._load(sid)
        if x["state"] != "running":  # ended: the samples the box saw while the pod was up (saved by _end)
            saved = self.gpu.get(sid) or json.loads(self.forge.store.get_bytes(f"sessions/{sid}/gpu.json") or b"[]")
            return {"name": x.get("gpu_name"), "samples": [s for s in saved if s["t"] > float(since)], "ended": True}
        d = self.call(sid, "GET", f"/gpu?since={float(since)}")
        seen = self.gpu.setdefault(sid, [])
        last = seen[-1]["t"] if seen else 0
        seen.extend(s for s in d["samples"] if s["t"] > last)
        return d

    def push(self, sid: str, pull: Callable[[str], str] | None = None) -> dict:
        """Pull the repo on the box (if it is a git project) and unpack the new snapshot over the pod's folder."""
        x = self._load(sid)
        said = []
        if pull:
            said.append(pull(x["project"]))
        code = self.forge._upload_code(self.project_path(x["project"]), said.append)
        idx = json.loads(self.forge.store.get_bytes(f"code/{code}/index.json"))
        urls = [self.forge.store.presign_get(f"code/{code}/part-{i:03d}", 3600) for i in range(idx["chunks"])]
        r = self.call(sid, "POST", "/code", {"urls": urls})
        self._say(sid, f"pushed code {code[:12]}: {r['files']} files in {r['seconds']} s")
        return {"code": code, "files": r["files"], "seconds": r["seconds"], "said": [s for s in said if s]}

    def test(self, sid: str, body: dict) -> dict:
        """Send one request to a port the pod opened, from the box, and say what came back and how fast."""
        x = self._load(sid)
        port = int(body.get("port") or 0)
        if port not in x["ports"]:
            raise SpecError(f"port {port} is not open on this pod (open: {', '.join(map(str, x['ports']))})")
        method = (body.get("method") or "GET").upper()
        if method not in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"):
            raise SpecError(f"method {method} is not supported")
        path = "/" + (body.get("path") or "").lstrip("/")
        payload = body.get("body")
        headers = {"Content-Type": "application/json"} if payload else {}
        url = self.port_url(x, port) + path
        t = time.time()
        try:
            r = self.http.request(method, url, content=payload.encode() if isinstance(payload, str) else None,
                                  headers=headers, timeout=float(body.get("timeout_s") or 90))
        except httpx.HTTPError as e:
            return {"url": url, "ok": False, "error": f"{type(e).__name__}: {e}", "ms": round((time.time() - t) * 1000)}
        text = r.text
        return {"url": url, "ok": r.status_code < 400, "status": r.status_code, "ms": round((time.time() - t) * 1000),
                "headers": {k: v for k, v in r.headers.items() if k.lower() in ("content-type", "content-length", "server")},
                "body": text[:64000], "truncated": len(text) > 64000}

    def stop(self, sid: str, reason: str = "stopped from the page") -> dict:
        x = self._load(sid)
        if x["state"] not in ACTIVE:
            return self.get(sid, probe=False)
        if x["state"] == "running":
            try:
                self.call(sid, "POST", "/stop")
            except SpecError:
                pass
        self._end(sid, reason, delete=True)
        return self.get(sid, probe=False)

    def _end(self, sid: str, reason: str, delete: bool) -> None:
        x = self._load(sid)
        if delete and x.get("pod_id"):
            try:
                self.forge.compute.delete_pod(x["pod_id"])
            except Exception as e:
                self._say(sid, f"could not delete pod {x['pod_id']}: {e}; the reaper tries again")
                return
        self._say(sid, f"ended: {reason}")
        if self.gpu.get(sid):
            self.forge.store.put_bytes(f"sessions/{sid}/gpu.json", json.dumps(self.gpu[sid]).encode())
        self._set(sid, state="ended", ended_at=time.time(), ended_reason=reason)

    # ------------------------------------------------------------------ the reaper

    def reap(self) -> list[dict]:
        """Delete session pods past their limits; close sessions whose pod is gone. Called by the UI's sync loop."""
        now, done = time.time(), []
        pods = {p.name[len(SESSION_PREFIX):]: p for p in self.forge.compute.list_pods() if p.name.startswith(SESSION_PREFIX)}
        for x in self.all(100):
            sid = x["sid"]
            if x["state"] not in ACTIVE:
                if sid in pods:  # ended here but the pod is still up: delete it again
                    self.forge.compute.delete_pod(pods[sid].id)
                    done.append({"sid": sid, "action": "deleted a pod of an ended session"})
                continue
            pod = pods.get(sid)
            age = now - x["created_at"]
            if x["state"] == "starting" and sid not in self.opened and age > 1200:
                self._end(sid, "never started (the server restarted while it was starting)", delete=bool(pod))
            elif x.get("pod_id") and not pod and age > 120:
                self._end(sid, "the pod is gone (idle stop, deadline or deleted on RunPod)", delete=False)
            elif x.get("deadline_at") and now > x["deadline_at"] + GRACE_S + 300:
                self._end(sid, "past its deadline", delete=True)
            elif x["state"] == "running" and pod and now - (x.get("ready_at") or x["created_at"]) > x["idle_min"] * 60 + 600:
                try:  # the agent should have stopped itself when idle; if it does not answer at all, it is gone
                    self.http.get(self.agent_url(x) + "/health", timeout=10).raise_for_status()
                except httpx.HTTPError:
                    self._end(sid, "its agent stopped answering", delete=True)
            else:
                continue
            done.append({"sid": sid, "action": self._load(sid).get("ended_reason")})
        for sid, pod in pods.items():  # a session pod with no record at all
            try:
                self._load(sid)
            except SpecError:
                self.forge.compute.delete_pod(pod.id)
                done.append({"sid": sid, "action": "deleted: no session record"})
        return done


def _num(v, key: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        raise SpecError(f"{key} must be a number")


def _ports(v) -> list[int]:
    items = v if isinstance(v, list) else str(v).replace(",", " ").split()
    out = []
    for p in items:
        try:
            n = int(p)
        except (TypeError, ValueError):
            raise SpecError(f"port {p!r} is not a number")
        if not 1024 <= n <= 65535 or n == AGENT_PORT:
            raise SpecError(f"port {n}: use 1024-65535, not {AGENT_PORT} (the agent's)")
        if n not in out:
            out.append(n)
    if len(out) > 5:
        raise SpecError("at most 5 ports")
    return out


def _id(cid) -> str:
    s = str(cid)
    if not s.isdigit():
        raise SpecError("bad command id")
    return s
