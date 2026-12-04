#!/usr/bin/env python3
"""Forge agent: runs ON a session pod (docs/PLATFORM_PLAN.md U3, PD4). Python standard library only.

bootstrap.sh starts it under the session's hard deadline and deletes the pod when it exits. It exits by
itself when nobody has called it for FORGE_IDLE_S (the page polls it through the box while it is open),
or when the box asks it to stop.

It listens on FORGE_AGENT_PORT behind RunPod's HTTP proxy. Every request must carry the per-pod token
(X-Forge-Token); only the box knows it. Endpoints:
  GET  /state                    commands, idle and deadline, the folder the code is in
  POST /exec    {cmd}            start a shell command in the code folder -> {id}
  GET  /exec/<id>?offset=N       its output from byte N (read by offset: the proxy's timeout never matters)
  POST /exec/<id>/stop           stop it (its whole process group)
  GET  /gpu?since=T              GPU samples (every 2 s) after time T
  POST /code    {urls}           unpack a new code snapshot over the folder (push code without a restart)
  POST /stop                     exit now: the pod deletes itself
"""
from __future__ import annotations

import hmac
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

TOKEN = os.environ.get("FORGE_AGENT_TOKEN", "")
PORT = int(os.environ.get("FORGE_AGENT_PORT", "7070"))
IDLE_S = float(os.environ.get("FORGE_IDLE_S", "1200"))
DEADLINE_AT = float(os.environ.get("FORGE_DEADLINE_AT", "0"))
HOME = Path(os.environ.get("FORGE_WORK_ROOT", "/workspace"))
OUT_CAP = 20 << 20          # bytes kept per command's output file; past it the output is dropped (said once)
SAMPLE_S = 2.0
GPU_FIELDS = ["utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu"]


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.touched = time.time()
        self.cmds: dict[str, dict] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self.samples: deque = deque(maxlen=3600)  # 2 h at 2 s
        self.gpu_name = ""
        self.workdir = HOME
        self.stopping = threading.Event()
        self.n = 0

    def touch(self):
        self.touched = time.time()


S = State()
LOGS = Path(tempfile.mkdtemp(prefix="forge-agent-"))  # its own folder: local test agents run side by side


def log(msg: str) -> None:
    print(f"[forge-agent {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- commands

def start_cmd(cmd: str) -> str:
    with S.lock:
        S.n += 1
        cid = str(S.n)
    out = LOGS / f"{cid}.log"
    f = open(out, "wb")
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=S.workdir, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1", "FORGE_AGENT_TOKEN": ""})
    with S.lock:
        S.cmds[cid] = {"id": cid, "cmd": cmd, "started_at": time.time(), "ended_at": None, "exit": None, "running": True}
        S.procs[cid] = p
    threading.Thread(target=_reap, args=(cid, p, f), daemon=True).start()
    log(f"$ {cmd} (#{cid}, pid {p.pid})")
    return cid


def _reap(cid: str, p: subprocess.Popen, f) -> None:
    code = p.wait()
    f.close()
    with S.lock:
        S.cmds[cid].update(running=False, exit=code, ended_at=time.time())
        S.procs.pop(cid, None)


def stop_cmd(cid: str) -> bool:
    with S.lock:
        p = S.procs.get(cid)
    if not p:
        return False
    try:
        os.killpg(p.pid, signal.SIGTERM)
        threading.Timer(10, lambda: p.poll() is None and os.killpg(p.pid, signal.SIGKILL)).start()
    except ProcessLookupError:
        pass
    return True


def read_out(cid: str, offset: int, limit: int = 256 << 10) -> dict:
    with S.lock:
        c = dict(S.cmds[cid])
    path = LOGS / f"{cid}.log"
    size = path.stat().st_size if path.exists() else 0
    text = b""
    if offset < size:
        with open(path, "rb") as f:
            f.seek(offset)
            text = f.read(limit)
    return {**c, "text": text.decode("utf-8", "replace"), "offset": offset + len(text), "size": size}


# ---------------------------------------------------------------- GPU

def sample_loop() -> None:
    q = ["nvidia-smi", "--query-gpu=" + ",".join(["name"] + GPU_FIELDS), "--format=csv,noheader,nounits"]
    while not S.stopping.is_set():
        try:
            out = subprocess.run(q, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
            gpus = []
            for line in out:
                parts = [x.strip() for x in line.split(",")]
                S.gpu_name = parts[0]
                gpus.append({k: _num(v) for k, v in zip(GPU_FIELDS, parts[1:])})
            if gpus:
                S.samples.append({"t": round(time.time(), 1), "gpus": gpus})
        except Exception:
            pass
        S.stopping.wait(SAMPLE_S)


def _num(v: str):
    try:
        return float(v)
    except ValueError:
        return None


# ---------------------------------------------------------------- code

def fetch_lib(url: str) -> None:
    """runner.py holds the one chunked-tar implementation (unpack); fetch and import it."""
    (LOGS / "forge_runner_lib.py").write_bytes(urllib.request.urlopen(url, timeout=60).read())
    sys.path.insert(0, str(LOGS))


def unpack_code(urls: list[str]) -> int:
    import forge_runner_lib  # noqa: E402 (fetched at start)
    forge_runner_lib.unpack(urls, S.workdir)
    return sum(1 for p in S.workdir.rglob("*") if p.is_file() and ".venv" not in p.parts)


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "forge-agent"

    def log_message(self, *a):
        pass

    def _send(self, code: int, obj) -> None:
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _auth(self) -> bool:
        if TOKEN and hmac.compare_digest(self.headers.get("X-Forge-Token", ""), TOKEN):
            S.touch()
            return True
        self._send(401, {"error": "no or wrong token"})
        return False

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/health":
            return self._send(200, {"ok": True})
        if not self._auth():
            return
        q = parse_qs(u.query)
        parts = u.path.strip("/").split("/")
        try:
            if u.path == "/state":
                with S.lock:
                    cmds = [dict(c) for c in S.cmds.values()]
                return self._send(200, {"workdir": str(S.workdir), "deadline_at": DEADLINE_AT, "idle_s": IDLE_S,
                                        "idle_for": 0, "gpu_name": S.gpu_name, "commands": cmds, "now": time.time()})
            if parts[0] == "exec" and len(parts) == 2:
                if parts[1] not in S.cmds:
                    return self._send(404, {"error": "no such command"})
                return self._send(200, read_out(parts[1], int(q.get("offset", ["0"])[0])))
            if u.path == "/gpu":
                since = float(q.get("since", ["0"])[0])
                return self._send(200, {"name": S.gpu_name, "samples": [s for s in list(S.samples) if s["t"] > since]})
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._auth():
            return
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/")
        try:
            b = self._body()
            if u.path == "/exec":
                cmd = (b.get("cmd") or "").strip()
                if not cmd:
                    return self._send(400, {"error": "cmd is empty"})
                return self._send(200, {"id": start_cmd(cmd)})
            if parts[0] == "exec" and len(parts) == 3 and parts[2] == "stop":
                return self._send(200, {"stopped": stop_cmd(parts[1])})
            if u.path == "/code":
                t = time.time()
                n = unpack_code(b["urls"])
                log(f"new code unpacked: {n} files")
                return self._send(200, {"files": n, "seconds": round(time.time() - t, 1)})
            if u.path == "/stop":
                self._send(200, {"stopping": True})
                S.stopping.set()
                return
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})


def watchdog() -> None:
    while not S.stopping.is_set():
        idle = time.time() - S.touched
        if idle > IDLE_S:
            log(f"idle for {idle / 60:.0f} min (limit {IDLE_S / 60:.0f}): stopping, the pod deletes itself")
            S.stopping.set()
            break
        S.stopping.wait(5)


def main() -> int:
    if not TOKEN:
        log("no FORGE_AGENT_TOKEN: refusing to listen")
        return 2
    plan = json.loads(urllib.request.urlopen(os.environ["FORGE_PLAN_URL"], timeout=60).read())
    S.workdir = HOME / plan["project"]
    S.workdir.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=sample_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"listening on :{PORT}; idle stop after {IDLE_S / 60:.0f} min")
    try:
        fetch_lib(plan["runner_url"])
        n = unpack_code(plan["code"]["urls"])
        log(f"code unpacked into {S.workdir}: {n} files")
    except Exception:
        traceback.print_exc()
        log("could not unpack the code: the console still works")
    if plan.get("setup"):
        start_cmd(plan["setup"])
    threading.Thread(target=watchdog, daemon=True).start()
    S.stopping.wait()
    for cid in list(S.procs):
        stop_cmd(cid)
    time.sleep(1)
    srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
