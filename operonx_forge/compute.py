"""Where pods run: RunPod (REST API v2), or local processes for tests and `forge --local` (free)."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

RUNPOD_API = "https://api.runpod.io/v2"
REMOTE = Path(__file__).parent / "remote"


@dataclass
class Gpu:
    id: str
    name: str
    vram_gb: int
    price: dict[str, float]   # cloud -> $/h per GPU
    stock: dict[str, str]     # cloud -> HIGH | MEDIUM | LOW | NONE (unreliable: see FINDINGS)


@dataclass
class Pod:
    id: str
    name: str
    status: str               # RUNNING, EXITED, ... ; GONE when it no longer exists
    created_at: float | None = None
    cost_per_hr: float | None = None
    gpu: str | None = None
    datacenter: str | None = None


class NoCapacity(Exception):
    """RunPod refused to create the pod (no instance free). Nothing was created, nothing is billed."""


class Compute(Protocol):
    name: str

    def gpus(self) -> list[Gpu]: ...
    def create_pod(self, *, name: str, image: str, gpu_id: str, gpu_count: int, cloud: str, disk_gb: int,
                   env: dict[str, str], command: str, ports: list[int] | None = None) -> Pod: ...
    def proxy_url(self, pod_id: str, port: int) -> str: ...
    def get_pod(self, pod_id: str) -> Pod: ...
    def list_pods(self) -> list[Pod]: ...
    def delete_pod(self, pod_id: str) -> bool: ...


def _ts(s) -> float | None:
    if not s:
        return None
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class RunPodCompute:
    name = "runpod"

    def __init__(self, api_key: str, base_url: str = RUNPOD_API):
        self.http = httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30)

    def _call(self, method: str, path: str, *, safe_to_repeat: bool = True, **kw) -> httpx.Response:
        """Network errors are retried for ~2 minutes, never fatal at once (a P0 lesson). A request that is not safe to
        repeat (creating a pod) is retried only if it never reached RunPod."""
        for i in range(12):
            try:
                return self.http.request(method, path, **kw)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if i == 11:
                    raise
            except httpx.TransportError:
                if i == 11 or not safe_to_repeat:
                    raise
            time.sleep(10)
        raise AssertionError

    def _ok(self, r: httpx.Response) -> dict:
        if r.status_code >= 400:
            raise RuntimeError(f"RunPod {r.request.method} {r.request.url.path}: HTTP {r.status_code} {r.text[:300]}")
        return r.json() if r.content else {}

    def gpus(self) -> list[Gpu]:
        merged: dict[str, Gpu] = {}
        for cloud in ("COMMUNITY", "SECURE"):
            data = self._ok(self._call("GET", "/catalog/gpus", params={"include": "AVAILABILITY", "product": "POD", "cloud": cloud, "count": 1}))
            for g in data.get("gpus", []):
                if g.get("manufacturer") != "NVIDIA" or not g.get(cloud.lower()):
                    continue
                c = cloud.lower()
                gpu = merged.setdefault(g["id"], Gpu(g["id"], g.get("name") or g["id"], int(g.get("memory") or 0), {}, {}))
                price = (g.get("price") or {}).get(c)
                if price:
                    gpu.price[c] = float(price)
                    gpu.stock[c] = g.get("availability") or "NONE"
        return sorted(merged.values(), key=lambda g: min(g.price.values(), default=99))

    def create_pod(self, *, name, image, gpu_id, gpu_count, cloud, disk_gb, env, command, ports=None) -> Pod:
        body = {"name": name, "image": image, "cloud": cloud.upper(), "gpu": {"id": gpu_id, "count": gpu_count},
                "disk": disk_gb, "env": env, "entrypoint": ["bash", "-c"], "cmd": [command]}
        if ports:
            body["ports"] = [f"{p}/http" for p in ports]  # each one answers at proxy_url (verified 2026-12-04)
        try:
            r = self._call("POST", "/pods", json=body, safe_to_repeat=False)
        except httpx.TransportError:
            # The request may have reached RunPod and created the pod: look before anything else is tried.
            for p in self.list_pods():
                if p.name == name:
                    return p
            raise
        if r.status_code in (400, 409, 422, 503) and any(w in r.text.lower() for w in ("no longer", "available", "capacity", "instances")):
            raise NoCapacity(r.text[:200])
        return self._pod(self._ok(r))

    @staticmethod
    def proxy_url(pod_id: str, port: int) -> str:
        return f"https://{pod_id}-{port}.proxy.runpod.net"

    def _pod(self, p: dict) -> Pod:
        gpu = p.get("gpu") or {}
        return Pod(id=p["id"], name=p.get("name", ""), status=p.get("status") or "UNKNOWN", created_at=_ts(p.get("createdAt")),
                   cost_per_hr=p.get("cost"), gpu=gpu.get("id") or gpu.get("displayName"), datacenter=p.get("dataCenterId"))

    def get_pod(self, pod_id) -> Pod:
        r = self._call("GET", f"/pods/{pod_id}")
        if r.status_code == 404:
            return Pod(id=pod_id, name="", status="GONE")
        return self._pod(self._ok(r))

    def list_pods(self) -> list[Pod]:
        pods, cursor = [], None
        while True:
            data = self._ok(self._call("GET", "/pods", params={"cursor": cursor} if cursor else None))
            pods += [self._pod(p) for p in data.get("pods", [])]
            page = data.get("pagination") or {}
            if not page.get("hasNextPage"):
                return pods
            cursor = page.get("nextCursor")

    def delete_pod(self, pod_id) -> bool:
        r = self._call("DELETE", f"/pods/{pod_id}")
        if r.status_code in (200, 202, 204, 404):
            return True
        raise RuntimeError(f"RunPod could not delete pod {pod_id}: HTTP {r.status_code} {r.text[:200]}")

    def balance(self) -> dict:
        return self._ok(self._call("GET", "/billing/balance"))


class LocalCompute:
    """Runs runner.py as a local process instead of a pod. Free. Pods live only as long as this Python process.

    It mimics bootstrap.sh: a hard time limit (deadline + grace), then the "pod" is gone.
    """
    name = "local"

    def __init__(self, work_root: Path):
        self.work_root = Path(work_root)
        self.pods: dict[str, dict] = {}
        self.n = 0
        self.fail_next = 0  # tests: make the next N creates fail with NoCapacity

    def gpus(self) -> list[Gpu]:
        return [Gpu("LOCAL", "local CPU", 0, {"community": 0.0, "secure": 0.0}, {"community": "HIGH", "secure": "HIGH"})]

    def create_pod(self, *, name, image, gpu_id, gpu_count, cloud, disk_gb, env, command, ports=None) -> Pod:
        if self.fail_next:
            self.fail_next -= 1
            raise NoCapacity("local: simulated no capacity")
        self.n += 1
        pod_id = f"local{self.n:03d}"
        log_dir = self.work_root / "pods"
        log_dir.mkdir(parents=True, exist_ok=True)
        penv = {**os.environ, **env, "RUNPOD_POD_ID": pod_id, "FORGE_LOCAL_POD": "1", "FORGE_WORK_ROOT": str(self.work_root / "pods"),
                "PYTHONIOENCODING": "utf-8"}
        console = open(log_dir / f"{pod_id}.console.log", "wb")
        script = "agent.py" if env.get("FORGE_AGENT_TOKEN") else "runner.py"  # a session pod runs the agent
        proc = subprocess.Popen([sys.executable, str(REMOTE / script)], env=penv, stdout=console, stderr=subprocess.STDOUT)
        limit = float(env["FORGE_DEADLINE_AT"]) + float(env.get("FORGE_GRACE_S", 900)) - time.time()
        timer = threading.Timer(max(limit, 0), proc.kill)
        timer.daemon = True
        timer.start()
        self.pods[pod_id] = {"name": name, "proc": proc, "created": time.time(), "timer": timer, "console": console}
        return Pod(pod_id, name, "RUNNING", time.time(), 0.0, gpu_id)

    @staticmethod
    def proxy_url(pod_id: str, port: int) -> str:
        return f"http://127.0.0.1:{port}"

    @staticmethod
    def free_port() -> int:
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def get_pod(self, pod_id) -> Pod:
        p = self.pods.get(pod_id)
        if not p or p["proc"].poll() is not None:
            return Pod(pod_id, p["name"] if p else "", "GONE")
        return Pod(pod_id, p["name"], "RUNNING", p["created"], 0.0, "LOCAL")

    def list_pods(self) -> list[Pod]:
        return [self.get_pod(i) for i, p in self.pods.items() if p["proc"].poll() is None]

    def delete_pod(self, pod_id) -> bool:
        p = self.pods.get(pod_id)
        if p and p["proc"].poll() is None:
            p["proc"].kill()
            p["proc"].wait(10)
        return True

    def wait(self, pod_id: str, timeout: float = 120) -> int | None:
        p = self.pods[pod_id]
        try:
            return p["proc"].wait(timeout)
        finally:
            p["console"].flush()
