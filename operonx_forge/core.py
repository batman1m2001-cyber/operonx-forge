"""The Forge library. Everything the CLI (and later a UI) can do is a method on `Forge` that returns plain data.

Run files in the store (runs/<run_id>/):
    job.json        what was asked (laptop)              pod.json      the pod's plan with presigned URLs (laptop)
    launch.json     which pod, GPU, price, deadline      status.json   phase + heartbeat (pod; laptop writes the first)
    run.log, metrics.jsonl (pod)                         out/<name>/   index.json + part-NNN (pod)
    ckpt/           index.json + a/ b/ slots (pod)       cancelled.json, registered.json (laptop)
    runs/_open/<run_id>: a marker while a run may still need attention (killing, registering)
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from . import snapshot, spec
from .check import last_check
from .compute import Compute, LocalCompute, NoCapacity, Pod, RunPodCompute
from .registry import MAX_CHUNKS, Registry
from .remote import runner
from .serving import RunPodServerless, Serving
from .settings import Settings
from .spec import Job, Ref, SpecError
from .store import DirStore, S3Store, Store

REMOTE = Path(__file__).parent / "remote"
GRACE_S = 900                 # after the deadline: time for the final upload before bootstrap.sh kills everything
PROVISION_TIMEOUT_S = 20 * 60  # a pod that never reported in this long is killed
HEARTBEAT_TIMEOUT_S = 10 * 60  # a pod whose runner went quiet this long is killed
RUN_ID_RE = re.compile(r"^\d{8}-\d{6}-[a-z0-9._-]+-[0-9a-f]{4}$")
FINAL_STATES = ("succeeded", "failed", "deadline", "crashed", "cancelled", "lost", "no_capacity", "not_started")
POD_PREFIX = "forge-"
BIN_FILES = ("bootstrap.sh", "runner.py", "forge_runtime.py", "agent.py")
SESSION_PREFIX = "forge-session-"  # pod sessions (sessions.py): their own reaper, never run pods


@dataclass
class Candidate:
    gpu_id: str
    gpu_name: str
    cloud: str
    price: float          # $/h per GPU
    vram_gb: int
    stock: str


@dataclass
class RunPlan:
    """What `submit` would do. Building it creates nothing and costs nothing."""
    project: str
    project_root: str | None
    job: Job
    params: dict
    candidates: list[Candidate]
    worst_case_usd: float
    max_hours: float
    resume_from: str | None = None
    code_hash: str | None = None       # preset when resuming
    inputs: dict | None = None         # preset (already resolved refs) when resuming
    checked: dict | None = None        # the last passing `forge check` of this code ({code, at}), else None
    check_skipped: bool = False        # started without a passing check on purpose (`--no-check`, "Skip check")
    via: str = "cli"                   # who started it: cli | ui


@dataclass
class RunInfo:
    run_id: str
    job: str
    project: str
    state: str
    created_at: float
    pod_id: str | None = None
    gpu: str | None = None
    cloud: str | None = None
    price: float | None = None         # $/h for the whole pod
    deadline_at: float | None = None
    heartbeat_at: float | None = None
    ended_at: float | None = None
    cost_usd: float | None = None
    error: str | None = None
    timings: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    registered: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    resume_from: str | None = None

    @property
    def final(self) -> bool:
        return self.state in FINAL_STATES

    def to_dict(self) -> dict:
        return asdict(self) | {"final": self.final}


def _j(data: bytes | None):
    return json.loads(data) if data else None


class Forge:
    def __init__(self, store: Store, compute: Compute, settings: Settings | None = None):
        self.store, self.compute = store, compute
        self.settings = settings or Settings()
        self.registry = Registry(store)
        self._bin: dict[str, str] | None = None
        self._bin_lock = threading.Lock()
        self._serving: Serving | None = None
        self._jobs: dict[str, bytes] = {}  # job.json is written once at submit and never changed: cached for good
        self._gpus: tuple[float, list] = (0.0, [])

    @classmethod
    def from_env(cls, start: Path | None = None, local: bool = False) -> "Forge":
        """R2 + RunPod from the .env, or (local=True / FORGE_LOCAL=1) a directory store + local processes: free."""
        s = Settings.load(start)
        if local or s.get("FORGE_LOCAL") == "1":
            root = Path(s.get("FORGE_LOCAL_DIR") or Path.home() / ".cache" / "operonx-forge" / "local")
            return cls(DirStore(root / "store"), LocalCompute(root), s)
        s.need("RUNPOD_API_KEY")
        return cls(S3Store.r2(s), RunPodCompute(s.get("RUNPOD_API_KEY")), s)

    # ------------------------------------------------------------------ GPUs and planning

    def gpus(self, max_age_s: float = 30):
        """The GPU catalog with prices and stock. Kept `max_age_s`: the page re-plans on every change of its picker."""
        at, cat = self._gpus
        if time.time() - at >= max_age_s or not cat:
            cat = self.compute.gpus()
            self._gpus = (time.time(), cat)
        return cat

    def candidates(self, job: Job, gpu: str | None = None) -> list[Candidate]:
        catalog = self.gpus()
        clouds = ["community", "secure"] if job.cloud == "any" else [job.cloud]
        wanted = [gpu] if gpu else job.gpu
        out: list[Candidate] = []
        if wanted:
            for w in wanted:
                match = [g for g in catalog if w.lower() in (g.id.lower(), g.name.lower())]
                if not match:
                    raise SpecError(f"unknown GPU {w!r}: use an id or name from `forge gpus`")
                g = match[0]
                out += [Candidate(g.id, g.name, c, g.price[c], g.vram_gb, g.stock.get(c, "?"))
                        for c in clouds if c in g.price and g.price[c] <= job.max_price]
        else:
            local = isinstance(self.compute, LocalCompute)
            for g in catalog:
                if g.vram_gb >= job.min_vram_gb or local:
                    out += [Candidate(g.id, g.name, c, g.price[c], g.vram_gb, g.stock.get(c, "?"))
                            for c in clouds if c in g.price and g.price[c] <= job.max_price]
            out.sort(key=lambda c: c.price)
        return out

    def plan(self, project_dir: Path | str, job: str | None = None, *, params: dict | None = None, gpu: str | None = None,
             max_price: float | None = None, max_hours: float | None = None) -> RunPlan:
        project = spec.load(spec.find_project(Path(project_dir).resolve()))
        j = project.job(job)
        if max_price is not None:
            j.max_price = max_price
        if max_hours is not None:
            j.max_hours = max_hours
        plan = self._plan(j, project.name, str(project.root), {**j.params, **(params or {})}, gpu)
        plan.checked = last_check(project.root, j.name)
        return plan

    def _plan(self, j: Job, project: str, root: str | None, params: dict, gpu: str | None, **extra) -> RunPlan:
        cands = self.candidates(j, gpu)
        if not cands:
            raise SpecError(f"no GPU fits job {j.name!r}: nothing at or under ${j.max_price}/h "
                            f"(cloud {j.cloud}, >= {j.min_vram_gb} GB). See `forge gpus`, or raise max_price.")
        worst = max(c.price for c in cands) * j.gpu_count * (j.max_hours + GRACE_S / 3600)
        return RunPlan(project, root, j, params, cands, round(worst, 3), j.max_hours, **extra)

    # ------------------------------------------------------------------ submitting

    def submit(self, plan: RunPlan, on_event: Callable[[str], None] | None = None) -> RunInfo:
        """Upload what is needed and create ONE pod (this is the step that costs money). Raises NoCapacity if no
        GPU could be had within the job's wait_for_gpu_min; then nothing was created."""
        say = on_event or (lambda msg: None)
        j = plan.job
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{j.name}-{secrets.token_hex(2)}"
        base = f"runs/{run_id}/"
        ttl = int((j.wait_for_gpu_min * 60) + j.max_hours * 3600 + GRACE_S + 7200)

        code_hash = plan.code_hash or self._upload_code(Path(plan.project_root), say)
        resolved, pod_inputs = self._inputs(j, plan, ttl, say)
        job_doc = {
            "run_id": run_id, "project": plan.project, "job": j.to_dict(), "params": plan.params, "code": code_hash,
            "inputs": resolved, "candidates": [asdict(c) for c in plan.candidates], "created_at": time.time(),
            "resume_from": plan.resume_from, "forge_version": self._bin_version(), "checked": plan.checked,
            "check_skipped": plan.check_skipped, "via": plan.via,
        }
        self.store.put_bytes(base + "job.json", json.dumps(job_doc, indent=1).encode())

        P = lambda key: self.store.presign_put(base + key, ttl)
        G = lambda key: self.store.presign_get(base + key, ttl)
        code_idx = _j(self.store.get_bytes(f"code/{code_hash}/index.json"))
        pod_plan = {
            "run_id": run_id, "job": j.name, "command": j.run, "setup": j.setup, "params": plan.params, "env": j.env,
            "code": {"urls": [self.store.presign_get(f"code/{code_hash}/part-{i:03d}", ttl) for i in range(code_idx["chunks"])]},
            "inputs": pod_inputs,
            "outputs": {name: {"kind": o.kind, "index_put": P(f"out/{name}/index.json"),
                               "urls": [P(f"out/{name}/part-{i:03d}") for i in range(MAX_CHUNKS)]}
                        for name, o in j.outputs.items()},
            "checkpoint": {"every_s": j.checkpoint_every_min * 60, "index_put": P("ckpt/index.json"),
                           "urls": {s: [P(f"ckpt/{s}/part-{i:03d}") for i in range(MAX_CHUNKS)] for s in ("a", "b")},
                           **self._restore(plan.resume_from, ttl)},
            "urls": {"status_put": P("status.json"), "status_get": G("status.json"), "log_put": P("run.log"),
                     "log_get": G("run.log"), "metrics_put": P("metrics.jsonl"), "gpu_put": P("gpu.jsonl")},
            "runtime_url": self.store.presign_get(self._bin_keys()["forge_runtime.py"], ttl),
        }
        self.store.put_bytes(base + "pod.json", json.dumps(pod_plan).encode())
        self.store.put_bytes(base + "status.json", json.dumps({"run_id": run_id, "phase": "provisioning"}).encode())
        self.store.put_bytes(f"runs/_open/{run_id}", b"")

        env = {"FORGE_RUN_ID": run_id, "FORGE_GRACE_S": str(GRACE_S), "FORGE_PLAN_URL": G("pod.json"),
               "FORGE_RUNNER_URL": self.store.presign_get(self._bin_keys()["runner.py"], ttl),
               "FORGE_BOOT_URL": self.store.presign_get(self._bin_keys()["bootstrap.sh"], ttl),
               "HF_XET_HIGH_PERFORMANCE": "1"}
        if self.settings.pod_hf_token:
            env["HF_TOKEN"] = self.settings.pod_hf_token
        for name in j.secrets:
            self.settings.need(name)
            env[name] = self.settings.get(name)

        command = ('curl -fsS --retry 5 --retry-all-errors "$FORGE_BOOT_URL" -o /tmp/forge-boot.sh && exec bash /tmp/forge-boot.sh; '
                   'curl -s -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID"; sleep 120')
        until = time.time() + j.wait_for_gpu_min * 60
        refused = 0
        while True:
            for c in plan.candidates:
                deadline_at = time.time() + j.max_hours * 3600  # counted from this create, not from the first try
                env["FORGE_DEADLINE_AT"] = str(int(deadline_at))
                try:
                    pod = self.compute.create_pod(name=POD_PREFIX + run_id, image=j.image, gpu_id=c.gpu_id, gpu_count=j.gpu_count,
                                                  cloud=c.cloud, disk_gb=j.disk_gb, env=env, command=command)
                except NoCapacity:
                    refused += 1
                    say(f"{c.gpu_name} ({c.cloud}, ${c.price}/h): no capacity")
                    continue
                launch = {"pod_id": pod.id, "gpu": c.gpu_name, "gpu_id": c.gpu_id, "cloud": c.cloud,
                          "price": round(c.price * j.gpu_count, 4), "created_at": time.time(), "deadline_at": deadline_at}
                self.store.put_bytes(base + "launch.json", json.dumps(launch, indent=1).encode())
                say(f"pod {pod.id} created: {c.gpu_name} x{j.gpu_count} ({c.cloud}) at ${launch['price']}/h")
                return self.status(run_id)
            if time.time() >= until:
                break
            say(f"all {len(plan.candidates)} GPU choices refused; trying again in 30 s")
            time.sleep(30)
        self.store.put_bytes(base + "launch.json", json.dumps({"error": "no_capacity", "refused": refused, "at": time.time()}).encode())
        self.store.delete([f"runs/_open/{run_id}"])
        raise NoCapacity(f"no GPU could be created in {j.wait_for_gpu_min} min ({refused} refusals). Nothing is running or billed.")

    def _upload_code(self, root: Path, say) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "code"
            snap = snapshot.stage(root, staged)
            h = snap["hash"]
            if self.store.get_bytes(f"code/{h}/index.json"):
                say(f"code {h[:12]} already uploaded ({snap['files']} files)")
                return h
            urls = [self.store.presign_put(f"code/{h}/part-{i:03d}", 3600) for i in range(4)]
            index = runner.pack(staged, urls, Path(tmp) / "chunks")
            self.store.put_bytes(f"code/{h}/index.json", json.dumps(index).encode())
            say(f"code {h[:12]} uploaded: {snap['files']} files, {snap['bytes'] / 1e6:.1f} MB")
            return h

    def _inputs(self, j: Job, plan: RunPlan, ttl: int, say) -> tuple[dict, dict]:
        """(resolved refs for job.json, what the pod needs)"""
        resolved, pod = {}, {}
        given = plan.inputs or {}
        for name, ref in j.inputs.items():
            if name in given:  # resume: reuse exactly what the first run used
                ref = Ref.parse(given[name]["ref"], given[name].get("include"))
            if ref.scheme == "hf":
                resolved[name] = {"ref": str(ref), "include": ref.include}
                pod[name] = {"type": "hf", "repo": ref.target, "revision": ref.version, "include": ref.include}
            elif ref.scheme in ("model", "dataset"):
                m = self.registry.resolve(ref)
                resolved[name] = {"ref": f"{ref.scheme}://{m['name']}@{m['version']}", "content_sha": m["content_sha"]}
                pod[name] = {"type": "tar", "urls": self.registry.chunk_urls(m, ttl), "single": m.get("single")}
                say(f"input {name}: {m['name']}@{m['version']} ({m['bytes'] / 1e6:.0f} MB)")
            else:  # file://, relative to the project
                if given.get(name, {}).get("blob"):
                    h = given[name]["blob"]
                else:
                    path = (Path(plan.project_root) / ref.target).resolve()
                    if not path.exists():
                        raise SpecError(f"input {name}: {path} does not exist")
                    h = self._upload_blob(path, say)
                idx = _j(self.store.get_bytes(f"blobs/{h}/index.json"))
                resolved[name] = {"ref": str(ref), "blob": h}
                pod[name] = {"type": "tar", "single": idx.get("single"),
                             "urls": [self.store.presign_get(f"blobs/{h}/part-{i:03d}", ttl) for i in range(idx["chunks"])]}
        return resolved, pod

    def _upload_blob(self, path: Path, say) -> str:
        h = snapshot.content_hash(path)
        if self.store.get_bytes(f"blobs/{h}/index.json") is None:
            urls = [self.store.presign_put(f"blobs/{h}/part-{i:03d}", 6 * 3600) for i in range(MAX_CHUNKS)]
            with tempfile.TemporaryDirectory() as tmp:
                index = runner.pack(path, urls, Path(tmp))
            self.store.put_bytes(f"blobs/{h}/index.json", json.dumps(index).encode())
            say(f"uploaded {path.name} ({index['bytes'] / 1e6:.1f} MB)")
        return h

    def _restore(self, resume_from: str | None, ttl: int) -> dict:
        if not resume_from:
            return {}
        idx = _j(self.store.get_bytes(f"runs/{resume_from}/ckpt/index.json"))
        if not idx:
            raise SpecError(f"run {resume_from} has no checkpoint to resume from")
        keys = [f"runs/{resume_from}/ckpt/{idx['slot']}/part-{i:03d}" for i in range(idx["chunks"])]
        return {"restore_from": resume_from, "restore_urls": [self.store.presign_get(k, ttl) for k in keys]}

    def _bin_version(self) -> str:
        h = hashlib.sha256()
        for name in BIN_FILES:
            h.update((REMOTE / name).read_bytes().replace(b"\r\n", b"\n"))
        return h.hexdigest()[:12]

    def _bin_keys(self) -> dict[str, str]:
        """runner.py, bootstrap.sh and forge_runtime.py in the store under bin/<content hash>/ (uploaded once)."""
        with self._bin_lock:  # two starts at once must never see half of it
            return self._bin_keys_locked()

    def _bin_keys_locked(self) -> dict[str, str]:
        if self._bin is None:
            v = self._bin_version()
            keys = {}
            for name in BIN_FILES:
                key = f"bin/{v}/{name}"
                if self.store.get_bytes(key) is None:
                    self.store.put_bytes(key, (REMOTE / name).read_bytes().replace(b"\r\n", b"\n"))
                keys[name] = key
            self._bin = keys
        return self._bin

    # ------------------------------------------------------------------ reading runs

    RUN_FILES = ("job", "launch", "status", "cancelled", "registered")

    def _files(self, run_id: str, names=RUN_FILES) -> dict:
        return self._files_many([run_id], names)[run_id]

    def _files_many(self, run_ids: list[str], names=RUN_FILES) -> dict[str, dict]:
        """Every (run, file) read at once: each read is a store round trip (~350 ms to R2), so never in series."""
        def read(k):
            rid, n = k
            if n == "job" and rid in self._jobs:
                return _j(self._jobs[rid])
            data = self.store.get_bytes(f"runs/{rid}/{n}.json")
            if n == "job" and data:
                self._jobs[rid] = data
            return _j(data)

        keys = [(rid, n) for rid in run_ids for n in names]
        if len(keys) == 1:
            vals = [read(keys[0])]
        else:
            with ThreadPoolExecutor(min(32, len(keys) or 1)) as ex:
                vals = list(ex.map(read, keys))
        out: dict[str, dict] = {rid: {} for rid in run_ids}
        for (rid, n), v in zip(keys, vals):
            out[rid][n] = v
        return out

    def _info(self, run_id: str, f: dict, pod: Pod | None, check_pod: bool) -> RunInfo:
        job, launch, st = f.get("job") or {}, f.get("launch") or {}, f.get("status") or {}
        if not job:
            raise SpecError(f"no run {run_id!r}")
        phase = st.get("phase")
        if f.get("cancelled"):
            state = "cancelled"
        elif phase in runner.FINAL:
            state = phase
        elif not launch:
            state = "submitting" if time.time() - job.get("created_at", 0) < 3600 else "not_started"
        elif launch.get("error"):
            state = launch["error"]
        else:
            if pod is None and check_pod:
                pod = self.compute.get_pod(launch["pod_id"])
            gone = pod is None or pod.status in ("GONE", "TERMINATED")
            state = "lost" if gone else (phase or "provisioning")
        info = RunInfo(
            run_id=run_id, job=job["job"]["name"], project=job.get("project", ""), state=state, created_at=job.get("created_at", 0),
            pod_id=launch.get("pod_id"), gpu=launch.get("gpu"), cloud=launch.get("cloud"), price=launch.get("price"),
            deadline_at=launch.get("deadline_at"), heartbeat_at=st.get("heartbeat_at"),
            ended_at=st.get("ended_at") or (f.get("cancelled") or {}).get("at"), error=st.get("error"),
            timings=st.get("timings") or {}, outputs=st.get("outputs") or {}, registered=f.get("registered") or {},
            metrics=st.get("metrics") or {}, resume_from=job.get("resume_from"))
        if launch.get("price") is not None and launch.get("created_at"):
            end = info.ended_at or (info.heartbeat_at if info.final else None) or time.time()
            info.cost_usd = round(max(0.0, end - launch["created_at"]) * launch["price"] / 3600, 4)
        return info

    def status(self, run_id: str) -> RunInfo:
        return self._info(run_id, self._files(run_id), None, check_pod=True)

    def run_ids(self) -> list[str]:
        return sorted((d for d in self.store.list_dirs("runs/") if RUN_ID_RE.match(d)), reverse=True)

    def list_runs(self, limit: int = 20) -> list[RunInfo]:
        with ThreadPoolExecutor(2) as ex:  # the run listing and the pod listing do not depend on each other
            ids_f, pods_f = ex.submit(self.run_ids), ex.submit(self.compute.list_pods)
            ids, pods = ids_f.result()[:limit], {p.id: p for p in pods_f.result()}
        files = self._files_many(ids)
        out = []
        for rid in ids:
            f = files[rid]
            if f.get("job"):
                pid = (f.get("launch") or {}).get("pod_id")
                out.append(self._info(rid, f, pods.get(pid) or Pod(pid or "", "", "GONE"), check_pod=False))
        return out

    def run_spec(self, run_id: str) -> dict:
        """What a run was asked to do (job.json): job settings, params, resolved inputs, code hash."""
        job = self._files(run_id, ("job",)).get("job")
        if not job:
            raise SpecError(f"no run {run_id!r}")
        return job

    def read_log(self, run_id: str, offset: int = 0) -> tuple[str, int]:
        data = self.store.get_range(f"runs/{run_id}/run.log", offset)
        return data.decode("utf-8", errors="replace"), offset + len(data)

    def metrics(self, run_id: str) -> list[dict]:
        data = self.store.get_bytes(f"runs/{run_id}/metrics.jsonl") or b""
        out = []
        for line in data.decode(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def gpu(self, run_id: str) -> list[dict]:
        """The run's GPU samples ({t, gpus}), every 5 s from the runner; empty for local runs and older runs."""
        data = self.store.get_bytes(f"runs/{run_id}/gpu.jsonl") or b""
        out = []
        for line in data.decode(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def follow(self, run_id: str, poll_s: float = 5, offset: int = 0) -> Iterator[dict]:
        """Events until the run ends: {"type": "log", "text"}, {"type": "state", "info"}, {"type": "registered", "versions"}.
        Stopping the iteration (Ctrl-C) only stops watching; the pod keeps its own deadline."""
        last = None
        while True:
            text, offset = self.read_log(run_id, offset)
            if text:
                yield {"type": "log", "text": text}
            info = self.status(run_id)
            if info.state != last:
                last = info.state
                yield {"type": "state", "info": info}
            if info.final:
                text, offset = self.read_log(run_id, offset)
                if text:
                    yield {"type": "log", "text": text}
                break
            time.sleep(poll_s)
        done = self.finalize(run_id)
        if done:
            yield {"type": "registered", "versions": done}

    # ------------------------------------------------------------------ ending runs

    def cancel(self, run_id: str) -> RunInfo:
        f = self._files(run_id)
        if not f.get("job"):
            raise SpecError(f"no run {run_id!r}")
        if (f.get("status") or {}).get("phase") in runner.FINAL:
            return self._info(run_id, f, None, check_pod=True)
        self.store.put_bytes(f"runs/{run_id}/cancelled.json", json.dumps({"at": time.time()}).encode())
        pod_id = (f.get("launch") or {}).get("pod_id")
        if pod_id:
            self.compute.delete_pod(pod_id)
        self.store.delete([f"runs/_open/{run_id}"])
        return self.status(run_id)

    def finalize(self, run_id: str) -> dict:
        """Register a succeeded run's outputs (once). Returns {output: "name@v"} for what was registered now."""
        f = self._files(run_id)
        info = self._info(run_id, f, None, check_pod=True)
        if not info.final:
            return {}
        if info.state != "succeeded" or f.get("registered") is not None:
            self.store.delete([f"runs/_open/{run_id}"])
            return {}
        lock = f"runs/{run_id}/registering.lock"
        if not self.store.put_bytes(lock, json.dumps({"at": time.time()}).encode(), if_absent=True):
            held = _j(self.store.get_bytes(lock)) or {}
            if time.time() - held.get("at", 0) < 1800:
                return {}  # another process is on it
            self.store.put_bytes(lock, json.dumps({"at": time.time()}).encode())
        job = f["job"]
        launch = f.get("launch") or {}
        done = {}
        for name, o in job["job"]["outputs"].items():
            if not o.get("register"):
                continue
            index = _j(self.store.get_bytes(f"runs/{run_id}/out/{name}/index.json"))
            if not index:
                continue
            base = job["inputs"].get(o.get("base") or "", {}).get("ref")
            lineage = {"run_id": run_id, "project": job["project"], "job": job["job"]["name"], "output": name,
                       "code": job["code"], "params": job["params"], "inputs": job["inputs"], "image": job["job"]["image"],
                       "gpu": launch.get("gpu"), "cloud": launch.get("cloud"), "price": launch.get("price"),
                       "job_s": info.timings.get("job_s"), "cost_usd": info.cost_usd, "resume_from": job.get("resume_from"),
                       "checked": job.get("checked"), "check_skipped": job.get("check_skipped", False)}
            v = self.registry.register(name=o["register"], kind=o["kind"], index=index, source=f"{run_id}-{name}",
                                       src_keys=[f"runs/{run_id}/out/{name}/part-{i:03d}" for i in range(index["chunks"])],
                                       lineage=lineage, base=base, metrics=info.metrics)
            done[name] = f"{o['register']}@{v}"
        self.store.put_bytes(f"runs/{run_id}/registered.json", json.dumps(done).encode())
        self.store.delete([lock, f"runs/_open/{run_id}"])
        return done

    def resume(self, run_id: str, *, params: dict | None = None, gpu: str | None = None, max_hours: float | None = None) -> RunPlan:
        """A plan for a new run of the same job, code, params and inputs that starts from `run_id`'s last checkpoint."""
        f = self._files(run_id, ("job",))
        if not f.get("job"):
            raise SpecError(f"no run {run_id!r}")
        if not self.store.get_bytes(f"runs/{run_id}/ckpt/index.json"):
            raise SpecError(f"run {run_id} has no checkpoint (the job writes them to FORGE_CHECKPOINT_DIR)")
        old = f["job"]
        j = Job.from_dict(old["job"])
        if max_hours is not None:
            j.max_hours = max_hours
        return self._plan(j, old["project"], None, {**old["params"], **(params or {})}, gpu, resume_from=run_id, code_hash=old["code"],
                          inputs=old["inputs"], checked=old.get("checked"))

    # ------------------------------------------------------------------ the reconciler (cost-safety layer 4)

    def sync(self) -> dict:
        """Kill forge pods that should not be running; register finished runs; close what is settled."""
        now = time.time()
        report = {"killed": [], "registered": {}, "closed": []}
        for pod in self.compute.list_pods():
            if not pod.name.startswith(POD_PREFIX) or pod.name.startswith(SESSION_PREFIX):
                continue
            run_id = pod.name[len(POD_PREFIX):]
            f = self._files(run_id) if RUN_ID_RE.match(run_id) else {}
            reason = self._kill_reason(f, pod, now)
            if reason:
                self.compute.delete_pod(pod.id)
                report["killed"].append({"pod": pod.id, "run_id": run_id, "reason": reason})
        for key, _ in self.store.list("runs/_open/"):
            run_id = key.rsplit("/", 1)[-1]
            try:
                done = self.finalize(run_id)
            except SpecError:
                self.store.delete([key])
                continue
            if done:
                report["registered"][run_id] = done
            if self.store.get_bytes(key) is None:
                report["closed"].append(run_id)
        if self.can_serve:
            try:
                report["endpoints"] = self.serving.sync()
            except Exception as e:  # endpoints idle at 0 workers cost nothing: never let this block the pod checks
                report["endpoints"] = [{"action": "none", "reason": f"endpoint check failed: {e}"}]
        return report

    def _kill_reason(self, f: dict, pod: Pod, now: float) -> str | None:
        job, launch, st = f.get("job"), f.get("launch") or {}, f.get("status") or {}
        age = now - (pod.created_at or launch.get("created_at") or now)
        if not job:
            return "not a run Forge knows"
        if f.get("cancelled"):
            return "run was cancelled"
        if st.get("phase") in runner.FINAL:
            return f"run already ended ({st['phase']})"
        if launch.get("pod_id") and launch["pod_id"] != pod.id and age > 120:
            return "a second pod for the same run"
        if pod.status == "EXITED":
            return "pod stopped"
        deadline = launch.get("deadline_at")
        if deadline and now > deadline + GRACE_S + 300:
            return "past its deadline"
        hb = st.get("heartbeat_at")
        if hb is None and age > PROVISION_TIMEOUT_S:
            return f"never reported in {age / 60:.0f} min"
        if hb is not None and now - hb > HEARTBEAT_TIMEOUT_S:
            return f"no heartbeat for {(now - hb) / 60:.0f} min"
        return None

    def pods(self) -> list[dict]:
        """Forge pods alive on the account, with their run or pod session: all of them bill."""
        out = []
        for p in self.compute.list_pods():
            if p.name.startswith(SESSION_PREFIX):
                out.append({"pod": asdict(p), "run_id": None, "session_id": p.name[len(SESSION_PREFIX):], "phase": "pod session"})
            elif p.name.startswith(POD_PREFIX):
                rid = p.name[len(POD_PREFIX):]
                out.append({"pod": asdict(p), "run_id": rid,
                            "phase": ((self._files(rid, ("status",)).get("status") or {}).get("phase")) if RUN_ID_RE.match(rid) else None})
        return out

    # ------------------------------------------------------------------ serving (FORGE_PLAN §7)

    @property
    def can_serve(self) -> bool:
        return self._serving is not None or isinstance(self.compute, RunPodCompute)

    @property
    def serving(self) -> Serving:
        """RunPod Serverless, built on first use. Not available with --local (no free stand-in)."""
        if self._serving is None:
            if not isinstance(self.compute, RunPodCompute):
                raise SpecError("serving needs RunPod: it has no --local mode")
            # RUNPOD_SERVE_KEY is for the apps calling the endpoint; managing endpoints needs the full key.
            # Endpoints only get a read-only HF token (for gated base models), never HF_TOKEN.
            self._serving = Serving(self.store, self.registry, RunPodServerless(self.settings.get("RUNPOD_API_KEY")),
                                    self.settings.get("HF_TOKEN_READ"))
        return self._serving

    # ------------------------------------------------------------------ registry and storage

    def models(self) -> list[dict]:
        return self.registry.latest()

    def show(self, ref: str) -> dict:
        r = Ref.parse(ref if "://" in ref else f"model://{ref}")
        if r.scheme == "model":  # accept datasets too when shown by name
            try:
                return self.registry.resolve(r) | {"aliases": self.registry.aliases(r.target)}
            except SpecError:
                r = Ref.parse(str(r).replace("model://", "dataset://", 1))
        return self.registry.resolve(r) | {"aliases": self.registry.aliases(r.target)}

    def tag(self, ref: str, alias: str) -> None:
        m = self.show(ref)
        self.registry.tag(m["name"], m["version"], alias)

    def push(self, path: Path | str, name: str, kind: str = "dataset", meta: dict | None = None,
             base: str | None = None) -> tuple[int, bool]:
        if base and not base.startswith(("hf://", "model://")):
            raise SpecError(f"--base must be hf://org/model or model://name@v, got {base!r}")
        return self.registry.push(Path(path), name, kind, meta, base)

    def pull(self, ref: str, dest: Path | str) -> dict:
        m = self.show(ref)
        runner.unpack(self.registry.chunk_urls(m), Path(dest))
        return m

    def check(self) -> dict[str, str]:
        """Credentials and connectivity. Reads only."""
        out = {}
        try:
            self.store.list_dirs("runs/")
            out["store"] = f"ok ({self.store.name})"
        except Exception as e:
            out["store"] = f"FAILED: {e}"
        try:
            pods = self.compute.list_pods()
            bal = self.compute.balance() if hasattr(self.compute, "balance") else {}
            out["compute"] = f"ok ({self.compute.name}; {len(pods)} pods; balance {bal or 'n/a'})"
        except Exception as e:
            out["compute"] = f"FAILED: {e}"
        tok = self.settings.get("HF_TOKEN")
        if not tok:
            out["huggingface"] = "no HF_TOKEN (public models still work)"
        else:
            import httpx
            try:
                r = httpx.get("https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {tok}"}, timeout=20)
                out["huggingface"] = f"ok ({r.json().get('name')})" if r.status_code == 200 else f"FAILED: HTTP {r.status_code}"
            except Exception as e:
                out["huggingface"] = f"FAILED: {e}"
            if not self.settings.get("HF_TOKEN_READ"):
                out["huggingface"] += "; pods get this token: a read-only HF_TOKEN_READ is safer on Community hosts"
        return out
