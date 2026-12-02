#!/usr/bin/env python3
"""Forge runner: runs ON the GPU pod. Python standard library only.

bootstrap.sh starts it under a hard time limit and deletes the pod when it exits, whatever happens.
The runner reads its plan (pod.json) from a presigned URL. It never holds storage keys: every file it
reads or writes has its own presigned URL in the plan.

Phases written to status.json: setup -> running -> finalizing -> succeeded | failed | deadline | crashed.

The laptop side imports `pack`, `unpack` and the transfer helpers from this file, so the chunked-tar
format has exactly one implementation. Tests run this file on a laptop with file:// URLs.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK_BYTES = int(os.environ.get("FORGE_CHUNK_BYTES", 1 << 30))  # 1 GiB per object: well under R2's 5 GiB PUT limit
FINAL = ("succeeded", "failed", "deadline", "crashed", "cancelled")
LOG_CAP_BYTES = 50 << 20  # past this, job output still goes to the console but no longer into run.log
REPORT_EVERY_S = 15
KILL_GRACE_S = 20
# These come from the image. A lock file that pins another torch would download ~3 GB of CUDA wheels.
IMAGE_OWNED = re.compile(r"^\s*(torch|torchvision|torchaudio|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)\s*($|[=<>!~;\[@ ])", re.I)


# ----------------------------------------------------------------------------------------------
# Transfer: presigned http(s) URLs on a pod; file:// URLs in tests and in `forge --local`.

def _local_path(url: str) -> Path:
    return Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path))


def _retry(fn, what: str, tries: int = 6):
    for i in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 412, 416) or i == tries - 1:
                raise
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if i == tries - 1:
                raise
            err = e.__class__.__name__
        wait = min(30, 2 ** (i + 1))
        print(f"[forge] {what}: {err}, retry in {wait}s", file=sys.stderr, flush=True)
        time.sleep(wait)


def http_get(url: str) -> bytes | None:
    """The object's bytes, or None if it does not exist."""
    if url.startswith("file:"):
        p = _local_path(url)
        return p.read_bytes() if p.exists() else None

    def go():
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()
    try:
        return _retry(go, "GET")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def get_json(url: str) -> dict | None:
    data = http_get(url)
    return json.loads(data) if data else None


def http_put(url: str, data: bytes | Path) -> None:
    if url.startswith("file:"):
        p = _local_path(url)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        if isinstance(data, Path):
            shutil.copyfile(data, tmp)
        else:
            tmp.write_bytes(data)
        os.replace(tmp, p)
        return

    def go():
        if isinstance(data, Path):
            with open(data, "rb") as f:
                req = urllib.request.Request(url, data=f, method="PUT", headers={
                    "Content-Length": str(data.stat().st_size), "Content-Type": "application/octet-stream"})
                urllib.request.urlopen(req, timeout=600).close()
        else:
            req = urllib.request.Request(url, data=data, method="PUT", headers={"Content-Type": "application/octet-stream"})
            urllib.request.urlopen(req, timeout=120).close()
    _retry(go, "PUT")


def put_json(url: str, obj) -> None:
    http_put(url, json.dumps(obj, indent=1).encode())


# ----------------------------------------------------------------------------------------------
# Chunked tar: a directory (or one file) as part-000, part-001, ... of at most CHUNK_BYTES each,
# plus an index with every file's size and sha256. No compression: weights don't compress.

class _ChunkSink(io.RawIOBase):
    """Cuts the bytes written to it into chunk files and uploads each one to the next URL, in the background."""

    def __init__(self, urls: list[str], tmpdir: Path, chunk_bytes: int, parallel: int = 3):
        self.urls, self.tmpdir, self.chunk_bytes = urls, Path(tmpdir), chunk_bytes
        self.tmpdir.mkdir(parents=True, exist_ok=True)
        self.n = self.total = 0
        self.pool = ThreadPoolExecutor(parallel)
        self.disk = threading.Semaphore(parallel + 1)  # at most this many chunk files on disk at once
        self.futures = []
        self._open()

    def writable(self):
        return True

    def _open(self):
        self.disk.acquire()
        self.path = self.tmpdir / f"part-{self.n:03d}"
        self.f, self.size = open(self.path, "wb"), 0

    def write(self, b):
        mv, done = memoryview(b), 0
        while done < len(mv):
            if self.size == self.chunk_bytes:
                self._ship()
                self._open()
            k = min(self.chunk_bytes - self.size, len(mv) - done)
            self.f.write(mv[done:done + k])
            self.size += k
            done += k
        self.total += len(mv)
        return len(mv)

    def _ship(self):
        self.f.close()
        if self.n >= len(self.urls):
            raise RuntimeError(f"more than {len(self.urls)} chunks of {self.chunk_bytes >> 20} MiB: too big")
        url, path = self.urls[self.n], self.path
        self.n += 1

        def upload():
            try:
                http_put(url, path)
            finally:
                path.unlink(missing_ok=True)
                self.disk.release()
        self.futures.append(self.pool.submit(upload))
        for f in self.futures:  # surface a failed upload early instead of after the whole tar
            if f.done():
                f.result()

    def finish(self) -> int:
        self._ship()
        try:
            for f in self.futures:
                f.result()
        finally:
            self.pool.shutdown()
        return self.n


class _Hashing(io.RawIOBase):
    def __init__(self, f, h):
        self.f, self.h = f, h

    def readable(self):
        return True

    def readinto(self, b):
        n = self.f.readinto(b)
        if n:
            self.h.update(memoryview(b)[:n])
        return n


def file_list(src: Path) -> list[tuple[str, Path]]:
    src = Path(src)
    if src.is_file():
        return [(src.name, src)]
    return [(p.relative_to(src).as_posix(), p) for p in sorted(src.rglob("*")) if p.is_file()]


def pack(src: Path, urls: list[str], tmpdir: Path, chunk_bytes: int = 0) -> dict:
    """Upload a directory or a single file as a chunked tar. Returns its index."""
    sink = _ChunkSink(urls, tmpdir, chunk_bytes or CHUNK_BYTES)
    files = []
    try:
        with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            for rel, p in file_list(src):
                st = p.stat()
                info = tarfile.TarInfo(rel)
                info.size, info.mtime = st.st_size, int(st.st_mtime)
                info.mode = 0o755 if os.access(p, os.X_OK) else 0o644
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    tar.addfile(info, io.BufferedReader(_Hashing(f, h)))
                files.append({"path": rel, "size": st.st_size, "sha256": h.hexdigest()})
    except BaseException:
        sink.pool.shutdown(cancel_futures=True)
        raise
    chunks = sink.finish()
    index = {"format": "tar", "chunks": chunks, "bytes": sum(f["size"] for f in files), "files": files}
    if Path(src).is_file():
        index["single"] = Path(src).name
    return index


class _ChunkSource(io.RawIOBase):
    """Reads chunk URLs one after another as one stream; resumes a dropped connection with a Range request."""

    def __init__(self, urls: list[str]):
        self.urls, self.i, self.cur, self.offset = list(urls), 0, None, 0

    def readable(self):
        return True

    def _open(self):
        url = self.urls[self.i]
        if url.startswith("file:"):
            f = open(_local_path(url), "rb")
            f.seek(self.offset)
            return f
        req = urllib.request.Request(url, headers={"Range": f"bytes={self.offset}-"} if self.offset else {})
        return _retry(lambda: urllib.request.urlopen(req, timeout=120), "GET chunk")

    def readinto(self, b):
        for attempt in range(6):
            if self.i >= len(self.urls):
                return 0
            try:
                if self.cur is None:
                    self.cur = self._open()
                n = self.cur.readinto(b)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                if attempt == 5:
                    raise
                print(f"[forge] download interrupted ({e.__class__.__name__}), resuming", file=sys.stderr, flush=True)
                if self.cur:
                    self.cur.close()
                self.cur = None
                time.sleep(2 ** attempt)
                continue
            if n:
                self.offset += n
                return n
            self.cur.close()
            self.cur, self.i, self.offset = None, self.i + 1, 0
        return 0


def unpack(urls: list[str], dest: Path) -> None:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BufferedReader(_ChunkSource(urls), 1 << 20), mode="r|") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:  # pragma: no cover (Python < 3.11.4)
            tar.extractall(dest)


# ----------------------------------------------------------------------------------------------
# The run.

class Reporter:
    """Owns status.json, run.log and metrics.jsonl in R2; re-uploads them every 15 s (that is the heartbeat)."""

    def __init__(self, urls: dict, work: Path, base: dict):
        self.urls, self.work = urls, work
        self.log_path, self.metrics_path = work / "run.log", work / "metrics.jsonl"
        self.log_path.touch()
        self.status = dict(base)
        self.lock = threading.Lock()      # guards status + log file
        self.put_lock = threading.Lock()  # one upload round at a time, so an older status never lands after a newer one
        self.log_full = False
        self.t0 = time.time()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def log(self, msg: str):
        line = f"[forge {time.strftime('%H:%M:%S', time.gmtime())} +{time.time() - self.t0:.0f}s] {msg}\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        self.append(line.encode())

    def append(self, data: bytes):
        with self.lock:
            if self.log_full:
                return
            with open(self.log_path, "ab") as f:
                if f.tell() + len(data) > LOG_CAP_BYTES:
                    f.write(b"\n[forge] run.log reached 50 MB: the rest of the output is not kept\n")
                    self.log_full = True
                    return
                f.write(data)

    def set(self, phase: str | None = None, **fields):
        with self.lock:
            if phase:
                self.status["phase"] = phase
                self.status.setdefault("phases", {})[phase] = time.time()
            self.status.update(fields)
        self.flush()

    def flush(self):
        with self.put_lock:
            with self.lock:
                self.status["heartbeat_at"] = time.time()
                status = json.dumps(self.status, indent=1).encode()
                log = self.log_path.read_bytes()
            for url, data in ((self.urls["log_put"], log), (self.urls["status_put"], status)):
                try:
                    http_put(url, data)
                except Exception as e:  # a failed report must never kill the run; the next one retries
                    print(f"[forge] report failed: {e}", file=sys.stderr, flush=True)
            if self.metrics_path.exists():
                try:
                    http_put(self.urls["metrics_put"], self.metrics_path)
                except Exception:
                    pass

    def _loop(self):
        while not self._stop.wait(REPORT_EVERY_S):
            self.flush()

    def stop(self):
        self._stop.set()


class CheckpointSync:
    """Uploads FORGE_CHECKPOINT_DIR every few minutes, once it has stopped changing.

    Two slots (a, b): a new upload goes to the slot the index does not point at, and the index is
    switched only when the upload is complete. A crash mid-upload never damages the last good checkpoint.
    """

    def __init__(self, src: Path, plan: dict, every_s: float, tmp: Path, rep: Reporter):
        self.src, self.plan, self.every_s, self.tmp, self.rep = src, plan, every_s, tmp, rep
        self.slot, self.synced_sig, self.seen_sig, self.last_at = None, None, None, time.time()
        self._stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def signature(self):
        return tuple((rel, p.stat().st_size, p.stat().st_mtime_ns) for rel, p in file_list(self.src)) if self.src.exists() else ()

    def sync(self, force: bool = False) -> bool:
        with self.lock:
            sig = self.signature()
            if not sig or sig == self.synced_sig:
                return False
            if not force and sig != self.seen_sig:  # still being written: wait for it to settle
                self.seen_sig = sig
                return False
            slot = "b" if self.slot == "a" else "a"
            t = time.time()
            index = pack(self.src, self.plan["urls"][slot], self.tmp / "ckpt")
            if self.signature() != sig:
                self.rep.log("checkpoint changed while uploading; will retry")
                return False
            index.update(slot=slot, at=time.time())
            put_json(self.plan["index_put"], index)
            self.slot, self.synced_sig, self.last_at = slot, sig, time.time()
            self.rep.log(f"checkpoint synced: {len(index['files'])} files, {index['bytes'] / 1e6:.0f} MB in {time.time() - t:.0f}s")
            return True

    def _loop(self):
        while not self._stop.wait(60):
            if time.time() - self.last_at >= self.every_s:
                try:
                    self.sync()
                except Exception as e:
                    self.rep.log(f"checkpoint sync failed: {e}")

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()


def validate(kind: str, d: Path) -> str | None:
    """None if the directory is a valid output of this kind, else what is wrong."""
    names = [rel for rel, _ in file_list(d)] if d.exists() else []
    if not names:
        return "is empty"
    top = {n for n in names if "/" not in n}
    has = lambda *exts: any(n.endswith(exts) for n in names)
    if kind == "hf-model" and not ("config.json" in top and any(n.endswith(".safetensors") for n in top)):
        return "needs config.json and *.safetensors at its top level"
    if kind == "peft-adapter" and not ("adapter_config.json" in top and top & {"adapter_model.safetensors", "adapter_model.bin"}):
        return "needs adapter_config.json and adapter_model.safetensors at its top level"
    if kind == "dataset" and not has(".jsonl", ".json", ".parquet", ".csv"):
        return "needs .jsonl, .json, .parquet or .csv files"
    return None


def env_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", name).upper()


def last_metrics(path: Path) -> dict:
    """The last value seen for every key in the metrics file."""
    out = {}
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.update({k: v for k, v in rec.items() if isinstance(v, (int, float, str, bool))})
    return out


class Run:
    def __init__(self, plan: dict, work: Path):
        self.plan, self.work = plan, work
        self.local = os.environ.get("FORGE_LOCAL_POD") == "1"
        self.deadline = float(os.environ["FORGE_DEADLINE_AT"])
        self.py = sys.executable
        self.timings: dict[str, float] = {}
        self.owns_status = False
        self.in_setup = False
        self.rep = Reporter(plan["urls"], work, {
            "run_id": plan["run_id"], "job": plan["job"], "pod": os.environ.get("RUNPOD_POD_ID"),
            "deadline_at": self.deadline, "started_at": time.time(),
        })

    def sh(self, cmd, cwd=None, env=None, check=True) -> int:
        """Run a setup command; its output goes to the log."""
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             shell=isinstance(cmd, str), executable="/bin/bash" if isinstance(cmd, str) and os.name == "posix" else None)
        for line in p.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
            self.rep.append(line)
        rc = p.wait()
        if check and rc != 0:
            raise RuntimeError(f"command failed with exit {rc}: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}")
        return rc

    def timed(self, name, fn):
        t = time.time()
        out = fn()
        self.timings[name] = round(time.time() - t, 1)
        return out

    # --- setup steps

    def install_deps(self, code: Path):
        if self.local:
            self.rep.log("local pod: dependency install skipped")
            return
        if not shutil.which("uv"):
            self.sh("curl -LsSf https://astral.sh/uv/install.sh | sh")
            os.environ["PATH"] = f"{Path.home() / '.local/bin'}{os.pathsep}{os.environ['PATH']}"
        req = None
        if (code / "uv.lock").exists() and (code / "pyproject.toml").exists():
            req = self.work / "req-lock.txt"
            self.sh(["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "--no-dev", "-q", "-o", str(req)], cwd=code)
        elif (code / "requirements.txt").exists():
            req = code / "requirements.txt"
        if not req:
            self.rep.log("no uv.lock or requirements.txt: nothing to install")
            return
        kept, dropped = [], []
        for line in req.read_text().splitlines():
            (dropped if IMAGE_OWNED.match(line) else kept).append(line)
        (self.work / "req.txt").write_text("\n".join(kept) + "\n")
        if dropped:
            self.rep.log("from the image, not installed: " + ", ".join(re.split(r"[=<>!~;\[@ ]", d.strip())[0] for d in dropped))
        cons = self.work / "constraints.txt"
        torch_v = subprocess.run([self.py, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
        cons.write_text(f"torch=={torch_v.stdout.strip()}\n" if torch_v.returncode == 0 else "")
        self.sh(["uv", "pip", "install", "-q", "--python", self.py, "--break-system-packages",
                 "-c", str(cons), "-r", str(self.work / "req.txt")])

    def fetch_inputs(self) -> dict[str, str]:
        paths = {}
        for name, spec in self.plan["inputs"].items():
            dest = self.work / "inputs" / name
            t = time.time()
            if spec["type"] == "hf":
                self.download_hf(spec, dest)
                paths[name] = str(dest)
            else:
                unpack(spec["urls"], dest)
                paths[name] = str(dest / spec["single"]) if spec.get("single") else str(dest)
            size = sum(p.stat().st_size for _, p in file_list(dest)) if dest.exists() else 0
            secs = max(time.time() - t, 0.01)
            self.timings[f"input_{name}_s"] = round(secs, 1)
            self.rep.log(f"input {name}: {size / 1e6:.0f} MB in {secs:.1f}s ({size / 1e6 / secs:.0f} MB/s)")
        return paths

    def download_hf(self, spec: dict, dest: Path):
        if self.local:
            raise RuntimeError("hf:// inputs need a real pod (they are not downloaded in local mode)")
        if subprocess.run([self.py, "-c", "import huggingface_hub"], capture_output=True).returncode != 0:
            self.sh(["uv", "pip", "install", "-q", "--python", self.py, "--break-system-packages", "huggingface_hub"])
        args = json.dumps({"repo_id": spec["repo"], "revision": spec.get("revision"), "local_dir": str(dest),
                           "allow_patterns": spec.get("include") or None, "repo_type": spec.get("repo_type", "model")})
        self.sh([self.py, "-c", "import json,sys; from huggingface_hub import snapshot_download; "
                 "snapshot_download(**json.loads(sys.argv[1]))", args])

    # --- the job

    def run_job(self, env: dict, code: Path) -> tuple[int, bool]:
        """(exit code, hit the deadline)"""
        posix = os.name == "posix"
        p = subprocess.Popen(self.plan["command"], shell=True, cwd=code, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=posix, executable="/bin/bash" if posix else None)

        def pump():
            fd = p.stdout.fileno()
            while True:
                data = os.read(fd, 65536)
                if not data:
                    break
                sys.stdout.buffer.write(data)
                sys.stdout.flush()
                self.rep.append(data)
        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        hit = False
        while p.poll() is None:
            if time.time() >= self.deadline:
                hit = True
                self.rep.log("deadline reached: stopping the job")
                self.kill(p, signal.SIGTERM if posix else None)
                try:
                    p.wait(KILL_GRACE_S)
                except subprocess.TimeoutExpired:
                    self.kill(p, signal.SIGKILL if posix else None)
                break
            time.sleep(1)
        rc = p.wait()
        reader.join(10)
        return rc, hit

    def _setup_watchdog(self):
        while self.in_setup:
            if time.time() >= self.deadline:
                self.rep.log("deadline reached during setup: giving up")
                self.rep.set("deadline", error="deadline reached during setup", ended_at=time.time(), timings=self.timings)
                os._exit(1)  # bootstrap.sh then deletes the pod
            time.sleep(5)

    @staticmethod
    def kill(p, sig):
        try:
            if sig is not None:
                os.killpg(p.pid, sig)  # the whole process group: the shell and everything the job started
            else:  # Windows (local mode only): kill the tree, not just the shell
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    # --- main

    def main(self) -> int:
        plan, work = self.plan, self.work
        prev = get_json(plan["urls"]["status_get"]) or {}
        if prev.get("phase") in FINAL:
            print(f"[forge] run already ended ({prev['phase']}) before this container start: nothing to do", flush=True)
            return 0
        self.owns_status = True
        if prev.get("phase") not in (None, "provisioning"):
            self.rep.log_path.write_bytes(http_get(plan["urls"]["log_get"]) or b"")  # keep the earlier container's log
            # The container restarted mid-run (host reboot, OOM-killed container...). Starting over would
            # silently double the cost: end the run; `forge resume` continues from the last checkpoint.
            self.rep.status.update({k: v for k, v in prev.items() if k not in ("phase", "heartbeat_at")})
            self.rep.set("crashed", error=f"the container restarted during '{prev.get('phase')}'")
            return 1
        self.rep.start()
        self.in_setup = True
        threading.Thread(target=self._setup_watchdog, daemon=True).start()
        self.rep.set("setup")
        self.rep.log(f"run {plan['run_id']} ({plan['job']}) on pod {os.environ.get('RUNPOD_POD_ID')}, "
                     f"deadline in {(self.deadline - time.time()) / 60:.0f} min")
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=30)
            if gpu.returncode == 0:
                self.rep.set(gpu=gpu.stdout.strip())
                self.rep.log(f"GPU: {gpu.stdout.strip()}")
        except (OSError, subprocess.TimeoutExpired):
            pass

        code = work / "code"
        self.timed("code_s", lambda: unpack(plan["code"]["urls"], code))
        self.timed("deps_s", lambda: self.install_deps(code))
        input_paths = self.timed("inputs_s", self.fetch_inputs)

        ckpt_dir = work / "checkpoint"
        ckpt_dir.mkdir(exist_ok=True)
        if plan["checkpoint"].get("restore_urls"):
            self.timed("restore_s", lambda: unpack(plan["checkpoint"]["restore_urls"], ckpt_dir))
            self.rep.log(f"checkpoint restored from {plan['checkpoint'].get('restore_from')}")

        env = dict(os.environ)
        for k in ("FORGE_PLAN_URL", "FORGE_RUNNER_URL", "FORGE_BOOT_URL", "RUNPOD_API_KEY"):
            env.pop(k, None)  # the job has no business with these
        bin_dir = work / "bin"
        bin_dir.mkdir(exist_ok=True)
        if os.name == "posix" and not (bin_dir / "python").exists():
            (bin_dir / "python").symlink_to(self.py)  # `python` = the interpreter the deps went into
        (work / "lib").mkdir(exist_ok=True)
        if plan.get("runtime_url"):
            rt = http_get(plan["runtime_url"])
            if rt:
                (work / "lib" / "forge_runtime.py").write_bytes(rt)
        (work / "params.json").write_text(json.dumps(plan["params"]))
        out_dirs = {}
        for name in plan["outputs"]:
            out_dirs[name] = work / "outputs" / name
            out_dirs[name].mkdir(parents=True, exist_ok=True)
        env.update(plan.get("env") or {})
        env.update({
            "FORGE_RUN_ID": plan["run_id"], "FORGE_JOB": plan["job"], "FORGE_PARAMS": json.dumps(plan["params"]),
            "FORGE_PARAMS_FILE": str(work / "params.json"), "FORGE_CHECKPOINT_DIR": str(ckpt_dir),
            "FORGE_METRICS_FILE": str(self.rep.metrics_path), "PYTHONUNBUFFERED": "1",
            "PATH": f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(work / "lib"), env.get("PYTHONPATH")])),
            "FORGE_INPUTS": json.dumps(input_paths), "FORGE_OUTPUTS": json.dumps({k: str(v) for k, v in out_dirs.items()}),
        })
        env.update({f"FORGE_INPUT_{env_name(k)}": v for k, v in input_paths.items()})
        env.update({f"FORGE_OUTPUT_{env_name(k)}": str(v) for k, v in out_dirs.items()})
        if plan.get("setup"):
            self.rep.log(f"setup command: {plan['setup']}")
            self.timed("setup_cmd_s", lambda: self.sh(plan["setup"], cwd=code, env=env))

        if time.time() >= self.deadline:
            self.rep.log("deadline reached during setup")
            self.rep.set("deadline", timings=self.timings)
            return 1

        self.in_setup = False
        ckpt = CheckpointSync(ckpt_dir, plan["checkpoint"], plan["checkpoint"].get("every_s", 600), work / "tmp", self.rep)
        ckpt.start()
        self.rep.set("running", timings=self.timings)
        self.rep.log(f"$ {plan['command']}")
        t = time.time()
        rc, hit = self.run_job(env, code)
        self.timings["job_s"] = round(time.time() - t, 1)
        ckpt.stop()
        self.rep.log(f"job ended: exit {rc}{' (deadline)' if hit else ''} after {self.timings['job_s']:.0f}s")
        self.rep.set("finalizing", rc=rc, timings=self.timings, metrics=last_metrics(self.rep.metrics_path))

        if rc != 0 or hit:
            try:
                ckpt.sync(force=True)  # keep what a resume needs; skip outputs, they are not trustworthy
            except Exception as e:
                self.rep.log(f"final checkpoint sync failed: {e}")
            self.rep.set("deadline" if hit else "failed", ended_at=time.time(), timings=self.timings)
            return 1

        outputs, problems = {}, []
        for name, spec in plan["outputs"].items():
            err = validate(spec["kind"], out_dirs[name])
            if err:
                problems.append(f"output '{name}' ({spec['kind']}) {err}")
        if problems:
            for p in problems:
                self.rep.log(p)
            ckpt.sync(force=True)
            self.rep.set("failed", error="; ".join(problems), ended_at=time.time())
            return 1
        t = time.time()
        for name, spec in plan["outputs"].items():
            index = pack(out_dirs[name], spec["urls"], work / "tmp" / name)
            meta = out_dirs[name] / "forge.json"
            if meta.exists():
                try:
                    index["meta"] = json.loads(meta.read_text())
                except ValueError:
                    self.rep.log(f"output {name}: forge.json is not valid JSON, ignored")
            put_json(spec["index_put"], index)
            outputs[name] = {"kind": spec["kind"], "bytes": index["bytes"], "files": len(index["files"]), "chunks": index["chunks"]}
            self.rep.log(f"output {name}: {len(index['files'])} files, {index['bytes'] / 1e6:.0f} MB uploaded")
        self.timings["upload_s"] = round(time.time() - t, 1)
        self.rep.set("succeeded", outputs=outputs, ended_at=time.time(), timings=self.timings)
        return 0


def main() -> int:
    plan = get_json(os.environ["FORGE_PLAN_URL"])
    if not plan:
        print("[forge] cannot read the run plan", flush=True)
        return 1
    work = Path(os.environ.get("FORGE_WORK_ROOT", "/tmp")) / f"forge-{plan['run_id']}"
    shutil.rmtree(work, ignore_errors=True)  # a restarted container starts clean
    (work / "tmp").mkdir(parents=True)
    run = Run(plan, work)
    try:
        return run.main()
    except BaseException as e:
        run.owns_status = True
        run.rep.log("runner error:\n" + traceback.format_exc())
        run.rep.set("crashed", error=f"{e.__class__.__name__}: {e}"[:500], ended_at=time.time(), timings=run.timings)
        return 1
    finally:
        if run.owns_status:
            run.rep.stop()
            run.rep.flush()


if __name__ == "__main__":
    sys.exit(main())
