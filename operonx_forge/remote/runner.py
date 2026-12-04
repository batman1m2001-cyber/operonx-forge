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
            gpu = self.work / "gpu.jsonl"
            if gpu.exists() and self.urls.get("gpu_put"):
                try:
                    http_put(self.urls["gpu_put"], gpu)
                except Exception:
                    pass

    def _loop(self):
        while not self._stop.wait(REPORT_EVERY_S):
            self.flush()

    def stop(self):
        self._stop.set()


GPU_FIELDS = ["utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu"]
GPU_EVERY_S = 5


class GpuSampler:
    """nvidia-smi every 5 s into gpu.jsonl ({t, gpus: [{field: value}]}, the pod agent's shape); the Reporter uploads it.
    Silent and off where there is no nvidia-smi (local runs, `forge check`)."""

    def __init__(self, path: Path):
        self.path = path
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        if shutil.which("nvidia-smi"):
            self.thread.start()

    def sample(self) -> dict | None:
        q = ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"]
        out = subprocess.run(q, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        gpus = []
        for line in out:
            vals = []
            for v in line.split(","):
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(None)  # "[N/A]" (power on some cards)
            gpus.append(dict(zip(GPU_FIELDS, vals)))
        return {"t": round(time.time(), 1), "gpus": gpus} if gpus else None

    def _loop(self):
        while not self._stop.is_set():
            try:
                s = self.sample()
                if s:
                    with open(self.path, "a") as f:
                        f.write(json.dumps(s) + "\n")
            except Exception:
                pass
            self._stop.wait(GPU_EVERY_S)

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


# --- what an output must contain (docs/CONVENTION.md §4, §5). Used on the pod before upload and by `forge push`.

# Training leftovers and pickles never belong in an output: they bloat it, and pickles run code when loaded.
FORBIDDEN = re.compile(r"(^|/)checkpoint-\d+/|(^|/)(optimizer|scheduler)\.|(^|/)rng_state|(^|/)trainer_state\.json$"
                       r"|\.(bin|pt|pth|ckpt|pkl|pickle)$", re.I)
TOKENIZER_FILES = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json"}
DATASET_FORMATS = ("chat", "text", "preference", "retrieval", "custom")
DATASET_SPLITS = ("train.jsonl", "eval.jsonl", "test.jsonl")
VALIDATE_ROWS = 100_000  # rows checked per split; a bigger split is checked up to here
ROLES = ("system", "user", "assistant", "tool")


def validate(kind: str, d: Path) -> str | None:
    """None if `d` is a valid output of this kind, else what is wrong."""
    d = Path(d)
    if d.is_file():
        return f"must be a folder, not the single file {d.name}"
    names = [rel for rel, _ in file_list(d)] if d.exists() else []
    if not names:
        return "is empty"
    bad = [n for n in names if FORBIDDEN.search(n)]
    if bad:
        return ("contains training leftovers or pickle files, which never belong in an output: "
                + ", ".join(bad[:5]) + (f" and {len(bad) - 5} more" if len(bad) > 5 else ""))
    top = {n for n in names if "/" not in n}
    if kind == "hf-model":
        if "config.json" not in top or not any(n.endswith(".safetensors") for n in top):
            return "needs config.json and *.safetensors at its top level"
        if not top & TOKENIZER_FILES:
            return "needs its tokenizer (tokenizer.json, tokenizer.model or tokenizer_config.json) at its top level"
    elif kind == "peft-adapter":
        if not {"adapter_config.json", "adapter_model.safetensors"} <= top:
            return "needs adapter_config.json and adapter_model.safetensors at its top level"
    elif kind == "dataset":
        return validate_dataset(d, top)
    return None


def validate_dataset(d: Path, top: set[str]) -> str | None:
    if "dataset.json" not in top:
        return "needs a dataset.json card ({\"format\": ..., \"description\": ...}) at its top level"
    try:
        card = json.loads((d / "dataset.json").read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return f"dataset.json is not valid JSON: {e}"
    if not isinstance(card, dict):
        return "dataset.json must be a JSON object"
    fmt = card.get("format")
    if fmt not in DATASET_FORMATS:
        return f"dataset.json: format must be one of {', '.join(DATASET_FORMATS)}, not {fmt!r}"
    if not isinstance(card.get("description"), str) or not card["description"].strip():
        return "dataset.json: description is required"
    if fmt == "custom":
        return None if card.get("schema") else "dataset.json: a custom dataset must describe its files in schema"
    if "train.jsonl" not in top:
        return "needs train.jsonl at its top level"
    extra = sorted(n for n in top if n.endswith(".jsonl") and n not in DATASET_SPLITS)
    if extra:
        return f"unknown split files {extra}: the splits are {', '.join(DATASET_SPLITS)}"
    check = ROW_CHECKS[fmt]
    for split in DATASET_SPLITS:
        if split not in top:
            continue
        rows = 0
        try:
            with open(d / split, encoding="utf-8") as f:
                for i, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    rows += 1
                    if rows > VALIDATE_ROWS:
                        break
                    try:
                        row = json.loads(line)
                    except ValueError:
                        return f"{split} line {i}: not valid JSON"
                    err = check(row) if isinstance(row, dict) else "not a JSON object"
                    if not err and "id" in row and not isinstance(row["id"], str):
                        err = "id must be a string"
                    if not err and "meta" in row and not isinstance(row["meta"], dict):
                        err = "meta must be an object"
                    if err:
                        return f"{split} line {i}: {err} ({fmt} format)"
        except UnicodeDecodeError:
            return f"{split} is not UTF-8"
        if rows == 0:
            return f"{split} is empty"
    return None


def _messages(m, where: str) -> str | None:
    if not isinstance(m, list) or not m:
        return f"{where} must be a non-empty list of messages"
    for j, x in enumerate(m):
        if not isinstance(x, dict) or x.get("role") not in ROLES:
            return f"{where}[{j}].role must be one of {', '.join(ROLES)}"
        if not isinstance(x.get("content"), str):
            return f"{where}[{j}].content must be a string"
    return None


def _row_chat(r: dict) -> str | None:
    err = _messages(r.get("messages"), "messages")
    if err:
        return err
    roles = [x["role"] for x in r["messages"]]
    if "user" not in roles:
        return "messages need at least one user turn"
    if roles[-1] != "assistant":
        return "the last message must be from the assistant"
    return None


def _row_text(r: dict) -> str | None:
    return None if isinstance(r.get("text"), str) and r["text"].strip() else 'needs a non-empty "text" string'


def _row_preference(r: dict) -> str | None:
    for k in ("prompt", "chosen", "rejected"):
        err = _messages(r.get(k), k)
        if err:
            return err
    if r["prompt"][-1]["role"] != "user":
        return "prompt must end with a user message"
    for k in ("chosen", "rejected"):
        if any(x["role"] != "assistant" for x in r[k]):
            return f"{k} must contain only assistant messages"
    return None


def _row_retrieval(r: dict) -> str | None:
    if not isinstance(r.get("query"), str) or not r["query"].strip():
        return 'needs a non-empty "query" string'
    pos, neg = r.get("pos"), r.get("neg", [])
    if not isinstance(pos, list) or not pos or not all(isinstance(x, str) for x in pos):
        return '"pos" must be a non-empty list of strings'
    if not isinstance(neg, list) or not all(isinstance(x, str) for x in neg):
        return '"neg" must be a list of strings'
    return None


ROW_CHECKS = {"chat": _row_chat, "text": _row_text, "preference": _row_preference, "retrieval": _row_retrieval}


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
        if self.local and (plan.get("env") or {}).get("FORGE_LOCAL_PYTHON"):
            # `forge check`: the job runs in the project's own environment, not the one forge itself runs in
            # (the same only when forge was started from inside the project's venv)
            self.py = plan["env"]["FORGE_LOCAL_PYTHON"]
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
        py = self.py
        if self.local:
            # `forge check` runs locally with the project's own environment, which has huggingface_hub
            # (transformers depends on it); never install anything into a local interpreter
            py = (self.plan.get("env") or {}).get("FORGE_LOCAL_PYTHON") or os.environ.get("FORGE_LOCAL_PYTHON")
            if not py or subprocess.run([py, "-c", "import huggingface_hub"], capture_output=True).returncode != 0:
                raise RuntimeError("hf:// inputs in local mode need the project's environment with huggingface_hub "
                                   "(`forge check` provides it); plain --local runs can't download them")
        elif subprocess.run([py, "-c", "import huggingface_hub"], capture_output=True).returncode != 0:
            self.sh(["uv", "pip", "install", "-q", "--python", py, "--break-system-packages", "huggingface_hub"])
        args = json.dumps({"repo_id": spec["repo"], "revision": spec.get("revision"), "local_dir": str(dest),
                           "allow_patterns": spec.get("include") or None, "repo_type": spec.get("repo_type", "model")})
        self.sh([py, "-c", "import json,sys; from huggingface_hub import snapshot_download; "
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
        GpuSampler(self.work / "gpu.jsonl").start()  # GPU use over the run (U4); after a container restart it starts over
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
            # `python` = the interpreter the deps went into. A shim, not a symlink: a venv's python is found
            # through pyvenv.cfg beside the path it was started from, so a link to .venv/bin/python loses the venv
            shim = bin_dir / "python"
            shim.write_text(f'#!/bin/sh\nexec "{self.py}" "$@"\n')
            shim.chmod(0o755)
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
