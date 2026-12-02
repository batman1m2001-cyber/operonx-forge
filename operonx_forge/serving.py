"""Serving: a registry version behind an OpenAI-compatible RunPod Serverless vLLM endpoint (FORGE_PLAN §7).

    volume    one RunPod global volume "forge-models", mounted on every worker at /runpod-volume
              (first 100 GB free; no datacenter pinning)
    endpoint  stock worker-vllm image; its start command is wrapped: if the version is not on the volume
              yet, copy it from R2 (presigned URLs), then start the worker as usual
    smoke     one request through the queue right after `up`: it does the copy and proves the model loads;
              on failure the endpoint is set to max 0 workers
    record    serve/<name>.json in the store (the source of truth for deployments)

Model weights never leave our storage (R2 -> RunPod volume). Adapters run as LoRA on their base model,
which the worker downloads by name (public HF model, cached on the volume by worker-vllm).
Facts behind each choice are in docs/FINDINGS.md ("Serving").
"""
from __future__ import annotations

import hashlib
import io
import json
import secrets
import tarfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import httpx

from .client import WAKE_INPUT, RunPodRuntime, ServeError, wait_for_job, wake  # noqa: F401 (re-exported)
from .registry import Registry
from .remote import runner
from .spec import NAME_RE, SpecError

REMOTE = Path(__file__).parent / "remote"
WORKER_IMAGE = "runpod/worker-v1-vllm:v2.32.1"   # vLLM 0.34; verified in spike S6 (2026-12-01)
WORKER_ENTRYPOINT = "exec python3 /src/main.py"   # the image's own ENTRYPOINT (Docker Hub config, 2026-12-01)
VOLUME_NAME = "forge-models"
VOLUME_ROOT = "/runpod-volume/forge"
DEFAULT_POOLS = ["AMPERE_16", "AMPERE_24"]
DEFAULT_IDLE_S = 60
SMOKE_TIMEOUT_S = 15 * 60
INIT_TIMEOUT_S = 900
URL_TTL_S = 7 * 24 * 3600
# worker-vllm puts the HF download cache and vLLM's compile cache on any mounted volume (BASE_PATH=/runpod-volume).
# On a global volume the HF cache breaks: its snapshot links come back as empty files, and the second worker
# died on an empty config.json (2026-12-01). Keep both caches on the worker's own disk; only our files go on
# the volume. Setting them in the endpoint env was not enough: vLLM still read /runpod-volume/huggingface-cache/hub
# (HF_HUB_CACHE, which wins over HF_HOME, is set outside the image), so the start command exports them last.
LOCAL_CACHES = {"HF_HOME": "/root/.cache/huggingface/hub", "HF_HUB_CACHE": "/root/.cache/huggingface/hub",
                "HUGGINGFACE_HUB_CACHE": "/root/.cache/huggingface/hub",
                "HF_DATASETS_CACHE": "/root/.cache/huggingface/datasets", "VLLM_CACHE_ROOT": "/root/.cache/vllm"}
LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)  # what vLLM accepts as max_lora_rank
SERVABLE = ("hf-model", "peft-adapter")

_EXPORTS = " ".join(f"{k}={v}" for k, v in LOCAL_CACHES.items())
# The worker's start command. The copy runs only when the version is not on the volume yet.
START_SH = f"""set -e
echo "[forge] cache env before: HF_HOME=${{HF_HOME:-}} HF_HUB_CACHE=${{HF_HUB_CACHE:-}} VLLM_CACHE_ROOT=${{VLLM_CACHE_ROOT:-}}"
export {_EXPORTS}
if [ ! -f "$FORGE_MODEL_DIR/.forge-complete" ]; then
  python3 -c 'import os, urllib.request as u; open("/tmp/forge-fetch.py", "wb").write(u.urlopen(os.environ["FORGE_FETCH_SCRIPT"], timeout=120).read())'
  python3 /tmp/forge-fetch.py
fi
{WORKER_ENTRYPOINT}
"""


@dataclass
class Deployment:
    name: str
    model: str                      # "name@v"
    kind: str
    base: str | None                # adapters: the HF id of the base model
    model_dir: str                  # where the version sits on the volume
    endpoint_id: str | None = None
    endpoint_name: str | None = None
    volume_id: str | None = None
    pools: list[str] = field(default_factory=lambda: list(DEFAULT_POOLS))
    max_workers: int = 1
    idle_s: int = DEFAULT_IDLE_S
    max_model_len: int = 4096
    status: str = "new"             # new | ready | failed | down
    error: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    @property
    def base_url(self) -> str | None:
        return f"https://api.runpod.ai/v2/{self.endpoint_id}/openai/v1" if self.endpoint_id else None

    def resources_yaml(self) -> str:
        return (f"llm:{self.name}:\n  api_type: openai\n  base_url: {self.base_url}\n"
                f"  api_key: ${{RUNPOD_SERVE_KEY}}\n  model: {self.name}\n")

    def to_dict(self) -> dict:
        return asdict(self) | {"base_url": self.base_url}

    @classmethod
    def from_json(cls, data) -> "Deployment":
        """Ignores fields older records carry that are gone now (always_on, removed 2026-12-01)."""
        raw = json.loads(data)
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


@dataclass
class ServePlan:
    """What `up` would do. Building it creates nothing."""
    deployment: Deployment
    model_bytes: int
    volume_needed: bool             # the global volume gets created
    pool_prices: dict[str, float]   # $/h per worker
    max_burn_per_h: float           # all max_workers busy on the priciest pool
    smoke_worst_usd: float
    update: bool                    # an existing endpoint gets patched


# ---------------------------------------------------------------- RunPod (a fake in tests)

class ServerlessAPI(Protocol):
    def pool_prices(self) -> dict[str, float]: ...
    def create(self, body: dict) -> dict: ...
    def update(self, endpoint_id: str, body: dict) -> dict: ...
    def get(self, endpoint_id: str) -> dict | None: ...
    def list(self) -> list[dict]: ...
    def delete(self, endpoint_id: str) -> None: ...
    def health(self, endpoint_id: str) -> dict: ...
    def run(self, endpoint_id: str, inp: dict) -> str: ...
    def job(self, endpoint_id: str, job_id: str) -> dict: ...
    def cancel(self, endpoint_id: str, job_id: str) -> None: ...
    def models(self, endpoint_id: str) -> list[str]: ...
    def chat(self, endpoint_id: str, model: str, messages: list[dict], **kw) -> str: ...
    def volumes(self) -> list[dict]: ...
    def create_volume(self, name: str) -> dict: ...


class RunPodServerless(RunPodRuntime):
    """Request routes (from RunPodRuntime) plus endpoint and volume management (needs the full key)."""

    def __init__(self, api_key: str):
        super().__init__(api_key)
        self.rest = httpx.Client(base_url="https://api.runpod.io/v2", headers={"Authorization": f"Bearer {api_key}"}, timeout=60)

    def _pages(self, path: str, key: str) -> list[dict]:
        out, cursor = [], None
        while True:
            data = self._ok(self._call(self.rest, "GET", path, params={"cursor": cursor} if cursor else None))
            out += data.get(key, [])
            page = data.get("pagination") or {}
            if not page.get("hasNextPage"):
                return out
            cursor = page.get("nextCursor")

    def pool_prices(self) -> dict[str, float]:
        data = self._ok(self._call(self.rest, "GET", "/catalog/gpus",
                                   params={"product": "SERVERLESS", "include": "AVAILABILITY"}))
        out: dict[str, float] = {}
        for g in data.get("gpus", []):
            pool, price = g.get("pool"), (g.get("price") or {}).get("serverless")
            if pool and price:
                out[pool] = max(out.get(pool, 0), float(price))
        return out

    def create(self, body):
        return self._ok(self._call(self.rest, "POST", "/serverless", json=body, safe_to_repeat=False))

    def update(self, endpoint_id, body):
        return self._ok(self._call(self.rest, "PATCH", f"/serverless/{endpoint_id}", json=body))

    def get(self, endpoint_id):
        r = self._call(self.rest, "GET", f"/serverless/{endpoint_id}")
        return None if r.status_code == 404 else self._ok(r)

    def list(self):
        return self._pages("/serverless", "endpoints")

    def delete(self, endpoint_id):
        """Scale to 0, then delete. RunPod answers 400 while a worker still runs (S6): retry for ~3 min."""
        self._call(self.rest, "PATCH", f"/serverless/{endpoint_id}", json={"workers": {"min": 0, "max": 0}})
        last = None
        for _ in range(18):
            r = self._call(self.rest, "DELETE", f"/serverless/{endpoint_id}")
            if r.status_code < 300 or r.status_code == 404:
                return
            last = f"HTTP {r.status_code} {r.text[:200]}"
            time.sleep(10)
        raise ServeError(f"could not delete endpoint {endpoint_id} (it is set to 0 workers, so it costs nothing): {last}")

    def volumes(self):
        return self._pages("/global-volumes", "globalVolumes")

    def create_volume(self, name):
        return self._ok(self._call(self.rest, "POST", "/global-volumes", json={"name": name}, safe_to_repeat=False))


# ---------------------------------------------------------------- the service

def lora_rank_cap(r: int) -> int:
    return next((x for x in LORA_RANKS if x >= r), LORA_RANKS[-1])


def _hf_base(m: dict) -> str | None:
    """`hf://org/repo@rev` -> `org/repo` (vLLM takes the repo id); None when the base is not on HF."""
    base = m.get("base") or ""
    return base.removeprefix("hf://").split("@")[0] if base.startswith("hf://") else None


class Serving:
    def __init__(self, store, registry: Registry, api: ServerlessAPI, hf_read_token: str = ""):
        self.store, self.registry, self.api = store, registry, api
        self.hf_token = hf_read_token  # only for gated base models; never a write token

    # --- records

    def _key(self, name: str) -> str:
        return f"serve/{name}.json"

    def get(self, name: str) -> Deployment | None:
        data = self.store.get_bytes(self._key(name))
        return Deployment.from_json(data) if data else None

    def _save(self, d: Deployment) -> None:
        d.updated_at = time.time()
        self.store.put_bytes(self._key(d.name), json.dumps(asdict(d), indent=1).encode())

    def list(self) -> list[Deployment]:
        out = []
        for key, _ in self.store.list("serve/"):
            if key.endswith(".json") and key.count("/") == 1:
                out.append(Deployment.from_json(self.store.get_bytes(key)))
        return sorted(out, key=lambda d: d.name)

    # --- plan / up

    def _volume(self) -> dict | None:
        return next((v for v in self.api.volumes() if v.get("name") == VOLUME_NAME), None)

    def plan(self, name: str, model: str | None = None, *, pools: list[str] | None = None, max_workers: int | None = None,
             idle_s: int | None = None, max_model_len: int | None = None) -> ServePlan:
        if not NAME_RE.match(name):
            raise SpecError(f"bad serve name {name!r} (lowercase letters, digits, . _ -)")
        prev = self.get(name)
        if not model and not prev:
            raise SpecError(f"no deployment {name!r} yet: give --model")
        ref = model or prev.model
        m = self.registry.resolve(ref if "://" in ref else f"model://{ref}")
        if m["kind"] not in SERVABLE:
            raise SpecError(f"{m['name']}@{m['version']} is a {m['kind']}: only {', '.join(SERVABLE)} can be served")
        base = None
        if m["kind"] == "peft-adapter":
            base = _hf_base(m)
            if not base:
                raise SpecError(f"{m['name']}@{m['version']}: an adapter needs an hf:// base to be served "
                                f"(has {m.get('base') or 'none'}; `forge push --base hf://org/model` sets it)")
        live = prev if prev and prev.status != "down" else None
        d = Deployment(
            name=name, model=f"{m['name']}@{m['version']}", kind=m["kind"], base=base,
            model_dir=f"{VOLUME_ROOT}/{m['name']}/{m['content_sha'][:16]}",
            endpoint_id=live.endpoint_id if live else None, endpoint_name=live.endpoint_name if live else None,
            pools=pools or (prev.pools if prev else list(DEFAULT_POOLS)),
            max_workers=max_workers if max_workers is not None else (prev.max_workers if prev else 1),
            idle_s=idle_s if idle_s is not None else (prev.idle_s if prev else DEFAULT_IDLE_S),
            max_model_len=max_model_len if max_model_len is not None else (prev.max_model_len if prev else 4096),
            created_at=prev.created_at if prev else time.time(),
        )
        if d.max_workers < 1:
            raise SpecError("max workers must be at least 1")
        prices = self.api.pool_prices()
        unknown = [p for p in d.pools if p not in prices]
        if unknown:
            raise SpecError(f"unknown serverless pools {unknown}; known: {', '.join(sorted(prices))}")
        top = max(prices[p] for p in d.pools)
        vol = self._volume()
        d.volume_id = vol["id"] if vol else None
        return ServePlan(
            deployment=d, model_bytes=m["bytes"], volume_needed=vol is None,
            pool_prices={p: prices[p] for p in d.pools}, max_burn_per_h=round(top * d.max_workers, 3),
            # one worker for the whole smoke timeout (copy + vLLM start), then its idle timeout
            smoke_worst_usd=round(top * (SMOKE_TIMEOUT_S + d.idle_s) / 3600, 3), update=bool(d.endpoint_id))

    def _bin_url(self, name: str) -> str:
        """runner.py / serve_fetch.py in the store under serve/_bin/<content hash>/ (uploaded once)."""
        data = (REMOTE / name).read_bytes().replace(b"\r\n", b"\n")
        key = f"serve/_bin/{hashlib.sha256(data).hexdigest()[:12]}/{name}"
        if self.store.get_bytes(key) is None:
            self.store.put_bytes(key, data)
        return self.store.presign_get(key, URL_TTL_S)

    def env(self, d: Deployment, m: dict) -> dict[str, str]:
        """Everything the worker needs: where the model goes on the volume, how to fetch it, how to serve it."""
        fetch = {"runner": self._bin_url("runner.py"), "chunks": self.registry.chunk_urls(m, URL_TTL_S),
                 "bytes": m["bytes"], "content_sha": m["content_sha"], "adapter_base": d.base}
        key = f"serve/_fetch/{d.name}-{m['name']}-{m['version']}.json"
        self.store.put_bytes(key, json.dumps(fetch).encode())
        env = {"FORGE_MODEL_DIR": d.model_dir, "FORGE_FETCH_URL": self.store.presign_get(key, URL_TTL_S),
               "FORGE_FETCH_SCRIPT": self._bin_url("serve_fetch.py"), "MAX_MODEL_LEN": str(d.max_model_len),
               **LOCAL_CACHES}
        if self.hf_token:
            env["HF_TOKEN"] = self.hf_token
        if d.kind == "peft-adapter":
            env.update({"MODEL_NAME": d.base, "ENABLE_LORA": "true", "MAX_LORA_RANK": str(lora_rank_cap(self._lora_rank(m))),
                        # ONE JSON object: vLLM 0.34 rejects the list form RunPod's docs show (S6)
                        "LORA_MODULES": json.dumps({"name": d.name, "path": d.model_dir, "base_model_name": d.base})})
        else:
            env.update({"MODEL_NAME": d.model_dir, "OPENAI_SERVED_MODEL_NAME_OVERRIDE": d.name})
        return env

    def _lora_rank(self, m: dict) -> int:
        """`r` from adapter_config.json, streamed from R2 until that file (it sorts first, so this reads little)."""
        src = io.BufferedReader(runner._ChunkSource(self.registry.chunk_urls(m)), 1 << 20)
        with tarfile.open(fileobj=src, mode="r|") as tar:
            for member in tar:
                if member.name.removeprefix("./") == "adapter_config.json":
                    return int(json.loads(tar.extractfile(member).read()).get("r") or 16)
        return 16

    def up(self, plan: ServePlan, *, say: Callable[[str], None] | None = None,
           smoke_timeout_s: float = SMOKE_TIMEOUT_S) -> Deployment:
        say = say or (lambda msg: None)
        d = plan.deployment
        m = self.registry.resolve(f"model://{d.model}")
        if not d.volume_id:
            vol = self._volume() or self.api.create_volume(VOLUME_NAME)
            d.volume_id = vol["id"]
            say(f"global volume {VOLUME_NAME} ({d.volume_id}) ready")
        body = {
            "env": self.env(d, m), "image": WORKER_IMAGE, "entrypoint": ["bash", "-c"], "cmd": [START_SH],
            "mounts": {"global": [{"volumeId": d.volume_id}]}, "gpu": {"pools": d.pools, "count": 1},
            "workers": {"min": 0, "max": d.max_workers, "idleTimeout": d.idle_s, "initTimeout": INIT_TIMEOUT_S},
            "flashboot": "FLASHBOOT",
        }
        if d.endpoint_id and self.api.get(d.endpoint_id):
            self.api.update(d.endpoint_id, body)
            say(f"endpoint {d.endpoint_id} updated to {d.model}")
        else:
            # unique name: a deleted endpoint leaves a hidden template that blocks reusing its name (S6)
            d.endpoint_name = f"forge-{d.name}-{secrets.token_hex(2)}"
            ep = self.api.create(body | {"name": d.endpoint_name, "type": "QUEUE", "timeout": 300000,
                                         "scaling": {"type": "QUEUE_DELAY", "queueDelay": 4}})
            d.endpoint_id = ep["id"]
            say(f"endpoint {d.endpoint_id} created ({d.endpoint_name})")
        d.status, d.error = "new", None
        self._save(d)
        # Always smoke-test: it copies the version onto the volume while the fetch URLs are fresh (7 days)
        self.smoke(d, say, smoke_timeout_s)
        return d

    def smoke(self, d: Deployment, say, timeout_s: float = SMOKE_TIMEOUT_S) -> None:
        """One request through the queue (it waits out the copy and the cold start), then the served name must be
        listed and answer. On failure: max 0 workers, since a worker whose vLLM failed keeps running (S6)."""
        try:
            secs = wait_for_job(self.api, d.endpoint_id, timeout_s=timeout_s, say=say, label="smoke", paused_grace_s=120)
            names = self.api.models(d.endpoint_id)
            if d.name not in names:
                raise ServeError(f"endpoint serves {names}, not {d.name!r}")
            t = time.time()
            text = self.api.chat(d.endpoint_id, d.name, [{"role": "user", "content": "Hello"}], max_tokens=16)
            say(f"smoke ok: cold start {secs:.0f}s, answer in {time.time() - t:.1f}s: {text[:80]!r}")
            d.status, d.error = "ready", None
        except Exception as e:
            try:
                self.api.update(d.endpoint_id, {"workers": {"min": 0, "max": 0}})
                stopped = "; the endpoint is set to 0 workers (costs nothing): fix and `forge serve up` again, or `down`"
            except Exception:
                stopped = "; could NOT set it to 0 workers: run `forge serve down`"
            d.status, d.error = "failed", f"{e}"[:4000]
            self._save(d)
            raise ServeError(f"smoke test failed: {e}{stopped}") from e
        self._save(d)

    def warm(self, name: str, *, timeout_s: float = SMOKE_TIMEOUT_S, say=None) -> float:
        """Wake a deployment (see `wake`). Unlike a failed smoke test, a failed warm-up leaves the endpoint as it is."""
        d = self.get(name)
        if not d or d.status == "down" or not d.endpoint_id:
            raise SpecError(f"no live deployment {name!r}")
        return wait_for_job(self.api, d.endpoint_id, timeout_s=timeout_s, say=say)

    # --- status / test / down

    def status(self, name: str) -> dict:
        d = self.get(name)
        if not d:
            raise SpecError(f"no deployment {name!r}")
        ep = self.api.get(d.endpoint_id) if d.endpoint_id and d.status != "down" else None
        return {"deployment": d.to_dict(), "endpoint": ep, "health": self.api.health(d.endpoint_id) if ep else None}

    def test(self, name: str, prompt: str, max_tokens: int = 200) -> tuple[str, float]:
        d = self.get(name)
        if not d or d.status == "down":
            raise SpecError(f"no live deployment {name!r}")
        t = time.time()
        text = self.api.chat(d.endpoint_id, d.name, [{"role": "user", "content": prompt}], max_tokens=max_tokens)
        return text, round(time.time() - t, 2)

    def down(self, name: str) -> Deployment:
        d = self.get(name)
        if not d:
            raise SpecError(f"no deployment {name!r}")
        if d.endpoint_id and d.status != "down":
            self.api.delete(d.endpoint_id)
        d.status, d.error = "down", None
        self._save(d)
        return d

    # --- reconciler (cost-safety for endpoints, FORGE_PLAN V4)

    def sync(self) -> list[dict]:
        known = {d.endpoint_id: d for d in self.list() if d.endpoint_id and d.status != "down"}
        actions = []
        endpoints = self.api.list()
        live = {ep["id"] for ep in endpoints}
        for eid, d in known.items():
            if eid not in live:  # deleted in the console: the record follows
                d.status, d.error = "down", "endpoint no longer exists on RunPod"
                self._save(d)
                actions.append({"endpoint": eid, "action": f"marked {d.name} down", "reason": "endpoint is gone"})
        for ep in endpoints:
            if not str(ep.get("name", "")).startswith("forge-"):
                continue
            d = known.get(ep["id"])
            w = ep.get("workers") or {}
            if (w.get("min") or 0) > 0:  # Forge never keeps a worker running: min > 0 bills 24/7
                self.api.update(ep["id"], {"workers": {"min": 0}})
                actions.append({"endpoint": ep["id"], "action": "min workers -> 0", "reason": "a worker would run (and bill) 24/7"})
            if not d:
                actions.append({"endpoint": ep["id"], "action": "none", "reason": f"{ep.get('name')} has no serve/ record "
                                "(min 0 costs nothing idle; delete it in the RunPod console if unused)"})
        return actions
