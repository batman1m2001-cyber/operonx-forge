"""forge serve against a fake RunPod Serverless API: every rule S6 taught, without spending anything.
The worker-side copy (remote/serve_fetch.py) runs for real, against the local store's file:// URLs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from operonx_forge.serving import (REMOTE, START_SH, VOLUME_NAME, RunPodServerless, ServeError, Serving,
                                   lora_rank_cap)
from operonx_forge.client import RunPodRuntime, wait_for_job
from operonx_forge.spec import SpecError

BASE = "Qwen/Qwen3-0.6B"


class FakeServerless:
    def __init__(self):
        self.endpoints: dict[str, dict] = {}
        self.names_used: set[str] = set()   # RunPod keeps a hidden template per name, even after delete
        self.calls: list[tuple] = []
        self.vols: list[dict] = []
        self.fail_smoke = False
        self.stuck = False                  # jobs never leave the queue (no GPU, broken worker)
        self.cancelled: list[str] = []
        self.n = 0

    def pool_prices(self):
        return {"AMPERE_16": 0.58, "AMPERE_24": 0.75, "ADA_24": 1.34}

    def volumes(self):
        return list(self.vols)

    def create_volume(self, name):
        v = {"id": f"gv{len(self.vols) + 1}", "name": name}
        self.vols.append(v)
        return v

    def create(self, body):
        if body["name"] in self.names_used:
            raise ServeError("endpoint template names must be unique")
        assert body["type"] == "QUEUE" and body["scaling"]["type"] == "QUEUE_DELAY"
        self.n += 1
        ep = {**json.loads(json.dumps(body)), "id": f"ep{self.n}"}
        self.endpoints[ep["id"]] = ep
        self.names_used.add(body["name"])
        self.calls.append(("create", ep["id"]))
        return ep

    def update(self, endpoint_id, body):
        ep = self.endpoints[endpoint_id]
        for k, v in body.items():
            ep[k] = {**ep.get(k, {}), **v} if isinstance(v, dict) and k == "workers" else v
        self.calls.append(("update", endpoint_id, body))
        return ep

    def get(self, endpoint_id):
        return self.endpoints.get(endpoint_id)

    def list(self):
        return list(self.endpoints.values())

    def delete(self, endpoint_id):
        self.endpoints.pop(endpoint_id, None)
        self.calls.append(("delete", endpoint_id))

    def health(self, endpoint_id):
        return {"workers": {"running": 1}, "jobs": {}}

    def run(self, endpoint_id, inp):
        return "job1"

    def cancel(self, endpoint_id, job_id):
        self.cancelled.append(job_id)

    def job(self, endpoint_id, job_id):
        if self.stuck:
            return {"status": "IN_QUEUE"}
        return {"status": "FAILED", "error": "vLLM: invalid --lora-modules"} if self.fail_smoke else {"status": "COMPLETED"}

    def models(self, endpoint_id):
        env = self.endpoints[endpoint_id]["env"]
        if env.get("ENABLE_LORA"):
            return [env["MODEL_NAME"], json.loads(env["LORA_MODULES"])["name"]]
        return [env.get("OPENAI_SERVED_MODEL_NAME_OVERRIDE") or env["MODEL_NAME"]]

    def chat(self, endpoint_id, model, messages, **kw):
        assert model in self.models(endpoint_id)
        return "Dạ, em chào anh/chị."


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("operonx_forge.serving.time.sleep", lambda s: None)


@pytest.fixture
def api():
    return FakeServerless()


@pytest.fixture
def serving(forge, api):
    forge._serving = Serving(forge.store, forge.registry, api)
    return forge._serving


def push_adapter(forge, tmp_path, name="sft", base=f"hf://{BASE}", r=32):
    d = tmp_path / f"adapter-{name}-{r}"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"r": r, "base_model_name_or_path": "/tmp/forge-x/inputs/base"}))
    (d / "adapter_model.safetensors").write_bytes(os.urandom(150_000) + bytes([r]))  # > 2 chunks of 64 KiB
    return forge.push(d, name, "peft-adapter", base=base)[0]


def worker_copy(env: dict, volume: Path) -> subprocess.CompletedProcess:
    """What the start command does on a worker, with /runpod-volume mapped to a temp dir."""
    e = {**os.environ, **env, "FORGE_MODEL_DIR": str(volume / env["FORGE_MODEL_DIR"].lstrip("/"))}
    return subprocess.run([sys.executable, str(REMOTE / "serve_fetch.py")], env=e, capture_output=True, text=True, timeout=60)


def test_serve_adapter_up_update_down(forge, serving, api, tmp_path):
    push_adapter(forge, tmp_path)
    plan = serving.plan("sft-demo", "sft@1")
    assert plan.volume_needed and not plan.update
    assert plan.max_burn_per_h == 0.75
    assert plan.smoke_worst_usd == round(0.75 * (900 + 60) / 3600, 3)
    assert not api.vols and not api.endpoints  # planning creates nothing

    d = serving.up(plan)
    assert d.status == "ready" and d.endpoint_id == "ep1" and d.endpoint_name.startswith("forge-sft-demo-")
    assert d.base_url == "https://api.runpod.ai/v2/ep1/openai/v1"
    assert api.vols == [{"id": "gv1", "name": VOLUME_NAME}] and d.volume_id == "gv1"
    ep = api.endpoints["ep1"]
    assert ep["mounts"] == {"global": [{"volumeId": "gv1"}]}
    assert ep["entrypoint"] == ["bash", "-c"] and ep["cmd"] == [START_SH] and "exec python3 /src/main.py" in START_SH
    env = ep["env"]
    assert d.model_dir.startswith("/runpod-volume/forge/sft/") and env["FORGE_MODEL_DIR"] == d.model_dir
    assert env["MODEL_NAME"] == BASE and env["ENABLE_LORA"] == "true" and env["MAX_LORA_RANK"] == "32"
    assert json.loads(env["LORA_MODULES"]) == {"name": "sft-demo", "path": d.model_dir, "base_model_name": BASE}
    assert "HF_TOKEN" not in env  # no token unless a read-only HF_TOKEN_READ is set
    # the worker's HF and compile caches stay off the volume (they broke on it: empty config.json)
    assert not any(env[k].startswith("/runpod-volume") for k in ("HF_HOME", "HF_DATASETS_CACHE", "VLLM_CACHE_ROOT"))
    assert ep["workers"]["min"] == 0 and ep["workers"]["max"] == 1 and ep["image"].startswith("runpod/worker-v1-vllm:")
    assert serving.get("sft-demo").status == "ready"
    assert "llm:sft-demo:" in d.resources_yaml() and "${RUNPOD_SERVE_KEY}" in d.resources_yaml()

    # a new version updates the same endpoint in place, on the same volume, in its own folder
    push_adapter(forge, tmp_path, r=8)
    d2 = serving.up(serving.plan("sft-demo", "sft@2"))
    assert d2.endpoint_id == "ep1" and len(api.endpoints) == 1 and len(api.vols) == 1
    env2 = api.endpoints["ep1"]["env"]
    assert env2["MAX_LORA_RANK"] == "8" and d2.model_dir != d.model_dir
    assert json.loads(env2["LORA_MODULES"])["path"] == d2.model_dir
    assert serving.plan("sft-demo").deployment.model == "sft@2"  # settings and model are remembered

    # down deletes; up again gets a fresh endpoint with a new name (old names stay taken)
    assert serving.down("sft-demo").status == "down" and not api.endpoints
    d4 = serving.up(serving.plan("sft-demo"))
    assert d4.endpoint_id == "ep2" and d4.endpoint_name != d.endpoint_name
    assert [x.name for x in serving.list()] == ["sft-demo"]


def test_worker_copies_the_version_onto_the_volume_once(forge, serving, api, tmp_path):
    push_adapter(forge, tmp_path)
    d = serving.up(serving.plan("sft-demo", "sft@1"))
    vol = tmp_path / "volume"
    r = worker_copy(api.endpoints[d.endpoint_id]["env"], vol)
    assert r.returncode == 0, r.stderr
    dest = vol / d.model_dir.lstrip("/")
    assert (dest / "adapter_model.safetensors").stat().st_size == 150_001
    assert json.loads((dest / "adapter_config.json").read_text())["base_model_name_or_path"] == BASE
    assert (dest / ".forge-complete").exists() and "copying" in r.stdout
    # the next worker finds the marker and copies nothing, even with dead URLs
    r2 = worker_copy(api.endpoints[d.endpoint_id]["env"] | {"FORGE_FETCH_URL": "http://127.0.0.1:9/gone"}, vol)
    assert r2.returncode == 0 and "already on the volume" in r2.stdout
    # a copy cut off before the marker is redone
    (dest / ".forge-complete").unlink()
    (dest / "adapter_model.safetensors").write_bytes(b"half")
    assert worker_copy(api.endpoints[d.endpoint_id]["env"], vol).returncode == 0
    assert (dest / "adapter_model.safetensors").stat().st_size == 150_001


def test_serve_hf_model(forge, serving, api, tmp_path):
    d = tmp_path / "full"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"x" * 100)
    (d / "tokenizer.json").write_text("{}")
    forge.push(d, "merged", "hf-model")
    api.create_volume(VOLUME_NAME)  # already there: reused
    plan = serving.plan("bot", "merged@1", pools=["ADA_24"], max_workers=2)
    assert not plan.volume_needed and plan.max_burn_per_h == round(1.34 * 2, 3)
    dep = serving.up(plan)
    env = api.endpoints[dep.endpoint_id]["env"]
    assert env["MODEL_NAME"] == dep.model_dir and env["OPENAI_SERVED_MODEL_NAME_OVERRIDE"] == "bot"
    assert "ENABLE_LORA" not in env and len(api.vols) == 1
    assert api.endpoints[dep.endpoint_id]["workers"] == {"min": 0, "max": 2, "idleTimeout": 60, "initTimeout": 900}


def test_serve_refuses_what_it_cannot_serve(forge, serving, api, tmp_path):
    push_adapter(forge, tmp_path, name="nobase", base=None)
    with pytest.raises(SpecError, match="hf:// base"):
        serving.plan("x", "nobase@1")
    g = tmp_path / "g"
    g.mkdir()
    (g / "dataset.json").write_text('{"format": "text", "description": "q"}')
    (g / "train.jsonl").write_text('{"text": "q"}\n')
    forge.push(g, "q", "dataset")
    with pytest.raises(SpecError, match="not a model"):
        serving.plan("x", "q@1")
    push_adapter(forge, tmp_path)
    with pytest.raises(SpecError, match="bad serve name"):
        serving.plan("Bad Name", "sft@1")
    with pytest.raises(SpecError, match="unknown serverless pools"):
        serving.plan("x", "sft@1", pools=["H100_NOPE"])
    with pytest.raises(SpecError, match="give --model"):
        serving.plan("never-served")
    with pytest.raises(SpecError, match="--base"):
        forge.push(g, "q2", "dataset", base="Qwen/x")
    assert not api.endpoints and not api.vols  # nothing billed was created


def test_failed_smoke_stops_the_endpoint(forge, serving, api, tmp_path):
    push_adapter(forge, tmp_path)
    api.fail_smoke = True
    with pytest.raises(ServeError, match="smoke test failed.*0 workers"):
        serving.up(serving.plan("sft-demo", "sft@1"))
    assert api.endpoints["ep1"]["workers"]["max"] == 0  # a broken vLLM worker otherwise keeps running (S6)
    rec = serving.get("sft-demo")
    assert rec.status == "failed" and "lora-modules" in rec.error


def test_sync_endpoints(forge, serving, api, tmp_path):
    push_adapter(forge, tmp_path)
    d = serving.up(serving.plan("a", "sft@1"))
    api.update(d.endpoint_id, {"workers": {"min": 1}})          # someone pinned a worker in the console
    stray = api.create({"name": "forge-old-1234", "type": "QUEUE", "scaling": {"type": "QUEUE_DELAY"}, "workers": {"min": 0}})
    other = api.create({"name": "someone-elses", "type": "QUEUE", "scaling": {"type": "QUEUE_DELAY"}, "workers": {"min": 3}})
    gone = serving.up(serving.plan("b", "sft@1"))
    api.endpoints.pop(gone.endpoint_id)                           # deleted in the console

    report = forge.sync()["endpoints"]
    assert api.endpoints[d.endpoint_id]["workers"]["min"] == 0
    assert api.endpoints[other["id"]]["workers"]["min"] == 3      # not ours: untouched
    by = {(e["endpoint"], e["action"]) for e in report}
    assert (d.endpoint_id, "min workers -> 0") in by
    assert (stray["id"], "none") in by
    assert (gone.endpoint_id, "marked b down") in by
    assert serving.get("b").status == "down"


def test_old_records_still_load(forge, serving):
    # records written before always-on was removed (e.g. serve/sft-demo.json in R2) carry the field
    forge.store.put_bytes("serve/old.json", json.dumps({"name": "old", "model": "sft@1", "kind": "peft-adapter",
                                                         "base": "Qwen/x", "model_dir": "/v", "always_on": False, "status": "down"}).encode())
    assert serving.get("old").status == "down" and [d.name for d in serving.list()] == ["old"]


def test_local_mode_has_no_serving(forge):
    with pytest.raises(SpecError, match="no --local mode"):
        forge.serving
    assert "endpoints" not in forge.sync()


def test_delete_scales_to_zero_and_retries_400():
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.method, req.url.path, req.content.decode() or None))
        if req.method == "DELETE":
            return httpx.Response(400 if len([s for s in seen if s[0] == "DELETE"]) < 3 else 204)
        return httpx.Response(200, json={})

    s = RunPodServerless("k")
    s.rest = httpx.Client(base_url="https://api.runpod.io/v2", transport=httpx.MockTransport(handler))
    s.delete("ep1")
    assert seen[0][0] == "PATCH" and json.loads(seen[0][2]) == {"workers": {"min": 0, "max": 0}}
    assert [m for m, _, _ in seen] == ["PATCH", "DELETE", "DELETE", "DELETE"]


def test_smoke_waits_out_a_paused_endpoint_after_update(forge, serving, api, tmp_path):
    """RunPod answers 409 ENDPOINT_PAUSED for a few seconds after a PATCH raises max workers."""
    push_adapter(forge, tmp_path)
    serving.up(serving.plan("sft-demo", "sft@1"))
    real_run, fails = api.run, iter([True, True])

    def run(eid, inp):
        if next(fails, False):
            raise ServeError('RunPod POST /run: HTTP 409 {"code":"ENDPOINT_PAUSED"}')
        return real_run(eid, inp)

    api.run = run
    assert serving.up(serving.plan("sft-demo")).status == "ready"
    api.run = lambda eid, inp: (_ for _ in ()).throw(ServeError('HTTP 409 {"code":"ENDPOINT_PAUSED"}'))
    with pytest.raises(ServeError, match="ENDPOINT_PAUSED"):  # an app's wake-up doesn't wait for a paused endpoint
        serving.warm("sft-demo")


def test_job_error_shows_the_log_tail():
    from operonx_forge.client import job_error
    err = json.dumps({"error_type": "RuntimeError", "error_message": "vLLM serve exited during startup with code 1",
                      "error_traceback": "Traceback ...wrapper...",
                      "logs": "INFO start\n\nOSError: config.json is not a valid JSON file\n"})
    msg = job_error({"status": "FAILED", "error": err})
    assert msg.startswith("RuntimeError: vLLM serve exited")
    assert msg.endswith("OSError: config.json is not a valid JSON file")


def test_lora_rank_cap():
    assert [lora_rank_cap(r) for r in (4, 16, 17, 64, 1000)] == [8, 16, 32, 64, 512]


def test_warm_waits_through_the_queue_and_cancels_on_timeout(forge, serving, api, tmp_path, monkeypatch):
    push_adapter(forge, tmp_path)
    d = serving.up(serving.plan("sft-demo", "sft@1"))
    said = []
    assert serving.warm("sft-demo", say=said.append) >= 0 and any("COMPLETED" in m for m in said)
    # stuck in the queue: give up at the timeout and cancel the job, but leave the endpoint as it is
    api.stuck = True
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr("operonx_forge.serving.time.time", lambda: next(clock))
    with pytest.raises(ServeError, match="no answer after 5 min.*cancelled"):
        serving.warm("sft-demo", timeout_s=300)
    assert api.cancelled == ["job1"] and api.endpoints[d.endpoint_id]["workers"]["max"] == 1
    serving.down("sft-demo")
    with pytest.raises(SpecError, match="no live deployment"):
        serving.warm("sft-demo")


def test_wake_needs_only_request_routes():
    """`wake` is what apps call with RUNPOD_SERVE_KEY: it must not touch the management API (api.runpod.io)."""
    hosts = []

    def handler(req: httpx.Request):
        hosts.append((req.url.host, req.method, req.url.path))
        if req.url.path.endswith("/run"):
            return httpx.Response(200, json={"id": "j1"})
        if "/status/" in req.url.path:
            return httpx.Response(200, json={"status": "COMPLETED"})
        return httpx.Response(200, json={"workers": {"running": 1}})

    api = RunPodRuntime("serve-key")  # what `wake` uses: it has no management client at all
    api.rt = httpx.Client(transport=httpx.MockTransport(handler))
    assert wait_for_job(api, "ep1", timeout_s=60) >= 0
    assert {h for h, _, _ in hosts} == {"api.runpod.ai"}
