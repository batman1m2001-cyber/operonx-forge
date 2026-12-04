"""Whole runs on the local store + local "pods" (the real runner.py, as a local process). Free."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import make_project, run_to_end
from operonx_forge.compute import NoCapacity, Pod
from operonx_forge.core import Forge
from operonx_forge.remote import runner
from operonx_forge.settings import Settings
from operonx_forge.store import DirStore


def test_success_registers_output_with_lineage(forge, project, tmp_path):
    plan = forge.plan(project, params={"steps": 4})
    assert plan.worst_case_usd == 0.0 and plan.candidates[0].gpu_id == "LOCAL"
    info, events = run_to_end(forge, plan)
    assert info.state == "succeeded", forge.read_log(info.run_id)[0]
    assert info.registered == {"model": "tiny@1"}
    assert any(e["type"] == "registered" for e in events) or forge.status(info.run_id).registered
    assert info.metrics["step"] == 3
    assert {"code_s", "inputs_s", "job_s", "upload_s"} <= set(info.timings)

    m = forge.show("model://tiny@latest")
    assert m["version"] == 1 and m["kind"] == "hf-model" and m["chunks"] > 1  # 200 KB over 64 KB chunks
    assert m["lineage"]["run_id"] == info.run_id and m["lineage"]["params"]["steps"] == 4
    assert m["lineage"]["inputs"]["notes"]["blob"]

    dest = tmp_path / "pulled"
    forge.pull("tiny@1", dest)
    cfg = json.loads((dest / "config.json").read_text())
    assert cfg["notes"] == "hello notes" and cfg["start"] == 0
    assert (dest / "model.safetensors").stat().st_size == 200_000

    log, _ = forge.read_log(info.run_id)
    assert "done" in log and "never-upload-me" not in log
    assert not forge.store.list("runs/_open/")  # settled


def test_code_snapshot_never_contains_env(forge, project):
    info, _ = run_to_end(forge, forge.plan(project))
    code = forge.store.list("code/")
    idx = json.loads(forge.store.get_bytes([k for k, _ in code if k.endswith("index.json")][0]))
    paths = {f["path"] for f in idx["files"]}
    assert ".env" not in paths and "train.py" in paths and "forge.toml" in paths


def test_failure_keeps_checkpoint_and_resume_continues(forge, project):
    info, _ = run_to_end(forge, forge.plan(project, params={"steps": 6, "fail_at": 3}))
    assert info.state == "failed" and info.registered == {}
    assert forge.store.get_bytes(f"runs/{info.run_id}/ckpt/index.json")
    assert forge.store.list(f"runs/{info.run_id}/out/") == []  # outputs of a failed run are not uploaded

    plan = forge.resume(info.run_id)
    plan.params["fail_at"] = -1
    info2, _ = run_to_end(forge, plan)
    assert info2.state == "succeeded" and info2.resume_from == info.run_id
    assert "start 3" in forge.read_log(info2.run_id)[0]
    assert forge.show("tiny@1")["lineage"]["resume_from"] == info.run_id


def test_invalid_output_fails_the_run(forge, project):
    info, _ = run_to_end(forge, forge.plan(project, params={"kind": "nothing"}))
    assert info.state == "failed" and "is empty" in info.error


def test_deadline_stops_the_job(forge, project):
    plan = forge.plan(project, params={"steps": 1000, "sleep": 0.05}, max_hours=4 / 3600)
    info, _ = run_to_end(forge, plan)
    assert info.state == "deadline"
    assert "deadline" in forge.read_log(info.run_id)[0]


def test_cancel_kills_the_pod(forge, project):
    info = forge.submit(forge.plan(project, params={"steps": 1000, "sleep": 0.05}))
    for _ in range(100):
        if forge.status(info.run_id).state == "running":
            break
        time.sleep(0.1)
    out = forge.cancel(info.run_id)
    assert out.state == "cancelled"
    assert forge.compute.get_pod(info.pod_id).status == "GONE"


def test_no_capacity_creates_nothing(forge, project):
    forge.compute.fail_next = 10**6
    plan = forge.plan(project)
    plan.job.wait_for_gpu_min = 0
    with pytest.raises(NoCapacity):
        forge.submit(plan)
    rid = forge.run_ids()[0]
    assert forge.status(rid).state == "no_capacity"
    assert not forge.compute.list_pods() and not forge.store.list("runs/_open/")


def _runner_env(forge, run_id):
    return {**os.environ, "FORGE_PLAN_URL": forge.store.presign_get(f"runs/{run_id}/pod.json", 60),
            "FORGE_DEADLINE_AT": str(time.time() + 600), "FORGE_LOCAL_POD": "1",
            "FORGE_WORK_ROOT": str(Path(forge.compute.work_root) / "pods2"), "RUNPOD_POD_ID": "restart"}


def test_container_restart_after_the_end_does_nothing(forge, project):
    info, _ = run_to_end(forge, forge.plan(project))
    before = forge.store.get_bytes(f"runs/{info.run_id}/status.json")
    r = subprocess.run([sys.executable, runner.__file__], env=_runner_env(forge, info.run_id), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "already ended" in r.stdout
    assert forge.store.get_bytes(f"runs/{info.run_id}/status.json") == before


def test_container_restart_mid_run_ends_the_run(forge, project):
    info, _ = run_to_end(forge, forge.plan(project))
    log_before = forge.read_log(info.run_id)[0]
    st = json.loads(forge.store.get_bytes(f"runs/{info.run_id}/status.json"))
    st["phase"] = "running"  # as if the container died mid-run
    forge.store.put_bytes(f"runs/{info.run_id}/status.json", json.dumps(st).encode())
    r = subprocess.run([sys.executable, runner.__file__], env=_runner_env(forge, info.run_id), capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    after = json.loads(forge.store.get_bytes(f"runs/{info.run_id}/status.json"))
    assert after["phase"] == "crashed" and "restarted" in after["error"]
    assert forge.read_log(info.run_id)[0].startswith(log_before)  # the earlier log is kept


class FakeCompute:
    name = "fake"

    def __init__(self, pods):
        self.pods, self.deleted = pods, []

    def list_pods(self):
        return self.pods

    def get_pod(self, pid):
        return next((p for p in self.pods if p.id == pid), Pod(pid, "", "GONE"))

    def delete_pod(self, pid):
        self.deleted.append(pid)
        return True

    def gpus(self):
        return []


def _fake_run(store, rid, *, status=None, launch=None):
    store.put_bytes(f"runs/{rid}/job.json", json.dumps({"run_id": rid, "project": "p", "job": {"name": "j", "outputs": {}},
                                                        "created_at": time.time() - 3600, "inputs": {}}).encode())
    if status:
        store.put_bytes(f"runs/{rid}/status.json", json.dumps(status).encode())
    if launch:
        store.put_bytes(f"runs/{rid}/launch.json", json.dumps(launch).encode())


def test_reconciler_kills_what_should_not_run(tmp_path):
    store = DirStore(tmp_path / "s")
    now = time.time()
    ok, ended, stale, late, young = (f"20261201-1200{i:02d}-j-000{i}" for i in range(5))
    pods = [Pod(f"p{i}", f"forge-{rid}", "RUNNING", now - 1800) for i, rid in enumerate([ok, ended, stale, late, young])]
    pods.append(Pod("p9", "forge-p1-20261201-1", "RUNNING", now - 1800))   # not a run Forge knows
    pods.append(Pod("pX", "someone-elses-pod", "RUNNING", now - 99999))     # not ours: never touched
    _fake_run(store, ok, status={"phase": "running", "heartbeat_at": now - 20}, launch={"pod_id": "p0", "deadline_at": now + 600, "created_at": now - 1800})
    _fake_run(store, ended, status={"phase": "succeeded", "heartbeat_at": now}, launch={"pod_id": "p1", "deadline_at": now + 600, "created_at": now - 1800})
    _fake_run(store, stale, status={"phase": "running", "heartbeat_at": now - 1200}, launch={"pod_id": "p2", "deadline_at": now + 600, "created_at": now - 1800})
    _fake_run(store, late, status={"phase": "running", "heartbeat_at": now}, launch={"pod_id": "p3", "deadline_at": now - 3600, "created_at": now - 9000})
    _fake_run(store, young, status={"phase": "provisioning"}, launch={"pod_id": "p4", "deadline_at": now + 600, "created_at": now - 60})
    pods[4].created_at = now - 60
    fc = FakeCompute(pods)
    report = Forge(store, fc, Settings({})).sync()
    reasons = {k["pod"]: k["reason"] for k in report["killed"]}
    assert set(fc.deleted) == {"p1", "p2", "p3", "p9"}, reasons
    assert "ended" in reasons["p1"] and "heartbeat" in reasons["p2"] and "deadline" in reasons["p3"]


def test_lost_run_when_pod_vanishes(tmp_path):
    store = DirStore(tmp_path / "s")
    rid = "20261201-120000-j-abcd"
    _fake_run(store, rid, status={"phase": "running", "heartbeat_at": time.time()}, launch={"pod_id": "gone", "created_at": time.time() - 60, "price": 0.2})
    f = Forge(store, FakeCompute([]), Settings({}))
    info = f.status(rid)
    assert info.state == "lost" and info.final and info.cost_usd is not None


def test_gpu_samples_are_recorded_where_there_is_nvidia_smi(forge, project, tmp_path, monkeypatch):
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho '87, 6144, 16376, 140.5, [N/A]'\n")
    (fake / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")  # the local pod inherits it
    info, _ = run_to_end(forge, forge.plan(project, params={"steps": 4}))
    assert info.state == "succeeded"
    g = forge.gpu(info.run_id)
    assert g and g[0]["gpus"] == [{"utilization.gpu": 87.0, "memory.used": 6144.0, "memory.total": 16376.0,
                                   "power.draw": 140.5, "temperature.gpu": None}]


def test_no_nvidia_smi_no_gpu_file(forge, project):
    if runner.shutil.which("nvidia-smi"):
        pytest.skip("this box has a GPU")
    info, _ = run_to_end(forge, forge.plan(project, params={"steps": 2}))
    assert info.state == "succeeded" and forge.gpu(info.run_id) == []
