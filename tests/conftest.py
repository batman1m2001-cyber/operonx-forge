import os
import sys
import textwrap
from pathlib import Path

os.environ["FORGE_CHUNK_BYTES"] = str(64 * 1024)  # small chunks: every test crosses chunk boundaries

import pytest  # noqa: E402

from operonx_forge.compute import LocalCompute  # noqa: E402
from operonx_forge.core import Forge  # noqa: E402
from operonx_forge.settings import Settings  # noqa: E402
from operonx_forge.store import DirStore  # noqa: E402

PY = f'"{sys.executable}"'

TRAIN = '''
import json, os, sys, time
from forge_runtime import inp, out, params, checkpoint_dir, log_metric
p = params(steps=5, fail_at=-1, sleep=0.0, kind="hf-model")
ck = os.path.join(checkpoint_dir(), "state.json")
start = json.load(open(ck))["step"] + 1 if os.path.exists(ck) else 0
print("start", start, flush=True)
for step in range(start, p["steps"]):
    if step == p["fail_at"]:
        print("boom", flush=True); sys.exit(3)
    log_metric(step=step, loss=1.0 / (step + 1))
    json.dump({"step": step}, open(ck, "w"))
    time.sleep(p["sleep"])
d = out("model")
if p["kind"] == "hf-model":
    json.dump({"start": start, "notes": open(inp("notes")).read()}, open(os.path.join(d, "config.json"), "w"))
    open(os.path.join(d, "model.safetensors"), "wb").write(os.urandom(200_000))
    json.dump({"model_max_length": 128}, open(os.path.join(d, "tokenizer_config.json"), "w"))
print("done", flush=True)
'''


def make_project(root: Path, job_extra: str = "", outputs: str = 'model = { kind = "hf-model", register = "tiny" }') -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "train.py").write_text(TRAIN)
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "notes.txt").write_text("hello notes")
    (root / ".env").write_text("SECRET=never-upload-me\n")
    (root / "forge.toml").write_text(textwrap.dedent(f"""
        [project]
        name = "t"

        [job.train]
        run = '{PY} train.py'
        max_hours = 0.5
        {job_extra}

        [job.train.inputs]
        notes = "file://data/notes.txt"

        [job.train.outputs]
        {outputs}
    """))
    return root


@pytest.fixture
def forge(tmp_path):
    return Forge(DirStore(tmp_path / "store"), LocalCompute(tmp_path / "pods"), Settings({}))


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path / "proj")


def run_to_end(forge: Forge, plan, timeout: float = 90):
    info = forge.submit(plan)
    forge.compute.wait(info.pod_id, timeout)
    events = list(forge.follow(info.run_id, poll_s=0.1))
    return forge.status(info.run_id), events
