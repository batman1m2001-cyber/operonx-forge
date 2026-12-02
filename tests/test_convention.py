"""The project standard (docs/CONVENTION.md): the runtime helpers, data and output rules, forge.toml rules,
`forge init` and `forge check`."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from operonx_forge import snapshot, spec
from operonx_forge.check import RECORD, check, last_check
from operonx_forge.remote import forge_runtime as rt
from operonx_forge.remote import runner
from operonx_forge.settings import Settings
from operonx_forge.spec import SpecError
from operonx_forge.templates import TEMPLATES, init, project_name

REMOTE = Path(rt.__file__).parent


def write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def rows(*items) -> str:
    return "".join(json.dumps(r) + "\n" for r in items)


# --- runtime helpers (P2, P4, P5)

def test_params_are_strict(monkeypatch):
    monkeypatch.setenv("FORGE_PARAMS", json.dumps({"lr": 0.1}))
    assert rt.params(lr=1.0, epochs=3) == {"lr": 0.1, "epochs": 3}
    monkeypatch.setenv("FORGE_PARAMS", json.dumps({"learning_rate": 0.1}))
    with pytest.raises(ValueError, match="not declared by the code: \\['learning_rate'\\]"):
        rt.params(lr=1.0)


def test_log_metric_needs_a_step_and_numbers(monkeypatch, tmp_path):
    path = tmp_path / "m.jsonl"
    monkeypatch.setenv("FORGE_METRICS_FILE", str(path))
    rt.log_metric(step=3, loss=0.5, nan=float("nan"))
    rec = json.loads(path.read_text())
    assert rec["step"] == 3 and rec["loss"] == 0.5 and rec["nan"] is None
    for bad in ({"loss": 1.0}, {"step": 1.0, "loss": 1.0}, {"step": True}, {"step": 1, "loss": "1.0"}):
        with pytest.raises(ValueError):
            rt.log_metric(**bad)


def test_checkpoint_saved_stops_the_job_only_under_check():
    code = "from forge_runtime import checkpoint_saved; checkpoint_saved(7); print('NEXT-LINE-RAN')"
    env = {**os.environ, "PYTHONPATH": str(REMOTE)}
    env.pop(rt.CHECK_CRASH_ENV, None)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "checkpoint saved at step 7" in p.stdout and "NEXT-LINE-RAN" in p.stdout
    p = subprocess.run([sys.executable, "-c", code], env={**env, rt.CHECK_CRASH_ENV: "1"}, capture_output=True, text=True)
    assert p.returncode == rt.CHECK_CRASH_CODE and "NEXT-LINE-RAN" not in p.stdout


def test_write_card_merges(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGE_OUTPUTS", json.dumps({"adapter": str(tmp_path)}))
    rt.write_card("adapter", description="x")
    rt.write_card("adapter", metrics={"loss": 1})
    assert json.loads((tmp_path / "forge.json").read_text()) == {"description": "x", "metrics": {"loss": 1}}


# --- data format (§4) and outputs (§5)

CHAT = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
GOOD = {
    "chat": CHAT,
    "text": {"text": "some text", "id": "a1", "meta": {"src": "x"}},
    "preference": {"prompt": [{"role": "user", "content": "q"}], "chosen": [{"role": "assistant", "content": "good"}],
                   "rejected": [{"role": "assistant", "content": "bad"}]},
    "retrieval": {"query": "q", "pos": ["relevant"], "neg": ["not"]},
}
BAD = {
    "chat": ({"messages": [{"role": "user", "content": "hi"}]}, "last message must be from the assistant"),
    "text": ({"text": " "}, "non-empty"),
    "preference": ({"prompt": [{"role": "user", "content": "q"}], "chosen": [{"role": "user", "content": "x"}],
                    "rejected": [{"role": "assistant", "content": "y"}]}, "only assistant"),
    "retrieval": ({"query": "q", "pos": []}, "pos"),
}


@pytest.mark.parametrize("fmt", sorted(GOOD))
def test_dataset_formats(tmp_path, fmt):
    d = tmp_path / fmt
    write(d / "dataset.json", json.dumps({"format": fmt, "description": "d"}))
    write(d / "train.jsonl", rows(GOOD[fmt], GOOD[fmt]))
    assert runner.validate("dataset", d) is None
    write(d / "eval.jsonl", rows(GOOD[fmt], BAD[fmt][0]))
    err = runner.validate("dataset", d)
    assert err.startswith("eval.jsonl line 2:") and BAD[fmt][1] in err


def test_dataset_card_and_splits(tmp_path):
    d = tmp_path / "d"
    write(d / "train.jsonl", rows(CHAT))
    assert "dataset.json" in runner.validate("dataset", d)
    write(d / "dataset.json", json.dumps({"format": "chat"}))
    assert "description" in runner.validate("dataset", d)
    write(d / "dataset.json", json.dumps({"format": "csv", "description": "d"}))
    assert "format must be one of" in runner.validate("dataset", d)
    write(d / "dataset.json", json.dumps({"format": "chat", "description": "d"}))
    write(d / "valid.jsonl", rows(CHAT))
    assert "unknown split files ['valid.jsonl']" in runner.validate("dataset", d)
    (d / "valid.jsonl").unlink()
    write(d / "test.jsonl", "")
    assert runner.validate("dataset", d) == "test.jsonl is empty"
    write(d / "test.jsonl", "{oops\n")
    assert "not valid JSON" in runner.validate("dataset", d)
    c = tmp_path / "custom"
    write(c / "dataset.json", json.dumps({"format": "custom", "description": "audio"}))
    write(c / "clips/a.wav", "x")
    assert "schema" in runner.validate("dataset", c)
    write(c / "dataset.json", json.dumps({"format": "custom", "description": "audio", "schema": {"clips/": "16 kHz wav"}}))
    assert runner.validate("dataset", c) is None


@pytest.mark.parametrize("leftover", ["pytorch_model.bin", "optimizer.pt", "checkpoint-500/config.json",
                                      "trainer_state.json", "rng_state.pth", "x.pkl", "sub/scheduler.pt"])
def test_outputs_refuse_training_leftovers(tmp_path, leftover):
    d = tmp_path / "a"
    write(d / "adapter_config.json", "{}")
    write(d / "adapter_model.safetensors", "x")
    assert runner.validate("peft-adapter", d) is None
    write(d / leftover, "x")
    assert "training leftovers" in runner.validate("peft-adapter", d)


# --- forge.toml (§2)

TOML = """
[project]
name = "p"
description = "d"

[job.train]
run = "python train.py"
params = {{ lr = 1.0 }}

[job.train.inputs]
data = "dataset://d@latest"
base = "hf://org/model"

[job.train.outputs]
model = {{ kind = "peft-adapter", base = "base", register = "p" }}
{extra}
"""


def load(tmp_path, extra=""):
    write(tmp_path / "forge.toml", TOML.format(extra=extra))
    return spec.load(tmp_path)


def test_check_and_serve_tables(tmp_path):
    p = load(tmp_path, """
[job.train.check]
params = { lr = 0.5 }
inputs = { data = "file://data/sample", base = { ref = "hf://org/tiny", include = ["*.json"] } }
timeout_min = 5

[serve.bot]
model = "p@prod"
gpu = "ADA_24"
max_workers = 2
""")
    c = p.jobs["train"].check
    assert c["params"] == {"lr": 0.5} and c["timeout_min"] == 5 and c["resume"] is True
    assert c["inputs"]["base"] == {"ref": "hf://org/tiny", "include": ["*.json"]}
    assert p.description == "d" and p.serve["bot"].gpu == ["ADA_24"] and p.serve["bot"].max_workers == 2
    assert load(tmp_path).jobs["train"].check == {}  # no check table: not "present"


@pytest.mark.parametrize("extra,msg", [
    ("[job.train.check]\ninputs = { nope = 'file://x' }", "no input 'nope'"),
    ("[job.train.check]\ninputs = { data = 'dataset://other@1' }", "file:// or a small hf://"),
    ("[job.train.check]\ntimeout_min = 500", "between 0 and 120"),
    ("[job.train.check]\nresume = 'no'", "true or false"),
    ("[job.train.check]\nparam = { lr = 1 }", "unknown keys ['param']"),
    ("[serve.bot]\nmodel = 'hf://org/model'", "model:// registry ref"),
    ("[serve.bot]\nmodel = 'p@1'\nworkers = 2", "unknown keys ['workers']"),
    ("[serve.Bot]\nmodel = 'p@1'", "deployment names"),
    ("[deploy.bot]\nmodel = 'p@1'", "unknown tables ['deploy']"),
])
def test_forge_toml_rejects(tmp_path, extra, msg):
    with pytest.raises(SpecError, match=msg.replace("[", "\\[").replace("]", "\\]").replace("(", "\\(")):
        load(tmp_path, extra)


def test_unknown_project_key(tmp_path):
    write(tmp_path / "forge.toml", '[project]\nname = "p"\nowner = "me"\n[job.x]\nrun = "true"\n')
    with pytest.raises(SpecError, match="unknown keys \\['owner'\\]"):
        spec.load(tmp_path)


def test_code_hash_matches_the_snapshot(tmp_path):
    root = tmp_path / "proj"
    write(root / "train.py", "print(1)\n")
    write(root / "run.sh", "echo hi\r\n")
    h = snapshot.code_hash(root)
    assert h == snapshot.stage(root, tmp_path / "staged")["hash"]
    write(root / RECORD, "{}")  # the check record never changes the hash it records
    assert snapshot.code_hash(root) == h
    write(root / "train.py", "print(2)\n")
    assert snapshot.code_hash(root) != h


# --- forge init

def test_init_templates(tmp_path):
    assert project_name("My Cool_Project!") == "my-cool_project"
    for t in TEMPLATES:
        files = init(tmp_path / t, t, name="demo")
        assert {".gitignore", ".forgeignore", "forge.toml", "pyproject.toml", "README.md"} <= set(files)
        p = spec.load(tmp_path / t)
        assert p.name == "demo" and "{{" not in (tmp_path / t / "forge.toml").read_text()
        j = next(iter(p.jobs.values()))
        assert j.check, "every template carries its check table"
        assert all(o.register for o in j.outputs.values())
    with pytest.raises(ValueError, match="not empty"):
        init(tmp_path / "dataset", "dataset")
    with pytest.raises(ValueError, match="unknown template"):
        init(tmp_path / "new", "nope")


def test_sample_data_of_the_templates_is_valid():
    root = Path(__file__).parent.parent / "operonx_forge" / "templates"
    assert runner.validate("dataset", root / "sft-lora" / "data" / "sample") is None


# --- forge check, end to end on the local machine

def checkable(root: Path, template: str = "dataset") -> Path:
    init(root, template, name="demo")
    write(root / "uv.lock", "version = 1\n")  # stands in for `uv lock`; the check uses this interpreter
    return root


def run_check(root: Path):
    return check(root, python=sys.executable, settings=Settings({}), say=lambda m: None)


def test_check_passes_the_dataset_template_and_records_it(tmp_path):
    root = checkable(tmp_path / "ds")
    assert last_check(root, "prepare") is None
    r = run_check(root)
    assert r.passed, [(f.rule, f.detail) for f in r.findings] + [r.log_tail]
    assert {f.rule for f in r.findings} >= {"§2 forge.toml", "P5 metrics", "§5 outputs"}
    assert last_check(root, "prepare")["code"] == r.code_hash
    write(root / "prepare.py", (root / "prepare.py").read_text() + "\n# changed\n")
    assert last_check(root, "prepare") is None  # changed code needs a new check


HELLO = '''
import json, os
from forge_runtime import checkpoint_dir, checkpoint_saved, log_metric, out, params
p = params(steps=4, resume={resume}, report={report})
ck = os.path.join(checkpoint_dir(), "s.json")
start = json.load(open(ck))["step"] + 1 if (p["resume"] and os.path.exists(ck)) else 0
for step in range(start, p["steps"]):
    log_metric(step=step, loss=1.0 / (step + 1))
    json.dump({{"step": step}}, open(ck, "w"))
    if p["report"]:
        checkpoint_saved(step)
d = out("result")
json.dump({{"format": "text", "description": "t"}}, open(os.path.join(d, "dataset.json"), "w"))
open(os.path.join(d, "train.jsonl"), "w").write(json.dumps({{"text": "x"}}) + "\\n")
'''


def hello_project(root: Path, resume=True, report=True, check_table="[job.train.check]\nparams = { steps = 4 }") -> Path:
    write(root / "train.py", HELLO.format(resume=resume, report=report))
    write(root / "pyproject.toml", '[project]\nname = "h"\nversion = "0"\n')
    write(root / "uv.lock", "version = 1\n")
    write(root / "forge.toml", textwrap.dedent(f"""
        [project]
        name = "h"

        [job.train]
        run = "python train.py"
        [job.train.outputs]
        result = {{ kind = "dataset" }}
    """) + check_table + "\n")
    return root


def finding(r, rule):
    return next(f for f in r.findings if f.rule == rule)


def test_check_crashes_and_resumes(tmp_path):
    r = run_check(hello_project(tmp_path / "ok"))
    assert r.passed, [(f.rule, f.detail) for f in r.findings] + [r.log_tail]
    assert "run 1 logged steps 0..0, the resumed run 1..3" in finding(r, "P4 resume").detail


def test_check_catches_a_job_that_restarts(tmp_path):
    r = run_check(hello_project(tmp_path / "restart", resume=False))
    assert not r.passed and "started over" in finding(r, "P4 resume").detail
    assert not (tmp_path / "restart" / RECORD).exists()


def test_check_catches_a_job_that_never_reports_checkpoints(tmp_path):
    r = run_check(hello_project(tmp_path / "silent", report=False))
    assert not r.passed and "without ever calling checkpoint_saved" in finding(r, "P4 checkpoint").detail


def test_check_static_rules(tmp_path):
    root = hello_project(tmp_path / "s", check_table="")
    (root / "uv.lock").unlink()
    r = run_check(root)
    assert not r.passed
    assert not finding(r, "L1/E1 lock file").ok and not finding(r, "§9 check table").ok
    assert not any(f.rule == "P4 checkpoint" for f in r.findings)  # nothing runs until the static rules pass


def test_run_plan_knows_whether_the_code_was_checked(forge, tmp_path):
    root = hello_project(tmp_path / "gate")
    assert forge.plan(root).checked is None
    assert run_check(root).passed
    assert forge.plan(root).checked["code"] == snapshot.code_hash(root)
