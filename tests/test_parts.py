"""Spec parsing, snapshot rules, chunked tar, registry."""
import json
import os
import threading
from pathlib import Path

import pytest

from operonx_forge import snapshot, spec
from operonx_forge.registry import Registry
from operonx_forge.remote import runner
from operonx_forge.spec import Ref, SpecError
from operonx_forge.store import DirStore


def write(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_spec_parses_and_rejects(tmp_path):
    write(tmp_path / "forge.toml", '''
[job.sft]
run = "python train.py"
gpu = "NVIDIA GeForce RTX 4090"
[job.sft.inputs]
base = { ref = "hf://Qwen/Qwen3-0.6B", include = ["*.json", "*.safetensors"] }
data = "dataset://vi-calls@3"
[job.sft.outputs]
adapter = { kind = "peft-adapter", base = "base", register = "vi-lora" }
''')
    j = spec.load(tmp_path).job(None)
    assert j.gpu == ["NVIDIA GeForce RTX 4090"] and j.inputs["base"].include == ["*.json", "*.safetensors"]
    assert j.inputs["data"].version == "3" and j.outputs["adapter"].base == "base"
    assert spec.Job.from_dict(json.loads(json.dumps(j.to_dict()))).inputs["data"].target == "vi-calls"

    for bad, msg in [('run = "x"\nepochs = 3', "unknown keys"), ('run = "x"\ncloud = "moon"', "cloud"),
                     ('run = "x"\nmax_hours = 500', "max_hours"), ('setup = "x"', "run")]:
        write(tmp_path / "forge.toml", f"[job.a]\n{bad}\n")
        with pytest.raises(SpecError, match=msg):
            spec.load(tmp_path)
    write(tmp_path / "forge.toml", '[job.a]\nrun = "x"\n[job.a.outputs]\no = { kind = "pickle" }\n')
    with pytest.raises(SpecError, match="kind"):
        spec.load(tmp_path)
    with pytest.raises(SpecError):
        Ref.parse("s3://bucket/x")


def test_snapshot_rules(tmp_path):
    root = tmp_path / "p"
    write(root / "train.py", "print(1)")
    (root / "run.sh").write_bytes(b"echo hi\r\nexit 0\r\n")
    write(root / ".env", "SECRET=1")
    write(root / ".env.prod", "SECRET=2")
    write(root / ".env.example", "SECRET=")
    write(root / ".venv/lib/x.py", "")
    write(root / "data/big.bin", "x")
    write(root / ".forgeignore", "data/\n")
    out = tmp_path / "staged"
    snap = snapshot.stage(root, out)
    assert set(snap["list"]) == {"train.py", "run.sh", ".env.example", ".forgeignore"}
    assert b"\r\n" not in (out / "run.sh").read_bytes()
    assert snapshot.stage(root, tmp_path / "staged2")["hash"] == snap["hash"]  # deterministic


def test_chunked_tar_roundtrip(tmp_path):
    src = tmp_path / "src"
    write(src / "a.txt", "a" * 10)
    (src / "sub").mkdir()
    (src / "sub" / "b.bin").write_bytes(os.urandom(300_000))
    store = DirStore(tmp_path / "store")
    urls = [store.presign_put(f"x/part-{i:03d}", 60) for i in range(20)]
    idx = runner.pack(src, urls, tmp_path / "tmp", chunk_bytes=100_000)
    assert idx["chunks"] >= 3 and {f["path"] for f in idx["files"]} == {"a.txt", "sub/b.bin"}
    runner.unpack([store.presign_get(f"x/part-{i:03d}", 60) for i in range(idx["chunks"])], tmp_path / "dst")
    assert (tmp_path / "dst/sub/b.bin").read_bytes() == (src / "sub/b.bin").read_bytes()
    with pytest.raises(RuntimeError, match="too big"):
        runner.pack(src, urls[:1], tmp_path / "tmp2", chunk_bytes=100_000)


def test_registry_versions_aliases_and_dedupe(tmp_path):
    reg = Registry(DirStore(tmp_path / "store"))
    d = tmp_path / "ds"
    write(d / "dataset.json", '{"format": "text", "description": "call notes"}')
    write(d / "train.jsonl", '{"text": "one"}\n')
    assert reg.push(d, "calls") == (1, True)
    assert reg.push(d, "calls") == (1, False)          # same content: nothing uploaded
    write(d / "train.jsonl", '{"text": "two"}\n')
    assert reg.push(d, "calls") == (2, True)
    reg.tag("calls", 1, "prod")
    assert reg.resolve("dataset://calls@prod")["version"] == 1
    assert reg.resolve("dataset://calls")["version"] == 2
    with pytest.raises(SpecError, match="not a model"):
        reg.resolve("model://calls@1")
    with pytest.raises(SpecError):
        reg.tag("calls", 1, "latest")
    reg.pull("dataset://calls@prod", tmp_path / "pulled")
    assert (tmp_path / "pulled" / "train.jsonl").read_text() == '{"text": "one"}\n'
    single = write(tmp_path / "one.jsonl", '{"text": "x"}\n')
    with pytest.raises(SpecError, match="must be a folder"):  # docs/CONVENTION.md §4: a dataset is a folder
        reg.push(single, "one")


def test_version_allocation_never_duplicates(tmp_path):
    reg = Registry(DirStore(tmp_path / "store"))
    got = []

    def alloc():
        got.append(reg._allocate("race", {"name": "race"}))
    threads = [threading.Thread(target=alloc) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(got) == list(range(1, 9))


def test_validate_kinds(tmp_path):
    d = tmp_path / "m"
    write(d / "config.json", "{}")
    assert "safetensors" in runner.validate("hf-model", d)
    (d / "model.safetensors").write_bytes(b"x")
    assert "tokenizer" in runner.validate("hf-model", d)
    write(d / "tokenizer.json", "{}")
    assert runner.validate("hf-model", d) is None
    assert runner.validate("peft-adapter", d) is not None
    assert runner.validate("dataset", tmp_path / "missing") == "is empty"


def test_image_owned_packages_are_dropped():
    keep = ["transformers==5.24.1", "peft==0.22.0", "accelerate==1.16.0 ; sys_platform == 'linux'", "torchmetrics==1.0"]
    drop = ["torch==2.8.0", "torchvision==0.23.0", "triton==3.4.0 ; sys_platform == 'linux'", "nvidia-cublas-cu12==12.8.4.1",
            "cuda-toolkit==13.2.2", "cuda-bindings==13.5.0", "Torch>=2"]
    assert not [x for x in keep if runner.IMAGE_OWNED.match(x)]
    assert all(runner.IMAGE_OWNED.match(x) for x in drop)


@pytest.mark.parametrize("example", sorted(p.parent.name for p in (Path(__file__).parent.parent / "examples").glob("*/forge.toml")))
def test_examples_still_parse(example):
    # removing an output kind once broke examples/hello-gpu without any test noticing
    from operonx_forge import spec
    proj = spec.load(Path(__file__).parent.parent / "examples" / example)
    assert proj.jobs
