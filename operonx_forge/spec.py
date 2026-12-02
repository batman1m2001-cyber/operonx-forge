"""forge.toml: the contract between your training project and Forge."""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"  # torch 2.8.0 + CUDA 12.8; verified on pods 2026-12-01
OUTPUT_KINDS = ("hf-model", "peft-adapter", "dataset")
MODEL_KINDS = ("hf-model", "peft-adapter")
CLOUDS = ("community", "secure", "any")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
MAX_HOURS_LIMIT = 72  # presigned URLs live at most 7 days; also a sanity cap


class SpecError(ValueError):
    pass


@dataclass
class Ref:
    """hf://org/repo[@rev] | model://name[@v|latest|alias] | dataset://name[@...] | file://path"""
    scheme: str
    target: str
    version: str | None = None
    include: list[str] | None = None

    @classmethod
    def parse(cls, raw, include=None) -> "Ref":
        if not isinstance(raw, str) or "://" not in raw:
            raise SpecError(f"bad ref {raw!r}: expected hf://, model://, dataset:// or file://")
        scheme, rest = raw.split("://", 1)
        if scheme not in ("hf", "model", "dataset", "file"):
            raise SpecError(f"bad ref {raw!r}: unknown scheme {scheme!r}")
        version = None
        if scheme != "file" and "@" in rest:
            rest, version = rest.rsplit("@", 1)
        if scheme in ("model", "dataset") and not NAME_RE.match(rest):
            raise SpecError(f"bad registry name {rest!r} (lowercase letters, digits, . _ -)")
        if scheme == "hf" and rest.count("/") != 1:
            raise SpecError(f"bad ref {raw!r}: expected hf://org/repo")
        return cls(scheme, rest, version, include)

    def __str__(self):
        return f"{self.scheme}://{self.target}" + (f"@{self.version}" if self.version else "")


@dataclass
class Output:
    name: str
    kind: str
    register: str | None = None   # registry name to register it under on success
    base: str | None = None       # for peft-adapter: the input it was trained on


@dataclass
class Job:
    name: str
    run: str
    image: str = DEFAULT_IMAGE
    setup: str | None = None
    gpu: list[str] = field(default_factory=list)  # catalog ids or names, in order of preference; empty = cheapest that fits
    gpu_count: int = 1
    min_vram_gb: int = 8
    cloud: str = "community"
    max_price: float = 0.40       # $/h per GPU; a GPU above this is never rented
    max_hours: float = 1.0        # hard deadline, enforced inside the pod
    disk_gb: int = 40
    wait_for_gpu_min: float = 5   # keep trying to get a GPU this long (failed attempts cost nothing)
    checkpoint_every_min: float = 10
    params: dict = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    secrets: list[str] = field(default_factory=list)  # names of laptop env vars to pass to the pod
    inputs: dict[str, Ref] = field(default_factory=dict)
    outputs: dict[str, Output] = field(default_factory=dict)
    check: dict = field(default_factory=dict)  # [job.<name>.check]: {params, inputs, timeout_min, resume} for `forge check`

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("inputs", "outputs")}
        d["inputs"] = {k: {"ref": str(r), "include": r.include} for k, r in self.inputs.items()}
        d["outputs"] = {k: o.__dict__ for k, o in self.outputs.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        d = dict(d)
        inputs = {k: Ref.parse(v["ref"], v.get("include")) for k, v in d.pop("inputs", {}).items()}
        outputs = {k: Output(**v) for k, v in d.pop("outputs", {}).items()}
        return cls(**d, inputs=inputs, outputs=outputs)


@dataclass
class Serve:
    """[serve.<name>] in forge.toml: how a registry version is deployed (docs/CONVENTION.md §10)."""
    name: str
    model: str                          # registry ref: name@version | name@alias | model://...
    gpu: list[str] | None = None        # RunPod Serverless pools
    max_workers: int | None = None
    idle_s: int | None = None
    max_model_len: int | None = None


@dataclass
class Project:
    name: str
    root: Path
    jobs: dict[str, Job]
    description: str = ""
    serve: dict[str, Serve] = field(default_factory=dict)

    def job(self, name: str | None) -> Job:
        if name is None:
            if len(self.jobs) == 1:
                return next(iter(self.jobs.values()))
            raise SpecError(f"which job? {', '.join(self.jobs)}")
        if name not in self.jobs:
            raise SpecError(f"no job {name!r} in forge.toml; jobs: {', '.join(self.jobs) or '(none)'}")
        return self.jobs[name]


def find_project(start: Path) -> Path:
    for d in [start, *start.parents]:
        if (d / "forge.toml").is_file():
            return d
    raise SpecError(f"no forge.toml in {start} or above")


def load(root: Path) -> Project:
    root = Path(root).resolve()
    path = root / "forge.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SpecError(f"no forge.toml in {root}") from None
    except tomllib.TOMLDecodeError as e:
        raise SpecError(f"forge.toml: {e}") from None
    unknown = set(data) - {"project", "job", "serve"}
    if unknown:
        raise SpecError(f"forge.toml: unknown tables {sorted(unknown)} (known: project, job, serve)")
    proj = data.get("project") or {}
    bad = set(proj) - {"name", "description"}
    if bad:
        raise SpecError(f"[project]: unknown keys {sorted(bad)} (known: name, description)")
    name = proj.get("name") or root.name
    if not NAME_RE.match(name):
        raise SpecError(f"[project]: bad name {name!r} (lowercase letters, digits, . _ -)")
    jobs = {jn: parse_job(jn, jd) for jn, jd in (data.get("job") or {}).items()}
    if not jobs:
        raise SpecError("forge.toml has no [job.<name>] table")
    serve = {sn: parse_serve(sn, sd) for sn, sd in (data.get("serve") or {}).items()}
    return Project(name=name, root=root, jobs=jobs, description=proj.get("description") or "", serve=serve)


def parse_serve(name: str, d: dict) -> Serve:
    where = f"[serve.{name}]"
    if not NAME_RE.match(name):
        raise SpecError(f"{where}: deployment names use lowercase letters, digits, . _ -")
    if not isinstance(d, dict):
        raise SpecError(f"{where} must be a table")
    known = set(Serve.__dataclass_fields__) - {"name"}
    unknown = set(d) - known
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)} (known: {', '.join(sorted(known))})")
    if not isinstance(d.get("model"), str) or not d["model"]:
        raise SpecError(f"{where}: `model` (a registry ref such as my-lora@prod) is required")
    ref = Ref.parse(d["model"] if "://" in d["model"] else f"model://{d['model']}")
    if ref.scheme != "model":
        raise SpecError(f"{where}: model must be a model:// registry ref")
    gpu = d.get("gpu")
    if isinstance(gpu, str):
        gpu = [gpu]
    if gpu is not None and (not isinstance(gpu, list) or not all(isinstance(g, str) for g in gpu)):
        raise SpecError(f"{where}: gpu must be a list of serverless pool names")
    for k in ("max_workers", "idle_s", "max_model_len"):
        v = d.get(k)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < (1 if k == "max_workers" else 0)):
            raise SpecError(f"{where}: {k} must be a whole number" + (" >= 1" if k == "max_workers" else ""))
    return Serve(name=name, model=d["model"], gpu=gpu, max_workers=d.get("max_workers"), idle_s=d.get("idle_s"),
                 max_model_len=d.get("max_model_len"))


def parse_job(name: str, d: dict) -> Job:
    d = dict(d)
    where = f"[job.{name}]"
    if not NAME_RE.match(name):
        raise SpecError(f"{where}: job names use lowercase letters, digits, . _ -")
    known = set(Job.__dataclass_fields__) - {"name"}
    unknown = set(d) - known
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
    if not d.get("run"):
        raise SpecError(f"{where}: `run` (the command) is required")
    raw_inputs = d.pop("inputs", {}) or {}
    raw_outputs = d.pop("outputs", {}) or {}
    raw_check = d.pop("check", None)
    if not isinstance(d.get("params", {}), dict):
        raise SpecError(f"{where}: params must be a table")
    if isinstance(d.get("gpu"), str):
        d["gpu"] = [d["gpu"]]
    job = Job(name=name, **d)

    for k, v in raw_inputs.items():
        if isinstance(v, dict):
            job.inputs[k] = Ref.parse(v.get("ref"), v.get("include"))
        else:
            job.inputs[k] = Ref.parse(v)
    for k, v in raw_outputs.items():
        if isinstance(v, str):
            v = {"kind": v}
        if v.get("kind") not in OUTPUT_KINDS:
            raise SpecError(f"{where}.outputs.{k}: kind must be one of {', '.join(OUTPUT_KINDS)}")
        bad = set(v) - {"kind", "register", "base"}
        if bad:
            raise SpecError(f"{where}.outputs.{k}: unknown keys {sorted(bad)}")
        if v.get("register") and not NAME_RE.match(v["register"]):
            raise SpecError(f"{where}.outputs.{k}: bad registry name {v['register']!r}")
        if v.get("base") and v["base"] not in job.inputs:
            raise SpecError(f"{where}.outputs.{k}: base {v['base']!r} is not an input of this job")
        job.outputs[k] = Output(name=k, **v)

    job.check = parse_check(where, raw_check, job) if raw_check is not None else {}

    if job.cloud not in CLOUDS:
        raise SpecError(f"{where}: cloud must be one of {', '.join(CLOUDS)}")
    if not 0 < job.max_hours <= MAX_HOURS_LIMIT:
        raise SpecError(f"{where}: max_hours must be between 0 and {MAX_HOURS_LIMIT}")
    if job.max_price <= 0 or job.gpu_count < 1:
        raise SpecError(f"{where}: max_price must be > 0 and gpu_count >= 1")
    return job


def parse_check(where: str, d: dict, job: Job) -> dict:
    """[job.<name>.check]: params and inputs that turn the job into a tiny local run for `forge check`."""
    where = f"{where}.check"
    if not isinstance(d, dict):
        raise SpecError(f"{where} must be a table")
    unknown = set(d) - {"params", "inputs", "timeout_min", "resume"}
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)} (known: params, inputs, timeout_min, resume)")
    if not isinstance(d.get("resume", True), bool):
        raise SpecError(f"{where}.resume must be true or false")
    params = d.get("params", {})
    if not isinstance(params, dict):
        raise SpecError(f"{where}.params must be a table")
    inputs = {}
    for k, v in (d.get("inputs") or {}).items():
        if k not in job.inputs:
            raise SpecError(f"{where}.inputs.{k}: the job has no input {k!r}")
        ref = Ref.parse(v.get("ref"), v.get("include")) if isinstance(v, dict) else Ref.parse(v)
        if ref.scheme not in ("file", "hf"):
            raise SpecError(f"{where}.inputs.{k}: use file:// or a small hf:// model; `forge check` runs without the registry")
        inputs[k] = {"ref": str(ref), "include": ref.include}
    timeout = d.get("timeout_min", 15)
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 0 < timeout <= 120:
        raise SpecError(f"{where}.timeout_min must be between 0 and 120")
    return {"params": params, "inputs": inputs, "timeout_min": timeout, "resume": d.get("resume", True)}
