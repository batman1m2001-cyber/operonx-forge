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
class Project:
    name: str
    root: Path
    jobs: dict[str, Job]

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
    name = data.get("project", {}).get("name") or root.name
    jobs = {jn: parse_job(jn, jd) for jn, jd in (data.get("job") or {}).items()}
    if not jobs:
        raise SpecError("forge.toml has no [job.<name>] table")
    return Project(name=name, root=root, jobs=jobs)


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

    if job.cloud not in CLOUDS:
        raise SpecError(f"{where}: cloud must be one of {', '.join(CLOUDS)}")
    if not 0 < job.max_hours <= MAX_HOURS_LIMIT:
        raise SpecError(f"{where}: max_hours must be between 0 and {MAX_HOURS_LIMIT}")
    if job.max_price <= 0 or job.gpu_count < 1:
        raise SpecError(f"{where}: max_price must be > 0 and gpu_count >= 1")
    return job
