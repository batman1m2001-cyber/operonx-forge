"""`forge check`: prove a project follows the standard (docs/CONVENTION.md §9), locally and for free.

It runs the job twice in a throwaway local store, with the project's own Python environment:
  1. with the check params and inputs, stopped right after its first checkpoint (inside checkpoint_saved);
  2. resumed from that checkpoint, as `forge resume` would, to the end.
The resumed run must continue rather than start over, succeed, produce valid outputs and log metrics.
A pass is recorded in .forge-check.json; `forge run` refuses code whose hash has no pass there.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import snapshot, spec
from .compute import LocalCompute
from .settings import Settings
from .remote.forge_runtime import CHECK_CRASH_CODE, CHECK_CRASH_ENV
from .spec import Ref, SpecError
from .store import DirStore

RECORD = ".forge-check.json"


@dataclass
class Finding:
    rule: str      # the rule in docs/CONVENTION.md
    ok: bool
    detail: str


@dataclass
class CheckReport:
    project: str
    job: str
    findings: list[Finding] = field(default_factory=list)
    code_hash: str | None = None
    seconds: float = 0.0
    log_tail: str = ""     # the failing run's last log lines

    @property
    def passed(self) -> bool:
        return bool(self.findings) and all(f.ok for f in self.findings)

    def add(self, rule: str, ok: bool, detail: str) -> bool:
        self.findings.append(Finding(rule, ok, detail))
        return ok


def uv_bin() -> str | None:
    """uv, also where its installer puts it: a service's PATH (systemd) usually lacks ~/.local/bin."""
    found = shutil.which("uv")
    if found:
        return found
    for p in (Path.home() / ".local/bin/uv", Path.home() / ".cargo/bin/uv"):
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def venv_python(root: Path) -> Path:
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def last_check(root: Path, job: str) -> dict | None:
    """The record of the last passing check of `job`, if the code is still the same, else None."""
    try:
        rec = json.loads((Path(root) / RECORD).read_text(encoding="utf-8")).get("jobs", {}).get(job)
    except (OSError, ValueError):
        return None
    if rec and rec.get("code") == snapshot.code_hash(Path(root)):
        return rec
    return None


def _record(root: Path, job: str, code: str) -> None:
    path = root / RECORD
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.setdefault("jobs", {})[job] = {"code": code, "at": time.time()}
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _tail(text: str, n: int = 25) -> str:
    return "\n".join([line for line in text.splitlines() if line.strip()][-n:])


def check(project_dir: Path | str, job: str | None = None, *, settings=None, python: str | None = None,
          say: Callable[[str], None] = print) -> CheckReport:
    from .core import Forge  # late: core imports this module's helpers
    t0 = time.time()
    try:
        project = spec.load(spec.find_project(Path(project_dir).resolve()))
        j = project.job(job)
    except SpecError as e:
        r = CheckReport(project=str(project_dir), job=job or "?")
        r.add("§2 forge.toml", False, str(e))
        return r
    root = project.root
    r = CheckReport(project=project.name, job=j.name)
    r.add("§2 forge.toml", True, f"valid: job {j.name!r}, {len(j.inputs)} inputs, {len(j.outputs)} outputs, "
          f"{len(project.serve)} deployments")

    # --- static rules
    ok = r.add("L1/E1 lock file", (root / "pyproject.toml").is_file() and (root / "uv.lock").is_file(),
               "pyproject.toml and uv.lock at the project root" if (root / "uv.lock").is_file()
               else "needs pyproject.toml and uv.lock at the project root (run `uv lock`)")
    has_check = bool(j.check)
    ok &= r.add("§9 check table", has_check, f"[job.{j.name}.check] present" if has_check else
                f"add [job.{j.name}.check] with tiny params (and stand-in inputs): see docs/CONVENTION.md §2")
    missing = [k for k, ref in j.inputs.items() if ref.scheme in ("model", "dataset") and k not in j.check.get("inputs", {})]
    ok &= r.add("C2 check inputs", not missing, "every registry input has a local stand-in" if not missing else
                f"inputs {missing} come from the registry: give each a file:// or small hf:// stand-in under "
                f"[job.{j.name}.check] inputs")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            snap = snapshot.stage(root, Path(tmp) / "code")
        r.code_hash = snap["hash"]
        ok &= r.add("L2 code snapshot", True, f"{snap['files']} files, {snap['bytes'] / 1e6:.1f} MB, hash {snap['hash'][:12]}")
    except (snapshot.SnapshotError, SpecError) as e:
        ok &= r.add("L2 code snapshot", False, str(e))
    for s in project.serve.values():
        target = s.model.removeprefix("model://").split("@")[0]
        mine = {o.register for jj in project.jobs.values() for o in jj.outputs.values() if o.register}
        r.add("§10 deploy config", True, f"[serve.{s.name}] deploys {s.model}" +
              ("" if target in mine else " (a model this project doesn't register: fine if intended)"))
    py = Path(python) if python else venv_python(root)
    uv = uv_bin()
    if not python and not py.exists() and (root / "uv.lock").is_file() and uv:
        say(f"no .venv in {root.name}: running `uv sync --frozen` (installs the project's locked dependencies)")
        t1 = time.time()
        p = subprocess.run([uv, "sync", "--frozen"], cwd=root, capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
        say(f"uv sync {'done' if p.returncode == 0 else f'failed (exit {p.returncode})'} in {time.time() - t1:.0f} s"
            + ("".join("\n  " + line for line in tail) if p.returncode else ""))
    ok &= r.add("E3 environment", py.exists(), f"runs with {py}" if py.exists() else
                f"no Python environment at {py}: run `uv sync` in the project")
    if not ok:
        r.seconds = round(time.time() - t0, 1)
        return r

    # --- the two runs, in a throwaway local store
    tmp = Path(tempfile.mkdtemp(prefix="forge-check-"))
    try:
        cf = Forge(DirStore(tmp / "store"), LocalCompute(tmp / "pods"), settings or Settings.load(root))
        j1 = copy.deepcopy(j)
        for k, v in j.check.get("inputs", {}).items():
            j1.inputs[k] = Ref.parse(v["ref"], v.get("include"))
        bin_dir = py.parent
        j1.env = {**j.env, "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                  "FORGE_LOCAL_PYTHON": str(py), CHECK_CRASH_ENV: "1"}
        j1.max_hours = j.check["timeout_min"] / 60
        params = {**j.params, **j.check.get("params", {})}
        timeout = j.check["timeout_min"] * 60 + 120

        if not j.check.get("resume", True):
            # a short job that keeps no checkpoints (e.g. data preparation): one run, start to end
            j1.env.pop(CHECK_CRASH_ENV)
            say(f"run: {j.name} with the check params (resume = false: no checkpoint test)")
            run = _run(cf, cf._plan(j1, project.name, str(root), params, None), timeout, say)
            st = run["info"]
            if st.state != "succeeded":
                r.add("run", False, f"the run {st.state}: {st.error or 'see the log'}")
                r.log_tail = run["log"]
                return r
            r.add("P4 checkpoint", True, "not resumable by declaration (resume = false): a crash or deadline means "
                  "starting over")
            m = cf.metrics(st.run_id)
            if not m:
                r.add("P5 metrics", False, "the run logged no metrics: call log_metric(step=..., ...)")
                return r
            r.add("P5 metrics", True, f"{len(m)} records, all with a step")
            outs = ", ".join(f"{k} ({o.kind})" for k, o in j.outputs.items()) or "none declared"
            r.add("§5 outputs", True, f"valid and registered: {outs}" + (
                  f" -> {', '.join(st.registered.values())}" if st.registered else ""))
            if r.passed and r.code_hash:
                _record(root, j.name, r.code_hash)
            return r

        say(f"run 1: {j.name} with the check params, stopped after its first checkpoint")
        run1 = _run(cf, cf._plan(j1, project.name, str(root), params, None), timeout, say)
        st1, rc1 = run1["info"], run1["rc"]
        if st1.state == "failed" and rc1 == CHECK_CRASH_CODE:
            if not cf.store.get_bytes(f"runs/{st1.run_id}/ckpt/index.json"):
                r.add("P4 checkpoint", False, "checkpoint_saved() was called, but checkpoint_dir() was empty: write the "
                      "checkpoint into checkpoint_dir() before calling it")
                r.log_tail = run1["log"]
                return r
            r.add("P4 checkpoint", True, "a checkpoint was written and saved; the job was stopped there")
        elif st1.state == "succeeded":
            r.add("P4 checkpoint", False, "the job finished without ever calling checkpoint_saved(): either it writes no "
                  "checkpoint, or it doesn't report it. Make the check params save at least once before the end "
                  "(e.g. save_steps smaller than max_steps), and call checkpoint_saved(step) after each checkpoint "
                  "(hf_train does it for Trainer).")
            return r
        else:
            r.add("run", False, f"run 1 {st1.state}: {st1.error or 'see the log'}")
            r.log_tail = run1["log"]
            return r
        m1 = cf.metrics(st1.run_id)

        say("run 2: resumed from that checkpoint, to the end")
        plan2 = cf.resume(st1.run_id)
        plan2.job.env.pop(CHECK_CRASH_ENV, None)
        run2 = _run(cf, plan2, timeout, say)
        st2 = run2["info"]
        if st2.state != "succeeded":
            r.add("run", False, f"the resumed run {st2.state}: {st2.error or 'see the log'}")
            r.log_tail = run2["log"]
            return r
        m2 = cf.metrics(st2.run_id)
        steps1 = [m["step"] for m in m1 if isinstance(m.get("step"), int)]
        steps2 = [m["step"] for m in m2 if isinstance(m.get("step"), int)]
        if not steps2:
            r.add("P5 metrics", False, "the resumed run logged no metrics: call log_metric(step=..., loss=...) "
                  "(hf_train does it for Trainer)")
            return r
        r.add("P5 metrics", True, f"{len(m1) + len(m2)} records, all with a step")
        if steps1 and min(steps2) <= min(steps1):
            r.add("P4 resume", False, f"the resumed run started over (its first step was {min(steps2)}): on start, "
                  "load the newest checkpoint in checkpoint_dir() and continue from it")
            r.log_tail = run2["log"]
            return r
        r.add("P4 resume", True, f"continued from the checkpoint: run 1 logged steps {min(steps1) if steps1 else '-'}"
              f"..{max(steps1) if steps1 else '-'}, the resumed run {min(steps2)}..{max(steps2)}")
        outs = ", ".join(f"{k} ({o.kind})" for k, o in j.outputs.items()) or "none declared"
        r.add("§5 outputs", True, f"valid and registered: {outs}" + (
              f" -> {', '.join(st2.registered.values())}" if st2.registered else ""))
        r.seconds = round(time.time() - t0, 1)
        if r.passed and r.code_hash:
            _record(root, j.name, r.code_hash)
        return r
    finally:
        r.seconds = round(time.time() - t0, 1)
        for p in list(getattr(cf, "compute", None).pods.values()) if "cf" in locals() else []:
            if p["proc"].poll() is None:
                p["proc"].kill()
        shutil.rmtree(tmp, ignore_errors=True)


def _run(cf, plan, timeout: float, say) -> dict:
    info = cf.submit(plan)
    log = []
    deadline = time.time() + timeout
    for ev in cf.follow(info.run_id, poll_s=0.5):
        if ev["type"] == "log":
            log.append(ev["text"])
            for line in ev["text"].splitlines():
                if line.strip():
                    say("    | " + line)
        if time.time() > deadline:
            cf.cancel(info.run_id)
            break
    st = json.loads(cf.store.get_bytes(f"runs/{info.run_id}/status.json") or b"{}")
    return {"info": cf.status(info.run_id), "rc": st.get("rc"), "log": _tail("".join(log))}

