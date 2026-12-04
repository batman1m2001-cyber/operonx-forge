"""Projects from git: the box clones a repo, the page lists its jobs (docs/PLATFORM_PLAN.md U1, PD1).

Layout under the projects dir (FORGE_PROJECTS_DIR, default ~/.local/share/operonx-forge/projects):
    <name>/project.json   url, branch, subdir, when added and pulled
    <name>/repo/          a shallow clone (depth 1) of the branch; the project is repo/<subdir>

The git token (GITHUB_TOKEN) is given to git through its environment for github.com only, never in the
command line or .git/config, and never leaves this box: pods still get only presigned URLs (D2).
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from . import spec
from .check import last_check
from .spec import SpecError

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")
URL_RE = re.compile(r"^https://[A-Za-z0-9.-]+(:\d+)?/[A-Za-z0-9._~/-]+$")
BRANCH_RE = re.compile(r"^[A-Za-z0-9._/][A-Za-z0-9._/-]{0,199}$")
GIT_TIMEOUT_S = 300


def _rmtree(path: Path, ignore_errors: bool = False) -> None:
    """shutil.rmtree that also deletes read-only files: git makes its packs read-only, and Windows refuses to delete those."""
    def clear_and_retry(fn, p, _exc):
        os.chmod(p, 0o700)
        fn(p)
    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=clear_and_retry)
        else:
            shutil.rmtree(path, onerror=clear_and_retry)
    except OSError:
        if not ignore_errors:
            raise


def default_dir() -> Path:
    return Path.home() / ".local" / "share" / "operonx-forge" / "projects"


class Projects:
    def __init__(self, root: Path | str, token: str = ""):
        self.root = Path(root)
        self._token = token
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings) -> "Projects":
        return cls(settings.get("FORGE_PROJECTS_DIR") or default_dir(), settings.get("GITHUB_TOKEN"))

    @property
    def has_token(self) -> bool:
        return bool(self._token)

    # ------------------------------------------------------------------ git

    def _git(self, args: list[str], url: str, cwd: Path | None = None) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true"}
        if self._token and (urlparse(url).hostname or "").lower() == "github.com":
            basic = base64.b64encode(f"x-access-token:{self._token}".encode()).decode()
            env |= {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                    "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}"}
        try:
            r = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise SpecError(f"git {args[0]} took over {GIT_TIMEOUT_S} s") from None
        if r.returncode:
            msg = (r.stderr or r.stdout).strip()
            if self._token:
                msg = msg.replace(self._token, "***")
            if "could not read Username" in msg or "Authentication failed" in msg or "Repository not found" in msg:
                msg += ("\n(a private repo needs GITHUB_TOKEN in Infisical: a fine-grained token with read access"
                        " to its contents)" if not self._token else "\n(check that GITHUB_TOKEN can read this repo)")
            raise SpecError(f"git {args[0]} failed: {msg[-1500:]}")
        return r.stdout

    @staticmethod
    def _commit(repo: Path) -> dict:
        out = subprocess.run(["git", "log", "-1", "--format=%H%x00%s%x00%an%x00%ct"], cwd=repo,
                             capture_output=True, text=True, timeout=30).stdout.strip()
        if not out:
            return {}
        sha, subject, author, at = out.split("\x00")
        return {"sha": sha, "subject": subject, "author": author, "at": int(at)}

    # ------------------------------------------------------------------ the four actions

    def add(self, url: str, branch: str = "main", subdir: str = "", name: str = "") -> dict:
        url, branch, subdir = (url or "").strip().rstrip("/"), (branch or "main").strip(), (subdir or "").strip().strip("/")
        if not URL_RE.match(url):
            raise SpecError("the repo URL must be https://host/owner/repo")
        if not BRANCH_RE.match(branch) or ".." in branch:
            raise SpecError(f"bad branch {branch!r}")
        if subdir and (subdir.startswith(("-", ".")) or ".." in subdir.split("/") or not re.match(r"^[\w./-]+$", subdir)):
            raise SpecError(f"bad folder {subdir!r}: a path inside the repo, like examples/qlora-sft")
        name = (name or "").strip().lower() or (subdir.rsplit("/", 1)[-1] if subdir else url.rsplit("/", 1)[-1].removesuffix(".git")).lower()
        name = re.sub(r"[^a-z0-9._-]", "-", name)
        if not NAME_RE.match(name):
            raise SpecError(f"bad project name {name!r} (lowercase letters, digits, . _ -)")
        with self._lock:
            home = self.root / name
            if home.exists():
                raise SpecError(f"there is already a project {name!r}; pick another name or remove it first")
            tmp = self.root / f".{name}.adding"
            _rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            try:
                self._git(["clone", "--depth", "1", "--single-branch", "--branch", branch, "--", url, str(tmp / "repo")], url)
                if subdir and not (tmp / "repo" / subdir).is_dir():
                    raise SpecError(f"the repo has no folder {subdir!r} on {branch}")
                now = time.time()
                meta = {"name": name, "url": url, "branch": branch, "subdir": subdir, "added_at": now, "pulled_at": now}
                (tmp / "project.json").write_text(json.dumps(meta, indent=1) + "\n")
                tmp.rename(home)
            except BaseException:
                _rmtree(tmp, ignore_errors=True)
                raise
        return self.get(name)

    def pull(self, name: str) -> dict:
        meta = self._meta(name)
        repo = self.root / name / "repo"
        with self._lock:
            before = self._commit(repo).get("sha")
            self._git(["fetch", "--depth", "1", "origin", meta["branch"]], meta["url"], cwd=repo)
            self._git(["reset", "--hard", "FETCH_HEAD"], meta["url"], cwd=repo)
            meta["pulled_at"] = time.time()
            (self.root / name / "project.json").write_text(json.dumps(meta, indent=1) + "\n")
        out = self.get(name)
        out["changed"] = before != (out.get("commit") or {}).get("sha")
        return out

    def remove(self, name: str) -> dict:
        self._meta(name)
        with self._lock:
            _rmtree(self.root / name)
        return {"removed": name}

    def list(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        names = sorted(p.name for p in self.root.iterdir() if p.is_dir() and NAME_RE.match(p.name) and (p / "project.json").is_file())
        return [self.get(n) for n in names]

    # ------------------------------------------------------------------ reading one

    def _meta(self, name: str) -> dict:
        if not NAME_RE.match(name or ""):
            raise SpecError(f"bad project name {name!r}")
        try:
            return json.loads((self.root / name / "project.json").read_text())
        except FileNotFoundError:
            raise SpecError(f"no project {name!r}") from None

    def path(self, name: str) -> Path:
        meta = self._meta(name)
        return self.root / name / "repo" / meta.get("subdir", "")

    def get(self, name: str) -> dict:
        meta = self._meta(name)
        root = self.path(name)
        out = meta | {"path": str(root), "commit": self._commit(self.root / name / "repo"), "jobs": [], "serve": [],
                      "forge_toml": (root / "forge.toml").is_file(), "error": None, "description": ""}
        if not out["forge_toml"]:
            return out  # any repo is fine: pod sessions (U3) do not need a forge.toml
        try:
            p = spec.load(root)
        except SpecError as e:
            out["error"] = str(e)
            return out
        out["description"] = p.description
        out["serve"] = sorted(p.serve)
        for j in p.jobs.values():
            chk = last_check(root, j.name)
            out["jobs"].append({"name": j.name, "run": j.run, "gpu": j.gpu, "min_vram_gb": j.min_vram_gb,
                                "max_price": j.max_price, "max_hours": j.max_hours, "cloud": j.cloud,
                                "outputs": {k: o.__dict__ for k, o in j.outputs.items()},
                                "checked_at": chk["at"] if chk else None})
        return out
