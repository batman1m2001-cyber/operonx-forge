"""Snapshot of a training project: which files go to the pod, and their content hash."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pathspec

ALWAYS_EXCLUDE = [  # even if git tracks them
    ".git/", ".env", ".env.*", "!.env.example", "*.pem", "*.key", ".forge-local/",
    ".forge-check.json",  # the local record of the last passing `forge check`; part of no snapshot
]
DEFAULT_EXCLUDE = [".venv/", "venv/", "__pycache__/", "*.pyc", "node_modules/", ".ipynb_checkpoints/",
                   ".pytest_cache/", ".mypy_cache/", ".ruff_cache/", "wandb/", "outputs/", "checkpoints/"]
MAX_FILE_MB = 50
MAX_TOTAL_MB = 200


class SnapshotError(ValueError):
    pass


def _spec(lines: list[str]) -> pathspec.PathSpec:
    return pathspec.GitIgnoreSpec.from_lines(lines)


def project_files(root: Path) -> list[str]:
    """Relative posix paths: git's view of the project (tracked + untracked, minus ignored) when it is a git repo,
    else every file minus .gitignore rules; then minus .forgeignore and the built-in excludes."""
    root = Path(root).resolve()
    files = None
    try:
        r = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=root, capture_output=True, timeout=60)
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and top.returncode == 0:
            files = [f for f in r.stdout.decode().split("\0") if f]
    except (OSError, subprocess.TimeoutExpired):
        pass
    if files is None:
        ignore = DEFAULT_EXCLUDE + _read(root / ".gitignore")
        files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
        files = [f for f in files if not _spec(ignore).match_file(f)]
    rules = DEFAULT_EXCLUDE + _read(root / ".forgeignore") + ALWAYS_EXCLUDE
    spec = _spec(rules)
    return sorted(f for f in files if not spec.match_file(f) and (root / f).is_file())


def _read(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


def stage(root: Path, dest: Path) -> dict:
    """Copy the snapshot into `dest` (shell scripts get LF line endings) and return {hash, files, bytes}."""
    root = Path(root).resolve()
    files = project_files(root)
    if not files:
        raise SnapshotError(f"nothing to upload from {root}")
    total, h, big = 0, hashlib.sha256(), []
    for rel in files:
        src, dst = root / rel, Path(dest) / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".sh":
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))  # CRLF breaks bash (a P1 lesson)
        else:
            shutil.copyfile(src, dst)
        size = dst.stat().st_size
        if size > MAX_FILE_MB << 20:
            big.append(f"{rel} ({size >> 20} MB)")
        total += size
        h.update(rel.encode() + b"\0" + hashlib.sha256(dst.read_bytes()).hexdigest().encode() + b"\n")
    if big:
        raise SnapshotError("files too big for the code snapshot (make them inputs, or add them to .forgeignore): " + ", ".join(big))
    if total > MAX_TOTAL_MB << 20:
        raise SnapshotError(f"the code snapshot is {total >> 20} MB (limit {MAX_TOTAL_MB}); move data to inputs or .forgeignore")
    return {"hash": h.hexdigest()[:32], "files": len(files), "bytes": total, "list": files}


def code_hash(root: Path) -> str:
    """The hash `stage` gives, without copying anything (to compare with the last passing `forge check`)."""
    root = Path(root).resolve()
    h = hashlib.sha256()
    for rel in project_files(root):
        data = (root / rel).read_bytes()
        if (root / rel).suffix == ".sh":
            data = data.replace(b"\r\n", b"\n")  # as stage() does
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).hexdigest().encode() + b"\n")
    return h.hexdigest()[:32]


def content_hash(path: Path) -> str:
    """Hash of a file or a directory tree (paths + contents)."""
    path = Path(path)
    h = hashlib.sha256()
    items = [(path.name, path)] if path.is_file() else [(p.relative_to(path).as_posix(), p) for p in sorted(path.rglob("*")) if p.is_file()]
    for rel, p in items:
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                fh.update(block)
        h.update(rel.encode() + b"\0" + fh.hexdigest().encode() + b"\n")
    return h.hexdigest()[:32]
