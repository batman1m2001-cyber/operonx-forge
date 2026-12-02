"""`forge init`: start a project that already follows docs/CONVENTION.md.

Each template is a folder here. Text files get `{{name}}` replaced by the project name; files stored as
`_gitignore` / `_forgeignore` become `.gitignore` / `.forgeignore` (stored without the dot so they don't act
on this repository).
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

HERE = Path(__file__).parent
TEMPLATES = {
    "sft-lora": "LoRA chat fine-tune with Hugging Face Trainer",
    "dataset": "a job that builds a chat dataset from raw data",
}
DOTTED = {"_gitignore": ".gitignore", "_forgeignore": ".forgeignore"}
TEXT = {".py", ".toml", ".md", ".json", ".jsonl", ".txt", ""}


def project_name(text: str) -> str:
    """A valid project name (docs/CONVENTION.md §7) from a folder name."""
    name = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-._")
    return name[:64] or "my-project"


def init(dest: Path | str, template: str, name: str | None = None) -> list[str]:
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; choose from {', '.join(TEMPLATES)}")
    dest = Path(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError(f"{dest} already exists and is not empty")
    name = project_name(name or dest.resolve().name)
    src = HERE / template
    written = []
    for f in sorted(src.rglob("*")):
        if f.is_dir() or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(src)
        rel = rel.with_name(DOTTED.get(rel.name, rel.name))
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in TEXT:
            text = f.read_text(encoding="utf-8").replace("{{name}}", name)
            target.write_text(text, encoding="utf-8", newline="\n")
        else:
            shutil.copyfile(f, target)
        written.append(rel.as_posix())
    return written
