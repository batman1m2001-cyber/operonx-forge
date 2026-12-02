"""Credentials and switches, from the environment and .env files. Never logged, never sent to a pod
except for the few secrets a pod needs (an HF token, and names listed in a job's `secrets`)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

USER_ENV = Path.home() / ".config" / "operonx-forge" / ".env"


def read_dotenv(path: Path) -> dict[str, str]:
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip().removeprefix("export ").strip()] = v.strip().strip('"').strip("'")
    return out


def find_dotenv(start: Path) -> Path | None:
    for d in [start, *start.parents]:
        if (d / ".env").is_file():
            return d / ".env"
    return None


@dataclass
class Settings:
    values: dict[str, str] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, start: Path | None = None) -> "Settings":
        """Real env vars win, then the nearest .env above `start`, then ~/.config/operonx-forge/.env."""
        values, sources = {}, []
        for path in [USER_ENV, find_dotenv((start or Path.cwd()).resolve())]:
            if path and path.is_file():
                values.update({k: v for k, v in read_dotenv(path).items() if v})
                sources.append(str(path))
        values.update({k: v for k, v in os.environ.items() if v})
        return cls(values, sources)

    def get(self, name: str, default: str = "") -> str:
        return self.values.get(name, default)

    def need(self, *names: str) -> None:
        missing = [n for n in names if not self.get(n)]
        if missing:
            where = ", ".join(self.sources) or "no .env found"
            raise RuntimeError(f"missing settings: {', '.join(missing)} (looked in the environment and {where})")

    @property
    def pod_hf_token(self) -> str:
        """A read-only token is enough on a pod and safer on Community hosts; fall back to HF_TOKEN."""
        return self.get("HF_TOKEN_READ") or self.get("HF_TOKEN")
