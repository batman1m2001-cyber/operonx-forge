"""Optional helper for training code run by Forge. Standard library only; Forge puts it on PYTHONPATH.

    from forge_runtime import inp, out, params, checkpoint_dir, log_metric

    base = inp("base")                 # local path of the input named "base" in forge.toml
    model.save_pretrained(out("adapter"))
    log_metric(step=10, loss=1.23)     # recorded with the run, and the last values go into the registry

Outside Forge (plain `python train.py` on your machine) set the same env vars, or pass defaults.
"""
from __future__ import annotations

import json
import os
import time


def _map(var: str) -> dict:
    return json.loads(os.environ.get(var) or "{}")


def inp(name: str, default: str | None = None) -> str:
    """Local path of an input. Raises KeyError if it isn't declared and no default is given."""
    path = _map("FORGE_INPUTS").get(name, default)
    if path is None:
        raise KeyError(f"no input named {name!r}; declared: {sorted(_map('FORGE_INPUTS'))}")
    return path


def out(name: str, default: str | None = None) -> str:
    """Empty local directory to write the output named `name` into."""
    path = _map("FORGE_OUTPUTS").get(name, default)
    if path is None:
        raise KeyError(f"no output named {name!r}; declared: {sorted(_map('FORGE_OUTPUTS'))}")
    os.makedirs(path, exist_ok=True)
    return path


def params(**defaults) -> dict:
    """The job's params (forge.toml + --param overrides), on top of the defaults given here."""
    return {**defaults, **json.loads(os.environ.get("FORGE_PARAMS") or "{}")}


def checkpoint_dir(default: str = "checkpoints") -> str:
    """Write checkpoints here; Forge uploads it every few minutes and restores it on `forge resume`."""
    path = os.environ.get("FORGE_CHECKPOINT_DIR", default)
    os.makedirs(path, exist_ok=True)
    return path


def log_metric(**values) -> None:
    """Append one metrics record, e.g. log_metric(step=10, loss=1.2)."""
    path = os.environ.get("FORGE_METRICS_FILE")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 1), **values}) + "\n")
