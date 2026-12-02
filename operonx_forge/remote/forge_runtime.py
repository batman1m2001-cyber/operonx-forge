"""How training code talks to Forge (docs/CONVENTION.md §3). Standard library only; Forge puts this file on
PYTHONPATH on pods and during `forge check`, so it is never a dependency of your project.

    from forge_runtime import inp, out, params, seed_everything, checkpoint_dir, checkpoint_saved, log_metric, write_card

    p = params(seed=0, lr=2e-4, epochs=3)       # every param the code accepts, with its default
    seed_everything(p["seed"])
    base = inp("base")                          # local path of the input "base" from forge.toml
    ...                                         # train; checkpoints into checkpoint_dir(), then checkpoint_saved(step)
    log_metric(step=10, loss=1.23)              # charted in `forge ui`; the last values go into the registry
    model.save_pretrained(out("adapter"))
    write_card("adapter", description="...", metrics={"eval_loss": 0.41})

With Hugging Face Trainer, `hf_train(trainer)` handles checkpoints, resume and metrics.
Outside Forge (plain `python train.py`) the defaults apply and metrics are not recorded.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

CHECK_CRASH_ENV = "FORGE_CHECK_CRASH_AFTER_CHECKPOINT"
CHECK_CRASH_CODE = 75  # `forge check` recognises a run it stopped on purpose by this exit code


def _map(var: str) -> dict:
    return json.loads(os.environ.get(var) or "{}")


def inp(name: str, default: str | None = None) -> str:
    """Local path of an input declared in forge.toml. Raises KeyError for an undeclared name (rule P1)."""
    path = _map("FORGE_INPUTS").get(name, default)
    if path is None:
        raise KeyError(f"no input named {name!r} in forge.toml; declared: {sorted(_map('FORGE_INPUTS'))}")
    return path


def out(name: str, default: str | None = None) -> str:
    """The empty local directory to write the output `name` into. Raises KeyError for an undeclared name (P1)."""
    path = _map("FORGE_OUTPUTS").get(name, default)
    if path is None:
        raise KeyError(f"no output named {name!r} in forge.toml; declared: {sorted(_map('FORGE_OUTPUTS'))}")
    os.makedirs(path, exist_ok=True)
    return path


def params(**defaults) -> dict:
    """The job's params (forge.toml + `--param` overrides) on top of `defaults`.

    `defaults` must list every param the code accepts (rule P2): a param from forge.toml or the command line
    that the code doesn't declare is an error, so a typo never goes unnoticed."""
    given = json.loads(os.environ.get("FORGE_PARAMS") or "{}")
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ValueError(f"params not declared by the code: {unknown}. The code declares: {sorted(defaults)}. "
                         "Fix the name in forge.toml / --param, or add it to params(...) with a default.")
    return {**defaults, **given}


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (whichever are installed), for repeatable runs (rule P3)."""
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)  # for subprocesses started from here on
    try:
        import numpy
        numpy.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def checkpoint_dir(default: str = "checkpoints") -> str:
    """Write checkpoints here (rule P4): Forge uploads it every few minutes and restores it on `forge resume`."""
    path = os.environ.get("FORGE_CHECKPOINT_DIR", default)
    os.makedirs(path, exist_ok=True)
    return path


def checkpoint_saved(step: int) -> None:
    """Call right after a checkpoint in checkpoint_dir() is complete (rule P4).

    `forge check` uses it to stop the job here, as a crash would, and then resumes it to prove that the
    checkpoint really brings training back to this point."""
    print(f"[forge] checkpoint saved at step {step}", flush=True)
    if os.environ.get(CHECK_CRASH_ENV) == "1":
        print(f"[forge check] stopping the job after its first checkpoint (step {step}), as a crash would", flush=True)
        sys.stderr.flush()
        os._exit(CHECK_CRASH_CODE)  # not SystemExit: training code must not be able to catch it


def log_metric(**values) -> None:
    """Append one metrics record (rule P5): an integer `step` plus numbers, e.g. log_metric(step=10, loss=1.2).
    Non-finite numbers (NaN, inf) are recorded as null."""
    step = values.get("step")
    if not isinstance(step, int) or isinstance(step, bool):
        raise ValueError(f"log_metric needs an integer step=..., got {step!r}")
    rec = {}
    for k, v in values.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"log_metric: {k}={v!r} is not a number")
        rec[k] = v if math.isfinite(v) else None
    path = os.environ.get("FORGE_METRICS_FILE")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 1), **rec}) + "\n")


def write_card(output: str, **fields) -> None:
    """Describe an output (rule P7): writes forge.json into it, e.g.
    write_card("adapter", description="Callbot LoRA on Qwen3-1.7B", metrics={"eval_loss": 0.41}).
    Calling it again adds to the card."""
    path = os.path.join(out(output), "forge.json")
    card = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            card = json.load(f)
    card.update(fields)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1, ensure_ascii=False)


# --- Hugging Face Trainer

def hf_train(trainer, **train_kwargs):
    """Train a transformers Trainer the Forge way (rules P4, P5) and return trainer.train()'s result:
    metrics go to log_metric, every save calls checkpoint_saved, and training resumes from the newest
    checkpoint in checkpoint_dir(). The Trainer must have output_dir=checkpoint_dir() and save checkpoints."""
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    ck = os.path.realpath(checkpoint_dir())
    if os.path.realpath(trainer.args.output_dir) != ck:
        raise ValueError(f"TrainingArguments(output_dir=...) must be checkpoint_dir() ({ck}), "
                         f"not {trainer.args.output_dir}: otherwise checkpoints are lost and resume can't work")
    if getattr(trainer.args.save_strategy, "value", trainer.args.save_strategy) == "no":
        raise ValueError("TrainingArguments(save_strategy='no') never saves a checkpoint: use 'steps' with save_steps")

    class ForgeCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if state.is_world_process_zero:
                nums = {k: v for k, v in (logs or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if nums:
                    log_metric(step=int(state.global_step), **nums)

        def on_save(self, args, state, control, **kw):
            if state.is_world_process_zero:
                checkpoint_saved(int(state.global_step))

    trainer.add_callback(ForgeCallback())
    last = get_last_checkpoint(ck) if os.path.isdir(ck) else None
    if last:
        print(f"[forge] resuming from {last}", flush=True)
    return trainer.train(resume_from_checkpoint=last, **train_kwargs)
