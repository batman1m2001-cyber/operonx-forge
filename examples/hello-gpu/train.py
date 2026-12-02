"""A stand-in for a training script: a few "steps" on the GPU, with checkpoints, metrics and an output.

Works anywhere: on a pod it uses CUDA; elsewhere (or without torch) it just counts.
`--param fail_at=12` makes it crash at step 12, to try `forge resume`.
`--param step_s=1 --param save_every=150` makes it behave like a real trainer: slow steps, a checkpoint
every N steps (the runner uploads a checkpoint only once it has stopped changing for a minute).
"""
import json
import os
import time

from forge_runtime import checkpoint_dir, inp, log_metric, out, params

p = params(steps=30, fail_at=-1, step_s=0.05, save_every=1)
ckpt = os.path.join(checkpoint_dir(), "state.json")
start = json.load(open(ckpt))["step"] + 1 if os.path.exists(ckpt) else 0
print(f"steps {start}..{p['steps'] - 1}" + (" (resumed)" if start else ""), flush=True)

try:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(2048, 2048, device=dev)
    print("torch", torch.__version__, "on", torch.cuda.get_device_name() if dev == "cuda" else "cpu", flush=True)
except ImportError:
    torch, x = None, None

loss = 1.0
for step in range(start, p["steps"]):
    if step == p["fail_at"]:
        raise SystemExit(f"failing on purpose at step {step}")
    if torch is not None:
        y = x @ x
        loss = float(y.abs().mean()) / (step + 1)
    else:
        loss = 1.0 / (step + 1)
    log_metric(step=step, loss=round(loss, 5))
    if (step + 1) % p["save_every"] == 0 or step == p["steps"] - 1:
        json.dump({"step": step}, open(ckpt, "w"))
        print(f"checkpoint at step {step}", flush=True)
    time.sleep(p["step_s"])

notes = open(inp("notes")).read()
with open(os.path.join(out("result"), "result.json"), "w") as f:
    json.dump({"steps": p["steps"], "final_loss": loss, "notes_chars": len(notes), "resumed_from": start}, f)
with open(os.path.join(out("result"), "forge.json"), "w") as f:
    json.dump({"note": "hello-gpu example"}, f)
print("done", flush=True)
