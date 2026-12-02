"""A stand-in for a training script: a few "steps" on the GPU, with checkpoints, metrics and an output.

It follows docs/CONVENTION.md like a real job does, so it is also the shortest example of the rules:
inputs and outputs by name (P1), every value a param (P2), a seed (P3), checkpoints that a resumed run
continues from (P4), metrics with a step (P5), an output that validates (P6) and its card (P7).

Works anywhere: on a pod it uses CUDA; elsewhere (or without torch) it just counts.
`--param fail_at=12` makes it crash at step 12, to try `forge resume`.
`--param step_s=1 --param save_every=150` makes it behave like a real trainer: slow steps, a checkpoint
every N steps (the runner uploads a checkpoint only once it has stopped changing for a minute).
"""
import json
import os
import random
import time

from forge_runtime import checkpoint_dir, checkpoint_saved, inp, log_metric, out, params, seed_everything, write_card

p = params(seed=0, steps=30, fail_at=-1, step_s=0.05, save_every=1)
seed_everything(p["seed"])
ckpt = os.path.join(checkpoint_dir(), "state.json")
start = 0
if os.path.exists(ckpt):  # P4: continue from the newest checkpoint
    with open(ckpt) as f:
        start = json.load(f)["step"] + 1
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
        loss = (1.0 + random.random() * 0.01) / (step + 1)
    log_metric(step=step, loss=round(loss, 5))
    if (step + 1) % p["save_every"] == 0 or step == p["steps"] - 1:
        with open(ckpt, "w") as f:
            json.dump({"step": step}, f)
        checkpoint_saved(step)
    time.sleep(p["step_s"])

# the output: a tiny `text` dataset (docs/CONVENTION.md §4), one line per note
notes = [line.strip() for line in open(inp("notes"), encoding="utf-8") if line.strip()]
d = out("result")
with open(os.path.join(d, "train.jsonl"), "w", encoding="utf-8", newline="\n") as f:
    f.writelines(json.dumps({"text": n}, ensure_ascii=False) + "\n" for n in notes)
with open(os.path.join(d, "dataset.json"), "w", encoding="utf-8") as f:
    json.dump({"format": "text", "description": "the notes input, one record per line (hello-gpu example)"}, f, indent=1)
write_card("result", description="hello-gpu example output", steps=p["steps"], final_loss=round(loss, 5),
           resumed_from=start)
print("done", flush=True)
