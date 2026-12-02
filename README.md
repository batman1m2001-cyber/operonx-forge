# operonx-forge

Run your own training code on rented RunPod GPUs. Forge keeps what it produces in a versioned
registry on Cloudflare R2, and every pod deletes itself when the job ends or its deadline passes.
Design and decisions: [FORGE_PLAN.md](FORGE_PLAN.md). Lessons from real runs: [docs/FINDINGS.md](docs/FINDINGS.md).

## Setup

```
uv sync
cp .env.example .env      # fill in R2_*, RUNPOD_API_KEY, HF_TOKEN
uv run forge setup        # checks R2, RunPod and Hugging Face; reads only
```

## A run

Put a `forge.toml` next to your training code (see [examples/hello-gpu](examples/hello-gpu)):

```toml
[job.sft]
run = "python train.py"
max_hours = 2             # hard limit, enforced inside the pod
max_price = 0.40          # $/h per GPU
min_vram_gb = 24

[job.sft.inputs]
base = "hf://Qwen/Qwen3-0.6B"
data = "dataset://vi-calls@latest"

[job.sft.outputs]
adapter = { kind = "peft-adapter", base = "base", register = "vi-lora" }
```

Your code reads `FORGE_INPUT_BASE`, writes into `FORGE_OUTPUT_ADAPTER`, and may use
`FORGE_PARAMS`, `FORGE_CHECKPOINT_DIR` and `FORGE_METRICS_FILE` (or `from forge_runtime import
inp, out, params, checkpoint_dir, log_metric`). Dependencies come from your `uv.lock` or
`requirements.txt`; torch comes from the image.

```
uv run forge run sft --dry-run       # GPUs it would try + the worst-case cost; creates nothing
uv run forge run sft                 # asks before creating the pod, then follows the log
uv run forge runs | status <run> | logs <run> -f | cancel <run> | resume <run>
uv run forge models | show vi-lora@latest | tag vi-lora@3 prod | pull vi-lora@prod ./out
uv run forge push ./data --name vi-calls      # a dataset into the registry
uv run forge ps | sync                        # pods alive; kill strays, register finished runs
```

`uv run forge --local …` does all of this for free: a local directory instead of R2, local
processes instead of pods.

## Serving

A registered `peft-adapter` (on an `hf://` base) or `hf-model` becomes an OpenAI-compatible
endpoint on RunPod Serverless (vLLM). It scales to zero, so it costs nothing while idle:

```
uv run forge serve up callbot --model vi-lora@prod --dry-run   # what it publishes, GPU pools, cost
uv run forge serve up callbot --model vi-lora@prod             # asks, then publishes + creates + smoke-tests
uv run forge serve warm callbot                                # wake it (3-6 min cold), then apps can call it
uv run forge serve test callbot "Xin chào"
uv run forge serve up callbot --model vi-lora@4                # same URL, new version
uv run forge serve ls | status callbot | down callbot
```

Weights stay in your storage: the first worker copies the version from R2 onto a RunPod global
volume (`forge-models`, first 100 GB free), and later workers read it from there. `up` prints the
`llm:` block for operonx `resources.yaml`. Apps should call the endpoint with `RUNPOD_SERVE_KEY`, a
RunPod key limited to serverless, not the account key.

With 0 idle workers the endpoint's OpenAI URL fails on a cold start (timeout or 502), so wake it
first. From an app (needs only httpx):

```python
from operonx_forge.client import wake
wake(endpoint_id, os.environ["RUNPOD_SERVE_KEY"])   # waits through the queue; instant when warm
```

## The web page

```
forge ui                 # opens http://127.0.0.1:8765 (Ctrl+C stops the page, not your runs)
```

Runs (live log, metrics charts, params), the registry with lineage, endpoints with their live
workers, and what is costing money right now (pods alive, $/h, balance). It can cancel a run, run
the reconciler, warm or take down an endpoint. Starting anything paid stays in the CLI. It serves
127.0.0.1 only.

## Tests

```
uv run pytest       # whole runs through the real runner, locally; plus serving against fake APIs; ~25 s, free
```
