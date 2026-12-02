# operonx-forge

Run **your own training code** on rented [RunPod](https://www.runpod.io) GPUs, keep what it produces
in a versioned registry on [Cloudflare R2](https://www.cloudflare.com/developer-platform/r2/), and
serve a trained model as an OpenAI-compatible endpoint that costs nothing while idle.

```
forge.toml + your code ──► forge check (local) ──► R2 ──► GPU pod runs it ──► registry (R2) ──► RunPod Serverless (vLLM)
                                                            └─ deletes itself               └─ OpenAI-compatible URL, scales to zero
```

Forge doesn't decide how you train: no `framework: transformers`, no `method: qlora`. It moves your
code and data to a GPU, runs any command, keeps the outputs with full lineage, and makes sure the
GPU stops billing.

**Status:** early, built for one person's workflow, but every path has run for real. Measured on
RunPod Community GPUs:

| | |
|---|---|
| A QLoRA fine-tune of Qwen3-0.6B, end to end, registered with lineage | **$0.003** |
| Deadline fires, checkpoint uploaded, pod deletes itself with the laptop idle; then `resume` and `cancel` | **$0.015** for all three |
| Serverless endpoint: scale to zero, then wake from zero and answer | **149 s** cold, under 3 s warm |

Details and the lessons behind each design choice: [docs/FINDINGS.md](docs/FINDINGS.md). Design and
decisions: [FORGE_PLAN.md](FORGE_PLAN.md).

## Why it is safe to leave running

Every pod carries its own limits, so nothing depends on your laptop staying online:

- **Deadline inside the pod:** the job is stopped at `max_hours`, and the pod is killed 15 minutes
  later whatever happens. The time is absolute, so a container restart can't extend it.
- **The pod deletes itself** when its job ends, fails or hits the deadline.
- **A reconciler** runs at the start of every `forge` command (and as `forge sync`) and deletes any
  Forge pod that should no longer exist.
- **Nothing billed starts without asking:** `forge run` and `forge serve up` print the worst-case
  cost and wait for `y`.
- **Pods get no storage keys**, only presigned URLs for their own run's files.
- **Endpoints keep 0 workers when idle.** A failed start is scaled to zero, and `forge sync` resets
  any pinned worker.

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- A **RunPod** account with credit and an API key (REST API v2)
- A **Cloudflare R2** bucket and an API token limited to it (Object Read & Write). The first 10 GB
  are free, and downloads cost nothing.
- A **Hugging Face** token, if your jobs download models from the Hub

## Setup

```
git clone https://github.com/batman1m2001-cyber/operonx-forge
cd operonx-forge
uv sync
cp .env.example .env      # fill in R2_*, RUNPOD_API_KEY, HF_TOKEN (never commit this file)
uv run forge setup        # checks R2, RunPod and Hugging Face; only reads
```

Try everything for free first: `uv run forge --local …` uses a local folder instead of R2 and local
processes instead of pods.

## A training project

Every training project follows one standard, [docs/CONVENTION.md](docs/CONVENTION.md), so that any
project can be read, checked, run, resumed, traced and deployed the same way, whoever wrote it. It
covers the layout, `forge.toml`, the rules for the code, the data format, what each output must
contain, where everything is stored, names, dependencies and deployment. Start from a template that
already follows it:

```
uv run forge init my-lora --template sft-lora     # LoRA chat fine-tune with Hugging Face Trainer
uv run forge init my-data --template dataset      # a job that builds a chat dataset from raw data
```

`forge.toml` is the project's only config:

```toml
[project]
name = "my-lora"

[job.train]
run = "python train.py"   # any command
max_hours = 2             # hard limit, enforced inside the pod
max_price = 0.40          # $/h per GPU: anything pricier is never rented
min_vram_gb = 16

[job.train.params]        # every tunable value; the code declares the same names
seed = 0
lr = 2e-4
max_steps = -1

[job.train.inputs]
base = "hf://Qwen/Qwen3-0.6B"
data = "dataset://my-data@latest"

[job.train.outputs]
adapter = { kind = "peft-adapter", base = "base", register = "my-lora" }

[job.train.check]         # a tiny version of the job, for `forge check`
params = { max_steps = 4, save_steps = 2 }
inputs = { base = "hf://trl-internal-testing/tiny-Qwen3ForCausalLM", data = "file://data/sample" }

[serve.my-bot]            # how a trained version is deployed
model = "my-lora@prod"
```

The code talks to Forge through one small stdlib-only helper that Forge puts on the path:
`from forge_runtime import inp, out, params, checkpoint_dir, checkpoint_saved, log_metric, write_card, hf_train`.
Datasets are folders with a `dataset.json` card and `train.jsonl` (formats: `chat`, `text`,
`preference`, `retrieval`, `custom`); outputs are `hf-model`, `peft-adapter` or `dataset`, and are
validated before upload. Dependencies come from the project's `uv.lock`; torch comes from the image.

**`forge check`** proves a project follows the standard, for free, on your machine. It runs the job
with the check params, **crashes it right after its first checkpoint, resumes it**, and passes only if
the resumed run continues rather than starting over, the outputs are valid and the metrics are
logged. `forge run` refuses code that hasn't passed (`--no-check` overrides, and the lineage records it).

```
uv run forge check                   # free, local, ~1 min
uv run forge run train --dry-run     # the GPUs it would try and the worst-case cost; creates nothing
uv run forge run train               # asks, creates the pod, follows the log (Ctrl-C only stops watching)
uv run forge runs | status <run> | logs <run> -f | cancel <run> | resume <run>
uv run forge models | show my-lora@latest | tag my-lora@3 prod | pull my-lora@prod ./out
uv run forge push ./data/my-data --name my-data   # put a dataset folder into the registry
uv run forge ps | sync                        # pods alive; delete strays, register finished runs
```

Two working examples: [examples/hello-gpu](examples/hello-gpu) (under a tenth of a cent; checkpoints,
metrics, resume) and [examples/qlora-sft](examples/qlora-sft) (a real QLoRA fine-tune, made from the
`sft-lora` template).

## Serving

A registered `peft-adapter` (on a public `hf://` base) or `hf-model` becomes an OpenAI-compatible
endpoint on RunPod Serverless, using RunPod's stock vLLM worker:

```
uv run forge serve up my-bot --dry-run                     # from the project: what [serve.my-bot] says
uv run forge serve up chat --model my-lora@prod --dry-run   # or all on the command line
uv run forge serve up chat --model my-lora@prod             # asks, creates the endpoint, smoke-tests it
uv run forge serve warm chat                                # wake it before apps call it
uv run forge serve test chat "Hello"
uv run forge serve up chat --model my-lora@4                # same URL, new version
uv run forge serve ls | status chat | down chat
```

Your weights never go to Hugging Face or any other host. The first worker copies the version from
R2 onto a RunPod global volume (first 100 GB free), and later workers read it from there.

**Cold starts:** with 0 workers, the OpenAI route fails on a cold start (timeout or 502), but the job
queue waits it out. Wake the endpoint first. From an app (needs only `httpx`):

```python
from operonx_forge.client import wake
wake(endpoint_id, os.environ["RUNPOD_SERVE_KEY"])   # returns once a worker answers; instant when warm
# then call https://api.runpod.ai/v2/<endpoint_id>/openai/v1 with any OpenAI client
```

Give apps their own RunPod key limited to Serverless (`RUNPOD_SERVE_KEY`), never the account key
that can create pods.

## The web page

```
uv run forge ui           # opens http://127.0.0.1:8765 (Ctrl+C stops the page, not your runs)
```

It shows:
- runs, with a live log, metric charts and params;
- the registry, with lineage;
- endpoints, with their live workers;
- what is costing money right now: pods alive, $/h and your balance.

It can cancel a run, run the reconciler, and warm or take down an endpoint. Starting anything paid
stays in the CLI. It serves 127.0.0.1 only.

![Runs](docs/screenshots/01-runs.png)
![A fine-tune run: metrics and log](docs/screenshots/02-run-qlora-sft-succeeded.png)

All pages: [docs/screenshots](docs/screenshots).

## Tests

```
uv run pytest       # free, about a minute: whole runs through the real runner on local processes,
                    # serving against a fake RunPod API, and the web page's API
```

## Limits

- One GPU type per pod and one pod per run; no multi-node training.
- RunPod only, for both training and serving.
- One user per registry: there is no locking between people.

## License

[MIT](LICENSE)
