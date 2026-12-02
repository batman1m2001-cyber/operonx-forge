# The Forge project standard (v1)

Every training project that runs on Forge follows this standard. It exists so that any project can be
read, checked, run, resumed, traced and deployed the same way, whoever wrote it.

Most of it is **enforced**. `forge check` proves a project follows it, locally and for free, and
`forge run` refuses code that hasn't passed `forge check`. Rules marked *(checked)* fail the check;
rules marked *(convention)* are for people and reviews.

Read **At a glance** first; the numbered sections hold the details, and each item links to its rule.
To bring a project you already have into the standard, follow §12.

## Getting started

Install the `forge` command once per machine (it needs [uv](https://docs.astral.sh/uv/)), then start
the project from a template, which already follows every rule:

```
uv tool install git+https://github.com/batman1m2001-cyber/operonx-forge
forge init my-project --template sft-lora     # LoRA chat fine-tune with Hugging Face Trainer
forge init my-data --template dataset         # a job that builds a chat dataset from raw data
cd my-project && uv lock && uv sync && forge check
```

Training on GPUs and the registry need credentials (R2, RunPod, Hugging Face) in a `.env` file that
is never committed. The keys are in the repository's `.env.example` and its README. `forge check`
needs none of them for public models.

## At a glance

A project follows the standard when all of these hold. Those marked ✓ are checked by `forge check`.

**Layout and config**
- [ ] ✓ `forge.toml`, `pyproject.toml` and `uv.lock` are at the project root ([L1](#1-project-layout)).
- [ ] ✓ `forge.toml` is valid, with no unknown keys ([§2](#2-forgetoml-the-only-config)). It is the
      only config: the code takes no command-line flags and reads no other config files.
- [ ] ✓ The code declares every param it accepts with `params(...)`, and a param it doesn't declare
      fails ([P2](#3-code-rules)). Every tunable value is one of them, set in `[job.<job>.params]`
      ([C1](#2-forgetoml-the-only-config)).
- [ ] ✓ The job has a `[job.<job>.check]` table: tiny params, plus a `file://` or tiny `hf://` stand-in
      for every registry input ([C2](#2-forgetoml-the-only-config)).
- [ ] `max_hours` is the real worst case you accept paying for ([C3](#2-forgetoml-the-only-config)).
- [ ] Real data is not in the repo, only `data/sample/` ([L2](#1-project-layout), [D2](#4-data-format)).

**Code** (through `forge_runtime`, [§3](#3-code-rules))
- [ ] Inputs come from `inp("<name>")` and outputs go to `out("<name>")`. No hard-coded paths, and
      no models or data downloaded by the code (P1; an undeclared name fails).
- [ ] `seed_everything(p["seed"])` is called (P3).
- [ ] ✓ Checkpoints go into `checkpoint_dir()`, `checkpoint_saved(step)` is called after each one, and
      the job continues from the newest one on start. With Trainer, `hf_train(trainer)` does all
      three (P4).
- [ ] ✓ Metrics are logged with `log_metric(step=<int>, <name>=<number>, ...)` (P5). Use the standard
      names `loss`, `eval_loss`, `learning_rate`.
- [ ] ✓ An output holds only the final artifact, in the layout of its kind (P6).
- [ ] Each output is described with `write_card(...)` (P7).
- [ ] A failure exits non-zero (P8). Secrets come only from env vars listed in `secrets` (P9).

**Data and outputs** ([§4](#4-data-format), [§5](#5-outputs-what-each-kind-must-contain))
- [ ] ✓ A dataset is a folder: `dataset.json` (`format` and `description`) plus `train.jsonl`, and
      optionally `eval.jsonl` and `test.jsonl`. The formats are `chat`, `text`, `preference`,
      `retrieval` and `custom`.
- [ ] ✓ An `hf-model` has `config.json`, `*.safetensors` and a tokenizer. A `peft-adapter` has
      `adapter_config.json` and `adapter_model.safetensors`. No output contains pickles (`*.bin`,
      `*.pt`, `*.pkl`) or training leftovers (`checkpoint-*/`, optimizer or scheduler state).

**Names** ([§7](#7-names))
- [ ] ✓ All names use lowercase letters, digits, `.`, `_` and `-`, at most 64 characters.
- [ ] Models are named `<base>-<task>-<method>` and datasets `<domain>-<task>`. `prod` is what is
      deployed.

**Every change** ([§11](#11-the-lifecycle-of-a-change))
```
forge check  →  forge run --dry-run  →  forge run  →  forge show  →  forge tag <model>@<n> prod  →  forge serve up
```
`forge run` refuses code whose current hash hasn't passed `forge check`.

---

## 1. Project layout

```
my-project/
├── forge.toml          the only config: jobs, params, inputs, outputs, limits, check, deploy   (§2)
├── pyproject.toml      dependencies (uv)                                                       (§8)
├── uv.lock             exact versions; pods install exactly these
├── train.py            the entry point named by `run` in forge.toml
├── <package>/          optional: your own modules, imported by train.py
├── data/
│   └── sample/         a few rows of each dataset input, in the standard format                (§4)
├── README.md           what it trains, from what, and how to judge the result
├── .gitignore          .venv/  .env  checkpoints/  outputs/  .forge-check.json
└── .forgeignore        optional: what not to ship to the pod (git-ignored files never ship)
```

- **L1** `forge.toml`, `pyproject.toml` and `uv.lock` sit at the project root. *(checked)*
- **L2** Real datasets are not in the repo. They live in the registry (`forge push`) and come in as
  inputs. Only `data/sample/` is committed. *(checked: the code snapshot is limited to 200 MB, 50 MB
  per file)*
- **L3** One project = one model or dataset family. Several jobs in one `forge.toml` are fine when
  they belong together (for example `prepare`, `train` and `eval`). *(convention)*

## 2. `forge.toml`: the only config

Everything that controls a run or a deployment is here, in one file. Training code takes no command
line flags and reads no other config files. Unknown keys are errors everywhere, so a typo can't be
silently ignored. *(checked)*

```toml
[project]
name = "callbot-lora"                 # required: lowercase letters, digits, . _ -
description = "Vietnamese customer-care assistant, LoRA on Qwen3"

[job.train]                           # one table per job; the job name is what `forge run <job>` takes
run = "python train.py"               # the command, run from the project root
# setup = "apt-get install -y ffmpeg" # optional: a shell command run before `run`
# image = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"   # the default; it decides the torch version
gpu = ["NVIDIA GeForce RTX 4090"]     # optional: ids or names from `forge gpus`, tried in order
min_vram_gb = 24                      # without `gpu`: every GPU with at least this much, cheapest first
max_price = 0.40                      # $/h per GPU: anything pricier is never rented
cloud = "community"                   # community (default, ~2x cheaper) | secure | any
max_hours = 6                         # hard deadline, enforced inside the pod
disk_gb = 40                          # container disk: inputs + outputs + checkpoints + 1 GiB
checkpoint_every_min = 10             # upload the checkpoint at most this often
secrets = ["WANDB_API_KEY"]           # laptop env vars passed to the pod (HF_TOKEN always is)
env = { TOKENIZERS_PARALLELISM = "false" }   # plain env vars for the job

[job.train.params]                    # every tunable value; the code declares the same names (§3)
seed = 0
epochs = 3
lr = 2e-4
batch = 4
max_len = 1024
lora_r = 16
save_steps = 50
max_steps = -1                        # -1: train for `epochs`

[job.train.inputs]                    # name = ref; the code reads them with inp("<name>")
base = "hf://Qwen/Qwen3-1.7B"         # hf://org/repo[@revision]
data = "dataset://callbot-chat@3"     # dataset://name@version | @latest | @<alias>
# extra = "file://data/glossary.jsonl"   # a local file or folder, uploaded by content hash
# big = { ref = "hf://org/repo", include = ["*.json", "*.safetensors"] }   # download only these files

[job.train.outputs]                   # name = {kind, register, base}; the code writes them with out("<name>")
adapter = { kind = "peft-adapter", base = "base", register = "qwen3-1.7b-callbot-lora" }

[job.train.check]                     # required: a tiny version of the job for `forge check` (§9)
params = { max_steps = 6, save_steps = 2, batch = 2, max_len = 128 }
inputs = { base = "hf://trl-internal-testing/tiny-Qwen3ForCausalLM", data = "file://data/sample" }
# timeout_min = 15                    # the check fails if a run takes longer
# resume = false                      # only for a short job that keeps no checkpoints (data prep, eval)

[serve.callbot]                       # optional: how a trained version is deployed (§10)
model = "qwen3-1.7b-callbot-lora@prod"
gpu = ["AMPERE_16", "AMPERE_24"]      # RunPod Serverless pools
max_workers = 1
idle_s = 60
max_model_len = 4096
```

- **C1** All tunable values are `params` in `forge.toml`. A one-off change is `forge run -p lr=1e-4`,
  and it is recorded with the run. *(checked: see P2)*
- **C2** Every `dataset://` and `model://` input has a stand-in under `[job.<name>.check] inputs`
  (`file://` or a tiny `hf://` model), because `forge check` runs offline from the registry.
  *(checked)*
- **C3** `max_hours` is the real worst case you accept paying for, not a large safe-looking number.
  `forge run` shows the cost of it before creating anything. *(convention)*

## 3. Code rules

Training code talks to Forge through one stdlib-only module, `forge_runtime`, which Forge puts on
`PYTHONPATH` on pods and during `forge check`. Your code needs nothing else from Forge.

```python
from forge_runtime import (inp, out, params, seed_everything, checkpoint_dir, checkpoint_saved,
                           log_metric, write_card, hf_train)
```

| Rule | What | Why |
|---|---|---|
| **P1 Paths** | Read inputs only with `inp(name)`, write outputs only with `out(name)`. No hard-coded paths, no downloading models or data yourself. *(checked: undeclared names raise)* | Every input is versioned and recorded in the lineage; a model downloaded inside the code is invisible |
| **P2 Params** | `p = params(seed=0, lr=2e-4, ...)` lists **every** param with its default. Forge raises on a param the code doesn't declare. *(checked)* | A typo like `-p lrr=1e-4` fails at once instead of being silently ignored |
| **P3 Seed** | A `seed` param, passed to `seed_everything(p["seed"])` or `TrainingArguments(seed=...)`. *(convention)* | Runs can be repeated |
| **P4 Checkpoints** | Write checkpoints only into `checkpoint_dir()`. After each complete checkpoint, call `checkpoint_saved(step)`. On start, continue from the newest checkpoint there. *(checked: `forge check` crashes the job after its first checkpoint and requires the resumed run to continue, not restart; a short job without checkpoints declares `resume = false`, §9)* | `forge resume`, deadlines and pod failures all rely on it |
| **P5 Metrics** | `log_metric(step=..., loss=...)`: every record has an integer `step`, every other value is a number. Use the standard names: `loss`, `learning_rate`, `epoch`, `grad_norm`, `eval_loss`, `eval_<name>`. *(checked: at least one record, all with `step`)* | Metrics are charted in `forge ui`; the last values go into the registry |
| **P6 Outputs** | Write only the final artifact into an output, in the layout of its kind (§5). Checkpoints, optimizer states and logs never go into outputs. *(checked)* | Outputs are what gets registered, served and downloaded |
| **P7 Card** | `write_card("<output>", description=..., metrics={...})` describes each output: what it is and its final eval numbers. *(convention; the templates do it)* | The registry shows it next to the lineage |
| **P8 Exit code** | Exit 0 only when every output is complete. Any failure exits non-zero. *(enforced by Forge: non-zero means outputs are discarded and the checkpoint is kept)* | A half-written model is never registered |
| **P9 Secrets** | Secrets come only from env vars listed in `secrets`. Never in code, `forge.toml`, data or logs. Code never reads `.env` (it never ships). *(convention; `.env` is always excluded)* | Pods run on shared hosts; logs are kept in R2 |
| **P10 Logs** | Print progress to stdout. The log is kept with the run; no other log files are needed. *(convention)* | `forge logs`, `forge ui` |

**With Hugging Face Trainer**, `hf_train` does P4 and P5 for you:

```python
args = TrainingArguments(output_dir=checkpoint_dir(), save_steps=p["save_steps"], logging_steps=10,
                         seed=p["seed"], max_steps=p["max_steps"], report_to=[], ...)
trainer = Trainer(model=model, args=args, train_dataset=train, ...)
result = hf_train(trainer)   # adds the Forge callback (metrics, checkpoint_saved) and resumes from the newest checkpoint
```

It refuses a Trainer whose `output_dir` is not `checkpoint_dir()` or that never saves.

**Without Trainer** (your own loop):

```python
ck = os.path.join(checkpoint_dir(), "state.pt")
start = torch.load(ck)["step"] + 1 if os.path.exists(ck) else 0
for step in range(start, total):
    ...
    log_metric(step=step, loss=loss)
    if (step + 1) % p["save_steps"] == 0:
        torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict()}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)          # complete before it becomes the checkpoint
        checkpoint_saved(step)
```

## 4. Data format

A **dataset** is a folder: a `dataset.json` card and one JSON Lines file per split. Datasets go into
the registry with `forge push <folder> --name <name>` or as the `dataset` output of a job. Both
validate the format. *(checked)*

```
callbot-chat/
├── dataset.json        {"format": "chat", "description": "...", ...}
├── train.jsonl         required
├── eval.jsonl          optional: used for eval_* metrics during training
└── test.jsonl          optional: held out, for the final evaluation only
```

`dataset.json`:

| Key | Required | Meaning |
|---|---|---|
| `format` | yes | one of the formats below |
| `description` | yes | what it contains, in one or two sentences |
| `language` | no | e.g. `vi`, `en`, `vi,en` |
| `source` | no | where it comes from (a URL, a system, a run) |
| `license` | no | the data's license or terms |
| `schema` | for `custom` | what each file contains |

Files are UTF-8, one JSON object per line. Each line may also carry an `id` (string) and a `meta`
(object), which Forge ignores.

| Format | Each line | Typical use |
|---|---|---|
| `chat` | `{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`. Roles: `system`, `user`, `assistant`, `tool`; content is a string; at least one `user` and one `assistant`; the last message is from the `assistant` | SFT of chat models (what the model learns is the assistant turns) |
| `text` | `{"text": "..."}` (non-empty) | continued pre-training |
| `preference` | `{"prompt": [messages], "chosen": [messages], "rejected": [messages]}`: `prompt` ends with a `user` message, `chosen` and `rejected` are assistant messages | DPO and other preference training |
| `retrieval` | `{"query": "...", "pos": ["..."], "neg": ["..."]}`: at least one positive; `neg` optional (the FlagEmbedding layout) | embedding and reranker training |
| `custom` | anything; `dataset.json` must then describe it in `schema` | audio, images, anything not above; not validated |

- **D1** Datasets are versioned like models. A change of content is a new version; a training run
  records exactly which one it read. Never edit data inside a running project. *(enforced by the
  registry)*
- **D2** `data/sample/` holds 20–50 rows of each dataset input, same format, same `dataset.json`.
  `forge check` trains on it. *(checked through C2)*
- **D3** Keep splits apart: `eval.jsonl` for tuning and `test.jsonl` for the final number only.
  *(convention)*

## 5. Outputs: what each kind must contain

| Kind | Must contain (top level) | Must not contain | Served by |
|---|---|---|---|
| `peft-adapter` | `adapter_config.json`, `adapter_model.safetensors`; the tokenizer is recommended (it keeps the chat template); `base` names the input it was trained on, an `hf://` model | anything below | vLLM, as LoRA on the public base |
| `hf-model` | `config.json`, `*.safetensors`, a tokenizer (`tokenizer.json`, `tokenizer.model` or `tokenizer_config.json`) | anything below | vLLM |
| `dataset` | §4 | anything below | an input to other jobs |
| every kind | optional `forge.json` card (P7) | `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.pkl` (pickles), `checkpoint-*/` folders, `optimizer.*`, `scheduler.*`, `rng_state*`, `trainer_state.json`, `training_args.bin` | |

*(checked on the pod before upload: a failing output fails the run and is not registered)*

## 6. Where everything is stored

All of it is in the Cloudflare R2 bucket, which is the source of truth. Nothing important lives only
on a laptop or a pod.

| What | Where | Kept |
|---|---|---|
| A **registered output** (model, adapter, dataset) | `registry/blobs/<name>/<run>/` + manifest `registry/_index/<name>/<version>.json` with its lineage | for good; versions are immutable |
| Aliases (`prod`, `staging`) | `registry/_alias/<name>/<alias>.json` | until moved with `forge tag` |
| A run: request, status, log, metrics | `runs/<run_id>/` | for good (small) |
| A run's checkpoint | `runs/<run_id>/ckpt/` (two slots, so an interrupted upload never breaks the last good one) | only what `forge resume` needs; not an output |
| Code snapshots, `file://` inputs | `code/<hash>/`, `blobs/<hash>/` | by content hash, uploaded once |
| Deployments | `serve/<name>.json`; the served weights are copied to the RunPod volume `forge-models` | until `forge serve down` |

**Lineage**: every registered version records the run, job, code hash, params, the exact input
versions with their hashes, image, GPU, duration, cost, and whether the code passed `forge check`.
`forge show <name>@<version>` and `forge ui` show it.

## 7. Names

| Thing | Pattern | Example |
|---|---|---|
| Project | `<what it produces>` | `callbot-lora` |
| Job | a verb: `prepare`, `train`, `eval` | `train` |
| Model / adapter in the registry | `<base>-<task>-<method>` | `qwen3-1.7b-callbot-lora` |
| Dataset in the registry | `<domain>-<task>` | `callbot-chat` |
| Aliases | `prod` = what is deployed; `staging` = the next candidate | `qwen3-1.7b-callbot-lora@prod` |
| Deployment (`[serve.<name>]`) | the name apps use: `llm:<name>` | `callbot` |

All names: lowercase letters, digits, `.`, `_`, `-`; at most 64 characters. *(checked)*

## 8. Dependencies and environment

- **E1** Dependencies are in `pyproject.toml`, locked in `uv.lock` (`uv lock`). *(checked)*
- **E2** On a pod, torch, CUDA and their companions come from the image and are never reinstalled.
  Pin uv to the image's torch, so everything else in the lock works with it:
  ```toml
  [tool.uv]
  package = false
  constraint-dependencies = ["torch==2.8.0"]   # what the image ships
  ```
  List `torch` in `dependencies` too, so the local environment (and `forge check`) has it.
- **E3** `forge check` runs the code with the project's own `.venv` (it runs `uv sync --frozen` if
  the `.venv` is missing).
- **E4** Need a system package? `setup = "apt-get install -y ..."`. Need another torch? Pick an image
  that has it. *(convention)*

## 9. `forge check`

```
forge check [job]
```

Free and local; nothing is uploaded and no GPU is rented. It:

1. validates `forge.toml`, the lock file, the check table and the code snapshot;
2. runs the job with the `check` params and inputs and **crashes it right after its first
   checkpoint** (inside `checkpoint_saved`);
3. **resumes** it the way `forge resume` would, and requires the resumed run to continue from the
   checkpoint, not start over;
4. requires the run to succeed, its outputs to pass §5 and its metrics to follow P5.

A short job that keeps no checkpoints (data preparation, an evaluation) sets `resume = false` in its
check table: the check then runs it once, start to end, and skips steps 2 and 3. Such a job restarts
from the beginning after a crash or a deadline, so use it only for jobs of minutes, not hours.

The check runs with the project's own environment (`.venv`, created with `uv sync --frozen` if it is
missing), so it tests the locked versions, not whatever is installed globally. Settings come from the
same `.env` as `forge run` (an `HF_TOKEN` for gated models, the job's `secrets`).

When everything passes, it records the code hash in `.forge-check.json`. **`forge run` refuses code
whose hash has no passing check**, so any change to the code or `forge.toml` needs a new check.
`forge run --no-check` skips this for an emergency; the run's lineage then says the code was not
checked.

## 10. Deploying

`[serve.<name>]` in `forge.toml` is the deployment's config. From the project folder:

```
forge tag qwen3-1.7b-callbot-lora@7 prod     # choose the version
forge serve up callbot                       # deploy what [serve.callbot] says (it asks first)
forge serve warm callbot                     # before apps call it after idle
```

Options on the command line (`--model`, `--gpu`, ...) override the table for that one deployment.
Apps use it as `llm:callbot` with `RUNPOD_SERVE_KEY` (see the README).

## 11. The lifecycle of a change

```
edit code / forge.toml
  → forge check                    free, ~1 min; must pass
  → forge run train --dry-run      the GPUs and the worst-case cost
  → forge run train                trains; registers <model>@<n> with lineage
  → forge show <model>@<n>         read the card, metrics and lineage
  → forge tag <model>@<n> prod     promote
  → forge serve up <deployment>    deploy
```

## 12. Bringing an existing project to the standard

In this order. Each step is small, and `forge check` tells you what is still missing.

1. **Scaffold:** `forge init /tmp/ref --template sft-lora` (or `dataset`). Copy its `forge.toml`,
   `.gitignore` and `.forgeignore` into your repo and use them as the starting point.
2. **Config:**
   - Move every value from argparse flags, YAML/JSON configs and constants at the top of the script
     into `[job.<job>.params]`.
   - Replace the parsing with `p = params(name=default, ...)` (P2).
   - Delete the old config files.
3. **Inputs:**
   - Replace each hard-coded path, and each `from_pretrained("org/model")` that downloads at run
     time, with an input in `forge.toml` (`hf://`, `dataset://`, `file://`).
   - In the code, read each one with `inp("<name>")` (P1).
4. **Data:**
   - Convert each dataset into a folder with `dataset.json` and `train.jsonl` in one of the formats
     (§4).
   - `forge push <folder> --name <domain>-<task>`.
   - Keep 20–50 rows of it in `data/sample/` and remove the rest of the data from the repo.
5. **Checkpoints:** with Trainer, set `output_dir=checkpoint_dir()` and call `hf_train(trainer)`.
   With your own loop, follow the pattern in §3 (P4).
6. **Metrics and outputs:**
   - Log metrics with `log_metric` (P5).
   - Save only the final artifact into `out("<name>")` (P6).
   - Describe it with `write_card` (P7).
7. **Dependencies:** create `pyproject.toml` with the torch constraint (E2), run `uv lock && uv sync`,
   and delete `requirements.txt`.
8. **Check:** add `[job.<job>.check]` with params that save a checkpoint before the end (for example
   `max_steps = 4, save_steps = 2`), then run `forge check` until it passes.
