# operonx-forge plan: your training code, on rented GPUs, into a registry, behind an endpoint

Status: **rev 6** (2026-12-02): adds the project standard (D9, P7). Rev 5 (2026-12-01) trimmed it to what is used. **P1–P3 are built and ran for real**:
training on RunPod pods (a QLoRA SFT of Qwen3-0.6B for $0.003, registered with full lineage) and
serving on RunPod Serverless (an operonx app answered through it, woke from zero in 149 s, scaled
back to zero). **P4 passed 2026-12-02**: checkpoint sync, a deadline, self-delete with the laptop
idle, `forge resume` and `forge cancel` all seen on real pods ($0.015). **P6 built 2026-12-02**:
`forge ui`, a local page over the same library. **P7 built 2026-12-02**: one standard for every
training project (docs/CONVENTION.md), `forge init` templates and `forge check`. Lessons: docs/FINDINGS.md.

## 0. The rule

Forge moves **your** code and **your** data to a GPU, runs it, keeps what it produced, shuts the GPU
down, and can put a produced model behind an endpoint. It never decides **how you train**: no
`framework: transformers`, no `method: qlora`. What it standardises is the **contract** around the
code: where inputs appear, where outputs must go, what an output is (§3).

```
forge.toml + your code ──► R2 ──► GPU pod runs it ──► registry (R2) ──► RunPod Serverless (vLLM)
                                     └─ deletes itself                └─ an `llm:` key for operonx apps
```

## 1. Facts (verified 2026-12-01) and what they force

| Fact | Consequence for Forge |
|---|---|
| RunPod **REST API v2** (`api.runpod.io/v2`) is current; v1 was retired 2026-11-15 | Build on v2 only, with httpx |
| A pod takes **one GPU type**; spot pods were removed in v2 | Forge tries GPU types itself, in order. No preemption handling |
| **R2**: about $0.015/GB/mo, first 10 GB free, **no download fees** | The store for code, run state and the registry. Pods download from it for free |
| Each pod gets `RUNPOD_POD_ID` and a pod-scoped `RUNPOD_API_KEY` that can delete its own pod (204) | The pod deletes itself; no laptop needed |
| Pod logs and exec endpoints return 403 for our keys | The pod uploads its own log to R2 |

## 2. Decisions

- **D1: Forge is its own product, not built on operonx graph ops.** Its work is resources living for
  hours on remote machines while the laptop comes and goes. Correctness comes from **reconciling
  recorded state** (R2 and the RunPod API) against what should be. The core does not import operonx.
- **D2: The pod is autonomous for everything that costs money.** Once a pod starts, nothing on the
  laptop is needed for it to set up, run, upload its outputs and **delete itself**. It holds no
  storage keys, only presigned URLs for its own run's files. *Registering* outputs is free metadata
  work the laptop does when it next looks: at the end of `forge run`, or in `forge sync`.
- **D3: R2 is the source of truth** for runs, the registry and deployments. Nothing important lives
  only on the laptop.
- **D4: The contract is the product.** Arbitrary code works as long as it reads inputs from and
  writes outputs to the agreed places (§3).
- **D5: No GPU-time money leaks.** Independent layers stop a pod (§5.3) and keep endpoints at zero
  workers when idle (§7, V4).
- **D6: Small, concrete providers.** `Compute` = RunPod pods (+ local processes for tests), `Store` =
  R2 (+ a local directory for tests), `Serving` = RunPod Serverless.
- **D8: The backend is a library; the CLI and a future UI are thin layers on it.** Every action is a
  function in `operonx_forge` that returns plain data; the CLI only parses and prints. The UI comes
  **after the backend is complete** (owner's call, 2026-12-01) and calls the same functions.
- **D9: One standard for every training project, enforced, not suggested** (owner's call,
  2026-12-02: "each person has their own convention, which is hard to control"). docs/CONVENTION.md
  fixes the layout, `forge.toml`, the code rules, the data format, what each output contains, where
  everything is stored, names, dependencies and deployment. Each rule is either checked by a machine
  or marked *(convention)*. `forge check` runs the job locally, crashes it after its first checkpoint
  and resumes it; `forge run` refuses code whose hash has not passed (`--no-check` overrides, and the
  lineage records it). D4 still holds for what runs: any command; the standard is about how a project
  is shaped so others can read, check, run and deploy it.

## 3. The contract

### 3.1 `forge.toml` (in your training project)

```toml
[project]
name = "vi-callbot-llm"

[job.sft]
run = "python train.py"          # anything; runs from the project root
# setup = "apt-get install -y ffmpeg"   # optional, runs before `run`
# image = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"   # the default
gpu = ["NVIDIA GeForce RTX 4090", "NVIDIA RTX A6000"]   # ids or names from `forge gpus`, tried in order;
                                 # leave out to try every GPU with >= min_vram_gb, cheapest first
min_vram_gb = 24
max_price = 0.40                 # $/h per GPU: anything pricier is never rented
cloud = "community"              # community (default, ~2x cheaper) | secure | any
max_hours = 6                    # hard deadline, enforced inside the pod
disk_gb = 40                     # container disk: must hold inputs + outputs + one 1 GiB upload chunk
checkpoint_every_min = 10
params = { epochs = 3, lr = 2e-4 }
secrets = ["WANDB_API_KEY"]      # laptop env vars passed to the pod (HF_TOKEN is passed automatically)

[job.sft.inputs]
base  = "hf://Qwen/Qwen3-1.7B"
train = "dataset://vi-calls@3"
extra = "file://data/glossary.jsonl"      # local; uploaded by content hash

[job.sft.outputs]
adapter = { kind = "peft-adapter", base = "base", register = "vi-callbot-lora" }
```

Dependencies come from the project's own `pyproject.toml` + `uv.lock` (or `requirements.txt`).

### 3.2 What the code sees

| Env var | Meaning |
|---|---|
| `FORGE_RUN_ID`, `FORGE_JOB` | identity |
| `FORGE_PARAMS` (JSON), `FORGE_PARAMS_FILE` | `params`, with `--param k=v` overrides |
| `FORGE_INPUT_<NAME>` | a read-only local path per input, already downloaded |
| `FORGE_OUTPUT_<NAME>` | an empty local directory per declared output: write the result here |
| `FORGE_CHECKPOINT_DIR` | local; the runner syncs it to R2 every few minutes and restores it on `forge resume` |
| `FORGE_METRICS_FILE` | append JSON lines (`{"step": 10, "loss": 1.2}`) to have them recorded with the run |
| `FORGE_INPUTS`, `FORGE_OUTPUTS` | the same paths as JSON maps |

`forge_runtime.py` is the stdlib-only helper the standard uses (D9): `inp`, `out`, `params` (raises on
undeclared params), `seed_everything`, `checkpoint_dir`, `checkpoint_saved`, `log_metric` (integer
step, numbers only), `write_card`, `hf_train` (Trainer: metrics, checkpoints, resume). Forge puts it on
`PYTHONPATH`, so it's never a dependency.

**Torch comes from the image.** `torch`, `torchvision`, `torchaudio`, `triton` and `nvidia-*` are
dropped from the project's requirements. Need another torch? Pick an image that has it.

### 3.3 Output kinds (a closed list)

| Kind | Must contain | Served by |
|---|---|---|
| `hf-model` | `config.json` + `*.safetensors` + its tokenizer | vLLM |
| `peft-adapter` | `adapter_config.json` + `adapter_model.safetensors`; `base` = an input name | vLLM, as LoRA on its public base |
| `dataset` | `dataset.json` (format, description) + `train.jsonl` (+ `eval`, `test`), rows valid for the format | an input to other jobs |

No output may contain pickles (`*.bin`, `*.pt`, ...) or training leftovers (`checkpoint-*/`,
optimizer, scheduler, `trainer_state.json`). The runner checks before upload and `forge push`
checks the same rules. A job writes `forge.json` into an output (`write_card`) to describe it.
The full rules, and the dataset formats (`chat`, `text`, `preference`, `retrieval`, `custom`), are
in docs/CONVENTION.md §4–5.

## 4. Storage layout

R2 bucket `operonx-forge` (the source of truth):

```
code/<hash>/                    project snapshots, by content hash (uploaded once)
blobs/<hash>/                   file:// inputs, by content hash
bin/<hash>/                     bootstrap.sh, runner.py, forge_runtime.py
runs/<run_id>/                  job.json, pod.json, launch.json, status.json, run.log, metrics.jsonl,
                                out/<name>/, ckpt/{a,b}/ (two slots: an interrupted upload never breaks the last good one)
runs/_open/<run_id>             marker while a run may still need killing or registering
registry/_index/<name>/<v>.json manifests only (v zero-padded): listing stays fast
registry/_alias/<name>/<alias>.json   e.g. prod → 3
registry/blobs/<name>/<source>/ the artifact
serve/<name>.json               one deployment (endpoint id, version, settings)
```

Every directory-like thing is stored the same way: an uncompressed tar cut into `part-000, …` of at
most 1 GiB, plus an `index.json` with every file's path, size and sha256. (R2's single PUT limit is
5 GiB; presigned URLs can't do multipart.)

## 5. A run

### 5.1 Sequence

Local `forge run sft`:
1. **Resolve.** Parse `forge.toml`, resolve refs (`@latest` → a number), snapshot the project (git
   ignore rules + `.forgeignore`; never `.env`) and hash it.
2. **Upload** to R2 whatever is missing: the snapshot, `file://` inputs and `bin/`. Write
   `runs/<id>/job.json`.
3. **Create the pod.** Name `forge-<run_id>`, a command that fetches `bootstrap.sh` and runs it.
   Walk the `gpu` list until one is accepted; if none are, fail with the stock table.
4. **Follow** the log from R2. Ctrl-C detaches. `forge cancel` is what stops a run.

On the pod (`bootstrap.sh` → `runner.py`, Python stdlib only):
1. `bootstrap.sh` runs the runner under `timeout` until deadline + 15 min, then **deletes the pod**
   (`DELETE /v2/pods/$RUNPOD_POD_ID` with the pod's own key, retried; if that fails, stops it).
2. The runner reads `status.json`. If the run already ended, it exits; if it was mid-run (the
   container restarted), it marks the run `crashed` and exits. It never silently starts over.
3. `status: setup` (re-uploaded with the log every 15 s: the heartbeat). Unpack code, install deps
   with uv into the image's Python, fetch inputs (`hf://` from HF, the rest from R2), restore the
   checkpoint when resuming.
4. `status: running`. Run the command; at the deadline, kill its process group. Sync the checkpoint
   dir every `checkpoint_every_min`.
5. Exit 0: validate each output against its kind, upload it, `status: succeeded`. Otherwise: final
   checkpoint sync (for `forge resume`), `status: failed | deadline`. Failed runs' outputs are not
   uploaded.

### 5.2 States

```
created → uploading → provisioning → setup → running → finalizing → succeeded
                          │            └────────┴──────────┴──────→ failed | cancelled
                          └→ no_capacity                    lost: pod gone without a final status
```

`lost` and `failed` runs can be resumed (`forge resume <run>`): a new pod restores the last synced
checkpoint into `FORGE_CHECKPOINT_DIR`.

### 5.3 Cost safety: each layer enough on its own for the common case

1. `bootstrap.sh` deletes the pod as soon as the runner exits (success or failure).
2. **Deadlines inside the pod**: the runner kills the job at `max_hours` (also during setup), and
   `bootstrap.sh` kills the runner at `max_hours` + 15 min. Both use an absolute time set at create,
   so a container restart can't extend them.
3. A `trap EXIT` in `bootstrap.sh` deletes the pod even if the runner itself crashes, and a
   restarted container never re-runs the job.
4. The **reconciler** runs at the start of every `forge` command and as `forge sync`. Any `forge-*`
   pod whose run is final, whose heartbeat is older than 10 min, or that is past its deadline gets
   terminated.
5. RunPod account settings: a spend limit and a low-balance alert.

## 6. Registry

- **Refs:** `hf://org/repo[@rev]`, `dataset://name@3|latest|<alias>`, `model://name@3|latest|prod`,
  `file://path`.
- **Versions** are integers, allocated with R2's conditional write (`If-None-Match: *`). Versions are
  immutable; **aliases** (`prod`) are mutable pointers.
- **The manifest** holds: name, version, kind, files (path, size, sha256), created_at, base (for
  adapters), metrics, and **lineage**: run_id, job, code sha, params, resolved input refs with their
  hashes, image, GPU, duration and estimated cost.
- **Backup:** R2 is durable by design. Models are never published to HF or any outside host.

## 7. Serving

### 7.1 Facts that decide the design

| Fact | So |
|---|---|
| RunPod's vLLM worker (`runpod/worker-v1-vllm:v2.32.1`, vLLM 0.34) loads a model only from an HF repo id or a local path | The registry's R2 tars must first be copied to the worker's disk or a volume |
| An endpoint can override the image's start command (`entrypoint`/`cmd`) | Wrap it: copy the version from R2 if it isn't there yet, then start the worker. No custom image |
| **Global volumes** mount at `/runpod-volume` in any datacenter; first 100 GB free, then $0.09/GB/month | One volume `forge-models` holds every served version, each in its own folder, with a marker file written last |
| LoRA: `ENABLE_LORA`, `LORA_MODULES` (**one JSON object**), `MAX_LORA_RANK` | An adapter is served on its public base model. No merge step |
| Serverless bills **per second per running worker**. Pools: `AMPERE_16` $0.58/h, `AMPERE_24` $0.75/h | `min workers = 0` costs nothing while idle; `max workers` caps the burn rate |
| With 0 workers, the OpenAI route fails on a cold start (timeout or 502); the job queue waits it out | Wake the endpoint through the queue first (`forge serve warm`, `client.wake()`) |

### 7.2 Flow

```
forge serve up callbot --model qwen3-0.6b-sft-demo@prod
   │
   ├─1 volume    global volume "forge-models" (created once), mounted at /runpod-volume
   ├─2 endpoint  POST /v2/serverless  "forge-callbot-<4 hex>"  (names stay taken after a delete)
   │             image worker-v1-vllm, start command wrapped (copy from R2 if missing, then the worker)
   │             pools [AMPERE_16, AMPERE_24], workers min 0 / max 1, idle 60 s
   │             dir = /runpod-volume/forge/<model>/<content hash>
   │             adapter → MODEL_NAME=<public HF base>  ENABLE_LORA  LORA_MODULES={name, path: dir, base_model_name}
   │             hf-model → MODEL_NAME=dir
   ├─3 smoke     one request through the queue: the first worker copies the version (presigned R2
   │             URLs, 7 days) and starts vLLM; capped; fails → max workers 0, reported
   └─4 record    R2 serve/callbot.json + prints the operonx resources.yaml entry:

        llm:callbot:
          api_type: openai
          base_url: https://api.runpod.ai/v2/<endpoint_id>/openai/v1
          api_key: ${RUNPOD_SERVE_KEY}
          model: callbot
```

`up` again with another version = PATCH the env: the same URL, a new model. `forge serve down
callbot` deletes the endpoint; the versions stay on the volume and in the registry.

### 7.3 Decisions

- **V1: Weights go R2 → RunPod global volume, never to Hugging Face.** The stock worker image with
  a wrapped start command. The smoke test always runs, because it is what copies the version while
  the presigned URLs are fresh. Public base models are downloaded by name from HF; an endpoint only
  ever gets a read-only `HF_TOKEN_READ`, for gated bases.
- **V2: Adapters are served as LoRA on the public base.** No merge, small uploads.
- **V3: `[serve.<name>]` in forge.toml, CLI flags override, state in R2.** Rev 5 said "no `[serve]`
  table"; D9 changed that (2026-12-02): how a project's model is deployed is part of the project and
  is reviewed with it. `forge serve up <name>` from the project folder reads the table; flags override
  it for that call; the deployed settings are kept in `serve/<name>.json`, so the next `up` reuses them.
- **V4: Cost safety for endpoints.** `min workers` is always 0. `max workers` defaults to 1.
  `initTimeout` is 900 s, so a worker that can't start is replaced, not billed forever. A failed
  smoke test sets the endpoint to max 0 workers (a broken vLLM worker otherwise keeps running).
  `forge sync` patches any `forge-*` endpoint with min > 0 back to 0, and reports ones with no
  `serve/` record.
- **V5: Apps get their own key.** `RUNPOD_SERVE_KEY` has serverless-only access (request routes on
  api.runpod.ai), never the account key that can create pods.

Training and serving never share a pod.

## 8. With operonx

A deployed model is an `llm:` key, so every operonx app can use it with no extra code. Before the
first call after idle, the app calls `operonx_forge.client.wake(endpoint_id, RUNPOD_SERVE_KEY)`
(httpx only).

## 9. Repository layout

```
operonx-forge/
├── operonx_forge/
│   ├── core.py         Forge: plan, submit, status, follow, cancel, resume, finalize, sync (the reconciler)
│   ├── spec.py         forge.toml, refs
│   ├── snapshot.py     which project files ship (git rules + .forgeignore; never .env), content hash
│   ├── check.py        `forge check`: the standard's static rules + a crash-and-resume run, locally
│   ├── templates/      `forge init`: sft-lora, dataset (both pass `forge check`)
│   ├── registry.py     manifests, versions, aliases, push, pull
│   ├── store.py        S3Store (R2) and DirStore (local directory)
│   ├── compute.py      RunPodCompute (REST v2) and LocalCompute (local processes)
│   ├── serving.py      forge serve: endpoints, the volume, smoke, sync
│   ├── client.py       wake() for apps (httpx only)
│   ├── ui.py, ui.html  `forge ui`: a local page over the library (D8), stdlib server, no build step
│   ├── settings.py     env vars + .env
│   ├── cli.py          `forge`: parsing and printing only (D8)
│   └── remote/         shipped to R2: bootstrap.sh, runner.py, forge_runtime.py, serve_fetch.py
├── tests/              whole runs on DirStore + LocalCompute, serving on a fake RunPod: free
├── examples/           hello-gpu, qlora-sft
└── scripts/            connection checks + the P3 operonx gate
```

**Tests:** the real runner.py runs as a local process against a local directory store, so success,
failure, deadline, cancel, container restart, resume and the reconciler are all tested for free.
`forge --local …` gives the same free mode from the command line.

## 10. CLI

```
forge setup                          check credentials (R2, RunPod, HF); reads only
forge init <dir> --template sft-lora|dataset     a new project that follows docs/CONVENTION.md
forge check [job] [-C dir]           free, local: the standard's rules + a crashed-and-resumed tiny run
forge gpus [--min-vram N]            prices + stock
forge run [job] [-p k=v] [--gpu X] [--max-price P] [--max-hours H] [--dry-run] [-y] [-d] [--no-check]
forge resume <run> [-p k=v]          a new run from the last checkpoint
forge runs   forge status <run>   forge logs <run> [-f]   forge cancel <run>   forge ps
forge sync                           kill stray pods and endpoints' pinned workers, register finished runs
forge push <path> --name x [--kind dataset] [--base hf://org/model]   forge pull <ref> <dir>
forge models   forge show <ref>   forge tag <ref> prod
forge --local <any of the above>     free test mode: local directory + local processes
forge serve up <name> [--model <ref>] [-C dir] [--gpu POOL]... [--max-workers N] [--idle S] [--max-model-len N] [--dry-run] [-y]
forge serve ls | status <name> | warm <name> | test <name> "prompt" | down <name>
forge ui [--port 8765]               the web page: runs, logs, metrics, registry, endpoints, spend
```

`forge run` and `forge serve up` show the **worst-case cost** and create nothing until you answer
`y`. `run`, `runs` and `ps` run the reconciler first.

## 11. Phases

| Phase | Builds | Gate (real RunPod + R2, not mocks) |
|---|---|---|
| **P1 hello GPU** | **done** | real runs on pods; zero pods alive afterwards; logs readable from R2 |
| **P2 contract + registry** | **done** | a real QLoRA SFT of Qwen3-0.6B driven only by `forge.toml` ($0.003); `forge show` has the full lineage |
| **P3 serve** | **done** | an operonx `chat` app answered via `llm:sft-demo`; woke from zero with `RUNPOD_SERVE_KEY` (149 s); 0 workers after the idle timeout |
| **P4 safety on real pods** | **done 2026-12-02** ($0.015, 3 pods) | on real pods: checkpoint sync + `forge resume`, a deadline firing, `forge cancel`, the laptop going offline mid-run. **Zero pods alive afterwards.** Billed: each run approved first |
| **P6 UI** | **built 2026-12-02**: `forge ui` (its own local page; Operon Studio lives in another repo). Runs with live log, metrics charts, params; registry with lineage; endpoints with live workers; pods alive, $/h and balance in the header. It can cancel a run, sync, warm and take down an endpoint; starting paid work (`run`, `resume`, `serve up`) stays in the CLI, which shows the worst case first | 37 tests pass (3 for the UI, plus every example's forge.toml parses: API on a real local run, cancel needs the header, other Hosts refused); checked against the real R2 data in light and dark |
| **P7 project standard** | **built 2026-12-02**: docs/CONVENTION.md; `forge_runtime` with strict params, metric checks, `checkpoint_saved`, `write_card`, `hf_train`; strict output and dataset validation; `[job.x.check]` and `[serve.x]` tables; `forge init` (sft-lora, dataset); `forge check`; `forge run` refuses unchecked code | free, local: `forge check` passes on both examples and both templates (the sft one trains a tiny Qwen3 on CPU, is stopped after its step-2 checkpoint and resumes at step 3); it fails a job that restarts or never reports a checkpoint; 73 tests pass |

## 12. Setup checklist

Secrets go in the project's `.env` (ignored by git; `.env.example` lists the keys). **Don't paste
them into chat.**

- [x] **Cloudflare R2:** bucket `operonx-forge` (ENAM), a token limited to that bucket with Object
  Read & Write → `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`.
- [x] **RunPod API key**, REST API v2 read/write → `RUNPOD_API_KEY`.
- [x] **`RUNPOD_SERVE_KEY`** (expires 2027-01-01): Serverless endpoints Read + Write only. Apps use it.
- [x] **HF token** → `HF_TOKEN`. Write access is no longer needed (it was added for spike S6); you
  can remove it.
- [ ] **Optional `HF_TOKEN_READ`:** a read-only HF token. If set, pods get it instead of `HF_TOKEN`.
- [ ] **RunPod billing:** spend limit, low-balance alert.

## 13. Open questions

- **Q1** Only you, or a team sharing one registry? (Assumed: you. A team needs locking and per-user
  keys.)
- **Q3** One `forge.toml` per training repo (assumed, and now the standard's layout), or one central
  workspace with many jobs?

## 14. Not doing

Kubernetes, queues, a web server, multi-node training, a training framework, our own eval system,
publishing models to HF.
