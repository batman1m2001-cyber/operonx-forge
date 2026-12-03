# Findings

Hard-won facts from real runs. Each one cost time or money to learn; read this before changing how
pods are created, started, or stopped. Newest first within each section. Dates are when it was seen.

## Cost and safety

- **A deadline that lives on the laptop is not a deadline.** (2026-12-01, ~$1.05 lost) Two spike pods
  ran idle 2.5 h because their only time limit was in the laptop watcher, which crashed when the
  network dropped. Every pod must carry its own deadline (`timeout` until an absolute
  `FORGE_DEADLINE_AT`) and delete itself.
- **Never end a pod command with `sleep`.** (2026-12-01) `...; sleep 900` after a crashed script kept
  the pod idle for 15 min per cycle. When the work ends or fails, delete the pod at once.
- **A container that exits is restarted, so a pod never stops by itself.** (2026-12-01, inferred: pods
  stayed `RUNNING` after their command ended) The bootstrap must read the run's final status from R2
  on start and only shut down if the run already ended.
- **The pod-scoped `RUNPOD_API_KEY` can delete its own pod** (`DELETE /v2/pods/$RUNPOD_POD_ID` →
  `204`). (2026-12-01, confirmed in the P1 log) The fallback key is not needed.
- **Watchers must survive network errors.** (2026-12-01) Retry for minutes; never crash on one
  failed request.
- **Ask before anything billed, with the worst-case cost** (price × hard deadline). `forge run` does
  this itself: it prints the GPUs it will try and the worst case, then waits for `y`.
- **Never blindly retry a "create pod" request.** (2026-12-01, found in code review, not yet hit) If
  the response is lost to a timeout, RunPod may already have created the pod; a retry rents a
  second one. Forge retries a create only when the connection never opened. Otherwise it looks
  the pod up by name, and the reconciler kills a second pod for the same run.

## RunPod API (REST v2)

- **The catalog's stock flag is unreliable in both directions.** (2026-12-01) GPUs marked `LOW`
  were refused with `400 "There are no longer any instances available"`; in one run 11 GPUs were
  refused before the 12th was accepted. Try every GPU under the price cap, in price order, and
  retry the round for a few minutes (failed creates cost nothing).
- **Pods start fast:** create → `RUNNING` in 1-5 s, bootstrap running ~2 s later, with
  `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (cached on hosts).
- **`entrypoint` + `cmd` are stored exactly as sent** (`entrypoint: ["bash","-c"]`, `cmd: [script]`).
- **Logs (`GET /pods/{id}/logs`) and exec (`POST /pods/{id}/exec`) return 403 for our scoped key**,
  even with Pods Read/Write ("This API key cannot run commands on pods"). Scopes can't be changed
  after a key is created, and the form has no separate switch. Don't depend on them: the pod
  uploads its own log to R2.
- **A fake pod id returns 404 before any permission check**, so permissions can't be tested for free.
- **Balance and limits are readable:** `GET /v2/billing/balance`, `GET /v2/account/limits`
  (default spend rate limit was $80/h).

## Measured: one full P1 run (2026-12-01, RTX A4000 Community $0.17/h, total $0.002)

| Step | Time |
|---|---|
| create → `RUNNING` | 1 s |
| bootstrap start → code unpacked | 1 s |
| install uv (standalone installer) | 1.0 s |
| install transformers + peft into the image's Python (torch reused) | 3.9 s |
| HF download Qwen3-0.6B, 1519 MB, **without** a token | 11.1 s (≈ 137 MB/s) |
| whole job | 30 s |
| job end → pod deleted itself (`204`) | 3 s |
| pod lifetime | 0.8 min |

At that speed a 16 GB base model takes about 2 min, a 4 GB one about 30 s. Downloading per run is fine;
no volume needed for training. One host only: speeds vary by host, so keep recording them.

## Measured: first run through the Forge backend (2026-12-01, `examples/hello-gpu`, RTX 3070 Community $0.13/h)

First GPU offered was accepted (no refusals this time). Times are counted from the pod being created:

| Step | Time |
|---|---|
| runner started (image cached) | +3 s |
| code + file:// input from R2, GPU seen | +6 s |
| job (30 torch steps) | 6 s |
| output uploaded (presigned PUT) | +13 s |
| `succeeded`, then the output was registered from the laptop (`hello-result@1`) | +15 s |
| pod gone; `forge ps` empty | checked right after |

Estimated cost $0.001. The RunPod balance did not change at once (billing lags or rounds). The
Linux code paths worked on the first try: torch 2.8.0+cu128 from the image, the `python` symlink,
and the self-delete in `bootstrap.sh`. `cost_usd` counts until `ended_at`; the pod lives a few
seconds longer while it deletes itself.

## Measured: first real QLoRA through Forge (2026-12-01, `examples/qlora-sft`, RTX A4500 Community $0.19/h, $0.003)

Qwen3-0.6B, 4-bit nf4 + LoRA r=16 (10M trainable params), 40 examples × 3 epochs = 30 steps. Train
loss 1.13; final step loss 0.32. Times are counted from the pod being created:

| Step | Time |
|---|---|
| GPU wait: 22 refusals over 2 rounds (catalog showed `NONE` almost everywhere ≤ $0.35/h) | ~1 min, free |
| runner started | +3 s |
| deps from uv.lock (torch, triton, 14 `nvidia-*` skipped as image-owned) | 2.6 s |
| HF download Qwen3-0.6B, 1519 MB | 11.9 s (128 MB/s; P1: 137 MB/s on another host) |
| dataset from the registry | 0.5 s |
| training (incl. model load) | 15 s |
| adapter (52 MB) validated + uploaded | 5.3 s |
| `succeeded` | +48 s |
| registered `qwen3-0.6b-sft-demo@1` (peft-adapter, base `hf://Qwen/Qwen3-0.6B`, metrics, lineage); 0 pods left | right after |

Setup is no longer the cost: **~20 s from pod start to the first training step** for a 0.6B model.
Not covered by this run: checkpoint sync and resume on a pod. The job (15 s) ended before the first
2-minute checkpoint sync.

## Measured: P4 pod safety on a real pod (2026-12-01, `examples/hello-gpu`, RTX 3070 Community $0.13/h)

Run `20261201-174817-hello-8826`: 1 step/s, a checkpoint every 150 steps, `checkpoint_every_min = 1`,
`--max-hours 0.1`, started with `-d`; **no forge command ran on the laptop until it was over**
(watched only with `scripts/p4_check.py`, which reads R2 and lists pods without reconciling).

| Step | Seen |
|---|---|
| Pod created → job running | 4 s (no deps to install) |
| Checkpoint written at step 149 (+150 s) → synced | +245 s: the runner waits until the folder has stayed unchanged across one 60 s check |
| Deadline (6 min) | job stopped at +356 s (`exit -15 (deadline)`), phase `deadline` |
| Final checkpoint (step 299) | synced 3 s after the stop, into the other slot (b) |
| Pod deleted by itself | gone within 30 s of the deadline; 0 forge pods alive |

- **A checkpoint is uploaded only once it stops changing** (two checks 60 s apart see the same
  files). Trainers that save every N steps are fine. A job that rewrites its checkpoint more often
  than once a minute gets only the final sync (at the deadline, failure or exit), so a pod that dies
  hard would lose everything since the start.
- **The laptop is not needed** for the deadline, the final checkpoint or the delete.
- **`forge resume` works on a pod** (2026-12-02, run `20261202-085709-hello-36c9`, $0.001): checkpoint
  restored in 0.3 s, the job continued at step 300 (`steps 300..399 (resumed)`), succeeded, output
  registered as `hello-result@2` with `resumed from` in its lineage; pod gone within 45 s.
- **`forge cancel` works on a pod** (2026-12-02, run `20261202-085912-hello-66ab`, $0.001): sent 30 s
  after the pod was created, while the job ran; it returned in 12 s with `cancelled`, the pod was
  gone at once and stayed gone (checked for 2 min, no restart). The pod gets no chance to write a
  final status: `status.json` stays `running`, and Forge reads `cancelled.json` (written by the
  laptop) instead. Any tool reading runs must do the same (D8: use `Forge.status`, not the raw file).
  A cancelled run uploads no final checkpoint; `forge resume` restarts from the last periodic sync.

## Measured: `forge check` on the examples (2026-12-02, local, CPU, free)

`examples/qlora-sft` (the `sft-lora` template with tiny-Qwen3 standing in for Qwen3-0.6B): **69 s**.
Run 1 was stopped inside `checkpoint_saved` at step 2 (exit 75), its checkpoint (11 files, 12 MB with
the optimizer state) synced, and run 2 restored it and logged steps 3..4. `hello-gpu`: 7 s. The
`dataset` template (no checkpoints, `resume = false`): 4 s.

- **The check found two bugs in the training template before any GPU time.** Both came from
  transformers 5 (5.24.1), and a pod would have hit them only after the setup it bills for:
  - `TrainingArguments(warmup_ratio=...)` is gone. `warmup_steps` now takes a float below 1 as a ratio.
  - `apply_chat_template(..., tokenize=True)` returns a `BatchEncoding`, which is dict-like but
    not a `dict`. Code that checks `isinstance(x, dict)` takes the keys as token ids. Use
    `hasattr(x, "keys")` or index `["input_ids"]`.
- **Qwen3's chat template puts an empty `<think>\n\n</think>\n\n` before the last assistant reply**
  when the prompt is rendered with `add_generation_prompt=True`. The prompt tokens are still a prefix
  of the full conversation, so masking the prompt by prefix works. The model learns to emit the empty
  think block, which is how Qwen3 answers in non-thinking mode.
- **Job env reaches the job, not the runner.** `FORGE_LOCAL_PYTHON` was set in the job's env but read
  by the runner from its own environment. The runner now reads the plan's env too.
- **First GPU run under the standard** (2026-12-03, run `20261203-173923-train-7a77`, `examples/qlora-sft`,
  keys from Infisical via `infisical run`, no `.env`): the 8 cheapest Community GPUs (RTX 3070 to
  RTX 4000 Ada) had no capacity, so it landed on an RTX 3090 at $0.22/h. Total cost $0.003, 89 s from
  `forge run` to registered. `hf_train` reported checkpoints at steps 10, 20 and 27. `eval_loss` went
  0.69 → 0.21 → 0.165. The adapter passed the strict output check (7 files with tokenizer and chat
  template, no leftovers) and was registered as `qwen3-0.6b-sft-demo@2`, with
  `checked: {code: c9677edb…}` and `dataset://sft-demo@2` in its lineage. The pod deleted itself.
- **A single `.jsonl` can no longer be pushed as a dataset.** A dataset is a folder with
  `dataset.json` (CONVENTION §4), so it always carries its format and description.

## Environment setup

- **uv ignores system packages inside a `--system-site-packages` venv.** (2026-12-01, P1: >8 min,
  pod killed) It downloaded torch + CUDA (~3 GB) again instead of reusing the image's torch.
  Install straight into the image's Python: `uv pip install --python "$(command -v python3)"
  --break-system-packages -c constraints.txt ...`, with `torch==<image version>` in the
  constraints. Verified locally: uv then reports nothing to install for packages already there.
- **Lock training projects against the image's torch.** (2026-12-01, qlora-sft example) A plain `uv lock`
  picked torch 2.15 (CUDA 13), plus `cuda-toolkit`, `cuda-bindings` and `cuda-pathfinder`. Those
  slipped past the filter, and the other pins could need a newer torch than the image has. Fix: in
  the project's `pyproject.toml` add `[tool.uv] constraint-dependencies = ["torch==2.8.0"]` (the
  image's version). The runner now also drops `cuda-*` packages.
- **Smoke-test training scripts on CPU before renting a GPU.** (2026-12-01) Transformers 5 removed
  `TrainingArguments(warmup_ratio=...)`. A tiny random model (real config shrunk, real tokenizer)
  caught that in seconds, for free. On a pod it would have cost a GPU setup.
- **The image's torch works out of the box:** torch 2.8.0+cu128 at `/usr/local/lib/python3.12/dist-packages`, on an RTX 3070 (driver 580) and an RTX A4000 (driver 560).
- **Pass `HF_TOKEN` to the pod:** HF warns that unauthenticated downloads get lower rate limits.
- **The Windows console is cp1252:** printing pod logs (tqdm bars) crashes Python unless stdout is reconfigured to UTF-8. A crash in the laptop's report step must never skip the leftover-pod check.
- **Shell scripts written on Windows get CRLF line endings and break bash** (`set: -: invalid
  option`). Python's `write_text` on Windows converts `\n` to `\r\n`. Normalise `.sh` files to LF
  when packaging; `.gitattributes` has `*.sh text eol=lf`.

## Hugging Face

- **Check token permissions before a billed step.** (2026-12-01, S6, $0) The spike stopped at
  `create_repo` with 403: `HF_TOKEN` was fine-grained with only `repo.content.read`.
  `GET /api/whoami-v2` → `auth.accessToken.fineGrained` shows the scopes. (Forge no longer
  publishes to HF, so it needs no write access. The owner's models stay in R2 and on RunPod.)

## Serving (RunPod Serverless, worker-vllm v2.32.1 / vLLM 0.34)

- **Measured P3 gate (2026-12-01, `forge serve up sft-demo`, adapter from R2 via the global volume,
  ~$0.10 by balance).**
  - The wrapped start command and the global volume mount were accepted on create.
  - The copy from R2 worked: vLLM loaded the LoRA from `/runpod-volume/forge/...`.

  | Step | Time |
  |---|---|
  | endpoint created → worker `ready` (after ~20 s `throttled`) | 176 s |
  | job running → first answer (copy 52 MB + vLLM start) | 345 s total |
  | operonx chat graph via `llm:sft-demo`, warm | 0.8-1.5 s per question, answers from the training data |
  | last request → 0 `running` workers (idle timeout 60 s) | **171 s** |

- **Cold calls through the OpenAI route fail.** (2026-12-01, P3 gate) The route doesn't wait out a
  cold start:
  - after scale-to-zero, operonx (OpenAI SDK: 120 s read timeout, 2 retries) gave up with
    `APITimeoutError` after 397 s;
  - a direct call at that time got a Cloudflare **502 after 47 s**;
  - meanwhile a worker sat `initializing` for 6+ min, and 2 jobs failed.

  With min 0 workers, an app must wake the endpoint through the queue (`/run`, which waits) before
  it uses the OpenAI URL, or keep a worker on.
- **Scale-to-zero takes longer than the idle timeout:** with `idleTimeout` 60 s, the worker stayed
  `running` ~3 min after the last request. Budget idle time as ~3 min, not 60 s.
- **The vLLM worker's caches break on a global volume.** (2026-12-01, wake-up test, <$0.01) With a
  volume mounted, worker-vllm sets `HF_HOME=/runpod-volume/huggingface-cache/hub` and
  `VLLM_CACHE_ROOT=/runpod-volume/vllm-cache` (image env). The first worker filled the HF cache. The
  next worker read the base model's `config.json` from it as an **empty file** (HF snapshots are
  links; global volumes have none) and vLLM exited at startup. Forge now points `HF_HOME`,
  `HF_DATASETS_CACHE` and `VLLM_CACHE_ROOT` at the worker's own disk; only Forge's plain files go
  on the volume. The real cause sat in the failed job's `error.logs` field: Forge now prints its
  tail.
  - **Setting these in the endpoint env is not enough.** Rerun 2 had `HF_HOME=/root/...` applied
    (endpoint version 3), yet vLLM still read `/runpod-volume/huggingface-cache/hub/models--…`.
    So the Hub cache dir comes from somewhere outside the image env, probably `HF_HUB_CACHE` set by
    the platform when a volume is mounted (it wins over `HF_HOME`). Forge's start command now
    exports `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_DATASETS_CACHE` and
    `VLLM_CACHE_ROOT` itself before `exec python3 /src/main.py`, and logs what it found first.
    **Confirmed on a worker:** rerun 3 started cleanly.
- **Measured wake-up test (2026-12-01, rerun 3; whole session of attempts ~$0.08 by balance).**
  The smoke test answered in 282 s, and the endpoint scaled to zero 156 s after the last
  request. Then `client.wake()` **with `RUNPOD_SERVE_KEY`** woke it in **149 s** (running after
  5 s). The operonx chat via `llm:sft-demo` answered right after: 2.8 s, then 0.8 s. **Cold calls
  work when the endpoint is woken first.**
- **Right after a PATCH raises max workers, `/run` answers 409 `ENDPOINT_PAUSED`** for ~10 s.
  (2026-12-01) `forge serve up` retries for up to 2 min; an app's wake-up doesn't (paused means
  switched off).
- **The serve key is denied everything but endpoint requests.** (2026-12-01) A key with only
  "Serverless endpoints: Read + Write" (Credentials page → API Keys) gets 403 "does not grant
  serverless:read / pods:read / billing:read" on the management API. A bad key gets 401. Calls
  to an endpoint id that doesn't exist answer 404 before any key check, so a key's request
  access can only be tested on a real endpoint.
- **Serverless worker logs are 403 for our key** (`GET /serverless/{id}/workers/{wid}/logs`), the same as
  pod logs. The smoke test's result is the only signal of what a worker did.
- **RunPod starts spare workers beyond `max`:** with max 1, the workers list showed 3 (2
  `THROTTLED`, 1 starting). Only one ever ran.
- **Qwen3 answers start with an empty `<think></think>`** even with `/no_think`. A vLLM reasoning
  parser would strip it (not tried).

- **Never publish the owner's models to Hugging Face.** (2026-12-01, decision) The first P3 build
  published each version to a private HF repo; the owner rejected that. Weights go R2 → a RunPod
  **global volume** (from the API spec and docs, not yet measured): mounted at `/runpod-volume` on
  workers in any datacenter, first 100 GB free, then $0.09/GB/month plus request fees. It has no
  atomic rename and is only eventually consistent, so Forge writes each version into its own
  folder and writes a `.forge-complete` marker last. A network volume would pin workers to one
  datacenter.
- **An endpoint can override the image's start command** (`entrypoint`/`cmd` in the create body,
  per the v2 spec). worker-vllm's own ENTRYPOINT is `python3 /src/main.py` (image config on Docker
  Hub), so Forge wraps it: copy from R2 if missing, then `exec python3 /src/main.py`.

- **Measured S6 (2026-12-01, `qwen3-0.6b-sft-demo@1` as LoRA on Qwen3-0.6B, `AMPERE_16` $0.58/h,
  ~$0.08 by balance, endpoint alive 16 min).** It works end to end: `/v1/models` lists the base and
  `sft-demo`, and the adapter answers from its training data ("bảo hành 12 tháng") where the base
  makes things up ("30 ngày"). Publish: R2 pull 14 s + HF upload 4 s for 52 MB.

  | Step | Time |
  |---|---|
  | first cold start, queue → answer | **316 s**: worker throttled ~25 s (no free GPU), `ready` at +179 s, then ~2 min of vLLM start |
  | warm request (chat, ≤120 tokens) | 0.8 s |
  | later cold start (worker stopped after its idle timeout) | **140 s**: running after 14 s, then vLLM starts again |

  FlashBoot did not make the second start fast: most of it is vLLM loading and warming up. Apps
  must allow minutes for the first request after idle. `ENFORCE_EAGER` might shorten it (BACKLOG).
- **`/health` `idle`/`ready` does not mean a running (billed) worker.** 4 min after the last
  request (idle timeout 30 s), health still said `idle=1 ready=1`. The next job still needed a full
  vLLM start, so the container had stopped. The balance agrees: ~$0.08, about 500 s at $0.58/h,
  not the 945 s the endpoint lived. Count `running` and `initializing` as billed, not `idle`.
  (`/v2/billing/serverless` showed no records yet, so the balance is the only check.)
- **Endpoint names stay taken after a delete** ("endpoint template names must be unique"): a
  hidden template keeps the name. Forge names endpoints `forge-<name>-<4 hex>`.
- **Product filters on the catalog need `include=AVAILABILITY`**: `GET /catalog/gpus?product=SERVERLESS`
  alone returns 400.

- **`LORA_MODULES` must be ONE JSON object** (or `name=path`), not the list the RunPod docs show.
  (2026-12-01, S6 attempt 1, ~$0.02) The worker passes the value to `--lora-modules` unchanged,
  and vLLM rejected `[{"name": .., "path": ..}]`. The worker then kept running with a broken vLLM
  and answered 502. **A failed start doesn't stop the worker**: Forge must check the first answer
  and scale to 0 itself.
- **Publishing a peft adapter needs its base-model path rewritten.** peft writes the training-time
  path (`/tmp/forge-*/inputs/base`) into `adapter_config.json` and `README.md`. HF rejects the
  README, and the path means nothing outside the pod. Set both to the registry's `base`.
- **Deleting an endpoint with a running worker returns 400.** Set workers `max: 0` first, then
  retry the delete until it returns 204.
- **First cold start, attempt 1 (AMPERE_16):** a worker was `ready` 64 s after the endpoint was
  created, and vLLM had finished starting (and failing) at 93 s. The 10 GB image seems to be on
  hosts already. The working run (above) waited longer for a GPU.

## Storage (R2)

- **R2 honours `If-None-Match: *` on PutObject** (412 when the key exists): safe registry version
  numbers with no race.
- **Presigned URLs let the pod read and write only its own run's files**; the pod never gets R2 keys.
  A presigned PUT URL can be reused (the log is re-uploaded every 15 s).
- **Laptop ↔ R2 (bucket in ENAM, laptop in Vietnam):** upload 1.9 MB/s, download 5 MB/s. Keep large
  data moving pod ↔ R2, not through the laptop.

## Prices seen (Community, 2026-12-01, $/GPU/h)

RTX 3070 0.13 · A5000 0.16 · 3080 0.17 · A4000 0.17 · 4000 Ada 0.20 · 3090 0.22 · 4080 0.27 ·
4090 0.34 (Secure 0.89) · A40 Secure-only 0.59. Secure costs about 2× Community, so a network
volume (Secure-only) rarely pays for training.
