# Backlog

Not scheduled. Pick up when real runs show the need.

## Model download

- **Speed probe:** download the first ~200 MB in the first 30 s; below a threshold (e.g. 20 MB/s) the pod deletes itself and Forge retries on another host or DC.
- **Speed guard:** keep measuring during the download; if the estimated finish passes the setup budget, stop and move hosts.
- **Setup budget:** `setup_max_min` in `forge.toml` (download + env), up to 3 retries, worst case shown before the pod is created.
- **Second source:** an optional R2 mirror of often-used base models; switch to it when HF is slow or down.
- **Remember slow DCs:** record download speed per DC on every run; prefer fast DCs.
- **Download while installing:** start the model download at second 0, in parallel with the env setup.
- **Only needed files:** fetch `*.safetensors` + configs, skip `.bin` duplicates and `original/`.
- **Pre-quantized bases for QLoRA:** e.g. `unsloth/...-bnb-4bit`, about 3x less to download (the job's choice, not Forge's).
- **High-concurrency downloads:** `HF_XET_HIGH_PERFORMANCE=1`.

## Environment

- **Baked env image:** `runpod/pytorch` + the project's `uv.lock`, built by GitHub Actions, pushed to GHCR, tagged by the lock hash; rebuilt only when deps change. Worth it mainly for deps that compile (flash-attn, deepspeed ops) or need a different torch; for plain transformers/peft/trl, uv on the standard image is likely about as fast.

## Measured facts to collect from real runs

- Download speed (HF, R2) per DC, env setup time, time to first training step.

## Backend (after the first real runs)

- **Pods hold HF_TOKEN in plain env** (visible in the pod's config). Move it to a RunPod Secret (`{{ RUNPOD_SECRET_... }}`) or use a read-only `HF_TOKEN_READ`.
- **Big logs:** run.log is re-uploaded whole every 15 s and capped at 50 MB. If real jobs log much more, upload it in parts.
- **`forge runs` speed:** it reads 5 small files per run from R2. Add a local cache of finished runs if it gets slow.
- **Disk size check:** warn before the run when outputs could exceed `disk_gb`.
- **Serving cold start:** 140-345 s, mostly vLLM start. Try `ENFORCE_EAGER=true` (skips CUDA-graph
  capture) and measure. Also strip Qwen3's empty `<think></think>` (vLLM reasoning parser).
- **Volume housekeeping:** old versions stay on the global volume (`forge-models`); add pruning once it nears 100 GB.

## Platform (from docs/PLATFORM_PLAN.md)

- **SSH / real terminal into a pod:** a TTY over a websocket through the in-pod agent, or RunPod's SSH with a key the box adds. The plan's U3 console runs commands without a TTY.
- **Upload a zip** for code not in git.
- **Pod templates:** saved GPU + image + setup per project.
- **Multi-user:** accounts instead of one password.
