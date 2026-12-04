# Platform plan: forge.operonx.dev as the place to run code on RunPod

Status: **DONE** 2026-12-04: U1 (#3), U2–U4 (one PR); results at the end (§6). Owner's ask, same day: "a place where I add the git repo of my
training code, press a button to run it on a pod, connect to the pod through it to test a deployment,
optimize GPU use. Not only training: training or optimized inference, whatever. No fiddly RunPod
steps. SSH into the pod: backlog."

## 1. Where forge is today (audit, 2026-12-04)

| Need | Today | Gap |
|---|---|---|
| Add code from a git repo | Code comes from a local folder with `forge.toml` (`snapshot.py`, git-aware, 200 MB cap) | No repo URL, no private-repo auth, no pull |
| Press a button to run | `forge run` (CLI) only; the page only *stops* spending (cancel, sync, down, warm: P6 rule) | Launching from the page, with the cost shown first |
| Any code, not only training | `run = "<any command>"`, but every run must pass `forge check` and be a one-shot job that ends | A way to run code that is not shaped as a finished job (an inference server, a benchmark, trying things) |
| Connect to the pod | Pods are autonomous and delete themselves; RunPod pod exec and logs return 403 for our keys (FORGE_PLAN §1) | A live link to a running pod: run a command, see output, reach a port |
| Test a deployment | `forge serve` puts a registered model on Serverless vLLM (cold 140–345 s) | Try a server on a pod first, hit it from the page |
| Optimize GPU use | Price per GPU (`forge gpus`), training metrics the job logs | GPU utilisation, VRAM, power over time; a hint when the card is the wrong size |
| A page that is easy to use | One 423-line `ui.html`: runs, models, endpoints tables | A redesign around projects and pods |

Live setup it builds on: `forge ui` on 127.0.0.1:8765 behind the password gate (`operonx-forge-gate`
:8770) at https://forge.operonx.dev, keys from Infisical `dev`, list reads cached (#1, #2).

## 2. Decisions

- **PD1: this box is the control plane.** It clones repos, makes the snapshot, writes it to R2 and
  starts pods. Git credentials (`GITHUB_TOKEN`, a fine-grained read-only token in Infisical) stay on
  the box; pods still get only presigned URLs (FORGE_PLAN D2 holds).
- **PD2: two kinds of work.**
  - A **run** is what exists today: `forge.toml` job, passes `forge check`, ends by itself, outputs
    registered with lineage. D9 (the standard) stays enforced for runs.
  - A **pod session** is new: any repo (no `forge.toml` needed), a pod you work in from the page.
    It stops when idle (no page activity for N min, default 20) or at its deadline (default 2 h),
    whichever is first. Nothing is registered unless you ask.
- **PD3: the page may now start billed work** (reverses P6's "only stops spending"). Guards, all
  enforced in the backend, not the page: password gate; the worst-case cost shown and confirmed
  before every start; `max_price` and `max_hours` caps; a **daily spend cap**
  (`FORGE_DAILY_CAP_USD`, default $5) checked before every start; every start written to R2.
- **PD4: no SSH; an agent in the pod.** The pod runs a small forge agent behind RunPod's HTTP proxy
  (`https://<pod>-<port>.proxy.runpod.net`) with a random per-pod token that only the box knows. The
  page talks to the box, and the box talks to the agent. The agent: run a command (output read by
  offset, not streamed, so the proxy's request timeout does not matter), GPU samples, push new code
  into the running pod, open a port for your server. To verify in U3, before building on it: the v2
  `ports` field, the proxy URL, the proxy timeout.
- **PD5: no front-end build step.** The stdlib server stays. `ui.html` becomes `static/` (one CSS
  file, a few ES modules, a hash router). Reason: no new dependencies in a public repo, nothing to
  build on the box.

## 3. Phases

Each phase lands in its own PR on `main`, is restarted live on forge.operonx.dev, and gets one round of
screenshots (desktop + phone).

### U1: new page, projects from git (~2 h, $0)

- **New layout.** Sidebar: Projects, Runs, Pods, Models, Endpoints, Settings. Today's three tables
  are ported into it. Settings shows which keys are present (names only), the balance and the daily cap.
- **Add project:** repo URL + branch. Private repos use `GITHUB_TOKEN`. The box clones to
  `/var/lib/operonx-forge/projects/<name>` and lists `forge.toml` jobs if there are any.
  A **Pull** button fetches new commits. Each project shows its last commit, its jobs and its
  `forge check` state.
- **Backend:** `Forge.projects` (add, pull, list, remove), plain functions like the rest (D8).
- **Gate:** add `qlora-sft` from its repo and see its jobs and last commit on forge.operonx.dev.

### U2: run from the page (~1.5 h, < $0.01)

- **Run button** on a job: GPU picker (price, VRAM, available now), max price, hours. Shows the
  worst-case cost, then a confirm.
- **Run screen:** provisioning → running → done, with the log and metrics live.
  - `forge check` runs on the box first. If the code changed since the last pass, the check runs
    in the background and the run starts when it passes.
  - "Skip check" is allowed, and it is recorded in lineage.
- **Daily spend cap** (PD3) in the backend.
- **Gate:** start `qlora-sft` from the page on the cheapest GPU; it finishes, its model is
  registered, the pod is gone; cost < $0.01.

### U3: pod sessions, connect from the page (~3 h, < $0.05)

- **First, verify the facts in PD4** with one cheap pod. If the proxy cannot carry it, stop and
  re-plan before building.
- **Open a pod:**
  - pick a project (any repo), a GPU and an image (default `runpod/pytorch`)
  - the code is unpacked in `/workspace/<project>`
  - an optional setup command (`pip install -r requirements.txt`, `uv sync`)
- **Pod screen:**
  - **Console:** run a command, see its output, stop it; history kept. Not a TTY. A real terminal
    is the SSH backlog item.
  - **GPU panel:** utilisation, VRAM, power, temperature, every 2 s.
  - **Ports:** start your server (`vllm serve …`, `python server.py`), then press "open port 8000".
    You get the proxy URL and a test box that sends an OpenAI-style chat request or a raw HTTP
    request and shows the reply and latency.
  - **Push code:** pull the repo on the box and send the change into the running pod, without
    restarting it.
  - **Stop pod.** The idle stop and the deadline are shown as a countdown.
- **Safety:**
  - The idle stop and the deadline are enforced in the pod, like runs (FORGE_PLAN §5).
  - The reconciler deletes any session pod past its limits.
  - The agent token never reaches the browser.
- **Gate:** open a pod on the cheapest GPU, run `nvidia-smi`, start a small HTTP server, call it
  through the test box, and watch the pod delete itself when idle; cost < $0.05.

### U4: GPU insight (~1.5 h, reuses U2/U3 pods)

- Runs and pods both record GPU samples (the runner logs them like metrics).
- Every run and pod shows GPU util / VRAM over time, peak VRAM, average util and cost.
- **Hints:**
  - peak VRAM under half the card → a smaller, cheaper GPU fits (with its price)
  - average util under 40% → the GPU is waiting (data loading, CPU)
  - VRAM near full → risk of OOM
- **Compare runs:** pick 2+ runs and see time, cost, peak VRAM, util and final metrics side by side.
- **Gate:** the U2 run and the U3 pod show their GPU charts and at least one correct hint.

## 4. Backlog (not in this plan)

- **SSH / real terminal into a pod:** a TTY over a websocket through the agent, or RunPod's SSH with
  a key the box adds.
- **Upload a zip** for code not in git.
- **Pod templates:** saved GPU + image + setup per project.
- **Multi-user:** accounts in place of one password.

## 5. Budget

About 8 h of work over U1–U4, and under $0.10 of GPU in total. Every paid step is a gate above, on
the cheapest GPU.

## 6. Results (2026-12-04)

- **U1:** projects from git, studio's shell in ember. PR #3.
- **U2 gate passed:** run `20261204-111503-train-ebbf` started from the page, check on the box, succeeded,
  `qwen3-0.6b-sft-demo@3` registered, pod gone, **$0.0027**. Found on the way: the runner's `bin/python`
  symlink lost the venv (a venv is found next to the path started), now an exec shim.
- **PD4:** the RunPod proxy answers ~25 s after the pod is up; requests up to ~100 s pass, 130 s gets a
  Cloudflare 524 at ~125 s. Command output is read by offset; the test box times out at 90 s.
- **U3 gate passed:** session `20261204-111457-de5a` on an RTX A4000: running in 39 s, `nvidia-smi` in the
  console, `python -m http.server 8000` answered the test box through the proxy (HTTP 200, 576 ms); the
  page closed, the idle stop (2 min) ended it and deleted the pod in 156 s; **$0.013**.
- **U4 gate passed:** run `20261204-112256-train-2ec5` (**$0.0025**) and session `20261204-112255-e9e2`
  (matmul load, 100% busy, **$0.0058**) both show GPU charts and the hint "VRAM peaked at 2.7 (0.9) of
  16 GB: no cheaper card in stock fits it…", correct: the A4000 is the cheapest card in stock. Compare page
  with the two runs side by side. The first hint draft counted a sample as used only above 15% of VRAM,
  which called a 100%-busy small model idle; now any process or busy % counts, and hints need 30 s of
  samples, not a sample count (runs sample every 5 s, pods every 2 s).
- **Total GPU spend for U2–U4:** about $0.03.
