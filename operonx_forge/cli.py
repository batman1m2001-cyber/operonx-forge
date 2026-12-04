"""`forge` command line. Only parsing and printing: every action is a `Forge` method (see core.py)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from .compute import NoCapacity
from .core import Forge, RunInfo, RunPlan
from .serving import ServePlan
from . import spec
from .spec import SpecError
from .snapshot import SnapshotError


def ago(t: float | None) -> str:
    if not t:
        return "-"
    s = time.time() - t
    return f"{s:.0f}s ago" if s < 90 else f"{s / 60:.0f}m ago" if s < 5400 else f"{s / 3600:.1f}h ago" if s < 172800 else f"{s / 86400:.0f}d ago"


def mb(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def money(x: float | None) -> str:
    return "-" if x is None else f"${x:.3f}"


def parse_params(items: list[str]) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SpecError(f"--param expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def print_plan(plan: RunPlan) -> None:
    j = plan.job
    print(f"job {j.name} ({plan.project})" + (f", resuming {plan.resume_from}" if plan.resume_from else ""))
    print(f"  run:      {j.run}")
    print(f"  image:    {j.image}")
    print(f"  limit:    {plan.max_hours} h inside the pod (+{15} min for the final upload), then it deletes itself")
    print(f"  GPUs it will try, in order (first one RunPod accepts; each at most ${j.max_price}/h):")
    for c in plan.candidates[:6]:
        print(f"    {c.gpu_name:<28} {c.cloud:<9} ${c.price:.2f}/h  {c.vram_gb} GB")
    if len(plan.candidates) > 6:
        print(f"    ... and {len(plan.candidates) - 6} more")
    print(f"  worst case: {money(plan.worst_case_usd)} (the priciest choice, running until the deadline)")
    print(f"  check:    " + (f"passed `forge check` {ago(plan.checked['at'])}" if plan.checked else
                             "NOT checked: this code has no passing `forge check`"))


def print_info(i: RunInfo) -> None:
    print(f"run {i.run_id}  [{i.state}]")
    print(f"  job {i.job} ({i.project}), created {ago(i.created_at)}" + (f", resumed from {i.resume_from}" if i.resume_from else ""))
    if i.pod_id:
        left = f", deadline in {(i.deadline_at - time.time()) / 60:.0f} min" if i.deadline_at and not i.final else ""
        print(f"  pod {i.pod_id}: {i.gpu} ({i.cloud}) ${i.price}/h, cost so far {money(i.cost_usd)}{left}")
    if i.heartbeat_at and not i.final:
        print(f"  last heartbeat {ago(i.heartbeat_at)}")
    if i.error:
        print(f"  error: {i.error}")
    if i.timings:
        print("  timings: " + ", ".join(f"{k} {v}s" for k, v in i.timings.items()))
    if i.metrics:
        print("  metrics: " + ", ".join(f"{k}={v}" for k, v in i.metrics.items() if k != "t"))
    for name, o in i.outputs.items():
        print(f"  output {name}: {o['kind']}, {o['files']} files, {mb(o['bytes'])}" +
              (f" -> {i.registered[name]}" if name in i.registered else ""))


def confirm(args, plan: RunPlan) -> bool:
    if args.yes:
        return True
    if not sys.stdin.isatty():
        print("Not creating a pod without confirmation: run in a terminal, or pass --yes.")
        return False
    return input(f"Create the pod? Worst case {money(plan.worst_case_usd)}. [y/N] ").strip().lower() in ("y", "yes")


def reconcile(forge: Forge) -> None:
    r = forge.sync()
    for k in r["killed"]:
        print(f"[sync] deleted pod {k['pod']} (run {k['run_id']}): {k['reason']}")
    for rid, done in r["registered"].items():
        print(f"[sync] run {rid}: registered " + ", ".join(done.values()))
    for e in r.get("endpoints", []):
        print(f"[sync] endpoint {e.get('endpoint', '?')}: {e['action']} ({e['reason']})")


def follow(forge: Forge, run_id: str, offset: int = 0) -> int:
    try:
        for ev in forge.follow(run_id, offset=offset):
            if ev["type"] == "log":
                sys.stdout.write(ev["text"])
                sys.stdout.flush()
            elif ev["type"] == "state":
                i = ev["info"]
                print(f"\n== {i.state}" + (f" ({i.error})" if i.error and i.final else ""), flush=True)
            elif ev["type"] == "registered":
                print("== registered: " + ", ".join(ev["versions"].values()))
    except KeyboardInterrupt:
        print(f"\nStopped watching. The pod keeps running until its job ends or its deadline.\n"
              f"  forge logs -f {run_id}    forge cancel {run_id}")
        return 130
    i = forge.status(run_id)
    print()
    print_info(i)
    return 0 if i.state == "succeeded" else 1


def cmd_run(forge: Forge, args) -> int:
    reconcile(forge)
    plan = forge.plan(args.project, args.job, params=parse_params(args.param), gpu=args.gpu,
                      max_price=args.max_price, max_hours=args.max_hours)
    if not plan.checked and not args.local:
        if not args.no_check:
            print(f"error: this code has not passed `forge check {plan.job.name}`, or changed since it did. Run it "
                  "first (free, local; docs/CONVENTION.md §9), or pass --no-check: the run's lineage will then say "
                  "the code was not checked.", file=sys.stderr)
            return 1
        print("warning: running code that has not passed `forge check` (--no-check); its lineage records that")
        plan.check_skipped = True
    return launch(forge, plan, args)


def cmd_check(_forge, args) -> int:
    from .check import check
    r = check(args.project, args.job, python=args.python, say=lambda m: print(m, flush=True))
    print(f"\nforge check {r.project} / {r.job}: {'PASSED' if r.passed else 'FAILED'} ({r.seconds:.0f}s)")
    for f in r.findings:
        print(f"  {'ok  ' if f.ok else 'FAIL'}  {f.rule:<18} {f.detail}")
    if r.log_tail and not r.passed:
        print("\nlast lines of the failing run's log:")
        print("\n".join("    " + line for line in r.log_tail.splitlines()))
    if r.passed:
        print(f"\nrecorded in .forge-check.json: `forge run {r.job}` accepts this code until it changes")
    else:
        print("\nthe rules are in docs/CONVENTION.md (the rule ids above point to them)")
    return 0 if r.passed else 1


def cmd_init(_forge, args) -> int:
    from .templates import TEMPLATES, init
    dest = Path(args.dir)
    try:
        files = init(dest, args.template, name=args.name)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"created {dest} from the {args.template!r} template ({TEMPLATES[args.template]}):")
    for f in files:
        print(f"  {f}")
    print(f"""
next:
  cd {dest}
  uv lock && uv sync          # the project's own environment (forge check uses it)
  forge check                 # free, local: proves the project follows docs/CONVENTION.md
  forge run --dry-run         # the GPUs and the worst-case cost""")
    return 0


def cmd_resume(forge: Forge, args) -> int:
    reconcile(forge)
    return launch(forge, forge.resume(args.run, params=parse_params(args.param), gpu=args.gpu, max_hours=args.max_hours), args)


def launch(forge: Forge, plan: RunPlan, args) -> int:
    print_plan(plan)
    if args.dry_run or not confirm(args, plan):
        return 0
    try:
        info = forge.submit(plan, on_event=lambda m: print(f"  {m}", flush=True))
    except NoCapacity as e:
        print(f"No GPU: {e}")
        return 2
    print(f"run {info.run_id} started. Ctrl-C stops watching, not the run.")
    return 0 if args.detach else follow(forge, info.run_id)


def cmd_runs(forge: Forge, args) -> int:
    reconcile(forge)
    runs = forge.list_runs(args.n)
    if not runs:
        print("no runs yet")
    for i in runs:
        extra = i.error or ", ".join(i.registered.values()) if i.final else (f"heartbeat {ago(i.heartbeat_at)}" if i.heartbeat_at else "")
        print(f"{i.run_id:<40} {i.state:<12} {(i.gpu or '-')[:22]:<22} {money(i.cost_usd):>8}  {ago(i.created_at):>9}  {extra}")
    return 0


def cmd_logs(forge: Forge, args) -> int:
    if args.follow:
        return follow(forge, args.run)
    text, _ = forge.read_log(args.run)
    sys.stdout.write(text or "(no log yet)\n")
    return 0


def cmd_ps(forge: Forge, args) -> int:
    reconcile(forge)
    pods = forge.pods()
    if not pods:
        print("no forge pods running")
    for p in pods:
        pod = p["pod"]
        age = f"{(time.time() - pod['created_at']) / 60:.0f} min" if pod.get("created_at") else "-"
        print(f"{pod['id']:<16} {pod['status']:<10} {(pod.get('gpu') or '-')[:24]:<24} ${pod.get('cost_per_hr') or 0}/h  {age:>8}  "
              + (f"run {p['run_id']} [{p['phase'] or '?'}]" if p['run_id'] else f"session {p.get('session_id')}"))
    return 0


def cmd_sync(forge: Forge, args) -> int:
    r = forge.sync()
    print(json.dumps(r, indent=1))
    return 0


def cmd_gpus(forge: Forge, args) -> int:
    print(f"{'GPU':<30} {'id':<34} {'VRAM':>5}  {'community':>14}  {'secure':>14}")
    for g in forge.gpus():
        if g.vram_gb < args.min_vram:
            continue
        cell = lambda c: f"${g.price[c]:.2f} {g.stock.get(c, '')[:4]}" if c in g.price else "-"
        print(f"{g.name[:30]:<30} {g.id[:34]:<34} {g.vram_gb:>4}G  {cell('community'):>14}  {cell('secure'):>14}")
    print("Stock flags are unreliable; failed creates cost nothing and Forge tries the next choice.")
    return 0


def cmd_models(forge: Forge, args) -> int:
    rows = forge.models()
    if not rows:
        print("registry is empty")
    for m in rows:
        aliases = " ".join(f"{a}->{v}" for a, v in m["aliases"].items())
        print(f"{m['name']:<32} {m['kind']:<13} v{m['latest']:<4} ({m['versions']} versions) {mb(m['bytes']):>10}  {ago(m['created_at'])}  {aliases}")
    return 0


def cmd_show(forge: Forge, args) -> int:
    m = forge.show(args.ref)
    files = m.pop("files")
    print(json.dumps(m, indent=1, default=str))
    print(f"{len(files)} files:")
    for f in files[:30]:
        print(f"  {f['path']:<50} {mb(f['size']):>10}  {f['sha256'][:12]}")
    if len(files) > 30:
        print(f"  ... and {len(files) - 30} more")
    return 0


def cmd_tag(forge: Forge, args) -> int:
    forge.tag(args.ref, args.alias)
    print(f"{args.alias} -> {forge.show(args.ref)['name']}@{forge.show(args.ref)['version']}")
    return 0


def cmd_push(forge: Forge, args) -> int:
    v, created = forge.push(args.path, args.name, args.kind, base=args.base)
    print(f"{args.name}@{v}" + ("" if created else " (unchanged: nothing uploaded)"))
    return 0


def cmd_pull(forge: Forge, args) -> int:
    m = forge.pull(args.ref, args.dest)
    print(f"{m['name']}@{m['version']} -> {args.dest} ({mb(m['bytes'])})")
    return 0


def cmd_ui(forge: Forge, args) -> int:
    from .ui import serve
    serve(forge, port=args.port, open_browser=not args.no_open)
    return 0


def cmd_setup(forge: Forge, args) -> int:
    ok = True
    for k, v in forge.check().items():
        ok &= not v.startswith("FAILED")
        print(f"{k:<12} {v}")
    return 0 if ok else 1


# ---------------------------------------------------------------- forge serve

def print_serve_plan(sp: ServePlan) -> None:
    d = sp.deployment
    on = f" on {d.base}" if d.base else ""
    print(f"serve {d.name}: {d.model} ({d.kind}{on})")
    vol = "forge-models (new: first 100 GB free, then $0.09/GB/month)" if sp.volume_needed else f"forge-models ({d.volume_id})"
    print(f"  model:     {mb(sp.model_bytes)} in R2; the first worker copies it to the global volume {vol}")
    print(f"  endpoint:  " + (f"update {d.endpoint_id}" if sp.update else "create a new one") + " (RunPod Serverless, vLLM)")
    print("  GPU pools: " + ", ".join(f"{p} ${v:.2f}/h" for p, v in sp.pool_prices.items()) + " (per worker, billed per second)")
    print(f"  workers:   0..{d.max_workers}; scales to zero {d.idle_s}s after the last request (idle costs nothing)")
    print(f"  cost:      up to ${sp.max_burn_per_h:.2f}/h while busy; smoke test worst case {money(sp.smoke_worst_usd)}")


def serve_confirm(args, sp: ServePlan) -> bool:
    if args.yes:
        return True
    if not sys.stdin.isatty():
        print("Not changing the endpoint without confirmation: run in a terminal, or pass --yes.")
        return False
    what = "Update" if sp.update else "Create"
    return input(f"{what} the endpoint? Smoke test worst case {money(sp.smoke_worst_usd)}. [y/N] ").strip().lower() in ("y", "yes")


def print_deployment(d) -> None:
    print(f"{d.name}  [{d.status}]  {d.model} ({d.kind})")
    if d.endpoint_id and d.status != "down":
        print(f"  endpoint {d.endpoint_id} ({d.endpoint_name}), pools {', '.join(d.pools)}, "
              f"workers 0..{d.max_workers}, idle {d.idle_s}s")
        print(f"  base_url {d.base_url}   model \"{d.name}\"   key: RUNPOD_SERVE_KEY")
    if d.error:
        print(f"  error: {d.error}")


def cmd_serve_up(forge: Forge, args) -> int:
    reconcile(forge)
    s = forge.serving
    cfg = None
    try:
        root = spec.find_project(Path(args.project).resolve())
    except SpecError:
        root = None  # not in a project: the command line (and the last deployment's settings) decide
    if root:
        cfg = spec.load(root).serve.get(args.name)
        if cfg:
            print(f"config: [serve.{args.name}] in {root / 'forge.toml'} (command-line options override it)")
    pick = lambda flag, key: flag if flag is not None else (getattr(cfg, key) if cfg else None)
    sp = s.plan(args.name, pick(args.model, "model"), pools=pick(args.gpu, "gpu"), max_workers=pick(args.max_workers, "max_workers"),
                idle_s=pick(args.idle, "idle_s"), max_model_len=pick(args.max_model_len, "max_model_len"))
    print_serve_plan(sp)
    if args.dry_run or not serve_confirm(args, sp):
        return 0
    d = s.up(sp, say=lambda m: print(f"  {m}", flush=True))
    print()
    print_deployment(d)
    print("\noperonx resources.yaml:\n" + d.resources_yaml())
    return 0


def cmd_serve_ls(forge: Forge, args) -> int:
    ds = forge.serving.list()
    if not ds:
        print("nothing served yet")
    for d in ds:
        print(f"{d.name:<24} {d.status:<7} {d.model:<34} {d.endpoint_id or '-':<16} {ago(d.updated_at)}")
    return 0


def cmd_serve_status(forge: Forge, args) -> int:
    st = forge.serving.status(args.name)
    d = forge.serving.get(args.name)
    print_deployment(d)
    if st["health"]:
        w = st["health"].get("workers") or {}
        j = st["health"].get("jobs") or {}
        busy = (w.get("running") or 0) + (w.get("initializing") or 0)
        print("  workers now: " + (" ".join(f"{k}={v}" for k, v in w.items() if v) or "none") +
              f"  -> {busy} billed (only running/initializing cost money; idle/ready are stopped and warm)")
        print("  jobs: " + (" ".join(f"{k}={v}" for k, v in j.items() if v) or "none"))
    elif d.status != "down":
        print("  endpoint not found on RunPod (run `forge sync`)")
    return 0


def cmd_serve_test(forge: Forge, args) -> int:
    text, secs = forge.serving.test(args.name, args.prompt, args.max_tokens)
    print(text)
    print(f"({secs}s; a first request after scale-to-zero includes the cold start)", file=sys.stderr)
    return 0


def cmd_serve_warm(forge: Forge, args) -> int:
    secs = forge.serving.warm(args.name, timeout_s=args.timeout * 60, say=lambda m: print(f"  {m}", flush=True))
    print(f"{args.name} is awake ({secs:.0f}s). It stays up while it gets requests, then ~3 min more; "
          "after that the next call needs another warm-up.")
    return 0


def cmd_serve_down(forge: Forge, args) -> int:
    d = forge.serving.down(args.name)
    print(f"{d.name}: endpoint deleted. The model stays in the registry and on the volume ({d.model_dir}); "
          f"`forge serve up {d.name}` brings it back.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forge", description="Run your training code on rented GPUs; keep the results in a registry.")
    p.add_argument("--local", action="store_true", help="free test mode: a local directory as the store, local processes as pods")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help):
        sp = sub.add_parser(name, help=help)
        sp.set_defaults(fn=fn)
        return sp

    def launch_opts(sp):
        sp.add_argument("--gpu", help="use only this GPU (id or name from `forge gpus`)")
        sp.add_argument("--max-hours", type=float)
        sp.add_argument("--yes", "-y", action="store_true", help="don't ask before creating the pod")
        sp.add_argument("--detach", "-d", action="store_true", help="don't follow the logs")
        sp.add_argument("--dry-run", action="store_true", help="show the plan and stop")

    sp = add("run", cmd_run, "run a job from forge.toml on a GPU pod")
    sp.add_argument("job", nargs="?")
    sp.add_argument("--param", "-p", action="append", metavar="K=V")
    sp.add_argument("--max-price", type=float, help="$/h per GPU")
    sp.add_argument("--project", "-C", default=".")
    sp.add_argument("--no-check", action="store_true", help="run code that has not passed `forge check` (recorded in the lineage)")
    launch_opts(sp)
    sp = add("check", cmd_check, "prove the project follows the standard: a tiny local run, crashed and resumed (free)")
    sp.add_argument("job", nargs="?")
    sp.add_argument("--project", "-C", default=".")
    sp.add_argument("--python", help="the Python to run the job with (default: the project's .venv)")
    sp.set_defaults(no_forge=True)
    sp = add("init", cmd_init, "create a new training project that follows the standard")
    sp.add_argument("dir")
    sp.add_argument("--template", "-t", default="sft-lora", choices=["sft-lora", "dataset"])
    sp.add_argument("--name", help="project name (default: the folder name)")
    sp.set_defaults(no_forge=True)
    sp = add("resume", cmd_resume, "re-run a failed or lost run from its last checkpoint")
    sp.add_argument("run")
    sp.add_argument("--param", "-p", action="append", metavar="K=V", help="override a param of the first run")
    launch_opts(sp)
    sp = add("runs", cmd_runs, "recent runs")
    sp.add_argument("-n", type=int, default=20)
    sp = add("status", lambda f, a: (print_info(f.status(a.run)), 0)[1], "one run in detail")
    sp.add_argument("run")
    sp = add("logs", cmd_logs, "a run's log")
    sp.add_argument("run")
    sp.add_argument("--follow", "-f", action="store_true")
    sp = add("cancel", lambda f, a: (print_info(f.cancel(a.run)), 0)[1], "stop a run now (deletes its pod)")
    sp.add_argument("run")
    add("ps", cmd_ps, "forge pods alive on RunPod")
    add("sync", cmd_sync, "kill stray pods, register finished runs")
    sp = add("gpus", cmd_gpus, "GPU prices and stock")
    sp.add_argument("--min-vram", type=int, default=0)
    add("models", cmd_models, "the registry")
    sp = add("show", cmd_show, "one registry version (model://name@3, dataset://x@latest, name@prod)")
    sp.add_argument("ref")
    sp = add("tag", cmd_tag, "point an alias (e.g. prod) at a version")
    sp.add_argument("ref")
    sp.add_argument("alias")
    sp = add("push", cmd_push, "upload a local file or directory as a registry version")
    sp.add_argument("path")
    sp.add_argument("--name", required=True)
    sp.add_argument("--kind", default="dataset")
    sp.add_argument("--base", help="for a peft-adapter: the model it was trained on (hf://org/model), needed to serve it")
    sp = add("pull", cmd_pull, "download a registry version")
    sp.add_argument("ref")
    sp.add_argument("dest")
    add("setup", cmd_setup, "check credentials (R2, RunPod, Hugging Face)")
    sp = add("ui", cmd_ui, "open the Forge web page: runs, logs, metrics, registry, endpoints (local only)")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--no-open", action="store_true", help="don't open a browser")

    serve = sub.add_parser("serve", help="serve a model as an OpenAI-compatible endpoint (RunPod Serverless)")
    ssub = serve.add_subparsers(dest="serve_cmd", required=True)

    def sadd(name, fn, help):
        sp = ssub.add_parser(name, help=help)
        sp.set_defaults(fn=fn)
        return sp

    sp = sadd("up", cmd_serve_up, "serve a registry version: create or update its endpoint, then test it")
    sp.add_argument("name", help="the served model name apps ask for (llm:<name>)")
    sp.add_argument("--model", "-m", help="registry ref (name@3, name@prod); default: [serve.<name>] in forge.toml, "
                    "else the one served now")
    sp.add_argument("--project", "-C", default=".", help="where to look for forge.toml ([serve.<name>])")
    sp.add_argument("--gpu", action="append", metavar="POOL", help="serverless GPU pool, repeatable (default AMPERE_16, AMPERE_24)")
    sp.add_argument("--max-workers", type=int)
    sp.add_argument("--idle", type=int, metavar="S", help="seconds a worker stays after the last request (default 60)")
    sp.add_argument("--max-model-len", type=int, help="context length vLLM reserves (default 4096)")
    sp.add_argument("--yes", "-y", action="store_true")
    sp.add_argument("--dry-run", action="store_true", help="show the plan and stop")
    sadd("ls", cmd_serve_ls, "deployments")
    sp = sadd("status", cmd_serve_status, "one deployment, with its workers right now")
    sp.add_argument("name")
    sp = sadd("test", cmd_serve_test, "send one chat message")
    sp.add_argument("name")
    sp.add_argument("prompt", nargs="?", default="Hello! Who are you?")
    sp.add_argument("--max-tokens", type=int, default=200)
    sp = sadd("warm", cmd_serve_warm, "wake the endpoint and wait until it answers (do this before an app calls it)")
    sp.add_argument("name")
    sp.add_argument("--timeout", type=float, default=15, metavar="MIN")
    sp = sadd("down", cmd_serve_down, "delete the endpoint (keeps the model)")
    sp.add_argument("name")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pod logs contain progress-bar glyphs
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "no_forge", False):  # local-only commands: no store, no credentials
            return args.fn(None, args)
        forge = Forge.from_env(Path(getattr(args, "project", ".")), local=args.local)
        return args.fn(forge, args)
    except (SpecError, SnapshotError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
