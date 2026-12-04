"""Starting billed work from the page (docs/PLATFORM_PLAN.md U2, PD3).

Every guard is here, in the backend; the page only shows them:
  - the worst case is planned again on the box and must be no more than what the page showed and the
    person confirmed (`confirm_usd`);
  - `max_price` and `max_hours` have hard ceilings;
  - the daily cap (FORGE_DAILY_CAP_USD, default $5): today's runs (what finished runs cost, the worst
    case still possible for live ones) plus starts in progress plus this start must fit under it;
  - every start is written to the store (starts/<launch_id>.json) before anything is created, and
    updated with its outcome.

A start whose code has no passing `forge check` runs the check on this box first and starts the run
only if it passes. "Skip check" starts it anyway, and the run's lineage records that.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from . import check as check_mod
from . import spec
from .compute import NoCapacity
from .core import GRACE_S, Forge
from .spec import SpecError

DEFAULT_DAILY_CAP_USD = 5.0
MAX_HOURS = 24.0
MAX_PRICE = 10.0   # $/h per GPU: above this a page start is refused (the CLI has no such limit)
ACTIVE = ("queued", "checking", "starting")


def daily_cap(settings) -> float:
    try:
        return float(settings.get("FORGE_DAILY_CAP_USD") or DEFAULT_DAILY_CAP_USD)
    except ValueError:
        return DEFAULT_DAILY_CAP_USD


class Launcher:
    def __init__(self, forge: Forge, project_path: Callable[[str], Path], *, check_fn=None, on_change=None):
        self.forge = forge
        self.project_path = project_path          # project name -> its folder with forge.toml
        self.check_fn = check_fn or check_mod.check
        self.on_change = on_change or (lambda: None)
        self.launches: dict[str, dict] = {}       # launch_id -> state, kept while this process lives
        self._lock = threading.RLock()   # shared with sessions.py: its cap check calls today() under it
        self.sessions = None             # sessions.Sessions: pod sessions count toward the daily cap too

    # ------------------------------------------------------------------ reading

    def options(self, project: str, job: str, *, gpu: str | None = None, max_price: float | None = None,
                max_hours: float | None = None) -> dict:
        """What the Run dialog shows: the job's limits, the GPUs that fit, the plan for the current choice
        (or why there is none), the check state and today's spend."""
        root = self.project_path(project)
        j = spec.load(spec.find_project(root)).job(job)
        clouds = ["community", "secure"] if j.cloud == "any" else [j.cloud]
        gpus = [{"gpu_id": g.id, "name": g.name, "vram_gb": g.vram_gb, "cloud": c, "price": g.price[c], "stock": g.stock.get(c, "?")}
                for g in self.forge.gpus() for c in clouds if c in g.price and g.vram_gb >= j.min_vram_gb]
        gpus.sort(key=lambda g: g["price"])
        out = {"job": {"name": j.name, "gpu": j.gpu, "gpu_count": j.gpu_count, "max_price": j.max_price,
                       "max_hours": j.max_hours, "min_vram_gb": j.min_vram_gb, "cloud": j.cloud},
               "gpus": gpus, "limits": {"max_price": MAX_PRICE, "max_hours": MAX_HOURS}, "grace_h": GRACE_S / 3600,
               "today": self.today(), "plan": None, "plan_error": None}
        try:
            plan = self._plan(project, job, gpu, max_price, max_hours)
            out["plan"] = {"candidates": [asdict(c) for c in plan.candidates], "worst_case_usd": plan.worst_case_usd,
                           "max_hours": plan.max_hours, "max_price": plan.job.max_price}
            out["checked"] = plan.checked
        except SpecError as e:
            out["plan_error"] = str(e)
            out["checked"] = check_mod.last_check(root, job)
        return out

    def today(self) -> dict:
        """What today's work may cost at most: finished runs at their cost, live runs at their cost so far plus
        what they can still spend before their deadline, starts in progress at their worst case."""
        day, now = time.strftime("%Y%m%d"), time.time()
        runs = [r for r in self.forge.list_runs(100) if r.run_id.startswith(day)]
        spent = live = 0.0
        for r in runs:
            if r.price is None:
                continue  # never got a pod
            spent += r.cost_usd or 0.0
            if not r.final and r.deadline_at:
                live += r.price * max(0.0, r.deadline_at + GRACE_S - now) / 3600
        sessions = self.sessions.committed() if self.sessions else {"spent_usd": 0.0, "live_worst_usd": 0.0, "sessions": 0}
        spent += sessions["spent_usd"]
        live += sessions["live_worst_usd"]
        with self._lock:
            pending = sum(x["worst_case_usd"] for x in self.launches.values() if x["state"] in ACTIVE and not x.get("run_id"))
        cap = daily_cap(self.forge.settings)
        committed = round(spent + live + pending, 4)
        return {"cap_usd": cap, "spent_usd": round(spent, 4), "live_worst_usd": round(live, 4), "pending_usd": round(pending, 4),
                "committed_usd": committed, "left_usd": round(max(0.0, cap - committed), 4), "runs": len(runs),
                "sessions": sessions["sessions"]}

    def get(self, launch_id: str) -> dict:
        with self._lock:
            x = self.launches.get(launch_id)
            if x:
                return dict(x, log=list(x["log"]))
        rec = self.forge.store.get_bytes(f"starts/{launch_id}.json")
        if not rec:
            raise SpecError(f"no start {launch_id!r}")
        x = json.loads(rec)
        x.setdefault("log", ["(this start was recorded without its log)"])
        return x

    # ------------------------------------------------------------------ starting

    def start(self, project: str, job: str, body: dict) -> dict:
        gpu = (body.get("gpu") or "").strip() or None
        max_price, max_hours = _num(body, "max_price", MAX_PRICE), _num(body, "max_hours", MAX_HOURS)
        skip = bool(body.get("skip_check"))
        try:
            confirmed = float(body.get("confirm_usd"))
        except (TypeError, ValueError):
            raise SpecError("confirm_usd is missing: the page must show the worst case and send what it showed")
        plan = self._plan(project, job, gpu, max_price, max_hours)
        if plan.worst_case_usd > confirmed + 1e-6:
            raise SpecError(f"the worst case is now ${plan.worst_case_usd:.3f}, more than the ${confirmed:.3f} you confirmed "
                            "(prices moved): look again and press Start")
        t = self.today()
        with self._lock:  # the cap check and the reservation are one step: two clicks can't both fit
            busy = [x for x in self.launches.values() if x["state"] in ACTIVE and x["project"] == project and x["job"] == job]
            if busy:
                raise SpecError(f"{project}/{job} is already starting ({busy[0]['launch_id']})")
            pending_now = sum(x["worst_case_usd"] for x in self.launches.values() if x["state"] in ACTIVE and not x.get("run_id"))
            committed = t["spent_usd"] + t["live_worst_usd"] + pending_now
            if committed + plan.worst_case_usd > t["cap_usd"] + 1e-9:
                raise SpecError(f"over the daily cap: today is at ${committed:.3f} of ${t['cap_usd']:.2f} (FORGE_DAILY_CAP_USD) "
                                f"and this start could cost ${plan.worst_case_usd:.3f}. Lower the hours or the price, "
                                "or raise the cap in Infisical.")
            launch_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
            x = {"launch_id": launch_id, "project": project, "job": job, "at": time.time(), "state": "queued",
                 "gpu": gpu, "max_price": plan.job.max_price, "max_hours": plan.max_hours, "worst_case_usd": plan.worst_case_usd,
                 "candidates": [c.gpu_name + f" ({c.cloud}) ${c.price}/h" for c in plan.candidates],
                 "check": "passed" if plan.checked else ("skipped" if skip else "to run"),
                 "run_id": None, "error": None, "log": [], "via": "ui"}
            self.launches[launch_id] = x
        self._record(launch_id)
        threading.Thread(target=self._run, args=(launch_id, gpu, max_price, max_hours, skip), daemon=True).start()
        return self.get(launch_id)

    def _plan(self, project, job, gpu, max_price, max_hours):
        if max_price is not None and not 0 < max_price <= MAX_PRICE:
            raise SpecError(f"max price must be above $0 and at most ${MAX_PRICE}/h")
        if max_hours is not None and not 0 < max_hours <= MAX_HOURS:
            raise SpecError(f"hours must be above 0 and at most {MAX_HOURS:g}")
        return self.forge.plan(self.project_path(project), job, gpu=gpu, max_price=max_price, max_hours=max_hours)

    def _say(self, launch_id: str, msg: str) -> None:
        with self._lock:
            self.launches[launch_id]["log"].append(time.strftime("%H:%M:%S ") + msg)

    def _set(self, launch_id: str, **kw) -> None:
        with self._lock:
            self.launches[launch_id].update(kw)
        self._record(launch_id)
        self.on_change()

    def _record(self, launch_id: str) -> None:
        with self._lock:
            x = dict(self.launches[launch_id], log=self.launches[launch_id]["log"][-300:])  # the log too: it outlives a restart
        try:
            self.forge.store.put_bytes(f"starts/{launch_id}.json", json.dumps(x, indent=1).encode())
        except Exception:
            traceback.print_exc()

    def _run(self, launch_id: str, gpu, max_price, max_hours, skip: bool) -> None:
        x = self.launches[launch_id]
        say = lambda m: self._say(launch_id, m)
        try:
            root = self.project_path(x["project"])
            if x["check"] == "to run":
                self._set(launch_id, state="checking")
                say(f"forge check {x['job']}: this code has no passing check yet, so it runs here first (free)")
                r = self.check_fn(root, x["job"], say=say)
                for f in r.findings:
                    say(("ok    " if f.ok else "FAIL  ") + f"{f.rule}: {f.detail}")
                if not r.passed:
                    if r.log_tail:
                        say("last lines of the failing run:\n" + r.log_tail)
                    return self._set(launch_id, state="check_failed", error="forge check failed: nothing was started")
                say(f"forge check passed in {r.seconds:.0f} s")
            self._set(launch_id, state="starting")
            plan = self._plan(x["project"], x["job"], gpu, max_price, max_hours)
            if plan.worst_case_usd > x["worst_case_usd"] + 1e-6:  # prices moved during the check: never spend past the confirm
                return self._set(launch_id, state="failed", error=f"the worst case rose to ${plan.worst_case_usd:.3f} during the "
                                 f"check (confirmed ${x['worst_case_usd']:.3f}): nothing was started; press Run again")
            plan.via = "ui"
            if not plan.checked:
                if not skip:
                    return self._set(launch_id, state="failed", error="the code changed during the check: press Run again")
                plan.check_skipped = True
                say("starting without a passing forge check (Skip check): the run's lineage records that")
            info = self.forge.submit(plan, on_event=say)
            self._set(launch_id, state="started", run_id=info.run_id, pod_id=info.pod_id, gpu_name=info.gpu, price=info.price)
            say(f"run {info.run_id} started")
        except NoCapacity as e:
            say(str(e))
            self._set(launch_id, state="no_capacity", error=str(e))
        except Exception as e:
            traceback.print_exc()
            say(f"{type(e).__name__}: {e}")
            self._set(launch_id, state="failed", error=f"{type(e).__name__}: {e}")


def _num(body: dict, key: str, ceiling: float) -> float | None:
    v = body.get(key)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        raise SpecError(f"{key} must be a number (at most {ceiling:g})")
