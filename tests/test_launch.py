"""Starting runs from the page (launcher.py, PLATFORM_PLAN U2): the guards, check-first, skip-check lineage."""
import json
import time

import pytest

from operonx_forge import check as check_mod
from operonx_forge import snapshot
from operonx_forge.compute import Gpu
from operonx_forge.launcher import Launcher
from operonx_forge.settings import Settings
from operonx_forge.spec import SpecError


def fake_check(passed: bool):
    def run(root, job, say=print, **_):
        r = check_mod.CheckReport(project="t", job=job, seconds=0.1)
        r.add("§2 forge.toml", True, "valid")
        r.add("C3 resume", passed, "resumed" if passed else "started over")
        if passed:
            check_mod._record(root, job, snapshot.code_hash(root))
        return r
    return run


def wait(launcher, lid, states=("started", "check_failed", "failed", "no_capacity"), timeout=60):
    for _ in range(int(timeout * 10)):
        x = launcher.get(lid)
        if x["state"] in states:
            return x
        time.sleep(0.1)
    raise AssertionError(f"launch stuck in {x['state']}: {x['log']}")


def priced(forge, price):
    forge.compute.gpus = lambda: [Gpu("LOCAL", "local CPU", 16, {"community": price}, {"community": "HIGH"})]


@pytest.fixture
def launcher(forge, project):
    return Launcher(forge, lambda name: project, check_fn=fake_check(True))


def test_options_show_gpus_plan_check_and_today(launcher, forge):
    priced(forge, 0.2)
    o = launcher.options("t", "train")
    assert o["gpus"][0]["name"] == "local CPU" and o["job"]["max_hours"] == 0.5
    assert o["plan"]["worst_case_usd"] == pytest.approx(0.2 * (0.5 + 0.25), abs=1e-3)
    assert o["checked"] is None and o["today"]["cap_usd"] == 5.0 and o["today"]["committed_usd"] == 0
    assert launcher.options("t", "train", max_price=0.1)["plan_error"].startswith("no GPU fits")
    assert launcher.options("t", "train", max_hours=2)["plan"]["worst_case_usd"] == pytest.approx(0.2 * 2.25, abs=1e-3)


def test_start_refuses_without_a_matching_confirm_and_past_the_ceilings(launcher, forge):
    priced(forge, 0.2)
    for body, msg in [({}, "confirm_usd is missing"), ({"confirm_usd": 0.1}, "the worst case is now $0.150"),
                      ({"confirm_usd": 99, "max_hours": 30}, "at most 24"), ({"confirm_usd": 99, "max_price": 50}, "at most $10"),
                      ({"confirm_usd": 99, "max_hours": "x"}, "must be a number")]:
        with pytest.raises(SpecError, match=msg.replace("$", r"\$")):
            launcher.start("t", "train", body)
    assert launcher.launches == {} and forge.run_ids() == []


def test_daily_cap_counts_runs_and_starts_in_progress(forge, project):
    forge.settings = Settings({"FORGE_DAILY_CAP_USD": "0.2"})
    priced(forge, 0.2)  # worst case 0.15
    gate = []
    slow_check = lambda root, job, say=print, **_: (gate.append(1), time.sleep(1.5), fake_check(True)(root, job, say))[-1]
    la = Launcher(forge, lambda name: project, check_fn=slow_check)
    x = la.start("t", "train", {"confirm_usd": 0.15})
    assert x["state"] in ("queued", "checking") and la.today()["pending_usd"] == pytest.approx(0.15)
    with pytest.raises(SpecError, match="already starting"):
        la.start("t", "train", {"confirm_usd": 0.15})
    la.launches[x["launch_id"]]["job"] = "other"  # not a duplicate any more: now it is the cap that refuses
    with pytest.raises(SpecError, match="over the daily cap"):
        la.start("t", "train", {"confirm_usd": 0.15})
    la.launches[x["launch_id"]]["job"] = "train"
    x = wait(la, x["launch_id"])
    assert x["state"] == "started", x["log"]
    t = la.today()  # the live run counts at its worst case still possible, the start no longer
    assert t["pending_usd"] == 0 and t["live_worst_usd"] > 0.1 and t["runs"] == 1
    forge.cancel(x["run_id"])


def test_check_runs_first_and_a_failure_starts_nothing(forge, project):
    la = Launcher(forge, lambda name: project, check_fn=fake_check(False))
    x = wait(la, la.start("t", "train", {"confirm_usd": 0})["launch_id"])
    assert x["state"] == "check_failed" and x["run_id"] is None and forge.run_ids() == []
    assert any("FAIL  C3 resume" in line for line in x["log"])
    rec = json.loads(forge.store.get_bytes(f"starts/{x['launch_id']}.json"))  # every start is in the store
    assert rec["state"] == "check_failed" and rec["via"] == "ui" and any("FAIL  C3 resume" in line for line in rec["log"])


def test_a_checked_start_runs_to_the_registry(launcher, forge, project):
    x = wait(launcher, launcher.start("t", "train", {"confirm_usd": 0})["launch_id"])
    assert x["state"] == "started", x["log"]
    assert any("forge check passed" in line for line in x["log"]) and any("pod local" in line for line in x["log"])
    forge.compute.wait(x["pod_id"], 60)
    list(forge.follow(x["run_id"], poll_s=0.1))
    lin = forge.show("tiny")["lineage"]
    assert lin["run_id"] == x["run_id"] and lin["check_skipped"] is False and lin["checked"]["code"]
    assert forge.run_spec(x["run_id"])["via"] == "ui"
    assert json.loads(forge.store.get_bytes(f"starts/{x['launch_id']}.json"))["run_id"] == x["run_id"]
    # checked now: the next start skips the check
    y = wait(launcher, launcher.start("t", "train", {"confirm_usd": 0})["launch_id"])
    assert y["check"] == "passed" and not any("forge check" in line for line in y["log"])
    forge.cancel(y["run_id"])


def test_skip_check_is_recorded_in_lineage(forge, project):
    calls = []
    la = Launcher(forge, lambda name: project, check_fn=lambda *a, **k: calls.append(1))
    x = wait(la, la.start("t", "train", {"confirm_usd": 0, "skip_check": True})["launch_id"])
    assert x["state"] == "started" and x["check"] == "skipped" and calls == []
    forge.compute.wait(x["pod_id"], 60)
    list(forge.follow(x["run_id"], poll_s=0.1))
    assert forge.show("tiny")["lineage"]["check_skipped"] is True
