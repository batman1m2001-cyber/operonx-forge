"""Pod sessions (sessions.py + remote/agent.py, PLATFORM_PLAN U3) on LocalCompute: the agent runs as a local process."""
import json
import socket
import sys
import time

import httpx
import pytest

from operonx_forge.compute import Gpu, Pod
from operonx_forge.launcher import Launcher
from operonx_forge.sessions import Sessions, public
from operonx_forge.spec import SpecError


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(fn, timeout=30, every=0.1):
    t = time.time()
    while time.time() - t < timeout:
        v = fn()
        if v:
            return v
        time.sleep(every)
    raise AssertionError("timed out")


def priced(forge, price):
    forge.compute.gpus = lambda: [Gpu("LOCAL", "local CPU", 16, {"community": price}, {"community": "HIGH"})]


@pytest.fixture
def sessions(forge, project):
    launcher = Launcher(forge, lambda name: project)
    s = Sessions(forge, lambda name: project, reserve_lock=launcher._lock, today=launcher.today)
    launcher.sessions = s
    yield s
    for x in s.all():
        if x["state"] in ("starting", "running"):
            s.stop(x["sid"])


def opened(s, body=None, project="t"):
    o = s.options(project)
    x = s.open(project, {"confirm_usd": o["plan"]["worst_case_usd"], **(body or {})})
    return until(lambda: (y := s.get(x["sid"], probe=False))["state"] != "starting" and y, timeout=30)


def run(s, sid, cmd, timeout=30):
    cid = s.exec(sid, cmd)["id"]
    out = until(lambda: (o := s.output(sid, cid, 0)) and not o["running"] and o, timeout=timeout)
    return out


def test_open_runs_commands_in_the_code_folder_and_never_shows_the_token(sessions):
    x = opened(sessions, {"ports": [free_port()]})
    assert x["state"] == "running", x["log"]
    assert "token" not in x and "token" not in json.dumps(sessions.all())
    out = run(sessions, x["sid"], "ls; cat data/notes.txt; echo $FORGE_AGENT_TOKEN.")
    assert out["exit"] == 0 and "train.py" in out["text"] and "hello notes" in out["text"]
    assert out["text"].rstrip().endswith(".") and ".env" not in out["text"]  # the token is blanked in commands; .env never uploaded
    state = sessions.get(x["sid"])["agent"]
    assert state["workdir"].endswith("/t") and len(state["commands"]) == 1


def test_the_agent_refuses_calls_without_the_token(sessions):
    x = opened(sessions)
    raw = sessions._load(x["sid"])
    url = sessions.agent_url(raw)
    assert httpx.get(url + "/health").status_code == 200
    assert httpx.get(url + "/state").status_code == 401
    assert httpx.post(url + "/exec", json={"cmd": "true"}, headers={"X-Forge-Token": "wrong"}).status_code == 401


def test_output_is_read_by_offset_and_a_command_can_be_stopped(sessions):
    x = opened(sessions)
    sid = x["sid"]
    cid = sessions.exec(sid, "for i in 1 2 3; do echo line$i; sleep 0.2; done; sleep 60")["id"]
    first = until(lambda: (o := sessions.output(sid, cid, 0)) and "line3" in o["text"] and o)
    assert first["running"] and sessions.output(sid, cid, first["offset"])["text"] == ""
    sessions.stop_cmd(sid, cid)
    done = until(lambda: (o := sessions.output(sid, cid, first["offset"])) and not o["running"] and o)
    assert done["exit"] != 0


def test_setup_runs_first_and_push_replaces_the_code(sessions, project):
    x = opened(sessions, {"setup": "echo set-up > setup.txt"})
    sid = x["sid"]
    until(lambda: not sessions.get(sid)["agent"]["commands"][0]["running"])
    (project / "data" / "notes.txt").write_text("new notes")
    r = sessions.push(sid)
    assert r["files"] >= 3
    out = run(sessions, sid, "cat setup.txt data/notes.txt")
    assert "set-up" in out["text"] and "new notes" in out["text"]


def test_the_test_box_calls_an_open_port_from_the_box(sessions):
    port = free_port()
    x = opened(sessions, {"ports": [port]})
    sid = x["sid"]
    sessions.exec(sid, f"{sys.executable} -m http.server {port} --bind 127.0.0.1")
    r = until(lambda: (t := sessions.test(sid, {"port": port, "path": "/data/notes.txt"})) and t.get("status") == 200 and t)
    assert r["body"] == "hello notes" and r["ms"] >= 0 and x["urls"][str(port)].endswith(str(port))
    with pytest.raises(SpecError, match="not open"):
        sessions.test(sid, {"port": port + 1})


def test_idle_stop_ends_the_session_and_the_reaper_closes_it(sessions, monkeypatch):
    monkeypatch.setattr("operonx_forge.sessions.MIN_IDLE_MIN", 0.01)
    x = opened(sessions, {"idle_min": 0.05})  # 3 s
    sid = x["sid"]
    pod_id = sessions._load(sid)["pod_id"]
    until(lambda: sessions.forge.compute.get_pod(pod_id).status == "GONE", timeout=30)
    sessions._load(sid)["created_at"] -= 300  # past the reaper's 2-minute grace for a pod that is gone
    assert sessions.reap()[0]["sid"] == sid
    assert sessions.get(sid)["state"] == "ended" and "gone" in sessions.get(sid)["ended_reason"]


def test_stop_deletes_the_pod(sessions):
    x = opened(sessions)
    pod_id = sessions._load(x["sid"])["pod_id"]
    assert sessions.stop(x["sid"])["state"] == "ended"
    assert sessions.forge.compute.get_pod(pod_id).status == "GONE"
    with pytest.raises(SpecError, match="the pod is ended"):
        sessions.exec(x["sid"], "true")


def test_limits_and_the_shared_daily_cap(sessions, forge):
    priced(forge, 0.4)
    for body, msg in [({}, "confirm_usd is missing"), ({"confirm_usd": 0.1}, "the worst case is now"),
                      ({"confirm_usd": 99, "hours": 9}, "at most 8"), ({"confirm_usd": 99, "idle_min": 500}, "idle stop"),
                      ({"confirm_usd": 99, "ports": [7070]}, "not 7070"), ({"confirm_usd": 99, "ports": "1,2"}, "1024-65535")]:
        with pytest.raises(SpecError, match=msg):
            sessions.open("t", body)
    # 6 h at $0.4/h ($2.41 worst case) fits the $5 cap; a second does too ($4.83); a third does not
    o = sessions.options("t", hours=6)
    assert o["plan"]["worst_case_usd"] == pytest.approx(0.4 * (6 + 120 / 3600), abs=1e-3)
    body = {"confirm_usd": o["plan"]["worst_case_usd"], "hours": 6}
    a, b = sessions.open("t", body), sessions.open("t", body)
    with pytest.raises(SpecError, match="over the daily cap"):
        sessions.open("t", body)
    assert sessions.today()["sessions"] == 2 and sessions.today()["committed_usd"] > 4
    for x in (a, b):
        until(lambda: sessions.get(x["sid"], probe=False)["state"] == "running")
        sessions.stop(x["sid"])
    assert sessions.today()["committed_usd"] < 0.01  # ended: only what they cost counts


def test_reaper_deletes_a_session_pod_with_no_record(sessions, forge, monkeypatch):
    deleted = []
    monkeypatch.setattr(forge.compute, "list_pods", lambda: [Pod("p1", "forge-session-19990101-000000-dead", "RUNNING"),
                                                             Pod("p2", "forge-other", "RUNNING")])
    monkeypatch.setattr(forge.compute, "delete_pod", deleted.append)
    assert sessions.reap() == [{"sid": "19990101-000000-dead", "action": "deleted: no session record"}]
    assert deleted == ["p1"]


def test_public_strips_the_token():
    assert public({"sid": "a", "token": "t"}) == {"sid": "a"}


def test_an_ended_session_keeps_the_gpu_samples_it_saw(sessions):
    x = opened(sessions)
    sid = x["sid"]
    sessions.gpu[sid] = [{"t": 1.0, "gpus": [{"utilization.gpu": 50.0}]}, {"t": 3.0, "gpus": [{"utilization.gpu": 70.0}]}]
    sessions.stop(sid)
    sessions.gpu.clear()  # as after a restart: read back from the store
    r = sessions.gpu_samples(sid, 2.0)
    assert r["ended"] and [s["t"] for s in r["samples"]] == [3.0]
