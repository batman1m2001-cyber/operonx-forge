"""`forge ui`: the JSON API over a real local run (free), and the checks that keep other sites out."""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from conftest import run_to_end
from operonx_forge import projects as projects_mod
from operonx_forge.projects import Projects
from operonx_forge.ui import Api, make_handler


@pytest.fixture
def ui(forge, tmp_path):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(Api(forge, Projects(tmp_path / "projects")), port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    httpd.server_close()


def call(url, method="GET", headers=None, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def get(url):
    code, body = call(url)
    assert code == 200, body
    return json.loads(body)


def test_ui_shows_runs_logs_metrics_and_registry(forge, project, ui):
    info, _ = run_to_end(forge, forge.plan(project, params={"steps": 4}))
    code, page = call(ui + "/")
    assert code == 200 and b"<title>operonx forge</title>" in page
    with urllib.request.urlopen(ui + "/static/forge-glyph.png", timeout=30) as r:  # the mark, kept a day; code is not
        assert r.headers["Content-Type"] == "image/png" and "max-age" in r.headers["Cache-Control"]
    code, js = call(ui + "/static/pages/projects.js")
    assert code == 200 and b"export async function pageProjects" in js
    assert call(ui + "/static/../ui.py")[0] == 404 and call(ui + "/static/%2e%2e/ui.py")[0] == 404

    runs = get(ui + "/api/runs")
    assert [r["run_id"] for r in runs] == [info.run_id] and runs[0]["state"] == "succeeded"
    d = get(f"{ui}/api/runs/{info.run_id}")
    assert d["spec"]["params"]["steps"] == 4 and [m["step"] for m in d["metrics"]] == [0, 1, 2, 3]
    log = get(f"{ui}/api/runs/{info.run_id}/log?offset=0")
    assert "done" in log["text"]
    assert get(f"{ui}/api/runs/{info.run_id}/log?offset={log['offset']}")["text"] == ""  # follows by offset

    assert [m["name"] for m in get(ui + "/api/models")] == ["tiny"]
    m = get(ui + "/api/models/tiny")
    assert m["versions"][0]["version"] == 1 and m["versions"][0]["lineage"]["run_id"] == info.run_id
    s = get(ui + "/api/summary")
    assert s["pods"] == [] and s["burn_per_h"] == 0 and s["local"] is True
    assert get(ui + "/api/endpoints") == {"available": False, "deployments": []}
    code, body = call(ui + "/api/runs/nope-123")
    assert code == 400 and b"no run" in body


def test_ui_cancel_needs_the_header(forge, project, ui):
    info = forge.submit(forge.plan(project, params={"steps": 1000, "sleep": 0.05}))
    for _ in range(300):
        if forge.status(info.run_id).state == "running":
            break
        time.sleep(0.1)
    code, _ = call(f"{ui}/api/runs/{info.run_id}/cancel", "POST")  # what a form on another site could send
    assert code == 403
    st = forge.status(info.run_id)
    assert not st.final and not forge.store.get_bytes(f"runs/{info.run_id}/cancelled.json")  # untouched (may still be in setup under load)
    code, body = call(f"{ui}/api/runs/{info.run_id}/cancel", "POST", {"X-Forge-UI": "1"})
    assert code == 200 and json.loads(body)["state"] == "cancelled"
    assert forge.compute.get_pod(info.pod_id).status == "GONE"


def test_ui_refuses_other_hosts(ui):
    # DNS rebinding: evil.example resolving to 127.0.0.1 still sends its own Host
    code, _ = call(ui + "/api/runs", headers={"Host": "evil.example"})
    assert code == 403
    code, _ = call(ui + "/", headers={"Host": "evil.example"})
    assert code == 403


def test_cache_serves_stale_then_refreshes_and_actions_clear_it():
    import time as _t
    from operonx_forge.ui import Cache
    c = Cache(fresh_s=0.05, stale_s=10, idle_s=0, warm_every_s=3600)  # no warming in this test
    calls = []

    def fn():
        calls.append(1)
        return len(calls)

    assert c.get("k", fn) == 1                 # first read is made in the request
    assert c.get("k", fn) == 1 and len(calls) == 1  # fresh: no read
    _t.sleep(0.1)
    assert c.get("k", fn) == 1                 # stale: served at once, refreshed behind
    for _ in range(50):
        if len(calls) == 2:
            break
        _t.sleep(0.02)
    assert c.get("k", fn) == 2                 # the refreshed value
    c.clear()                                  # an action: the next read is made in the request
    assert c.get("k", fn) == 3


def test_cache_drops_a_refresh_that_an_action_overtook():
    import threading
    from operonx_forge.ui import Cache
    c = Cache(fresh_s=0, stale_s=10, idle_s=0, warm_every_s=3600)
    gate, vals = threading.Event(), iter(["old", "slow-refresh"])

    def fn():
        v = next(vals)
        if v == "slow-refresh":
            gate.wait(2)
        return v

    assert c.get("k", fn) == "old"
    t = threading.Thread(target=c._refresh, args=("k",)); t.start()
    c.clear()                                  # cancel/down/... lands while the refresh is in flight
    gate.set(); t.join()
    assert "k" not in c._d                     # the pre-action read was not stored


def git(*args, cwd):
    import subprocess
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


def test_projects_from_git_add_list_pull_remove(tmp_path, ui, monkeypatch):
    from conftest import make_project
    monkeypatch.setattr(projects_mod, "URL_RE", projects_mod.re.compile(r"^file:///.+$"))  # a local repo stands in for GitHub
    src = tmp_path / "src"
    make_project(src / "examples" / "tiny")
    (src / "examples" / "tiny" / ".env").unlink()
    git("init", "-q", "-b", "main", cwd=src)
    git("add", "-A", cwd=src)
    git("commit", "-q", "-m", "first", cwd=src)
    H = {"X-Forge-UI": "1"}
    body = {"url": src.as_uri(), "branch": "main", "subdir": "examples/tiny"}

    assert call(ui + "/api/projects", "POST", body=body)[0] == 403  # no header: what another site could send
    code, raw = call(ui + "/api/projects", "POST", H, body)
    p = json.loads(raw)
    assert code == 200, raw
    assert p["name"] == "tiny" and p["commit"]["subject"] == "first" and [j["name"] for j in p["jobs"]] == ["train"]
    assert p["jobs"][0]["checked_at"] is None and p["jobs"][0]["outputs"]["model"]["register"] == "tiny"
    assert [x["name"] for x in get(ui + "/api/projects")] == ["tiny"]
    code, raw = call(ui + "/api/projects", "POST", H, body)
    assert code == 400 and b"already a project" in raw

    (src / "examples" / "tiny" / "NEW.md").write_text("x")
    git("add", "-A", cwd=src)
    git("commit", "-q", "-m", "second", cwd=src)
    code, raw = call(ui + "/api/projects/tiny/pull", "POST", H)
    r = json.loads(raw)
    assert code == 200 and r["changed"] is True and r["commit"]["subject"] == "second"
    assert json.loads(call(ui + "/api/projects/tiny/pull", "POST", H)[1])["changed"] is False

    packs = list((tmp_path / "projects" / "tiny" / "repo" / ".git" / "objects").rglob("*"))
    assert any(f.is_file() and not os.access(f, os.W_OK) for f in packs)  # git's read-only objects: what Windows refused to delete
    code, raw = call(ui + "/api/projects/tiny/remove", "POST", H)
    assert code == 200, raw
    assert get(ui + "/api/projects") == [] and not (tmp_path / "projects" / "tiny").exists()


def test_projects_refuse_bad_input(ui):
    H = {"X-Forge-UI": "1"}
    for body, msg in [({"url": "file:///etc"}, b"https://"), ({"url": "https://github.com/a/b", "branch": "-x"}, b"bad branch"),
                      ({"url": "https://github.com/a/b", "subdir": "../x"}, b"bad folder"),
                      ({"url": "https://github.com/a/b --upload-pack=x"}, b"https://")]:
        code, raw = call(ui + "/api/projects", "POST", H, body)
        assert code == 400 and msg in raw, raw
    assert call(ui + "/api/projects/nope/pull", "POST", H)[0] == 400
    s = get(ui + "/api/settings")
    assert s["keys"]["GITHUB_TOKEN"] is False and s["daily_cap_usd"] == 5.0
