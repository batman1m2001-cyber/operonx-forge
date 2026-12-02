"""`forge ui`: the JSON API over a real local run (free), and the checks that keep other sites out."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from conftest import run_to_end
from operonx_forge.ui import Api, make_handler


@pytest.fixture
def ui(forge):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(Api(forge), port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    httpd.server_close()


def call(url, method="GET", headers=None):
    req = urllib.request.Request(url, method=method, headers=headers or {})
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
    assert code == 200 and b"<title>Forge</title>" in page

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
