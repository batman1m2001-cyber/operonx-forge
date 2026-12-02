"""For apps that call a Forge endpoint: only httpx, no storage or training code. Works with a serverless-only
RunPod key (RUNPOD_SERVE_KEY): it touches only the request routes on api.runpod.ai.

    from operonx_forge.client import wake
    wake("<endpoint id>", os.environ["RUNPOD_SERVE_KEY"])   # returns once a worker answers
    # then call https://api.runpod.ai/v2/<endpoint id>/openai/v1 as usual

Why: with 0 idle workers, the OpenAI route does not wait out a cold start (it times out or answers 502),
but the job queue does (P3 gate, docs/FINDINGS.md).
"""
from __future__ import annotations

import json
import time

import httpx

RUNTIME = "https://api.runpod.ai/v2"
WAKE_TIMEOUT_S = 15 * 60
WAKE_INPUT = {"prompt": "Hello", "sampling_params": {"max_tokens": 1}}


class ServeError(RuntimeError):
    pass


class RunPodRuntime:
    """The request routes of an endpoint (queue, health, OpenAI)."""

    def __init__(self, api_key: str):
        self.rt = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=120)

    @staticmethod
    def _call(client, method, url, *, safe_to_repeat=True, **kw) -> httpx.Response:
        for i in range(8):
            try:
                return client.request(method, url, **kw)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                pass
            except httpx.TransportError:
                if not safe_to_repeat:
                    raise
            if i == 7:
                raise ServeError(f"network: {method} {url} kept failing")
            time.sleep(5)
        raise AssertionError

    @staticmethod
    def _ok(r: httpx.Response) -> dict:
        if r.status_code >= 300:
            raise ServeError(f"RunPod {r.request.method} {r.request.url.path}: HTTP {r.status_code} {r.text[:300]}")
        return r.json() if r.content else {}

    def health(self, endpoint_id):
        try:
            return self._call(self.rt, "GET", f"{RUNTIME}/{endpoint_id}/health").json()
        except (ValueError, ServeError):
            return {}

    def run(self, endpoint_id, inp):
        return self._ok(self._call(self.rt, "POST", f"{RUNTIME}/{endpoint_id}/run", json={"input": inp},
                                   safe_to_repeat=False))["id"]

    def job(self, endpoint_id, job_id):
        return self._ok(self._call(self.rt, "GET", f"{RUNTIME}/{endpoint_id}/status/{job_id}"))

    def cancel(self, endpoint_id, job_id):
        self._call(self.rt, "POST", f"{RUNTIME}/{endpoint_id}/cancel/{job_id}")

    def models(self, endpoint_id):
        data = self._ok(self._call(self.rt, "GET", f"{RUNTIME}/{endpoint_id}/openai/v1/models"))
        return [m.get("id") for m in data.get("data", [])]

    def chat(self, endpoint_id, model, messages, **kw):
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 200, **kw}
        data = self._ok(self._call(self.rt, "POST", f"{RUNTIME}/{endpoint_id}/openai/v1/chat/completions",
                                   json=body, safe_to_repeat=False))
        return data["choices"][0]["message"]["content"]


def job_error(s: dict) -> str:
    """A failed job's error, readable: the worker sends a JSON string with error_message and a traceback
    (worker logs are not readable with our keys, so this is the only diagnosis there is)."""
    err = s.get("error") or s.get("output")
    if isinstance(err, str):
        try:
            err = json.loads(err)
        except ValueError:
            return err[:4000]
    if isinstance(err, dict):
        # the worker's own log tail holds the real cause (vLLM's exception); the traceback is only the wrapper's
        tail = [line for line in str(err.get("logs") or err.get("error_traceback") or "").splitlines() if line.strip()]
        tail = "\n".join(tail[-12:])
        return f"{err.get('error_type', '')}: {err.get('error_message', '')}" + (f"\n{tail}" if tail else "")
    return json.dumps(err)[:4000]


def wait_for_job(api, endpoint_id: str, *, timeout_s: float, say=None, label: str = "wake",
                 paused_grace_s: float = 0) -> float:
    """Send a 1-token job through the queue and wait for it; the queue waits out a cold start (copy + vLLM
    start). Returns seconds taken. On timeout the job is cancelled, so it can't start a worker later.
    `paused_grace_s`: right after a PATCH that raises max workers, RunPod still answers 409 ENDPOINT_PAUSED
    for a few seconds (2026-12-01); retry that long."""
    say = say or (lambda msg: None)
    t0 = time.time()
    while True:
        try:
            job = api.run(endpoint_id, WAKE_INPUT)
            break
        except ServeError as e:
            if "ENDPOINT_PAUSED" not in str(e) or time.time() - t0 > paused_grace_s:
                raise
            say(f"{label}: endpoint still paused after the update, retrying")
            time.sleep(5)
    last = None
    while True:
        s = api.job(endpoint_id, job)
        st = s.get("status")
        w = " ".join(f"{k}={v}" for k, v in ((api.health(endpoint_id).get("workers") or {}).items()) if v) or "none"
        if (st, w) != last:
            say(f"{label}: {st}, workers {w} (+{time.time() - t0:.0f}s)")
            last = (st, w)
        if st == "COMPLETED":
            return round(time.time() - t0, 1)
        if st in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise ServeError(f"{label} request {st}: {job_error(s)}")
        if time.time() - t0 > timeout_s:
            try:
                api.cancel(endpoint_id, job)
            except Exception:
                pass
            raise ServeError(f"no answer after {timeout_s / 60:.0f} min ({label} request cancelled)")
        time.sleep(3)


def wake(endpoint_id: str, api_key: str, timeout_s: float = WAKE_TIMEOUT_S, say=None) -> float:
    """Make sure the endpoint has a running worker before calling its OpenAI URL. Instant when already warm."""
    return wait_for_job(RunPodRuntime(api_key), endpoint_id, timeout_s=timeout_s, say=say)
