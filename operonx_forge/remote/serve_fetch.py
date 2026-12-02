"""Runs on a serverless worker before vLLM starts (stdlib only): copy one registry version from R2 onto
the volume, once. Later workers find `.forge-complete` and skip it (the start command checks first).

Environment (set by `forge serve up`):
    FORGE_MODEL_DIR   /runpod-volume/forge/<model>/<content hash>
    FORGE_FETCH_URL   presigned GET of a JSON: {"runner": url, "chunks": [urls], "bytes": n,
                      "content_sha": .., "adapter_base": "org/model" | null}
The URLs last 7 days; the smoke test in `forge serve up` runs this right away, so they are used at once.
"""
import importlib.util
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def get(url: str) -> bytes:
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == 4:
                raise
            print(f"[forge] fetch retry ({e})", flush=True)
            time.sleep(3 * (i + 1))
    raise AssertionError


def main() -> int:
    dest = Path(os.environ["FORGE_MODEL_DIR"])
    done = dest / ".forge-complete"
    if done.exists():
        print(f"[forge] model already on the volume: {dest}", flush=True)
        return 0
    t = time.time()
    plan = json.loads(get(os.environ["FORGE_FETCH_URL"]))
    runner_path = Path(tempfile.gettempdir()) / "forge-runner.py"
    runner_path.write_bytes(get(plan["runner"]))
    spec = importlib.util.spec_from_file_location("forge_runner", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    print(f"[forge] copying {plan['bytes'] / 1e6:.0f} MB from R2 to {dest}", flush=True)
    runner.unpack(plan["chunks"], dest)
    if plan.get("adapter_base"):  # peft wrote the training pod's local path; vLLM gets the base by name
        ac = dest / "adapter_config.json"
        cfg = json.loads(ac.read_text())
        cfg["base_model_name_or_path"] = plan["adapter_base"]
        ac.write_text(json.dumps(cfg, indent=2))
    # written last: a half-copied version (worker killed mid-copy) has no marker and is copied again
    done.write_text(json.dumps({"at": time.time(), "content_sha": plan["content_sha"]}))
    print(f"[forge] copied in {time.time() - t:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
