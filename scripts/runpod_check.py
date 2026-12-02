# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27"]
# ///
"""Check that Forge can reach RunPod, and show what GPUs you can rent right now.

Reads RUNPOD_API_KEY from the project's .env (or the environment). Read-only: it
creates nothing and costs nothing.

    uv run scripts/runpod_check.py            # GPUs with stock in either cloud
    uv run scripts/runpod_check.py --all      # every GPU, stock or not
    uv run scripts/runpod_check.py --min-vram 24
"""

import argparse
import os
import sys
from pathlib import Path

import httpx

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
API = "https://api.runpod.io/v2"
RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0, None: 0}


def api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("RUNPOD_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def gpus(client: httpx.Client, cloud: str) -> dict:
    r = client.get("/catalog/gpus", params={"include": "AVAILABILITY", "product": "POD", "cloud": cloud, "count": 1})
    r.raise_for_status()
    return {g["id"]: g for g in r.json()["gpus"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="include GPUs with no stock")
    parser.add_argument("--min-vram", type=int, default=0, help="only GPUs with at least this many GB")
    args = parser.parse_args()

    key = api_key()
    if not key:
        print(f"RUNPOD_API_KEY is empty in {ENV_FILE}")
        return 1

    with httpx.Client(base_url=API, headers={"Authorization": f"Bearer {key}"}, timeout=30) as client:
        r = client.get("/pods")
        if r.status_code in (401, 403):
            print(f"FAILED: HTTP {r.status_code}. The key is wrong or lacks Pods: Read.\n{r.text[:300]}")
            return 1
        r.raise_for_status()
        pods = r.json().get("pods", [])
        print(f"API key ok. Pods running now: {len(pods)}")
        for p in pods:
            print(f"  - {p.get('name')}  {p.get('id')}  {p.get('status')}")

        community, secure = gpus(client, "COMMUNITY"), gpus(client, "SECURE")

    rows = []
    for gid, g in {**secure, **community}.items():
        if g.get("manufacturer") != "NVIDIA" or g.get("memory", 0) < args.min_vram:
            continue
        c, s = community.get(gid, {}), secure.get(gid, {})
        c_av = c.get("availability") if g.get("community") else None
        s_av = s.get("availability") if g.get("secure") else None
        if not args.all and RANK[c_av] == 0 and RANK[s_av] == 0:
            continue
        price = g.get("price", {})
        rows.append((g["name"], g["memory"], price.get("community") if g.get("community") else None,
                     price.get("secure") if g.get("secure") else None, c_av or "-", s_av or "-"))

    rows.sort(key=lambda r: (r[2] or r[3] or 99))
    fmt = "{:<22} {:>5}  {:>10}  {:>10}  {:>10}  {:>10}"
    print("\n" + fmt.format("GPU", "VRAM", "community", "secure", "stock C", "stock S"))
    print(fmt.format("", "GB", "$/h", "$/h", "", ""))
    for name, mem, cp, sp, ca, sa in rows:
        print(fmt.format(name, mem, f"{cp:.2f}" if cp else "-", f"{sp:.2f}" if sp else "-", ca, sa))
    print(f"\n{len(rows)} GPU types shown. Prices are per GPU per hour.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
