"""P4: look at a run without touching it. Reads R2 and the RunPod pod list only: no reconciler, no
deletes, so what you see is what the pod did by itself.

    uv run scripts/p4_check.py <run_id> [log lines]
"""
import json
import sys
import time

from operonx_forge import Forge


def main():
    run_id = sys.argv[1]
    tail = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    f = Forge.from_env()
    get = lambda k: f.store.get_bytes(f"runs/{run_id}/{k}")
    st = json.loads(get("status.json") or "{}")
    launch = json.loads(get("launch.json") or "{}")
    ck = json.loads(get("ckpt/index.json") or "null")
    now = time.time()
    print(f"phase:      {st.get('phase')}  {st.get('error') or ''}")
    if st.get("deadline_at"):
        print(f"deadline:   {(st['deadline_at'] - now) / 60:+.1f} min from now")
    if st.get("heartbeat_at"):
        print(f"heartbeat:  {now - st['heartbeat_at']:.0f}s ago")
    print(f"checkpoint: " + (f"slot {ck['slot']}, {len(ck['files'])} files, synced {now - ck['at']:.0f}s ago" if ck else "none"))
    print(f"cancelled:  {bool(get('cancelled.json'))}")
    pid = launch.get("pod_id")
    alive = [p for p in f.compute.list_pods() if p.name.startswith("forge-")]
    mine = [p for p in alive if p.id == pid]
    print(f"pod {pid}:  " + (f"ALIVE ({mine[0].status})" if mine else "gone"))
    print(f"all forge pods alive: {len(alive)} " + " ".join(f"{p.name}={p.status}" for p in alive))
    log = (get("run.log") or b"").decode("utf-8", "replace").splitlines()
    print("--- run.log tail")
    print("\n".join(log[-tail:]))


if __name__ == "__main__":
    main()
