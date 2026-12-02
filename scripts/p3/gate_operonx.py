"""P3 gate: an operonx chat graph answering through a Forge endpoint (`llm:<name>`).

Runs in the operonx (Operon) environment:
    cd ../Operon && uv run python ../operonx-forge/scripts/p3/gate_operonx.py <resources.yaml> <name> "question" ...

With FORGE_WAKE=<endpoint id> it first wakes the endpoint through the queue (operonx_forge.client.wake):
the OpenAI route alone fails on a cold start.

RUNPOD_SERVE_KEY comes from the environment or operonx-forge/.env (falls back to RUNPOD_API_KEY for a
local test; apps should get a serverless-only key).
"""
import asyncio
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
FORGE_ENV = Path(__file__).resolve().parents[2] / ".env"
env = dict(line.split("=", 1) for line in FORGE_ENV.read_text(encoding="utf-8").splitlines()
           if "=" in line and not line.lstrip().startswith("#"))
os.environ.setdefault("RUNPOD_SERVE_KEY", env.get("RUNPOD_SERVE_KEY", "").strip() or env["RUNPOD_API_KEY"].strip())

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operonx_forge.client import wake  # noqa: E402  (httpx only)
from operon.core import END, PARENT, START, GraphOp, Operon  # noqa: E402
from operon.providers import chat  # noqa: E402

resources, name, questions = sys.argv[1], sys.argv[2], sys.argv[3:]

with GraphOp(name="forge-p3-gate") as graph:
    c = chat(
        resource=name,
        # /no_think: Qwen3's switch for a direct answer (the adapter was trained on direct answers)
        template={"system": "Bạn là nhân viên chăm sóc khách hàng, trả lời ngắn gọn và lịch sự. /no_think",
                  "user": "{query}"},
        query=PARENT["query"],
        outputs={"content": PARENT["answer"]},
    )
    START >> c >> END

engine = Operon(graph, resources=resources)


async def main():
    ok = True
    if os.environ.get("FORGE_WAKE"):
        secs = wake(os.environ["FORGE_WAKE"], os.environ["RUNPOD_SERVE_KEY"], say=lambda m: print(f"  {m}", flush=True))
        print(f"[{secs:6.1f}s] endpoint awake", flush=True)
    for q in questions:
        t = time.time()
        try:
            out = await engine.run(inputs={"query": q})
            ans = out.get("answer") if isinstance(out, dict) else out
            print(f"[{time.time() - t:6.1f}s] Q: {q}\n          A: {str(ans).strip()[:300]}", flush=True)
        except Exception as e:
            ok = False
            print(f"[{time.time() - t:6.1f}s] Q: {q}\n          ERROR {e.__class__.__name__}: {str(e)[:300]}", flush=True)
    return ok


sys.exit(0 if asyncio.run(main()) else 1)
