"""Build a `chat` dataset from raw question/answer records.

Follows the Forge project standard (§4 for the data format):
https://github.com/batman1m2001-cyber/operonx-forge/blob/main/docs/CONVENTION.md

  input   raw      a folder of .jsonl files (or one .jsonl file), one {"question": ..., "answer": ...} per line
  output  dataset  dataset.json + train.jsonl / eval.jsonl / test.jsonl in the chat format
  params  every tunable value, declared below and set in forge.toml

The split is decided by a hash of the question, so the same question always lands in the same split,
whatever else changes in the data: an eval row never leaks into train in a later version.
Standard library only; a short job, so it keeps no checkpoints (`resume = false` in forge.toml).
"""
import hashlib
import json
import os

from forge_runtime import inp, log_metric, out, params, write_card

p = params(eval_pct=5, test_pct=5, min_answer_chars=1,
           system="You are a helpful assistant. Answer briefly and politely.")


def raw_files(path):
    if os.path.isfile(path):
        return [path]
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs if f.endswith(".jsonl"))


def split_of(question):
    bucket = int(hashlib.sha256(question.strip().lower().encode()).hexdigest(), 16) % 100
    if bucket < p["test_pct"]:
        return "test"
    if bucket < p["test_pct"] + p["eval_pct"]:
        return "eval"
    return "train"


rows = {"train": [], "eval": [], "test": []}
seen = set()
counts = {"read": 0, "bad_json": 0, "missing_fields": 0, "short_answer": 0, "duplicate": 0}
files = raw_files(inp("raw"))
if not files:
    raise SystemExit(f"no .jsonl files in the raw input {inp('raw')}")
for path in files:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            counts["read"] += 1
            try:
                rec = json.loads(line)
            except ValueError:
                counts["bad_json"] += 1
                continue
            q, a = rec.get("question"), rec.get("answer")
            if not isinstance(q, str) or not isinstance(a, str) or not q.strip():
                counts["missing_fields"] += 1
                continue
            if len(a.strip()) < p["min_answer_chars"]:
                counts["short_answer"] += 1
                continue
            key = q.strip().lower()
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": q.strip()},
                    {"role": "assistant", "content": a.strip()}]
            rows[split_of(q)].append({"messages": msgs})

dropped = {k: v for k, v in counts.items() if k != "read"}
if not rows["train"]:
    raise SystemExit(f"no usable training rows: {counts['read']} read, dropped {dropped}")

d = out("dataset")
for split, items in rows.items():
    if items or split == "train":
        with open(os.path.join(d, f"{split}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
with open(os.path.join(d, "dataset.json"), "w", encoding="utf-8") as f:
    json.dump({"format": "chat", "description": "Question/answer pairs as one-turn conversations",
               "source": f"{len(files)} raw .jsonl files"}, f, indent=1)

sizes = {split: len(items) for split, items in rows.items()}
log_metric(step=0, **{f"{k}_rows": v for k, v in sizes.items()}, **{f"dropped_{k}": v for k, v in dropped.items()})
write_card("dataset", description="Question/answer pairs as one-turn conversations", rows=sizes, counts=counts)
print(f"{counts['read']} records read -> {sizes}; dropped {dropped}", flush=True)
