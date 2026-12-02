# {{name}}

Builds the `{{name}}` dataset (chat format) from raw question/answer records, as a
[Forge](https://github.com/batman1m2001-cyber/operonx-forge) project. It follows the Forge project standard
([the Forge project standard](https://github.com/batman1m2001-cyber/operonx-forge/blob/main/docs/CONVENTION.md)): read its *At a glance* before changing the project.

| File | What it is |
|---|---|
| `forge.toml` | the job: command, limits, params, input, output, the check |
| `prepare.py` | cleans, de-duplicates and splits the records; writes `dataset.json` + `train/eval/test.jsonl` |
| `data/sample/` | a few raw records, used only by `forge check` |
| `data/raw/` | your raw records (create it): `.jsonl` files, one `{"question": ..., "answer": ...}` per line |

## Use it

```sh
uv lock && uv sync      # the local environment
forge check             # free, local: runs prepare.py on the sample and validates the dataset it builds
forge run               # builds the dataset and registers it as {{name}}@1, @2, ...
```

A training project then reads it as `data = "dataset://{{name}}@latest"` (or a fixed version).
The split comes from a hash of the question, so a question never moves between train, eval and test.
