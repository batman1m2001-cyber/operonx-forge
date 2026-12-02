# {{name}}

LoRA chat fine-tune with Hugging Face Trainer, as a [Forge](https://github.com/batman1m2001-cyber/operonx-forge) project.
It follows [the Forge project standard](https://github.com/batman1m2001-cyber/operonx-forge/blob/main/docs/CONVENTION.md): read its *At a glance* before changing the project.
`forge.toml` is the only config.

| File | What it is |
|---|---|
| `forge.toml` | the job: command, GPU limits, params, inputs, outputs, the check, the deployment |
| `train.py` | the training code; reads its inputs, params and output folders from Forge |
| `pyproject.toml`, `uv.lock` | the dependencies, locked; the pod installs exactly these |
| `data/sample/` | a tiny dataset in the `chat` format, used only by `forge check` |

## Use it

```sh
uv lock && uv sync                          # the local environment (forge check runs the job in it)
forge check                                 # free, local: a tiny run, crashed and resumed, outputs validated
forge push path/to/your-dataset --name {{name}}-chat    # your real data (chat format, with dataset.json)
forge run --dry-run                         # the GPUs it would rent and the worst-case cost
forge run                                   # train; the adapter is registered as {{name}}@1, @2, ...
```

Change the values in `[job.train.params]`, not in the code: `forge run --param lr=1e-4` overrides one for a run.

## Data

A dataset folder with `dataset.json` (`"format": "chat"`) and `train.jsonl` (optional `eval.jsonl`).
One conversation per line:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

The loss is computed on the final assistant message only.

## Deploy

Tag the version you want (`forge tag {{name}}@3 prod`), uncomment `[serve.{{name}}]` in `forge.toml`,
then `forge serve up {{name}}`.
