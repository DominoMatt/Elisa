# shared

Code, data and trained files that layers 7 and up use together: `ROUTER/`, `PROBE/`, `GATE/` and
`FRANKENSTEIN/`. There is one copy of each file here, so a fix reaches every
layer. It is not a layer: it has no program of its own. The layers'
Makefiles compile these files directly, and their tests cover them.

Layers 1 to 6 (`ELIZA/` to `ENCODER/`) do not use this folder. Each of them still
stands alone, with its own copies, because each shows one step of AI history.

| Files | What they are | First written in |
|---|---|---|
| `wordpiece`, `unicode_*`, `utf8` | BERT's tokenizer | `TOKENIZER/` |
| `encoder`, `model_*`, `safetensors`, `tensor_ops`, `json`, `memory_gate` | the transformer encoder and the memory gate | `ENCODER/` |
| `network`, `rng`, `file_util` | the backpropagation network and helpers | `BACKPROP/` |
| `eliza`, `eliza_internal.h`, `eliza_script`, `sexpr`, `text_util` | the ELIZA engine, with the reply hooks added; `ELIZA/` keeps the 1966 version | `ELIZA/`, `ROUTER/` |
| `gate_cascade`, `gate_backing`, `gate_cascade_sim` | the cascade: which model to ask, when to stop, which crisis flags count, and its simulation | `ROUTER/`, `PROBE/` |
| `turn_engine`, `turn_flow`, `turn_ask` | one typed turn through every model and the one spoken conversation: the flow rules, when to ask "DO YOU MEAN X, OR Y?" | `PROBE/` |
| `turn_display`, `turn_file` | the text of one turn; the file format of saved and batch turns | `PROBE/` |
| `option_values` | two checks of command-line values | `ROUTER/` |
| `tests/turn_fixture` | the checks and fake models that the tests of `PROBE/` and `FRANKENSTEIN/` use | `PROBE/` |
| `router_*` | intents, embedding store, heads, crisis verdicts, tuning, replies, stand-ins | `ROUTER/` |

The crisis rules live in `router_crisis` (term net, head floor) and `gate_backing` (backing); since
2026-12-21 one more rule is named there: `CRISIS_LONE_FLAG_IGNORED_MODEL` ("distilbert"). Its flag does not count when no
other model that ran flags crisis (a term hit always counts). The cascade, the vote and "any model flags" scores, the
backing forms, GATE's union and FRANKENSTEIN's chat display all use it, each looking the model up by name.

The `turn_*` files came from PROBE, so their functions and types still start with
`probe_` or `Probe`.

The cascade is named `gate_*` because choosing which model to trust is the gate's
job: it is the fixed-rule gate, and the learned gate of `GATE/` would be its
alternative. It is here, not in `GATE/`, because the other layers use it and no
layer may have a path into another.

The rest:

| Folder or file | What it holds | In git |
|---|---|---|
| `data/guard/`, `data/doctor/` | intents, training and test lines, replies (the format is in `ROUTER/README.md`) | yes |
| `data/clarify.txt`, `data/standin_distilbert.txt` | the "do you mean" phrases; the stand-in calibration | yes |
| `scripts/` | the DOCTOR and guard scripts | yes |
| `models.txt` | where the models are (paths relative to a layer's folder) | yes |
| `cache/` | the embedding stores, made by `router embed` | no |
| `heads/` | the trained heads and the cascade's thresholds, made by `router train`, `tune` and `cascadetune` | no |

`ROUTER/` is the only layer that makes the files in `cache/` and `heads/` from the
data. The chat adds the vectors of turns you type to `cache/`.

## Files from before 2026-12-18

Each layer used to have its own `cache/` and `heads/`. They are not in git, so
they stay where they were until you move them. PROBE's are the ones to keep. From
the `Elisa` folder:

```
mv PROBE/cache/*.store shared/cache/
mv PROBE/heads/* shared/heads/
```

The old `ROUTER/cache`, `ROUTER/heads`, `GATE/cache` and `GATE/heads` are no longer
read.

The chat moved from `PROBE/` to `FRANKENSTEIN/` on 2026-12-19, so your saved chats
are in `PROBE/logs/`. To keep adding to the same files, move them before you start
the new chat with `--test` or `train` (if `FRANKENSTEIN/logs` already exists, move the
files by hand instead):

```
mv PROBE/logs FRANKENSTEIN/logs
```

## After a change

Run `make test` in `ROUTER/`, `PROBE/`, `GATE/` and `FRANKENSTEIN/`.
