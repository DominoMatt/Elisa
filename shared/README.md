# shared

Code that layers 7 and up use together: `ROUTER/`, `PROBE/`, `GATE/`, and later
`FRANKENSTEIN/`. There is one copy of each file here, so a fix reaches every
layer. It is not a layer: it has no program and no tests of its own. The layers'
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
| `router_*` | intents, embedding store, heads, crisis verdicts, tuning, replies, stand-ins | `ROUTER/` |

The cascade is named `gate_*` because choosing which model to trust is the gate's
job: it is the fixed-rule gate, and the learned gate of `GATE/` would be its
alternative. It is here, not in `GATE/`, because `ROUTER/` and `PROBE/` use it and no
layer may have a path into another.

The data folders are not shared: each layer still has its own `data/`.

After a change here, run `make test` in `ROUTER/`, `PROBE/` and `GATE/`.
