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
| `router_*` | intents, embedding store, heads, crisis verdicts, tuning, replies, stand-ins | `ROUTER/` |

Not here yet, because the copies differ: `router_cascade.[ch]` (`ROUTER/` has an
older version without the newer crisis rules) and `probe_backing.[ch]`, which
belongs with it. Each layer keeps its own in `src/`. `router_cascade_sim.c` is here
and uses the `router_cascade.h` of the layer that compiles it.

The data folders are not shared either: each layer still has its own `data/`.

After a change here, run `make test` in `ROUTER/`, `PROBE/` and `GATE/`.
