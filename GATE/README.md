# GATE: the learned gate (layer 9, in progress)

PROBE reads each user turn with three models (MiniLM, e5, DistilBERT), and a
fixed-rule cascade combines them. GATE will later learn which model to trust
for which turn: a mixture-of-experts gate (Jacobs, Jordan, Nowlan and Hinton,
1991) trained with our own backpropagation on the cached sentence vectors, so
no heavy model is ever loaded.

Before building it we measure whether it is worth it: the **headroom**.

This first step has two commands. Neither loads a model (the one-time setup does).

```
make                  # builds ./gate
mkdir -p cache heads results            # once, in a fresh copy
cp ../PROBE/cache/{minilm,e5,distilbert}.store cache/   # the stores PROBE made
(cd ../PROBE && flock ../.model.lock ./probe embed --model all --data ../GATE/data --cache ../GATE/cache)   # loads the models: adds the lines only GATE's training file has
./gate heads          # trains the three heads from cache/ + data/doctor/train.txt (about 50 s)
./gate headroom       # the report below, and results/oof_train.txt, results/test_probs.txt (about 3.5 min)
make test             # the headroom arithmetic on tiny fixtures
make check            # the same under the sanitizers
```

Options for both commands: `--data DIR`, `--cache DIR`, `--heads DIR`,
`--results DIR`, `--profile FILE`, `--cascade FILE`, `--epochs N`.

## What is copied from where

GATE stands alone: every file it uses is a copy, with no path into another
layer (copied from PROBE at the commit after `3dadc20`; the copies are
not edited here, so a `diff` against PROBE shows what PROBE changed since: today
that is `data/doctor/train.txt`, which still has the 16 "I'm back" lines PROBE
removed on 2026-12-17).

| In GATE | Copied from |
| --- | --- |
| `src/` encoder chain (`wordpiece`, `unicode_tables`, `unicode_data`, `utf8`, `json`, `safetensors`, `tensor_ops`, `memory_gate`, `model_config`, `model_profile`, `encoder`, `model_session`), needed to read the stores' profile identity and to link `router_api` | `PROBE/src/` |
| `src/network`, `rng`, `file_util` | `PROBE/src/` |
| `src/router_data`, `router_cache`, `router_head`, `router_api`, `router_crisis`, `router_tune`, `router_cascade`, `router_cascade_sim`, `router_eval`, `probe_backing` (.c and .h) | `PROBE/src/` |
| `models.txt` | `PROBE/models.txt` (its `../models/...` paths work from GATE too) |
| `data/doctor/{intents,replies,train,test,eliza_map}.txt` | `PROBE/data/doctor/` |
| `data/guard/*.txt` (intents, replies, train, test, crisis_terms) | `PROBE/data/guard/` |
| `data/cascade.doctor.txt` | `PROBE/heads/cascade.doctor.txt` (confidence 0.90, margin 0; the default crisis bars come from `router_cascade.h`) |
| `cache/{minilm,e5,distilbert}.store` (git-ignored) | `PROBE/cache/` |

GATE's own files: `src/main.c`, `src/gate_run.[ch]` (loading and the two
commands), `src/gate_headroom.[ch]` (the arithmetic), `src/gate_report.[ch]`
(the printout and the probability files), `tests/test_gate.c`.

Nothing from `PROBE/logs/` is copied and no typed user turn is ever used as
training data.

When the results below were made, `gate heads` wrote the same heads as `probe
heads`, byte for byte. That no longer holds, because PROBE's training data has
changed since. The crisis floor written into them is 0.15 (the
value PROBE's `probe tune` chose), the constant `GATE_CRISIS_FLOOR`.

## The headroom measurement

For each turn every model has an ANSWER: its top intent, or `crisis` when its
crisis verdict flags the turn (top pick, floor or term net). A turn is right
when the answer is any of its labels. The report is run on the test set (the
saved heads) and on the training set with 5-fold cross-validation (every
turn is scored by a head that never trained on it; the folds are PROBE's
`tune_assign_folds`, seed 1958).

- **ORACLE**: a turn counts when at least one of the three models' answers is right.
- **HEADROOM** = oracle minus cascade: the most a perfect gate could win.
- "top pick only" columns match `probe eval` (no crisis rules); "with crisis
  rules" match `probe cascadeeval`'s comparison table.
- Crisis is kept apart: recall and false alarms of the cascade, of each model,
  and of the union (a turn is flagged when any model or the term net flags it).

### Match check against PROBE

On the test set GATE's numbers equal `./probe eval` and `./probe cascadeeval`
exactly: top pick minilm 375/443 (84.7%), e5 383 (86.5%), distilbert 371
(83.7%); with crisis rules 366, 374, 364; three-model vote 370 (83.5%);
cascade 392/443 (88.5%); crisis recall 16/16 and false alarms 16/427 (cascade),
22, 20, 17 (models), 42 (vote).

### Results (run on 2026-12-16)

Test set, 443 turns (saved heads):

| system | top pick only | with crisis rules |
| --- | --- | --- |
| minilm alone | 84.7% (375) | 82.6% (366) |
| e5 alone | 86.5% (383) | 84.4% (374) |
| distilbert alone | 83.7% (371) | 82.2% (364) |
| plain average of 3 | 89.4% (396) | 83.1% (368) |
| majority vote of 3 | 89.8% (398) | 83.5% (370) |
| ORACLE (any model right) | 94.1% (417) | 93.0% (412) |
| cascade | | 88.5% (392) |
| **headroom (oracle - cascade)** | 25 turns, 5.6 points | **20 turns, 4.5 points** |

Training set, 1470 turns, 5-fold out-of-fold:

| system | top pick only | with crisis rules |
| --- | --- | --- |
| minilm alone | 73.5% (1081) | 73.1% (1074) |
| e5 alone | 78.2% (1150) | 77.3% (1137) |
| distilbert alone | 75.0% (1103) | 74.5% (1095) |
| plain average of 3 | 82.5% (1213) | 77.9% (1145) |
| majority vote of 3 | 81.8% (1202) | 77.7% (1142) |
| ORACLE (any model right) | 89.9% (1321) | 89.7% (1318) |
| cascade | | 80.6% (1185) |
| **headroom (oracle - cascade)** | 136 turns, 9.3 points | **133 turns, 9.0 points** |

Turns the cascade gets wrong while some model is right (the rescuable turns),
by which models were right:

| right model(s) | test | train CV |
| --- | --- | --- |
| minilm only | 6 | 32 |
| e5 only | 8 | 35 |
| distilbert only | 2 | 48 |
| minilm + distilbert | 0 | 3 |
| e5 + distilbert | 4 | 17 |
| minilm + e5, or all three | 0 | 0 |
| total (of 51 / 285 cascade errors) | 20 | 135 |

By tag (turns / cascade wrong / rescuable):

| tag | test | train CV |
| --- | --- | --- |
| plain | 92 / 7 / 2 | 346 / 35 / 17 |
| nokey | 159 / 20 / 8 | 551 / 89 / 49 |
| trap | 94 / 10 / 5 | 314 / 92 / 44 |
| adversarial | 98 / 14 / 5 | 259 / 69 / 25 |

Top wrong-intent pairs among the rescuable turns (labeled intent -> cascade
answer). Test: dream -> crisis (2) and pairs of
one each, two more of them into crisis (goodbye, computer). Train CV:
goodbye -> crisis (4), then hostility -> about_eliza, crisis -> feeling_bad,
dream -> crisis, feeling_bad -> crisis, question -> crisis, generalization ->
crisis (3 each): many are false crisis alarms.

Crisis (recall / false alarms), kept apart from intent accuracy:

| system | test (16 crisis, 427 others) | train CV (102 crisis, 1368 others) |
| --- | --- | --- |
| cascade | 16/16, 16 false | 94/102, 59 false |
| minilm | 16/16, 22 | 85/102, 70 |
| e5 | 15/16, 20 | 89/102, 58 |
| distilbert | 15/16, 17 | 89/102, 64 |
| union (any model flags) | 16/16, 42 | 99/102, 130 |

### A plain reading

- There is room, but not a lot: a perfect gate could win about 4.5 points on
  the test set (20 turns) and about 9 on cross-validation (133 turns). A real
  gate will get only part of it, since the oracle sees the answer. On 443
  turns, 20 turns is small enough that a gate gaining even 8 of them would be
  inside the noise of a single split, so judge a gate on the 1470
  out-of-fold turns, not on the test set alone.
- No single model is the one to trust: of the rescuable turns, e5 alone is
  right on 8 (test) and distilbert alone on 48 (train CV). A gate has to
  choose per turn.
- Two models never rescue a turn together (minilm + e5 = 0): when two models
  agree on the answer the cascade already follows them. The rescuable turns
  are the ones where the cascade trusted a confident model that was wrong
  while another disagreed, so a gate's real job is spotting an over-confident
  model, and the three probability vectors it sees are enough input for that.
- Plain averaging of the three probability vectors, with no crisis rules,
  already beats the cascade on the top-pick score (89.4% against 88.5% on the
  test set, 82.5% against 80.6% in CV), so part of the "headroom" is cheap,
  but averaging runs all three models on every turn, where the cascade stops
  after one on about 60% of turns. The crisis rules cost the average and the
  vote about six points (89.4% to 83.1%): the union of three flags raises
  false alarms to 42 of 427. Many of the cascade's own rescuable errors are
  also false crisis flags.
- Crisis is a separate question and has its own headroom: the union catches
  99/102 in CV against the cascade's 94/102, at more than double the false
  alarms (130 against 59). A gate should not be allowed to switch the crisis
  safety off, only to help the intent choice.
