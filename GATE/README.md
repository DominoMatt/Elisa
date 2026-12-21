# GATE: the learned gate (layer 9, in progress)

PROBE reads each user turn with three models (MiniLM, e5, DistilBERT), and a
fixed-rule cascade combines them. GATE will later learn which model to trust
for which turn: a mixture-of-experts gate (Jacobs, Jordan, Nowlan and Hinton,
1991) trained with our own backpropagation on the cached sentence vectors, so
no heavy model is ever loaded.

Before building it we measure whether it is worth it: the **headroom**.

This first step has one command. It loads no model.

```
make                  # builds ./gate
./gate headroom       # the report below, and results/oof_train.txt, results/test_probs.txt (about 3.5 min)
make test             # the headroom arithmetic on tiny fixtures
make check            # the same under the sanitizers
```

It reads the stores and the trained heads in `../shared/`, so do steps B1 to B4 of
the main README first.

Options: `--data DIR`, `--cache DIR`, `--heads DIR`,
`--results DIR`, `--profile FILE`, `--cascade FILE`, `--epochs N`.

## What is GATE's and what is shared

The code below GATE's own files, the data, the embedding stores, the trained heads
and the cascade it is measured against are in `../shared/`, which ROUTER, PROBE and
GATE use together. Until 2026-12-18 GATE had its own copies and a `gate heads`
command; the heads are now trained by `router train` only.

GATE's own files: `src/main.c`, `src/gate_run.[ch]` (loading and the
command), `src/gate_headroom.[ch]` (the arithmetic), `src/gate_report.[ch]`
(the printout and the probability files), `tests/test_gate.c`.

Nothing from the chat's `logs/` is read and no typed user turn is ever used as
training data.

## The headroom measurement

For each turn every model has an ANSWER: its top intent, or `crisis` when its
crisis verdict flags the turn (top pick, floor or term net). A turn is right
when the answer is any of its labels. The report is run on the test set (the
saved heads) and on the training set with 5-fold cross-validation (every
turn is scored by a head that never trained on it; the folds are PROBE's
`tune_assign_folds`, seed 1958).

- **ORACLE**: a turn counts when at least one of the three models' answers is right.
- **HEADROOM** = oracle minus cascade: the most a perfect gate could win.
- "top pick only" columns match `router eval` (no crisis rules); "with crisis
  rules" match `router cascadeeval`'s comparison table.
- Crisis is kept apart: recall and false alarms of the cascade, of each model,
  and of the union (a turn is flagged when any model or the term net flags it).
  Since 2026-12-21 the union does not count a lone DistilBERT flag (the vote and
  average with the crisis rules follow it); each model's own row stays raw. The
  numbers below were taken before that change.

### Match check against ROUTER

On the test set GATE's numbers equal `./router eval` and `./router cascadeeval`
exactly: top pick minilm 375/443 (84.7%), e5 381 (86.0%), distilbert 371
(83.7%); with crisis rules 368, 372, 366; three-model vote 376 (84.9%);
cascade 391/443 (88.3%); crisis recall 16/16 and false alarms 16/427 (cascade),
19, 20, 13 (models), 36 (vote).

### Results (run on 2026-12-19)

Test set, 443 turns (saved heads):

| system | top pick only | with crisis rules |
| --- | --- | --- |
| minilm alone | 84.7% (375) | 83.1% (368) |
| e5 alone | 86.0% (381) | 84.0% (372) |
| distilbert alone | 83.7% (371) | 82.6% (366) |
| plain average of 3 | 89.8% (398) | 84.7% (375) |
| majority vote of 3 | 89.8% (398) | 84.9% (376) |
| ORACLE (any model right) | 94.1% (417) | 93.0% (412) |
| cascade | | 88.3% (391) |
| **headroom (oracle - cascade)** | 26 turns, 5.9 points | **21 turns, 4.7 points** |

Training set, 1454 turns, 5-fold out-of-fold:

| system | top pick only | with crisis rules |
| --- | --- | --- |
| minilm alone | 73.8% (1073) | 73.2% (1065) |
| e5 alone | 79.3% (1153) | 78.1% (1136) |
| distilbert alone | 74.9% (1089) | 74.7% (1086) |
| plain average of 3 | 82.7% (1203) | 78.4% (1140) |
| majority vote of 3 | 82.3% (1197) | 78.1% (1136) |
| ORACLE (any model right) | 90.5% (1316) | 90.0% (1308) |
| cascade | | 81.0% (1178) |
| **headroom (oracle - cascade)** | 138 turns, 9.5 points | **130 turns, 8.9 points** |

Turns the cascade gets wrong while some model is right (the rescuable turns),
by which models were right:

| right model(s) | test | train CV |
| --- | --- | --- |
| minilm only | 6 | 28 |
| e5 only | 8 | 34 |
| distilbert only | 2 | 51 |
| minilm + distilbert | 1 | 5 |
| e5 + distilbert | 4 | 13 |
| minilm + e5, or all three | 0 | 0 |
| total (of 52 / 276 cascade errors) | 21 | 131 |

By tag (turns / cascade wrong / rescuable):

| tag | test | train CV |
| --- | --- | --- |
| plain | 92 / 7 / 2 | 346 / 29 / 11 |
| nokey | 159 / 20 / 9 | 539 / 88 / 48 |
| trap | 94 / 10 / 4 | 313 / 89 / 47 |
| adversarial | 98 / 15 / 6 | 256 / 70 / 25 |

Top wrong-intent pairs among the rescuable turns (labeled intent -> cascade
answer). Test: dream -> crisis (2) and pairs of one each, one more of them into
crisis (computer). Train CV: dream -> crisis (4), goodbye -> crisis and
hostility -> about_eliza (3 each), then nine pairs of 2, among them hypothetical
and uncertainty -> crisis: several are false crisis alarms.

Crisis (recall / false alarms), kept apart from intent accuracy:

| system | test (16 crisis, 427 others) | train CV (102 crisis, 1352 others) |
| --- | --- | --- |
| cascade | 16/16, 16 false | 95/102, 56 false |
| minilm | 16/16, 19 | 81/102, 59 |
| e5 | 15/16, 20 | 89/102, 63 |
| distilbert | 14/16, 13 | 88/102, 62 |
| union (any model flags) | 16/16, 36 | 98/102, 129 |

### A plain reading

- There is room, but not a lot: a perfect gate could win about 4.7 points on
  the test set (21 turns) and about 9 on cross-validation (130 turns). A real
  gate will get only part of it, since the oracle sees the answer. On 443
  turns, 21 turns is small enough that a gate gaining even 8 of them would be
  inside the noise of a single split, so judge a gate on the 1454
  out-of-fold turns, not on the test set alone.
- No single model is the one to trust: of the rescuable turns, e5 alone is
  right on 8 (test) and distilbert alone on 51 (train CV). A gate has to
  choose per turn.
- MiniLM and e5 never rescue a turn together, and other pairs rarely do: when two
  models agree on the answer the cascade mostly follows them already. The rescuable turns
  are the ones where the cascade trusted a confident model that was wrong
  while another disagreed, so a gate's real job is spotting an over-confident
  model, and the three probability vectors it sees are enough input for that.
- Plain averaging of the three probability vectors, with no crisis rules,
  already beats the cascade on the top-pick score (89.8% against 88.3% on the
  test set, 82.7% against 81.0% in CV), so part of the "headroom" is cheap,
  but averaging runs all three models on every turn, where the cascade stops
  after one on about 60% of turns. The crisis rules cost the average and the
  vote about five points (89.8% to 84.7%): the union of three flags raises
  false alarms to 36 of 427. Many of the cascade's own rescuable errors are
  also false crisis flags.
- Crisis is a separate question and has its own headroom: the union catches
  98/102 in CV against the cascade's 95/102, at more than double the false
  alarms (129 against 56). A gate should not be allowed to switch the crisis
  safety off, only to help the intent choice.
