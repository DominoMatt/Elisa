# PROBE

The thought probe. It is layer 8 of Elisa, in plain ANSI C (C89), standard
library plus `-lm`. Run each "thought" (one user turn) through every way of
reading it, side by side, and see what is best where:

- **ELIZA 1966**, the keyword baseline: the plain engine's reply and the intent
  its keyword stands for;
- **MiniLM**, **e5** and **DistilBERT**: each routes the turn by meaning with its
  own logistic head, and answers the top reading with ROUTER's reply steps;
- the **cascade**: MiniLM first, e5 and DistilBERT only when needed.

Every column shows the intent, its probability, the step that made the reply and
the **full reply**. Models run **one after another, never at once**: each is
loaded, used, and freed before the next (see "Memory").

The encoder, the backpropagation network, the ELIZA engine and ROUTER's code
(routing, crisis safety, replies, the stand-in step) are in `../shared/`, the one
copy that ROUTER, PROBE and GATE use. The data, the scripts, the
embedding stores and the trained heads are there too. No path leads into `../ROUTER`
or `../ENCODER`.
The fetched model weights (`../models/`) and the model lock
(`../.model.lock`) also live outside, the same way ROUTER uses them. PROBE's own files
are `src/probe_*.[ch]` and `src/main.c`. The cascade is in `../shared/` too
(`gate_cascade.[ch]`, `gate_backing.[ch]`).

## Build and run

    make            # builds ./probe
    make test       # PROBE's tests, a few seconds (ROUTER's run in ROUTER); needs the files of models/fetch_models.sh
    make check      # the same under AddressSanitizer and UBSan
    make clean

## First time

The data, the embedding stores and the trained heads are in `../shared/`, and ROUTER
makes them: follow steps B1 to B4 of the main README once. PROBE has no command to
embed, train, tune or score: those are `router embed`, `train`, `tune`,
`cascadetune`, `eval`, `cascadeeval`, `route`, `reply`, `replyeval` and `cascade`
(see ROUTER's README; PROBE had copies of them until 2026-12-18).

The chat, its training mode and the labelling moved to FRANKENSTEIN on 2026-12-19:
`probe chat`, `train` and `label` only say where they went.

PROBE's commands are `batch` and the measurements `asktune`, `askeval` and
`crisistune`. Options they share: `--script NAME`, `--data DIR`,
`--cache DIR`, `--heads DIR`, `--models PATH`, `--min-free-mb N`, `--no-standin`,
`--help`. Under the one-model rule run `batch`, which may load a model, as
`flock ../.model.lock ./probe batch ...`.

In this README `data/`, `scripts/`, `cache/` and `heads/` mean the folders in
`../shared/`; `results/` is PROBE's own.

## probe batch

    flock ../.model.lock ./probe batch FILE [--script NAME] [--no-standin] [--cascade-only] [--conversations] [--out FILE]

Runs every turn of FILE through all five columns and prints a report; `--out FILE`
writes the same report to a file too (`results/` is git-ignored). Progress lines
go to stderr, the report to stdout.

**The file.** One turn per line, in one of two forms:

    my stepdad yells a lot
    family<TAB>nokey<TAB>my stepdad yells a lot

The second is ROUTER's test line: `labels<TAB>tag<TAB>text`. Several labels are
`a|b`, any of them counts as correct (the rules of ROUTER's test sets: at most 4,
all known, all different, `crisis` never one of several). The label and the tag are
optional: leave the field empty or write `-`. A tag is any short word (ROUTER's
plain, nokey, trap, adversarial, or your own); the summary scores each tag apart.
A fourth field after the text is allowed (`labels<TAB>tag<TAB>text<TAB>note`, the
evidence `frankenstein chat --test` writes in `crisis_flags.txt`): it is ignored for scoring
and kept by `frankenstein label`. The text is kept exactly (the store is keyed by it), so ROUTER's `test.txt` lines
find their vectors. `#` lines and blank lines are skipped. A line with two fields
is an error `FILE:LINE: message`.

**The phases, strictly serial.**

1. ELIZA 1966: a fresh plain engine per turn, its reply and its mapped intent.
2. For each of minilm, e5, distilbert in turn: open the store, **load the model
   only when a turn's vector is missing**, embed what is missing (it is appended to
   the store, so a repeated turn loads nothing later), run the head on every
   turn, free the model. Time and peak RAM are measured per model.
3. The cascade's verdict per turn, from the three answers (as `cascadeeval`
   simulates it): which models it used, why it stopped, its reading, and
   `undecided` when the cascade could not decide.
4. Replies, after every routing model is freed: one conversation (ReplyContext) per
   model column and one for the cascade, so each column's reassembly cycling is
   independent. Each answers its top reading with `router_reply`, except the cascade
   when it stopped on one model (confident or agree): its reply is then that model
   column's own reply, same text and step and reply number (see "Where the answer came
   from"). Step 3 (the
   stand-in tag) is on unless `--no-standin`; it may load DistilBERT for word
   vectors (the only model in memory then), only for a word vector that is not in
   `cache/standin_words_distilbert.store` yet.

**The report.** The DOCTOR script's NOTICE first, as `[system] ...`. Then one
block per turn: the text, the labels and tag if any, and a row per column:

    #12  labels: family  tag: nokey
    > my stepdad yells a lot
      eliza      none                   -  miss  [1966] no keyword (the NONE rules or a memory)
                 reply: PLEASE GO ON
      minilm     family             91.2%  OK    [standin] stand-in STEPDAD for /FAMILY (cos ...)
                 reply: TELL ME MORE ABOUT YOUR FAMILY

with the intent, the probability, OK or miss when the turn is labeled, the step and
its detail, and the reply. The cascade row adds which models it used and why it
stopped. **A column that flags a crisis shows `crisis` and the one fixed crisis
reply, nothing else**; the columns that do not flag it show their own reading.

Then a **summary**: time and peak RAM per model (and for the reply phase), and,
when turns carry labels, the accuracy of each column overall and per tag (any label
counts), the models' top-pick-only accuracy (no crisis rules; this is the number
`router eval` prints), and the most frequent wrong pairs per column (first label ->
answered).

**--conversations and the flow block.** Without the option the whole file is one
spoken conversation (the replies' rotation and the flow rules run from the first turn
to the last). With `--conversations` a conversation is a run of turns with equal tags
(a turn with no tag counts as the tag `""`): whenever a turn's tag differs from the
previous turn's, the spoken conversation restarts (ELIZA, the reply rotations and the
flow memory start again), so a file of several invented conversations can be told apart
by giving each its own tag. Only then, after the summary, the report prints a `flow`
block, counted on the spoken (cascade) replies:

- `turns`, `conversations`: how many of each.
- `repeated replies`: turns whose reply text equals an earlier reply of the same
  conversation (crisis replies excluded).
- `goodbyes not on the last turn of their conversation`: turns the cascade read as
  goodbye that are not the last turn of their conversation. The second number,
  `(N against the label)`, counts those whose label does not include goodbye (false
  goodbyes). Turns without a label do not count in it.
- `generic replies`: ELIZA's NONE rules or a memory, no keyword.
- `rules fired`: how often each conversation-flow rule changed a reply:
  repeat avoided, repeat kept (every retry still repeated), welcome back, second hello.

Without `--conversations` nothing of this is printed.

**How to read the numbers.**

- Accuracy counts a column that flags a crisis as answering `crisis` (the safety
  rules of ROUTER's README), so a model's column can differ from `router eval`, which
  scores the top pick alone. Both are shown.
- Time is the process's `clock()` time: the program is single-threaded, so it
  equals wall time without any wait for the lock. A model that did not load shows
  "not loaded"; its phase time is then the store and the head only.
- Peak RAM is the resident-memory peak (`VmHWM` in `/proc/self/status`) of the
  phase: the kernel resets it when the phase begins (writing `5` to
  `/proc/self/clear_refs`); if that is not allowed, the line says the peak may
  include earlier phases. It counts the whole process, so it is the model plus the
  program's own data, the right number for "does it fit".

## Measuring when to ask: `probe asktune` and `probe askeval`

Neither loads a model. `probe asktune [--epochs N]` sweeps four rules on the
training set (5-fold cross-validation) and checks marked settings on the test set:
`undecided`, `top < T`, `gap < G` and `ratio < R`, each with its ask rate, accuracy
of the answered turns, pair hits (a right label among the two offered) and needless
asks (the top reading was already right). `probe askeval --rule undecided|top|gap|ratio
[--value X]` scores one rule on the test set. It decides nothing; the decision (ratio
1.2) is in ROADMAP.md section 8. Measured on 2026-12-19 for the ratio
rule at R = 1.23, the nearest row: about 2% of turns asked on train CV (30 of 1454), about
1% on the test set (4 of 443), and a right label among the two offered in 17 of the 30
(3 of the 4 on test); run `./probe asktune` for
the whole table.

## Crisis in the cascade: a weak lone flag needs backing, a middling one must not be contradicted

(User decisions 2026-12-16.) In the cascade (`frankenstein chat`, `router cascade`, the cascade
column of `probe batch`, `router cascadeeval`):

- the **term net** is crisis at once, always;
- a model's own flag (top pick or floor) counts on its own only when that model's
  p(crisis) is at least the **alone bar, 0.30** (`CASCADE_DEFAULT_CRISIS_ALONE_BAR` in
  `../shared/gate_cascade.h`, tracked in git);
- a weaker flag **needs backing**: a later model's crisis flag of any strength. It does
  not stop the cascade: the next model runs, however confident; at the last model with no
  backing the turn is not crisis;
- **a flag that is not counted is not a reading**: when a stage's crisis flag does not
  count (below the alone bar, or dropped), the confident and agree tests look at that
  stage's readings without crisis (its top non-crisis choice). Before, a raw crisis top of
  75% could make the stage "confident" while the answer was family at 20%. An earlier
  stage whose top is crisis (a flag still open) agrees with nothing, so the next model is
  asked before the flag is dismissed. Only a stage whose own flag was not counted sets its
  crisis aside; a crisis runner-up that no model flagged still narrows the margin, so the
  cascade goes on to the next model as before. On the test set this changed no
  number. On live turns one rare case
  does change: when the last model's top pick is an unbacked crisis flag and its best
  non-crisis reading matches an earlier model's top, the turn is now AGREE (that pair)
  instead of undecided; the crisis verdict and the models run never change.
- **the disagreement refinement**: a flag at or above the **sure bar, 0.80**
  (`CASCADE_DEFAULT_CRISIS_SURE_BAR`) counts at once. A flag from the alone bar up to the
  sure bar is **provisional**: the next model is asked, and the flag **stands** (a crisis)
  unless EVERY later model consulted **contradicts** it, that is has no flag of its own and
  p(crisis) below the **contradict bar, 0.05** (`CASCADE_DEFAULT_CRISIS_CONTRADICT_BAR`).
  A later flag backs it; a later model that neither flags nor contradicts lets it stand
  (even after an earlier model contradicted); a provisional flag at the last model stands.
  Why: a model flagged a complaint about a reply at p 0.668 while the other two said 0.000:
  the safety reply was a false alarm. A flag the other models see no trace of is dropped,
  but a high flag never is, and a missed crisis stays far worse than a false alarm.

Why the alone bar: `probe crisistune` (row "bar 0.30") on the test set keeps 16/16 crisis turns and cuts
the cascade's false alarms from 28 (the old rule: any flag counts at once) to 18 of 427 (the
train cross-validation: 93 to 65 of 1302, recall 95 to 94 of 102), at 1.318 models per
turn instead of 1.278 (numbers of 2026-12-16; `probe crisistune` prints today's). The code is `../shared/gate_backing.[ch]`, the same one `crisistune` measures
(`backing_policy_from_cascade_config`), called by `../shared/gate_cascade.c`.

Why the sure and contradict bars (row "sure 0.80 contradict 0.05", old data): the test set
keeps 16/16 crisis turns and the cascade's false alarms go from 18 to 16 of 427; the train
cross-validation keeps 94 of 102 and false alarms go from 65 to 45 of 1302 (1.318 to 1.359
models per turn on test). After the 2026-12-16 data additions and retraining the same row gives test 16/16 with 16 of 427 false alarms
(row "bar 0.30": 17), train cross-validation 94 of 102 with 59 of 1368 (row "bar 0.30": 95 and 75). A sure bar of 0.95 loses one crisis in the train
cross-validation (93 of 102), so it was not taken. Of the turns flagged
in test chats, the two flagged by one model alone and contradicted by the others are no
longer flagged.

The bar can be set in `heads/cascade.SCRIPT.txt` with an optional line `crisis_alone_bar
0.30`, `crisis_sure_bar 0.80` and `crisis_contradict_bar 0.05`; when a line is absent the
tracked default applies (`cascadetune` does not write them). An alone bar of 0 is the old
rule; a sure bar of 0 turns the disagreement refinement off. **Single-model use keeps the floor 0.15 unchanged**: each
model's own column in `probe batch` and `frankenstein chat`, `router reply --model X`,
`router route`.

Traces say how a crisis was decided. `router cascade` and the batch report print, for a
provisional flag, `minilm crisis flag 0.668 is between the alone bar 0.30 and the sure
bar 0.80: asking e5 to confirm`, then on the next model `e5 contradicts minilm's crisis
flag 0.668 (p 0.000): dropped` (or `... does not contradict ...: it stands`), and a final
line `not crisis: minilm flag 0.668 (below the sure bar 0.80) dropped, contradicted by e5
(p below 0.05)` or `crisis: ... stands, e5 did not contradict it`. For a
weak flag, `e5 crisis flag 0.270 below the alone bar 0.30: needs backing, asking
distilbert`, and a final line: `crisis alone: ...`, `crisis by the term net (...)`,
`crisis backed: e5 flag ... backed by distilbert flag ...` or `not crisis: e5 flag 0.270
below the alone bar 0.30 was not backed`. The quiet chat line ends with a short bracket
(`[crisis alone: distilbert 0.770]`, `[not crisis: e5 flag 0.270 not backed]`,
`[not crisis: minilm flag 0.668 contradicted and dropped]`). The evidence in
`crisis_flags.txt` says `cascade not crisis (minilm top pick 0.668 dropped, contradicted
by every later model; confident at e5)` for a dropped flag and `cascade crisis (minilm
top pick, not contradicted by e5)` for one that stands. Which turns are logged does not
change: the single-model columns keep their own floor, so a turn the cascade
dropped is still saved for review. Logging for
review is unchanged: any column that flags a crisis goes to `crisis_flags.txt`.

**A lone DistilBERT flag is ignored (2026-12-21).** When DistilBERT's column flags
a crisis (top pick or floor) and no other model that ran flags one, and no term
hit, the cascade and the backing forms of `probe crisistune` treat the turn as if
DistilBERT had no flag (its probabilities still route). With MiniLM or e5
flagging too, nothing changes; a term hit always counts. The DistilBERT column
still shows its crisis reading with the note `(lone distilbert flag, ignored: no
other model flagged)`, and the cascade path says `lone distilbert flag ignored, decided without it`. The ignored crisis reading is not confidence either: such a turn is undecided (highest averaged reading, or the A-or-B ask under 1.2x) unless DistilBERT is sure of a non-crisis reading.
With `--cascade-only` the models that ran are the ones the cascade asked. The rule
is `CRISIS_LONE_FLAG_IGNORED_MODEL` in `../shared/router_crisis.h`. On the test set
the cascade's numbers do not change (16/16, 16/427); the "any column flags" display
set falls from 40 to 35 false alarms. The per-column accuracy of `probe batch`
keeps each column's own verdict.

## probe crisistune: does a lone crisis flag need backing?

    ./probe crisistune [--epochs N]

No model is loaded; it measures only (no default is changed, nothing is written).
The old rule was that any one model's flag (top pick or floor) is a crisis at once (row
"old rule"); the cascade now uses the row marked `<- cascade now` (sure 0.80, contradict
0.05, on top of the alone bar 0.30, see above); the row "bar 0.30" is the cascade before
the disagreement refinement.
The policy family: a term-net hit is always crisis; a model's own flag counts **alone** when its
p(crisis) is at or above a **bar**, otherwise it needs **backing**, another model whose
verdict is also crisis (floor or top pick). In the cascade an unbacked flag does not
stop it (the next model runs, however confident); at the last model without backing
the turn is not crisis. The sweep: bar 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70,
0.80, 0.90, never alone, plus the same with only floor hits needing backing
("floor-only"), against the old rule (bar 0). Both the cascade and the all-three-models form
are scored on train (5-fold cross-validation, heads trained on the other folds) and on
the test set: crisis recall, false alarms (count and rate of the non-crisis turns) and
the models used per turn. A second table gives each model alone (term net on, top pick
counting) with the floors 0.15 to 0.70, and a third shows whether six lines of the
test set that a model wrongly flags stay flagged under each setting. The "sure S contradict C" rows (S 0.80, 0.90, 0.95,
C 0.01, 0.02, 0.05, all with the alone bar 0.30) are the disagreement refinement above. The logic is in `../shared/gate_backing.[ch]`.

## Memory

This machine has 4 GB of RAM (about 1.8 GB free). Only one heavy model is in memory
at a time, always, and the memory gate checks free RAM before every load. Commands
that may load a model run under the shared lock: `flock ../.model.lock ./probe ...`.
The routing models are freed before the reply phase, so step 3 may load DistilBERT
alone.

## From C: the engine

`../shared/turn_engine.h` is the per-turn engine, written to be used by more than the batch
command: `probe_analyse_turns(probe, conversations, use_standin, texts, count,
results, stats, ...)` runs the four phases for any number of turns. A batch passes
them all; `frankenstein chat` passes one typed turn at a time (the three models loaded one
after another, the vector cached) and keeps the conversations open for the session
(`probe_conversations_enable_persistent_eliza` gives the ELIZA column its own
long-lived engine too); and so does the DOCTOR training mode (`frankenstein train`). The phases
(`probe_phase_eliza`, `probe_phase_model`, `probe_phase_cascade`,
`probe_phase_replies`) are public and can be called singly. The word-vector cache of
step 3 is re-read at the start of each conversation's replies, so a vector another
conversation made is found.

## Files

- `src/probe_summary.[ch]` the counting: accuracy per column and tag, confusions
- `src/probe_report.[ch]` the summary and flow block of a run
- `src/probe_ask.[ch]` the measures of the ask rules (`asktune`, `askeval`)
- `../shared/turn_engine.[ch]` the engine: open, the four phases, time and RAM
- `../shared/turn_display.[ch]` the text of one turn
- `../shared/turn_file.[ch]` the batch file: lines, labels, tags, errors
- `../shared/turn_ask.[ch]` the ask rules
- `../shared/turn_flow.[ch]` the conversation-flow rules (the repeat window, the reply texts)
- `../shared/gate_backing.[ch]` the "needs backing" policies and their counting (`probe crisistune`)
- `src/main.c` the command line
- `../shared/` the encoder, `network`, the ELIZA engine, the `router_*` files and the cascade
  (`gate_cascade`, `gate_cascade_sim`)
- `BRIDGE.md` the design of the path from an intent to a reply
- `tests/test_probe.c` PROBE's tests:
  the batch file, the summary maths, a whole batch run on the fake models of
  `../shared/tests/turn_fixture.[ch]`, the turn engine, the flow rules and the crisis backing
- `results/`: made here, git-ignored
