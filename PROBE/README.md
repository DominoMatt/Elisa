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

This layer is **stand-alone**. The encoder, the backpropagation network, the
ELIZA engine and ROUTER's code (routing, crisis safety, replies, the stand-in
step, the cascade) are **copied** into `src/`, with their data (`data/guard`,
`data/doctor`, `data/standin_distilbert.txt`, `scripts/doctor.txt`,
`scripts/guard.txt`, `models.txt`). No path leads into `../ROUTER` or `../ENCODER`.
Only the fetched model weights (`../models/`) and the shared lock
(`../.model.lock`) live outside, the same way ROUTER uses them. PROBE's own files
are `src/probe_*.[ch]` and `src/main.c` (ROUTER's command line without
`import-cache`, with `heads` and `batch`); the copied ROUTER sources are
unchanged.

## Build and run

    make            # builds ./probe
    make test       # model-free tests: ROUTER's copied tests and PROBE's own, a few seconds
    make check      # the same under AddressSanitizer and UBSan
    make clean

## First time: heads and cache

PROBE keeps its own embedding stores (`cache/`) and heads (`heads/`), both
git-ignored. Embedding every phrasing of the data takes about 16 minutes with all
three models, so there is a **one-time seeding step**: the stores are plain text
keyed by the exact text, so a copy of another folder's stores is just a data copy.
If ROUTER's stores exist:

    mkdir -p cache
    cp ../ROUTER/cache/*.store cache/      # the three model stores and the stand-in word-vector store

(or run `flock ../.model.lock ./probe embed --model all` to make them from
scratch). Then, with no model loaded:

    ./probe heads --model all              # train the three heads (about 50 s)
    ./probe tune --model all               # 5-fold CV on the training set: the crisis floor and the epochs
    ./probe cascadetune                    # the cascade's thresholds
    ./probe eval                           # accuracy on the test set, against ELIZA 1966

`probe train` is **not** the head training: that name is reserved for the DOCTOR
training mode (see ROADMAP.md). Head training is `probe heads`.

All of ROUTER's other commands are kept with the same meaning: `embed`, `tune`,
`eval`, `route`, `reply`, `replyeval`, `cascade`, `cascadetune`, `cascadeeval`
(see ROUTER's README for them: data formats, crisis safety, replies, the cascade).
The options are the same too: `--script NAME`, `--data DIR`, `--cache DIR`,
`--heads DIR`, `--models PATH`, `--min-free-mb N`, `--no-standin`, `--help`.
Under the one-model rule run every command that may load a model, `batch`
included, as `flock ../.model.lock ./probe ...`.

## probe batch

    flock ../.model.lock ./probe batch FILE [--script NAME] [--no-standin] [--out FILE]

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
The text is kept exactly (the store is keyed by it), so ROUTER's `test.txt` lines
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
   independent. Each answers its top reading with `router_reply`. Step 3 (the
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
`probe eval` prints), and the most frequent wrong pairs per column (first label ->
answered).

**How to read the numbers.**

- Accuracy counts a column that flags a crisis as answering `crisis` (the safety
  rules of ROUTER's README), so a model's column can differ from `probe eval`, which
  scores the top pick alone. Both are shown.
- Time is the process's `clock()` time: the program is single-threaded, so it
  equals wall time without any wait for the lock. A model that did not load shows
  "not loaded"; its phase time is then the store and the head only.
- Peak RAM is the resident-memory peak (`VmHWM` in `/proc/self/status`) of the
  phase: the kernel resets it when the phase begins (writing `5` to
  `/proc/self/clear_refs`); if that is not allowed, the line says the peak may
  include earlier phases. It counts the whole process, so it is the model plus the
  program's own data, the right number for "does it fit".

## Memory

This machine has 4 GB of RAM (about 1.8 GB free). Only one heavy model is in memory
at a time, always, and the memory gate checks free RAM before every load. Commands
that may load a model run under the shared lock: `flock ../.model.lock ./probe ...`.
The routing models are freed before the reply phase, so step 3 may load DistilBERT
alone.

## From C: the engine

`src/probe_core.h` is the per-turn engine, written to be used by more than the batch
command: `probe_analyse_turns(probe, conversations, use_standin, texts, count,
results, stats, ...)` runs the four phases for any number of turns. A batch passes
them all; the interactive probe will pass one typed turn at a time (the three models
loaded one after another, the vector cached) and keep the conversations open for the
session; the DOCTOR training mode (`probe train`) will do the same. The phases
(`probe_phase_eliza`, `probe_phase_model`, `probe_phase_cascade`,
`probe_phase_replies`) are public and can be called singly. The word-vector cache of
step 3 is re-read at the start of each conversation's replies, so a vector another
conversation made is found.

## Files

- `src/probe_batch.[ch]` the batch file: lines, labels, tags, errors
- `src/probe_summary.[ch]` the counting: accuracy per column and tag, confusions
- `src/probe_core.[ch]` the engine: open, the four phases, time and RAM
- `src/probe_report.[ch]` the text of a run
- `src/main.c` the command line (ROUTER's, plus `heads` and `batch`)
- `src/router_*`, the encoder, `network`, ELIZA files: copied from ROUTER
- `data/guard/`, `data/doctor/`, `data/standin_distilbert.txt`, `scripts/`,
  `models.txt`: copied from ROUTER; `data/clarify.txt`, `scripts/guard.txt` and
  `BRIDGE.md` are PROBE's own
- `tests/test_router.c` ROUTER's tests, copied; `tests/test_probe.c` PROBE's:
  the batch file, the summary maths, and a whole batch run on fake stores and heads
- `cache/`, `heads/`, `results/`, `logs/`: made here, git-ignored
