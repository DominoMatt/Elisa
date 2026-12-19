> **Not a plan. Provisional ideas only.** This draft was written by an AI
> worker on 2026-12-16 and has not been reviewed or agreed with the project
> owner. None of its decisions (D1-D10), task lists or file names are
> settled. Some of it is already out of date: since it was written, the
> cascade became 88.5% (agree fix), PROBE's chat was fixed by three audits,
> and the "one ELIZA" (single conversation) question is open. ROADMAP.md
> section 10 remains the reference for FRANKENSTEIN. Since 2026-12-19 the folder
> exists, with PROBE's chat moved into it as it was; the copying described in
> section 2 is out of date, because the layers now share code in `shared/`.

# FRANKENSTEIN (layer 10): build plan, draft for review

Draft 2026-12-16, from ROADMAP.md (sections 7-10, Ideas, Assumptions, Order of
work), README.md, ROUTER/README.md, PROBE/README.md and the source lists of
ROUTER/src and PROBE/src. Nothing in the project was changed.

## 1. What FRANKENSTEIN must do (ROADMAP section 10)

A chat app for a learner at a terminal: one conversation with ELIZA, matched by
meaning, with switches that show every decision.

- **The loop.** ELIZA's keyword, decomposition and reassembly, with the intent
  chosen by meaning. The router (the cascade) or, later, the learned gate picks
  the intent; `router_reply` writes the reply with its four steps (ELIZA as is,
  forced keyword, stand-in tag, guard script, intent reply), the step named.
- **NOTICE first.** The script's `(NOTICE ...)` prints as a `[system]` line
  before anything else; a DOCTOR session never starts without it. When
  recording is on, the notice says so.
- **Switches to show the workings:** the 1966 trace (what plain ELIZA would
  have done), the WordPiece tokens, the route scores (top readings with
  probabilities, crisis verdict and layer), and which expert answered (today:
  the cascade path, which models ran and why it stopped; later: GATE's pick).
- **Memory budget.** One encoder resident at a time, the memory gate before
  every load, the shared `../.model.lock`.
- **Cascade.** MiniLM first, e5 and DistilBERT only when needed; the crisis
  rules as PROBE has them now (term net at once; alone bar 0.30; sure bar
  0.80; contradict bar 0.05).
- **Ask A or B (or up to about three)** when the top reading is less than 1.2
  times the second; never for crisis, a set holding crisis, or gibberish. The
  pick answers the ORIGINAL turn; free words ("my mother") matched to the
  options by meaning; anything else is a new turn.
- **Walk the readings** (`:next` / `:prev`, and possibly "that's not what I
  meant" matched by meaning) after a confident answer that missed.
- **Recording / training off unless turned on.** Local, plain text; 30% of
  non-crisis turns held out by FNV-1a hash of the lowercased text (bucket < 30),
  the same rule as `probe train`; labels only when wrong (`:wrong`).
- **Crisis.** Always and only the one fixed reply from `data/guard/replies.txt`;
  never offered as a choice or a reading; flagged turns go only to
  `crisis_flags.txt` (see the out-of-date note in section 6).
- Guard intents answer first in character; meta_identity explains honestly
  what the program is.

## 2. What it copies, and what is new

Stand-alone rule: own copies in `FRANKENSTEIN/src`, `data/`, `scripts/`, own
Makefile (`make`, `make test`, `make check`, `make clean`) and README; no path
into another layer. Shared: `../models/` (weights) and `../.model.lock` only.

**Copy from PROBE, not ROUTER.** PROBE's copies are now the newest:
`router_cascade.c` differs from ROUTER's (it calls `probe_backing.[ch]`, the
crisis backing / disagreement rules), and `PROBE/data/doctor/train.txt` has
1167 lines against ROUTER's 1091 (the 66 lines added 2026-12-16). ROUTER's heads
are therefore stale too.

| From PROBE (originally from) | Files |
|---|---|
| ENCODER | `wordpiece`, `encoder`, `model_config`, `model_profile`, `model_session`, `safetensors`, `tensor_ops`, `json`, `memory_gate`, `utf8`, `unicode_data`, `unicode_tables`, `models.txt` |
| BACKPROP | `network`, `rng`, `file_util` |
| ELIZA (with ROUTER's hooks) | `eliza.[ch]`, `eliza_internal.h`, `eliza_script.c`, `sexpr`, `text_util`, `scripts/doctor.txt` |
| ROUTER | `router_api`, `router_data`, `router_cache`, `router_head`, `router_baseline`, `router_crisis`, `router_reply`, `router_standin`, `router_cascade` (PROBE's version), `router_tune`, `router_eval`, `router_cascade_sim` (only if `heads`/`eval` commands are kept, see D6) |
| PROBE | `probe_backing.[ch]` (needed by `router_cascade.c`), `probe_clarify.[ch]` + `data/clarify.txt`, `scripts/guard.txt`, `data/guard`, `data/doctor`, `data/standin_distilbert.txt`; the hash / file-path / save helpers and `ChatTee` from `probe_chat.[ch]` (lifted into a smaller own file, not the whole 1361-line chat) |
| Tests | `tests/test_router.c` (ROUTER's, as PROBE copied it) and the relevant parts of `tests/test_probe.c` |

Keep copied files byte-identical where possible (as PROBE did), so a later
`cmp` shows what drifted. `probe_backing` keeps its name for that reason, even
though "probe" in a FRANKENSTEIN file name reads oddly (D7).

**Genuinely new:**

- **A single-conversation turn engine.** One `ReplyContext`, one reply
  rotation, one ELIZA engine for the session. PROBE keeps a conversation per
  column, so its `ELIZA:` line (the cascade's) can sit at a different point of
  a rotation than the column it names ("reply 1 of 4" while MiniLM's column
  showed reply 2 of 4); that confused the user (the pasted `i'm not sure`
  example). In FRANKENSTEIN the reply shown is the reply given; the 1966 trace
  switch runs plain ELIZA on a saved/restored engine state (`eliza_state_save /
  restore`) so showing it does not advance the conversation.
- **A model-residency manager** (see D1): which encoder stays loaded between
  turns, freeing before the next loads.
- **The app loop and switches:** prompt, commands, show/hide switches at the
  prompt and on the command line, the quiet default view.
- **An expert-chooser seam:** the turn engine asks "which reading answers?"
  through one function; the cascade is the first implementation, GATE drops in
  later without touching the loop.
- **Recording mode** adapted from `probe train` to the single-conversation app.

## 3. Open decisions for the user (recommended default in bold)

- **D1. Models between turns.** PROBE loads and frees every model every turn
  (MiniLM about 0.3 s to load, e5 about 0.4 s, DistilBERT about 0.8 s, judging
  from PROBE's `loaded` vs `cached` times). Options: (a) load and free per turn
  as PROBE does; **(b) keep MiniLM resident (89 MB) between turns; when the
  cascade needs e5 or DistilBERT, free MiniLM first, load the next, free it
  after the turn, reload MiniLM lazily at the next turn**; (c) keep whichever
  model was used last. (b) fits "one encoder resident" and the ~1.8 GB free,
  and about 69% of turns stop at MiniLM alone.
- **D2. GATE before FRANKENSTEIN?** The Order of work puts GATE first. GATE has
  no logs to train on until `probe train` has been used for a while.
  **Recommend: ship FRANKENSTEIN on the cascade first, with the expert-chooser
  seam, and add GATE as a drop-in later.** This changes the Order of work, so
  it needs the user's yes.
- **D3. Default view.** **Default: the quiet view (the `ELIZA:` line plus a
  one-line trace naming the intent, probability, step and models used).**
  Switches off by default: `1966`, `tokens`, `scores`, `expert`. Each can be
  turned on from the command line or at the prompt. Alternatively a single
  `--show-all` / `:show all` for a teaching demo.
- **D4. How recording is turned on.** **`--record` on the command line only,
  never by a command mid-session**, so the notice at the start can say it is
  on. One mode, which is `probe train`'s capture (labels only when wrong,
  `:wrong`, 30% held out); no separate `--test`. Logs under
  `FRANKENSTEIN/logs/NAME/` (git-ignored), not PROBE's.
- **D5. Names.** Binary **`./frank`** (or `./frankenstein`); commands at the
  prompt **`:quit :reset :next :prev :wrong :help`** (as PROBE) plus
  **`:show NAME` / `:hide NAME`** for switches; flags **`--script NAME`,
  `--record`, `--no-standin`, `--show 1966,tokens,scores,expert`**.
- **D6. Does the app train its own heads?** **No training commands in the app:
  copy PROBE's heads and cascade thresholds into `heads/` (git-ignored) with a
  one-time seeding step, like PROBE's `cp` of the stores, plus a small
  `frank eval` that runs the test set through the app's own turn engine on
  cached vectors.** Training stays in PROBE/GATE. If the stand-alone rule must
  hold strictly (rebuild heads from this folder alone), a `frank heads`
  command is added and `router_tune`, `router_cascade_sim` are needed.
- **D7.** Keep copied names (`probe_backing`, `probe_clarify`) unchanged, **yes**.
- **D8. "That's not what I meant" by meaning.** Needs an embedding of the
  command phrase each turn or a small extra intent. **Default: commands only in
  the first build; meaning-matched repair later.**
- **D9. Lock.** PROBE holds `../.model.lock` for the whole session. With a
  resident model that is unavoidable; **default: the same, documented.**
- **D10. Copy timing.** The "I'm back" TODO (ROADMAP section 8: undo the 16
  `returning` lines filed under greeting, re-check "see you tomoorow") is to
  be done at the next tune. **Copy data and heads after that tune**, or the app
  ships the labelling the user wants reversed.

## 4. Worker tasks (in order)

1. **Scaffold and copies.** Make `FRANKENSTEIN/` with the copies of section 2,
   Makefile, `.gitignore` (cache, heads, logs, results), a stub `main.c`.
   Done: `make`, `make test` (ROUTER's copied tests pass), `make check` clean;
   `grep -rn '\.\./ROUTER\|\.\./PROBE\|\.\./ENCODER'` finds nothing; `cmp`
   against PROBE shows the copied files unchanged.
2. **Turn engine + residency manager** (`frank_turn.[ch]`, `frank_models.[ch]`).
   One conversation; cascade run with the residency policy of D1 and the
   memory gate; readings, crisis verdict, reply via `router_reply`; the 1966
   trace on saved/restored state; the expert-chooser seam. Done: tests on fake
   stores and heads (as PROBE's) show one rotation (a repeated intent cycles
   1, 2, 3 of N), crisis always the fixed reply and never in readings, no two
   models ever open at once (counted by the fake provider), the 1966 trace not
   advancing the engine.
3. **Recording module** (can run **in parallel with task 2**; it only writes
   files). `frank_record.[ch]` lifted from `probe_chat.[ch]`: FNV-1a 30% hash,
   train/test/crisis file paths, line format `label<TAB>user<TAB>text<TAB>note`,
   the `#` and backslash escape, pending last turn, transcript tee. Done:
   tests give the same buckets as PROBE for the same texts, and the same lines.
4. **App loop and switches** (after 2 and 3). NOTICE first (plus the recording
   line when on), prompt only on a terminal, commands of D5, the switches of
   D3, ask A/B/C via `probe_clarify`, the walk, `:wrong`. Done: piped-session
   tests (as PROBE's chat tests) for: notice first, quiet and full views, an
   ask then a pick answering the original turn, the walk at both ends, a
   crisis turn (fixed reply, no ask, no walk, logged only to crisis_flags),
   recording off writes nothing.
5. **Real-model checks and `frank eval`** (after 4). `frank eval` runs the 443
   test turns through the same turn engine on cached vectors. Done: crisis
   16/16 on test; accuracy within a point of `probe cascadeeval`; the
   measurements of section 5 recorded.
6. **README and roadmap** (after 5; a writer task). FRANKENSTEIN/README.md in
   PROBE's style; a row in the top README; ROADMAP section 10 status and the
   out-of-date items of section 6 put to the user, not fixed silently.

Later, not in this build: GATE as a second expert chooser; the second
(game-character) script; meaning-matched repair (D8).

## 5. Risks and what to measure

- **Latency per turn**, with D1's policy against load/free per turn: MiniLM
  stop, e5 stop, DistilBERT stop, and the stand-in step loading DistilBERT
  mid-turn. Measure on real typed turns (ROADMAP assumption 5), not only bench
  sentences. Risk: a three-model turn plus a stand-in load is several seconds.
- **Memory peak** per turn type (`VmHWM`, as PROBE measures), and that the
  resident MiniLM is truly freed before e5 loads. Never more than one encoder
  in memory; the stand-in DistilBERT load must also free MiniLM first.
- **Crisis recall stays 16/16 on test**, through the app's own path (task 5),
  and the false alarms stay at PROBE's 16/427. Any change to copied crisis
  code fails the task.
- **Copy drift.** PROBE is still changing (uncommitted work in `probe_chat`,
  `main.c`, tests). Take the copies after PROBE is committed, and record the
  commit copied from in the README.
- **The rotation.** A single conversation means a walk (`:next`) or an ask
  advances the same rotation (PROBE accepts this). Check it does not make the
  replies feel repetitive; if it does, try the readings on a saved state and
  commit only the one shown.
- **Recording consent.** Recording must be impossible to turn on silently
  (D4); tests check nothing is written when it is off.

## 6. Things in the ROADMAP that look out of date (flagged, not fixed)

1. **Crisis logging.** Section 10 says "crisis turns are not recorded" (A or B)
   and "crisis turns are never logged" (Training mode). Section 8 replaced that
   on 2026-12-16: crisis-flagged turns are logged to their own
   `crisis_flags.txt` in test/training modes. Section 10 should say the same.
2. **Training mode picking.** Section 10 says the person "may pick the best
   fit"; section 9 (GATE) says "the user picks the best reply (a single
   keypress)". The user chose "only when wrong" (`:wrong`), as `probe train`
   is built. Both sections need updating.
3. **When to ask.** Section 10 says ask "when the cascade ends undecided";
   the decision since is the ratio rule (top < 1.2 times the second), section 8.
4. **Cascade numbers.** Section 10 quotes 84.9% at 1.28 models per turn;
   with the crisis backing and disagreement rules it is 1.318-1.359 models per
   turn, and the cascade is 88.0% after the 2026-12-16 data additions (section
   8). Section 7's status line also still says 84.9%.
5. **Section 7 status** says "Next: the stand-in reply step ... then PROBE";
   both are done.
6. **Order of work** says PROBE is "in progress: probe train being built";
   PROBE's README describes `probe train` as built (uncommitted). And GATE
   before FRANKENSTEIN is in question (D2).
7. **ROUTER is behind PROBE** (data, heads, cascade code), and ROUTER's README
   still describes the fallback to ELIZA in its "History" paragraph, which the
   ROADMAP says was measured and dropped. Worth a note so no one copies from
   ROUTER by mistake.
8. **Pending:** the "I'm back" reversal (section 8 TODO), see D10.

Unsure, for the orchestrator to check: the per-model load times in D1 are read
off PROBE's sample time lines (loaded vs cached), not measured separately;
whether `SentenceResult`'s `token_ids` is enough for the tokens switch (pieces
as text need the tokenizer's vocabulary, which `ModelSession` holds).
