# FRANKENSTEIN

The chat: layer 10 of Elisa, in plain ANSI C (C89), standard library plus `-lm`.
ELIZA's 1966 structure (keyword, decomposition, reassembly), matched by meaning
with three small encoders. It was PROBE's chat until 2026-12-19; nothing in how it
answers changed with the move. What it is meant to become is in `../ROADMAP.md`,
section 10.

One conversation with ELIZA. Each turn is read by ELIZA 1966, MiniLM, e5 and
DistilBERT, one model in memory at a time, and the cascade chooses the reading that
answers. The turn engine, the cascade, the replies, the data and the trained heads
are in `../shared/`, which ROUTER, PROBE and GATE use too. `src/` has the chat itself.

## Build and run

    make            # builds ./frankenstein
    make test       # the chat's tests, on fake models; needs the files of models/fetch_models.sh
    make check      # the same under AddressSanitizer and UBSan
    make clean

    flock ../.model.lock ./frankenstein          # the chat
    flock ../.model.lock ./frankenstein train    # the DOCTOR training mode
    flock ../.model.lock ./frankenstein label logs/doctor/user_test.txt

The first time, follow steps B1 to B4 of the main README, which make the files in
`../shared/cache/` and `../shared/heads/`. `frankenstein train` is **not** the
training of the heads: that is `router train`.

Options: `--script NAME`, `--data DIR`, `--cache DIR`, `--heads DIR`, `--models PATH`,
`--min-free-mb N`, `--no-standin`, `--cascade-only`, `--quiet`, `--test`, `--scratch`,
`--help`.

In this README `data/`, `scripts/`, `cache/` and `heads/` mean the folders in
`../shared/`; `logs/` is this folder's own (git-ignored). Chats saved before
2026-12-19 are in `../PROBE/logs/`: see "Files from before 2026-12-18" in `../shared/README.md`.

## The chat

    flock ../.model.lock ./frankenstein chat [--script NAME] [--no-standin] [--test] [--quiet] [--cascade-only]
    flock ../.model.lock ./frankenstein                 # the same: no command means chat

Type a turn, press Enter, see the five columns (ELIZA 1966, MiniLM, e5,
DistilBERT, cascade) as in PROBE's `probe batch`: intent, probability, step and the full
reply, then one line with the time of each model and whether it had to load
(`loaded`) or found every vector in the store (`cached`). The script's NOTICE
prints first, as `[system] ...`. A column that flags a crisis shows only the one
fixed crisis reply.

- **One conversation with ELIZA for the whole session** (the spoken one), and the ELIZA
  1966 column keeps its own engine too (a batch gives it a fresh engine every turn;
  here it keeps its MEMORY and its reassembly cycling, as in a real chat). The model
  columns are previews of that one conversation (see "Where the answer came from").
  `:reset` starts both again.
- **One model in memory at a time, per turn**: MiniLM is loaded, used and freed,
  then e5, then DistilBERT; a model loads only when the store lacks the turn's
  vector, and the new vector is appended to `cache/*.store`, so a repeated turn
  loads nothing (step 3 may load DistilBERT alone, for a word vector not yet in the
  word cache). The session needs the lock for its whole length, so run it as
  `flock ../.model.lock ./frankenstein chat`; other model commands wait until you leave.
- **`--scratch`** (with `chat --test` or `train`) makes it a throwaway session: a demo, a
  checklist run, a test of the tool. Every file it writes (`user_train.txt`, `user_test.txt`,
  `crisis_flags.txt`, the session transcript) goes under `logs/scratch/SCRIPT/` instead of
  `logs/SCRIPT/`. Nothing reads that folder (not `frankenstein label`, not training), and the first
  screen says `SCRATCH SESSION`. Use it whenever the turns should not count.
- Commands at the prompt: `:quit` (or end of input), `:reset`, `:next`, `:prev`, `:help`, and with
  `--test` or in `frankenstein train` also `:wrong` and `:other` (see "`:wrong` and `:other`" below). Other
  lines starting with `:` are reported, never answered as turns.
- Input is read line by line, so it also works piped (`printf 'turn\n:quit\n' |
  flock ../.model.lock ./frankenstein chat`). The `> ` prompt and the help line appear only
  when standard input is a terminal (detected with `isatty` on POSIX systems; on any
  other system the prompt is simply left out).
- Progress lines are off in chat; each turn's time line replaces them.

### The answer, and --quiet

At the end of each block the cascade column's reply stands out on its own line,
`ELIZA: <reply>`, so a person can just read the conversation. `--quiet` keeps
only that: the NOTICE, a one-line trace (`  cascade: family 97.8% [eliza]`, plus
`(loaded minilm)` when a model had to load), the `ELIZA:` lines, the questions
below, the walk and the `[system]` messages. The default stays the full
five-column view. The quiet trace names the models the cascade used:
`  cascade: greeting 100.0% via minilm [intent_reply]`. A crisis the term net decided
shows as `  cascade: crisis (term net: 'kms') via minilm` with no percentage. The
`[step]` is the step of the reply actually shown, so a turn that is then asked about
(DO YOU MEAN) shows none: the preview reply the cascade made is discarded.

### A crisis term needs no model

The crisis term net is checked on the typed text before any model is run. If it
matches and the turn then cannot be analysed (the memory gate refuses a model, a model
fails to load, step 3 cannot be set up), the turn is still answered: the fixed crisis
reply is printed (straight from the guard file, no model or step-3 setup involved), the
turn counts (it takes the next number), and with capture on (`--test` or train) it goes
to `crisis_flags.txt` with the evidence `flags: term end my life; the models failed:
<the error>`. A turn with no term that fails to analyse is "not answered" and not logged,
as before. If the models do run, nothing changes.

### Where the answer came from

There is ONE conversation with ELIZA (user decision 2026-12-17, replacing the
conversation per column of 2026-12-16). Each model column shows a PREVIEW: the reply that
model's reading would give from where the conversation stands. A preview is made and
taken back, so it advances nothing (no reply rotation, no MEMORY, no LIMIT step). The
cascade column is the reply actually given, made last and kept, so the conversation
advances once per turn, by the reply shown. So the column of the model the cascade
stopped on always shows the same reply as the final `ELIZA:` line (same text, same step,
same "reply N of M"), and a column's "reply N of M" is the one that column's reading
would give next, not a count of its own.

- **The cascade stopped on one model** (confident, or two models agree; the model is the
  one the cascade reports, `stop_stage`): the cascade's reading is that model's, so the
  reply is the same as that model's column. If that model's own column flagged a crisis
  the cascade did not accept, the preview was the fixed crisis reply, but the cascade
  speaks the reply for its own intent.
  On an agree stop the cascade's ranked readings are the average of the TWO agreeing
  models only, so the agreed intent is first (a third model that disagreed, say e5 with
  dream at 65% against minilm and distilbert agreeing on family at 40%, no longer outvotes
  the pair; before 2026-12-16 the average ran over every stage, and the answer could
  contradict the "agree on" line).
- **The cascade ended undecided** (averaged readings): the same conversation answers,
  with the averaged reading.
- **A crisis** (changed 2026-12-18) is shown in one of two ways:
  - *Certain: the cascade calls it a crisis, and a crisis term matched or at least one model
    that ran gives p(crisis) of 0.50 or more.* The one fixed crisis text (from the guard file, never
    rotated) IS ELIZA's reply, marked `(crisis)`. There is no 1966 or casual line, because it
    could turn the person's own words back on them, and the conversation does not advance:

        ELIZA: (crisis) I'm a computer program, and I'm not able to help with this. ...

    A crisis term with every model failing is answered the same way.
  - *Flagged: any other turn a model's column flags.* Either the cascade does not call it a
    crisis, or it does but no model reaches 0.50 ("nevermind": highest 0.309). An ordinary reply
    stays, marked `(crisis)` (for a weak crisis, the reply of the next most likely reading), and
    the fixed text follows as a `[system]` message. This does not need `--test` or `train`:

        ELIZA: (crisis) WHAT WOULD IT MEAN TO YOU IF YOU GOT IT

        [system] (crisis) I'm a computer program, and I'm not able to help with this. ...

  The 0.50 is `CHAT_CRISIS_CERTAIN_BAR` in `src/frank_chat.h`. It changes only what is shown,
  not the cascade's verdict, the scores or the logging. Measured 2026-12-18 on the turns the
  cascade calls a crisis: on the training set (5-fold, 96 real and 61 false) it moves 17 false
  alarms and 3 real crises to the flagged form; on the test set (16 and 16), 4 and 0. At 0.60 a
  real crisis of the test set moves too.

  A turn no model flags gets neither. With `--cascade-only` a model that did not run cannot
  flag. The model columns that flag a crisis show only `reply: (crisis) I'm a computer
  program...` in their own row, so the fixed text is printed once.
The full view says where the answer came from:

- the cascade row carries its path, as in PROBE's `probe batch`: `used minilm; stopped:
  minilm is confident (100.0%)`, `used minilm+e5; stopped: e5 and minilm agree on
  goodbye`, `undecided after 3 models; averaged: ...`, or the crisis basis lines;
- a model column the cascade did not consult is marked `(not used by cascade)`
  under its row (its reading is shown, but it played no part in the answer);
- a model column that shows crisis while the cascade does not read a crisis gets a
  line under its row: `(flag not counted by the cascade: not backed)`, or `(flag not
  counted by the cascade: contradicted by e5)` for a provisional flag every later model
  contradicted;
- a crisis that the term net decided shows as `crisis (term net: 'kms')` with no
  percentage (the head's p(crisis) did not decide it), in the column rows, the path line
  and the source line;
- an undecided path names the pair the answer reads (the crisis intent is never named
  unless the verdict is crisis), the same pair the cascade column shows;
- just above `ELIZA:` a line says `reading from minilm (uncertainty 97.7%); reply
  2 of 4` (the same reply the minilm column shows), `reading from e5, agreed with minilm
  (goodbye 55.0% averaged); reply 1 of 3`, `reading averaged over minilm, e5,
  distilbert (greeting 40.0%); reply 2 of 3`, or
  `crisis flagged by minilm; answered with the fixed crisis reply`.

### --cascade-only

With `--cascade-only` (chat and batch) only the models the cascade actually asks
are run: MiniLM first, then e5 only when the cascade goes on, then DistilBERT
likewise. "Goes on" is the real rule: not confident, no agreement, or a weak
crisis flag still waiting for backing (the next model runs however confident the
answers are). The cascade's answer is the same as in the full run; a column of a
model that did not run prints `(not run)` and the time line says `not run`. Two
consequences: with `--test` the crisis logging (`crisis_flags.txt`) sees only the
models that ran (a flag of a model that never ran cannot be logged; the start
`[system]` line says so), and step 3 (the stand-in tag) may still load DistilBERT
for a word vector afterwards (`--no-standin` avoids that). The full view, which
runs and logs every column, stays the default.

### Ask when unsure: "DO YOU MEAN X, OR Y?"

When the cascade's top reading probability is less than **1.2 times** the
second (the ratio rule; `CLARIFY_RATIO_THRESHOLD` in `src/frank_clarify.h`,
`ProbeChatOptions.ask_ratio`), the end of the block is a question instead of the
reply: `ELIZA: DO YOU MEAN SOMETHING YOU IMAGINE, OR SOMETHING YOU WANT?`
The phrases come from `data/clarify.txt` (loaded once; errors read `file:LINE`);
`none` always goes second. Never asked for a crisis verdict, a pair holding crisis,
or gibberish as either reading.

The next typed line is the answer, read case-insensitively:

- `1`, `a`, `first`, `the first` picks the first option; `2`, `b`, `second`,
  `the second` the second. The reply of that reading follows, in the conversation that
  answered the turn (the model's it stopped on, else the cascade's own):
  `ELIZA: <reply>`, with its intent, probability and step.
- A bare `yes`/`no`/`y`/`n` matches neither option: the question is repeated once with
  the options numbered (`PLEASE ANSWER 1 FOR ..., OR 2 FOR ...`). A second one is a new turn.
- Anything else, a normal sentence or a command, is no answer: that line is a new
  turn (or runs as the command) and nothing is picked.

The top reading's reply was already computed for the block, but it is only a preview:
before the question is asked, the conversation that answered the turn is put back to how
it stood before the turn's replies (see "The reply rule" below). So only a reply that is
printed advances the conversation: the picked reading's reply is the first one the
conversation gives for the turn, and if you type a new turn instead of answering, the
asked turn used no reply at all.

### The reply rule: the conversation advances once per turn

A reading's reply is made by router_reply, which advances the conversation it is made
in (ELIZA's reassembly cycling and LIMIT, MEMORY for a step 1 reply, the intent's reply
rotation). To keep a walk or a question from using up replies nobody sees, one rule
holds: **the conversation that answers a turn advances once per turn, for the reply
that is shown last.** Every reply for a reading of the turn (the answer, a `:next` or
`:prev` step, the pick of a question, a `:wrong` pick) is made from the conversation as
it stood before the turn's replies, and what is left behind is that state plus the one
reply shown last. So walking past a reading and back leaves no second MEMORY entry, no
extra LIMIT step and no skipped reply, and a reading always shows the same reply (a
reply depends only on the state before the turn, the turn's text and the intent), so going
back to reading 1 shows what reading 1 first said. The model columns' previews advance nothing, so a walk
touches only the one conversation: the reply shown by a walk replaces the turn's first
reply, it does not add to it.

A turn that fails to analyse (a model that cannot load, a missing file) leaves no trace:
ELIZA 1966's MEMORY and cycling and every reply conversation are put back, the turn
does not take a number, and the message says which turn `:next` and `:wrong` still
refer to (or that there is none). Turn numbers are counted over the whole session,
`:reset` included (the numbers do not restart at #1).

### Conversation-flow rules: the spoken reply only

Three rules shape the reply that is SPOKEN (the cascade column: what `chat`, `chat --test`,
`train` and `batch` say). The model columns' previews are left as they are. The code is
`../shared/turn_flow.[ch]` and `speak_cascade_turn` in `../shared/turn_engine.c`; they are always on.

1. **No repeats.** The last `FLOW_REPEAT_WINDOW` (6) spoken replies are remembered. If a new
   one equals one of them, the reply step is asked again (the rotation or the ELIZA
   reassembly moves on), up to `FLOW_REPEAT_RETRIES` (3) times; the first new reply is
   taken, the last one when all repeat. Never for a crisis reply.
2. **Welcome back.** After a spoken goodbye, a greeting reading is answered "WELCOME BACK.
   WHAT WOULD YOU LIKE TO TALK ABOUT"; any other reading (not goodbye, not crisis) gets
   "WELCOME BACK. " in front of its reply (if it fits).
3. **Second hello.** A greeting that is not the first spoken turn (and not right after a
   goodbye) is answered "HELLO AGAIN. WHAT IS ON YOUR MIND".

Data: `data/doctor/flow_replies.txt` (`key<TAB>text`, keys `welcome_back`,
`welcome_back_prefix`, `hello_again`). A missing file switches rules 2 and 3 off.

A weak-goodbye rule (a goodbye reading below a probability bar and without a farewell cue
was answered with the next reading) was tried and removed on 2026-12-17: it lost on held-out
training data. See ROADMAP section 8.

The trace is appended to the reply's detail, for example `repeat of "YOU ARE SURE" avoided` (or `kept after 3
tries`), `welcome back after a goodbye`, `second hello`.

The flow state (the recent replies, "the last spoken reading was goodbye", the number of
spoken turns) belongs to the one spoken conversation: it is in `ProbeConversations`, is part
of `ProbeConversationState` (so `:next`, `:prev`, asks, `:wrong` and the previews put it
back with the rest), and `:reset` clears it. A reading the user picks (`:next`, ask,
`:wrong`) is recorded in the window and sets the goodbye flag, but no rule changes it. A
batch is one conversation across the whole file.

### Walk the readings: `:next` and `:prev`

*What they are for.* Their value is in a chat session with NO encoder. A small classifier
with no encoder spreads its probability over several intents, and the right one is often
second or third, so stepping through the ranked readings is how you find it. With the three
encoders the second reading is usually a few percent, and a close second already raises
the "DO YOU MEAN X, OR Y?" dialog, so here `:next` and `:prev` add little. To pick the
best answer and save it, use `:wrong`. Like `:wrong` they work only under `--test` and in
`frankenstein train`; plain `chat` does not list them and answers them with a short message.

`:next` / `:prev` show the reply for the next / previous reading of the LAST turn
(the cascade's ranked readings; crisis is never one of them): intent, probability,
step, then `ELIZA: <reply>`. The position starts at the reading that answered
(the top one, or the one picked in an ask); at either end the command says so and
stays. A crisis turn has no other readings, and says so. Each step calls
router_reply from the state before the turn, so the conversation has advanced once for the turn,
by the reply shown last (see "The reply rule"). There is only
the one conversation, so a walk moves its rotation, the same one later turns use.
`:wrong` picks use it too.

### `:wrong` and `:other`: pick the best answer of the block above

With `--test` and in `frankenstein train`, `:wrong` lists the DISTINCT answers of the last turn's
block (one line per intent, in the order: the answer given, the models, ELIZA 1966), each
with its reply and the columns that gave it:

    ELIZA: WHICH ANSWER WAS BEST?
        1  HOW DO YOU DO.  PLEASE TELL ME YOUR PROBLEM
           (greeting: e5, distilbert, cascade)
        2  WHY ARE YOU INTERESTED IN WHETHER I AM OR NOT
           (about_eliza: minilm)
        3  WHY DO YOU ASK
           (question: eliza 1966)
        0  NONE OF THESE
      (a number; 0 means none of these; Enter cancels)

A number picks that answer: its reading is shown (as `:next` does) and the turn's label
becomes its intent. `0` sets the label to `-` (unknown, to fix later with `frankenstein label`),
`i` (or `ignore`) marks the turn ignored, Enter cancels, and a sentence is the next turn.
**Ignored:** the turn stays in its file with the label `-` and the note `ignored` (a
crisis-file turn keeps its evidence and gets `; ignored` at the end). Training and scoring
skip it, and `frankenstein label` does not offer it. Use it for a message to the developer or a test
of the program that should not count, while you keep chatting; a later `:wrong` pick on the
same turn undoes it. It is also in the `:other` list. Crisis is never offered. Picking among the
columns also says which model you trusted for the turn. A turn with no answers to offer (the
models failed) gets the ranked readings in plain words (the phrases of `data/clarify.txt`)
instead. `:other` is the older fix: the cascade's top 5 ranked readings with intent names and
probabilities, where an intent name can also be typed. This list is NOT the one of the
"DO YOU MEAN X, OR Y?" question, which takes the cascade's top two ranked readings (the
averaged scores), not the columns' answers. `:next` and `:prev` only look and save nothing.
The pick is saved with WHICH COLUMNS gave that answer, in the note: `picked:e5+distilbert+cascade`,
or `picked:eliza` when you chose ELIZA 1966's answer (the columns are named as in the block:
`eliza`, `minilm`, `e5`, `distilbert`, `cascade`). That note is the training signal for GATE (which
model to trust on which turn). A pick from `:other`, or a typed intent name, has the plain note
`picked`. Under `--test` the turn is written to `user_test.txt` as a three-field line with the label,
and as a four-field line when the note is `picked:...`; in `frankenstein train` it is written to the train
or held-out file with the note.
In plain `chat` (no capture) both commands say that labels are only saved with `--test` or in
`frankenstein train`. Before 2026-12-17 `:wrong` was the intent-name list and worked only in
`frankenstein train`; that list is now `:other`.

### --test: your own held-out test turns

With `--test`, a `[system]` line at the start says where the turns are saved, and
each turn you type is appended to `logs/NAME/user_test.txt` (one folder per script
NAME, made when needed; `logs/` is git-ignored) in the batch-file format, label
still unknown. The last turn is held until you type the next one (or `:reset`, `:quit`,
the end of input), so `:wrong` can still give it a label:

    -<TAB>user<TAB>my sister borrowed my car again

Not every saved turn is meant for ELIZA. In a test or training session the person may
also be talking to someone else (a developer, or an AI agent that will read the
transcript), and a later turn can correct an earlier one (a typo). That is not always so,
and one line cannot tell you. Read the turns around a line before you label it, train on
it or count it as a model miss (see ROADMAP section 8 and `../CLAUDE.md`).

The rules:

- **Held out.** The file is never read by `heads`, `tune` or `cascadetune`, which read
  only the training files of `data/`. It is test data for `probe batch` (after
  `frankenstein label`), not training data; it never leaks into a head.
- **A crisis-flagged turn goes to its own file.** A turn that ANY column flags as a
  crisis is NOT written to `user_test.txt`; it is appended to
  `logs/NAME/crisis_flags.txt` (git-ignored, local only), so false alarms can be
  seen and fixed, and a `[system]` line says so:

      -<TAB>crisis_flag<TAB>the text you typed<TAB>flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade crisis (e5 floor)

  The first three fields are a normal batch line (label `-` until you label it). The
  4th field is the evidence: the flagging models with the layer that flagged
  (`top pick` or `floor`) and their p(crisis), a term-net hit as `term kms`, then the
  other models' p(crisis), then the cascade's verdict: `cascade crisis (e5 floor)`,
  `cascade crisis (distilbert floor, backs e5)` (a weak flag backed), `cascade not crisis
  (e5 floor 0.270 not backed)` (a lone weak flag nothing backed), or `cascade not crisis
  (confident at minilm)` when it never reached the flagging model.
  `probe batch` and `frankenstein label` read these 4-field lines (the note is ignored for
  scoring and kept on rewrite). Label them with `frankenstein label logs/doctor/crisis_flags.txt`:
  `crisis` (a single label) for a true flag, or the real intent for a false alarm.
  Crisis is never offered as an A-or-B choice. (The turn's vector is still added to
  `cache/*.store` like any turn the models read.)
  **A lone DistilBERT flag does not make a crisis turn (2026-12-21).** When the
  DistilBERT column is the only column that flags (no other model that ran flags, no
  term hit), the turn is not shown or saved as a crisis: no `(crisis)` mark, no fixed text,
  and it is saved to `user_test.txt` / the train files like any other turn. The column
  keeps showing its crisis reading with `(lone distilbert flag, ignored: no other model
  flagged)`, the quiet line adds `[lone distilbert flag ignored]`, and so that false alarms
  stay reviewable a line is still appended to `crisis_flags.txt` whose evidence
  ends the flag list with `[lone distilbert flag, ignored: no other model flagged]`.
  `:wrong` -> `crisis` on such a turn moves it to the crisis file as usual.
- A turn starting with `#` is saved with a leading backslash (`\# my text`), so a
  text-only line cannot be read as a comment; a turn starting with a backslash gets one
  more. `probe batch` and `frankenstein label` remove one leading backslash when they read the
  text, so they see the original turn. The same escape is used in `crisis_flags.txt`.
  Tabs typed in a turn become spaces (the format is tab-separated).
- When a turn was asked about, it is written after the answer, and its label is the
  intent the person picked (`why<TAB>user<TAB>...`, they named it in their own
  words; `none` is a real label), else `-`. A new sentence as the answer means `-`.
- The file is appended to across sessions; every turn is written as soon as it is
  answered, so a stopped session loses nothing.
- **A transcript of the session.** The whole session, everything printed to the
  screen plus every line you typed (turns, `:next`, answers to a question), in order,
  is also saved to `logs/NAME/session_YYYY-MM-DD_HHMMSS.txt` (local time of the
  start, one file per session; `logs/` is git-ignored). The start `[system]` line
  names the file. Typed lines appear as `> text`, once: in a session with a transcript the
  turn block starts with `#N` and the columns, without repeating the typed text.

## frankenstein train: the DOCTOR training mode

    flock ../.model.lock ./frankenstein train [--script NAME] [--no-standin] [--quiet] [--cascade-only]

`frankenstein train` is `frankenstein chat` (the same screen, cascade, columns, commands `:next` `:prev`
`:reset` `:help` `:quit`, the same "DO YOU MEAN X, OR Y?" question and the same session
transcript) plus training capture. It takes the options of `chat` except `--test`, which
it refuses (train already does what `--test` does and more). Logs go under `logs/NAME/`
(NAME the script, default `doctor`).

- **Labels only when wrong.** Every turn is accepted silently: its label is the cascade's
  final intent (the intent you picked, when it asked). When the reply was off, type
  `:wrong` right after the turn (or `:other`, the same with the intent names, below). It
  lists the cascade's ranked readings of that turn, the top 5, numbered (crisis is never in
  the list), then a "none" line, and reads one answer: a number picks that reading (its reply is shown, as
  `:next` does, and the turn's label becomes that intent), `0` sets the label to `-`
  (unknown, to fix later with `frankenstein label`; it is `0`, not the intent `none`, that says
  no reading fits), an intent name typed exactly also works (the intent `none` is a name
  like another), an empty line or a number out of range cancels with no change. Anything
  else is a sentence, not an answer: it prints `Not changed.` and is taken as the next
  turn, as an unanswered question is. `:wrong` with no turn yet says so. A bare `yes`,
  `no`, `y` or `n` is not an answer (it is not an intent name at this question; the
  intents `yes` and `no` are picked by their number): the prompt is repeated once ("Type
  the number of the right reading, 0 if none fits, or Enter to cancel"), and a second
  one cancels. A `-` is read as `0`.
- **The last turn is pending.** It stays in memory, so `:wrong` can fix it, and is
  written when the next turn is typed, on `:reset`, on `:quit` and at the end of input.
  The start message and `:help` say so.
- **30% held out by a fixed hash.** Each non-crisis turn goes either to
  `logs/NAME/user_test.txt` (held out, the file `--test` writes) or to
  `logs/NAME/user_train.txt`. The choice is FNV-1a (32 bits) over the turn lowercased
  (ASCII): bucket = hash % 100, bucket below 30 is held out. The same text always
  goes the same way, in every session. Held-out turns must never be trained on.
- **The line format** is the batch line with a note:
  `label<TAB>user<TAB>text<TAB>note`. The note says how the label was got: `accepted`
  (the cascade's intent, silently), `asked` (the answer to DO YOU MEAN), `picked` (chosen
  with `:wrong`), `none` (`:wrong` then `0`, label `-`) or `unanswered` (the turn was asked
  about with DO YOU MEAN and you typed a new turn instead of answering: label `-`; the
  cascade's guess was never accepted). `probe batch` and `frankenstein label`
  read these lines like any 4-field line (the note is ignored for scoring and kept on
  rewrite); `frankenstein label` offers the `-` ones.
- **Crisis-flagged turns** go to `logs/NAME/crisis_flags.txt` exactly as under `--test`
  (label `-`, the evidence as the note), never to `user_test.txt` or `user_train.txt`. If
  you type `:wrong` after one, the same numbered list is offered and the pick becomes
  that line's label (a false alarm, labeled); `0` keeps `-`. Only the label is set: no
  casual reply is printed after the crisis reply. The crisis message of `--test` and train
  is printed after the answer. Two things are kept apart: the file a turn goes to
  (any column's flag sends it to the crisis file) and whether the crisis reply was ELIZA's
  answer (only a certain crisis, see "Where the answer came from"). A flagged turn
  got an ordinary reply with the fixed text under it, so a number picked at `:wrong` shows that reading's
  reply as on any turn, and `crisis` typed there shows the fixed crisis reply (see
  below). The pick still labels the line in the crisis file.
- **A missed crisis.** If you type the intent name `crisis` at the `:wrong` question for
  an ordinary turn (crisis is never listed, but a person can say it), the turn moves to
  `crisis_flags.txt` (not `user_train.txt` or `user_test.txt`) with label `crisis` and the
  evidence `missed: the person labeled it crisis with :wrong`, and the fixed crisis reply
  is shown (straight from the guard file, so it cannot fail), as for a real crisis turn;
  `:next` then says the last turn was a crisis. When a column had flagged the turn
  already (the cascade did not call it crisis), its original evidence is kept and the
  note is appended after `; `. If you then relabel the turn with `:wrong` to another
  intent (or `0`), it stays in the crisis file (a crisis reply was shown) with that
  label and the note `labeled crisis with :wrong, then relabeled X` (X is the label,
  `-` for 0); no casual reply follows the crisis reply already shown. Relabel to
  `crisis` again restores the `missed:` note.
- **Not used by `router train` yet.** `user_train.txt` is only collected for now; feeding it
  into training is a later step. `user_test.txt` must never be trained on, ever.

## frankenstein label: giving the saved turns a label

    flock ../.model.lock ./frankenstein label FILE [--script NAME]

For each line `-<TAB>tag<TAB>text` of FILE (a label field of `-`, or empty) it shows
the text and a numbered list of readings: the union of the top 3 of each of the three
models, read from the cached vectors, ordered by the mean probability over the three
models. A vector that is missing is made by loading that model alone (all the missing
turns first, one model after another). Then:

| you type | result |
|---|---|
| `1` | the label of reading 1 |
| `2 1` | `b\|a`: both labels, the first typed most central (at most 4; commas also work) |
| `0` | other: then type an intent name, validated against the script's intents and the guard intents |
| Enter | skip: the line stays `-` |
| `:quit` or end of input | stop; what was labeled so far is saved |

`crisis` can only be a single label. A bad answer is explained and asked again.
Comment lines, blank lines, labeled lines and bare-text lines are kept exactly.
FILE is rewritten in place safely: written to `FILE.tmp`, then renamed over FILE.
The result is a normal batch file: `probe batch FILE` scores it.

## Example session

    $ flock ../.model.lock ./frankenstein chat --test
    [system] Notice: this is a demonstration of ELIZA, ...
    [system] Test capture is on: the turns you type are saved to logs/doctor/user_test.txt ...
    > my sister borrowed my car again
    #1
    > my sister borrowed my car again
      eliza      family                 -        [1966] keyword MY, pattern (0 YOUR 0 (/FAMILY) 0)
                    reply: TELL ME MORE ABOUT YOUR FAMILY
      minilm     family             98.0%        [eliza] keyword MY, pattern (0 YOUR 0 (/FAMILY) 0)
      ...
      time: eliza 0.00 s | minilm 0.40 s loaded | e5 0.57 s loaded | distilbert 1.04 s loaded | replies 0.13 s (no model)
    > my sister borrowed my car again       <- the same turn: nothing loads, ELIZA cycles
      time: eliza 0.00 s | minilm 0.12 s cached | e5 0.12 s cached | distilbert 0.22 s cached | ...
    > :quit
    $ flock ../.model.lock ./frankenstein label logs/doctor/user_test.txt
    [1/2] my sister borrowed my car again
      1) family             mean  98.6%  (minilm 98%, e5 100%, distilbert 98%)
      2) apology            mean   0.3%  (minilm 1%, e5 0%, distilbert 0%)
      0) other: you type an intent name
    label> 1
      -> family

## Files

- `src/main.c` the command line
- `src/frank_chat.[ch]` the chat, the test capture, `frankenstein train`, the question and the walk
- `src/frank_clarify.[ch]` the question frame, its phrases and the answer parsing
- `src/frank_label.[ch]` `frankenstein label`: readings, answers, the safe rewrite of the file
- `../shared/turn_*` the engine, the flow rules, the ask rule, the text of one turn, the file format
- `tests/test_frankenstein.c` the tests, on the fake models of `../shared/tests/turn_fixture.[ch]`
- `logs/`: made here, git-ignored
