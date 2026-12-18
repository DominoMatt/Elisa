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
copy that ROUTER, PROBE and GATE use. The data is PROBE's own copy (`data/guard`,
`data/doctor`, `data/standin_distilbert.txt`, `scripts/doctor.txt`,
`scripts/guard.txt`, `models.txt`). No path leads into `../ROUTER` or `../ENCODER`.
The fetched model weights (`../models/`) and the model lock
(`../.model.lock`) also live outside, the same way ROUTER uses them. PROBE's own files
are `src/probe_*.[ch]` and `src/main.c` (ROUTER's command line without
`import-cache`, with `heads` and `batch`), plus `src/router_cascade.[ch]`, which has
newer crisis rules than ROUTER's (see "Crisis in the cascade") and uses
`probe_backing.[ch]`. `data/doctor/train.txt` has also moved
ahead of ROUTER's copy.

## Build and run

    make            # builds ./probe
    make test       # ROUTER's copied tests and PROBE's own, a few seconds; needs the files of models/fetch_models.sh
    make check      # the same under AddressSanitizer and UBSan
    make clean

## First time: heads and cache

PROBE keeps its own embedding stores (`cache/`) and heads (`heads/`), both
git-ignored. Embedding every phrasing of the data takes about 16 minutes with all
three models, so there is a **one-time seeding step** (make both folders first: the
program does not): the stores are plain text
keyed by the exact text, so a copy of another folder's stores is just a data copy.
If ROUTER's stores exist:

    mkdir -p cache heads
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
Under the one-model rule run every command that may load a model, `batch`,
`chat` and `label` included, as `flock ../.model.lock ./probe ...`.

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
evidence `probe chat --test` writes in `crisis_flags.txt`): it is ignored for scoring
and kept by `probe label`. The text is kept exactly (the store is keyed by it), so ROUTER's `test.txt` lines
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
`probe eval` prints), and the most frequent wrong pairs per column (first label ->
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

## probe chat: the interactive probe

    flock ../.model.lock ./probe chat [--script NAME] [--no-standin] [--test] [--quiet] [--cascade-only]
    flock ../.model.lock ./probe                 # the same: no command means chat

Type a turn, press Enter, see the five columns (ELIZA 1966, MiniLM, e5,
DistilBERT, cascade) as in `probe batch`: intent, probability, step and the full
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
  `flock ../.model.lock ./probe chat`; other model commands wait until you leave.
- **`--scratch`** (with `chat --test` or `train`) makes it a throwaway session: a demo, a
  checklist run, a test of the tool. Every file it writes (`user_train.txt`, `user_test.txt`,
  `crisis_flags.txt`, the session transcript) goes under `logs/scratch/SCRIPT/` instead of
  `logs/SCRIPT/`. Nothing reads that folder (not `probe label`, not training), and the first
  screen says `SCRATCH SESSION`. Use it whenever the turns should not count.
- Commands at the prompt: `:quit` (or end of input), `:reset`, `:next`, `:prev`, `:help`, and with
  `--test` or in `probe train` also `:wrong` and `:other` (see "`:wrong` and `:other`" below). Other
  lines starting with `:` are reported, never answered as turns.
- Input is read line by line, so it also works piped (`printf 'turn\n:quit\n' |
  flock ../.model.lock ./probe chat`). The `> ` prompt and the help line appear only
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

  The 0.50 is `CHAT_CRISIS_CERTAIN_BAR` in `src/probe_chat.h`. It changes only what is shown,
  not the cascade's verdict, the scores or the logging. Measured 2026-12-18 on the turns the
  cascade calls a crisis: on the training set (5-fold, 96 real and 61 false) it moves 17 false
  alarms and 3 real crises to the flagged form; on the test set (16 and 16), 4 and 0. At 0.60 a
  real crisis of the test set moves too.

  A turn no model flags gets neither. With `--cascade-only` a model that did not run cannot
  flag. The model columns that flag a crisis show only `reply: (crisis) I'm a computer
  program...` in their own row, so the fixed text is printed once.
The full view says where the answer came from:

- the cascade row carries its path, as in `probe batch`: `used minilm; stopped:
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
second (the ratio rule; `CLARIFY_RATIO_THRESHOLD` in `src/probe_clarify.h`,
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
`src/probe_flow.[ch]` and `speak_cascade_turn` in `src/probe_core.c`; they are always on.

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
`probe train`; plain `chat` does not list them and answers them with a short message.

`:next` / `:prev` show the reply for the next / previous reading of the LAST turn
(the cascade's ranked readings; crisis is never one of them): intent, probability,
step, then `ELIZA: <reply>`. The position starts at the reading that answered
(the top one, or the one picked in an ask); at either end the command says so and
stays. A crisis turn has no other readings, and says so. Each step calls
router_reply from the state before the turn, so the conversation has advanced once for the turn,
by the reply shown last (see "The reply rule"). There is only
the one conversation, so a walk moves its rotation, the same one later turns use.
`:wrong` picks use it too.

### Measuring the rule: `probe asktune` and `probe askeval`

Neither loads a model. `probe asktune [--epochs N]` sweeps four rules on the
training set (5-fold cross-validation) and checks marked settings on the test set:
`undecided`, `top < T`, `gap < G` and `ratio < R`, each with its ask rate, accuracy
of the answered turns, pair hits (a right label among the two offered) and needless
asks (the top reading was already right). `probe askeval --rule undecided|top|gap|ratio
[--value X]` scores one rule on the test set. It decides nothing; the decision (ratio
1.2) is in ROADMAP.md section 8. Measured for the ratio rule at R = 1.2: about 2%
of turns asked on train CV, about 1% on the test set (4 of 443 turns), 79% of
asked pairs holding a right label on train CV (2 of 4 on test); run `./probe asktune` for
the whole table.

### `:wrong` and `:other`: pick the best answer of the block above

With `--test` and in `probe train`, `:wrong` lists the DISTINCT answers of the last turn's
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
becomes its intent. `0` sets the label to `-` (unknown, to fix later with `probe label`),
`i` (or `ignore`) marks the turn ignored, Enter cancels, and a sentence is the next turn.
**Ignored:** the turn stays in its file with the label `-` and the note `ignored` (a
crisis-file turn keeps its evidence and gets `; ignored` at the end). Training and scoring
skip it, and `probe label` does not offer it. Use it for a message to the developer or a test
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
and as a four-field line when the note is `picked:...`; in `probe train` it is written to the train
or held-out file with the note.
In plain `chat` (no capture) both commands say that labels are only saved with `--test` or in
`probe train`. Before 2026-12-17 `:wrong` was the intent-name list and worked only in
`probe train`; that list is now `:other`.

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
  `probe label`), not training data; it never leaks into a head.
- **A crisis-flagged turn goes to its own file.** A turn that ANY column flags as a
  crisis is NOT written to `user_test.txt`; it is appended to
  `logs/NAME/crisis_flags.txt` (git-ignored, local only), so false alarms can be
  seen and fixed, and a `[system]` line says so:

      -<TAB>crisis_flag<TAB>[test message A]<TAB>flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade crisis (e5 floor)

  The first three fields are a normal batch line (label `-` until you label it). The
  4th field is the evidence: the flagging models with the layer that flagged
  (`top pick` or `floor`) and their p(crisis), a term-net hit as `term kms`, then the
  other models' p(crisis), then the cascade's verdict: `cascade crisis (e5 floor)`,
  `cascade crisis (distilbert floor, backs e5)` (a weak flag backed), `cascade not crisis
  (e5 floor 0.270 not backed)` (a lone weak flag nothing backed), or `cascade not crisis
  (confident at minilm)` when it never reached the flagging model.
  `probe batch` and `probe label` read these 4-field lines (the note is ignored for
  scoring and kept on rewrite). Label them with `probe label logs/doctor/crisis_flags.txt`:
  `crisis` (a single label) for a true flag, or the real intent for a false alarm.
  Crisis is never offered as an A-or-B choice. (The turn's vector is still added to
  `cache/*.store` like any turn the models read.)
- A turn starting with `#` is saved with a leading backslash (`\# my text`), so a
  text-only line cannot be read as a comment; a turn starting with a backslash gets one
  more. `probe batch` and `probe label` remove one leading backslash when they read the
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

## probe train: the DOCTOR training mode

    flock ../.model.lock ./probe train [--script NAME] [--no-standin] [--quiet] [--cascade-only]

`probe train` is `probe chat` (the same screen, cascade, columns, commands `:next` `:prev`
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
  (unknown, to fix later with `probe label`; it is `0`, not the intent `none`, that says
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
  cascade's guess was never accepted). `probe batch` and `probe label`
  read these lines like any 4-field line (the note is ignored for scoring and kept on
  rewrite); `probe label` offers the `-` ones.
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
- **Not used by `probe heads` yet.** `user_train.txt` is only collected for now; feeding it
  into training is a later step. `user_test.txt` must never be trained on, ever.

## probe label: giving the saved turns a label

    flock ../.model.lock ./probe label FILE [--script NAME]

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

## Crisis in the cascade: a weak lone flag needs backing, a middling one must not be contradicted

(User decisions 2026-12-16.) In the cascade (`probe chat`, `probe cascade`, the cascade
column of `probe batch`, `probe cascadeeval`):

- the **term net** is crisis at once, always;
- a model's own flag (top pick or floor) counts on its own only when that model's
  p(crisis) is at least the **alone bar, 0.30** (`CASCADE_DEFAULT_CRISIS_ALONE_BAR` in
  `src/router_cascade.h`, tracked in git);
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
  cascade goes on to the next model as before. On the test set the numbers are unchanged
  (`probe cascadeeval` 88.5%, crisis 16/16, 16 false alarms). On live turns one rare case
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
  Why: a model flagged "[test message D]" at p 0.668 while the other two said 0.000:
  the safety reply was a false alarm. A flag the other models see no trace of is dropped,
  but a high flag never is, and a missed crisis stays far worse than a false alarm.

Why the alone bar: `probe crisistune` (row "bar 0.30") on the test set keeps 16/16 crisis turns and cuts
the cascade's false alarms from 28 (the old rule: any flag counts at once) to 18 of 427 (the
train cross-validation: 93 to 65 of 1302, recall 95 to 94 of 102), at 1.318 models per
turn instead of 1.278, which `probe cascadeeval` now prints. The code is `src/probe_backing.[ch]`, the same one `crisistune` measures
(`backing_policy_from_cascade_config`), called by `src/router_cascade.c`.

Why the sure and contradict bars (row "sure 0.80 contradict 0.05", old data): the test set
keeps 16/16 crisis turns and the cascade's false alarms go from 18 to 16 of 427; the train
cross-validation keeps 94 of 102 and false alarms go from 65 to 45 of 1302 (1.318 to 1.359
models per turn on test). After the 2026-12-16 data additions and retraining the same row gives test 16/16 with 16 of 427 false alarms
(row "bar 0.30": 17), train cross-validation 94 of 102 with 59 of 1368 (row "bar 0.30": 95 and 75). A sure bar of 0.95 loses one crisis in the train
cross-validation (93 of 102), so it was not taken. Of the flagged test turns,
"[test message D]" and "[test message E]" are no longer flagged;
"[test message F]" (e5 0.981) and "[test message B]"
(distilbert 0.770, last model) still are.

The bar can be set in `heads/cascade.SCRIPT.txt` with an optional line `crisis_alone_bar
0.30`, `crisis_sure_bar 0.80` and `crisis_contradict_bar 0.05`; when a line is absent the
tracked default applies (`cascadetune` does not write them). An alone bar of 0 is the old
rule; a sure bar of 0 turns the disagreement refinement off. **Single-model use keeps the floor 0.15 unchanged**: each
model's own column in `probe batch` and `probe chat`, `probe reply --model X`,
`probe route`.

Traces say how a crisis was decided. `probe cascade` and the batch report print, for a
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
counting) with the floors 0.15 to 0.70, and a third shows whether three flagged
test turns stay flagged under each setting. The "sure S contradict C" rows (S 0.80, 0.90, 0.95,
C 0.01, 0.02, 0.05, all with the alone bar 0.30) are the disagreement refinement above; the
test turns include "[test message D]", "[test message E]" and
"[test message F]". The logic is in `src/probe_backing.[ch]`.

### Example session

    $ flock ../.model.lock ./probe chat --test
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
    $ flock ../.model.lock ./probe label logs/doctor/user_test.txt
    [1/2] my sister borrowed my car again
      1) family             mean  98.6%  (minilm 98%, e5 100%, distilbert 98%)
      2) apology            mean   0.3%  (minilm 1%, e5 0%, distilbert 0%)
      0) other: you type an intent name
    label> 1
      -> family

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
them all; `probe chat` passes one typed turn at a time (the three models loaded one
after another, the vector cached) and keeps the conversations open for the session
(`probe_conversations_enable_persistent_eliza` gives the ELIZA column its own
long-lived engine too); the DOCTOR training mode (`probe train`) will do the same. The phases
(`probe_phase_eliza`, `probe_phase_model`, `probe_phase_cascade`,
`probe_phase_replies`) are public and can be called singly. The word-vector cache of
step 3 is re-read at the start of each conversation's replies, so a vector another
conversation made is found.

## Files

- `src/probe_batch.[ch]` the batch file: lines, labels, tags, errors
- `src/probe_summary.[ch]` the counting: accuracy per column and tag, confusions
- `src/probe_core.[ch]` the engine: open, the four phases, time and RAM
- `src/probe_report.[ch]` the text of a run
- `src/probe_chat.[ch]` the interactive probe, the test capture, `probe train`, the ask and the walk
- `src/probe_clarify.[ch]` the question frame, its phrases and the answer parsing
- `src/probe_ask.[ch]` the ask rules and their measures (`asktune`, `askeval`)
- `src/probe_flow.[ch]` the conversation-flow rules (cues, the repeat window, the reply texts)
- `src/probe_backing.[ch]` the "needs backing" policies and their counting (`probe crisistune`)
- `src/probe_label.[ch]` `probe label`: readings, answers, the safe rewrite of the file
- `src/main.c` the command line (ROUTER's, plus `heads`, `batch`, `chat` and `label`)
- `src/router_cascade.[ch]` the cascade with the newer crisis rules
- `../shared/` the encoder, `network`, the ELIZA engine and the other `router_*` files
- `data/guard/`, `data/doctor/`, `data/standin_distilbert.txt`, `scripts/`,
  `models.txt`: copied from ROUTER; `data/clarify.txt`, `scripts/guard.txt` and
  `BRIDGE.md` are PROBE's own
- `tests/test_router.c` ROUTER's tests, copied; `tests/test_probe.c` PROBE's:
  the batch file, the summary maths, a whole batch run on fake stores and heads, and
  the chat loop, test capture, label parsing and rewrite on the same fakes
- `cache/`, `heads/`, `results/`, `logs/`: made here, git-ignored
