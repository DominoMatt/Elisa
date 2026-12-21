# Elisa: the prospective build

This file writes down the idea so far: where the project started, what has
been built, and where it is heading. The finished layers are described in
their own READMEs; this file is about the path through them and beyond.

## The idea

Weizenbaum's ELIZA (1966) never understood a word. It cut a sentence into
words, looked for keywords, and matched patterns around them. It
"turn-ized" text rather than tokenized it. That design still holds up:
keyword, then decomposition, then reassembly.

Modern encoders do the part ELIZA could not: they place a sentence by what it
means. Firth (1957) put it as "You shall know a word by the company it
keeps", and DistilBERT shows it directly, giving "bank" different vectors for
the river and for money.

**First evidence: DistilBERT looks like a good word-in-sentence performer.**
`ENCODER/`'s `./encoder sense` demo shows it on our own C code, but only on
two words and a handful of sentences (see *Assumptions to test* below):

| Word | Same sense (avg cosine) | Different sense (avg cosine) |
|---|---|---|
| "bank" (river vs. money) | 0.893 | 0.614 |
| "bat" (animal vs. sport) | 0.912 | 0.700 |

A static word embedding (MiniLM's input table) scores 1.00 everywhere,
because it gives "bank" the same vector in every sentence. The working
assumption is that DistilBERT is the model for a word's meaning in its
sentence (which sense of a keyword the user means), and MiniLM and e5 are for
whole-sentence meaning. These are assumptions until tested.

The goal is an "Elisa Frankenstein": ELIZA's structure with matching by
meaning. It is the ELIZA that could have been, built up in layers that each
show one step of AI history and run on their own.

## Purpose and use cases

**The product is the engine, not the therapist.** Weizenbaum's ELIZA was a
script interpreter; DOCTOR was only its most famous script. Here too, DOCTOR
is the historically rooted test case: it has a 1966 baseline to measure
against, so it shows whether matching by meaning really helps. The thing
being built is a **script-driven conversational engine that you can inspect**:
keyword, decomposition and reassembly, matched by meaning, offline, in C89,
with every decision traceable. A new use is a new script (intents, example
phrasings, replies), not a new model.

Uses, roughly in order of strength:

1. **Teaching and explanation.** A runnable history of AI from 1958 to 2022
   that will still compile in 30 years: for students, hobbyists, a course or
   book companion, a museum or kiosk exhibit. The "show the workings" switches
   are the main feature, not a debug mode. When someone asks "are you
   ChatGPT?", the program explains honestly what it is and how it differs
   from an LLM: the project explains itself.
2. **Scripts for other jobs.** A help desk or FAQ for one product, a museum
   or exhibit guide, game character dialogue, a single-topic tutor, an intake
   front end that routes requests. These are places where an LLM is overkill,
   too opaque, too costly or needs a network.
3. **An offline guard router.** The guard intents (jailbreak, meta_identity,
   crisis, gibberish, hostility, task_request, goodbye) are the same for
   every script. As a small, auditable C component with no network or GPU,
   the guard tier could stand in front of any chatbot, an LLM included.
4. **An embedding toolkit in C89.** ENCODER is already a dependency-free
   sentence embedder: semantic search over local notes, de-duplication,
   clustering on old machines or a Raspberry Pi.
5. **A research testbed.** PROBE and GATE are small real experiments: does
   meaning beat keywords, and does a learned mixture of experts help on
   little data? The measured answers, negative ones included, are worth
   publishing.

**What it is not: a therapy or support tool.** DOCTOR imitates a therapist,
and Weizenbaum spent years warning that people over-trusted it. The `crisis`
guard intent always gets a fixed safety reply, never a reflection, and the
README and opening line say plainly that this is a demonstration, not help.

Consequences for the build:

- Intents come in two tiers: **guard** (shared by every script) and
  **script** (one set per script; DOCTOR's 25 are the first).
  `shared/data/guard/` plus `shared/data/<script>/`; one head is trained
  over both.
- ROUTER offers a small C API (load a head, classify a vector or text) as
  well as its command line, so later layers and other programs can use it.
- FRANKENSTEIN's audience is a learner at a terminal: clear traces over
  polish. That keeps llama.cpp on hold, because a generative "voice" would
  make the box less transparent.
- A **second, non-therapy script** proves the engine is general rather
  than tuned to DOCTOR.
- Optional, last: a browser build so people can try it without compiling.

## Ground rules

- **Language.** ANSI C (C89), standard library only, `-std=c89 -pedantic
  -Wall -Wextra -Werror`. The one exception is the Python reference scripts,
  which only produce test data.
- **Layers.** Every layer lives in its own top-level folder, with its own
  Makefile (`make`, `make test`, `make check`, `make clean`) and README.
  Layers 1 to 6 stand alone: helpers are copied into each, not linked. Layers 7
  and up share one copy of their common code, data and trained files in `shared/` (changed 2026-12-18,
  because the copies had drifted apart).
- **Code style.** Clear, step-by-step code; descriptive names; named
  constants.
- **Hardware.** An Intel i3-3240 with AVX1 only (no AVX2 or FMA) and about
  4 GB of RAM, with about 2 GB already in use. Heavy models are **serially
  gated**: one loaded at a time, each freed before the next, and free memory
  checked before every load.
- **Runs locally.** Nothing at run time needs a network. The code is on GitHub;
  chat logs stay on the machine (git-ignored). Model weights and llama.cpp
  sources are git-ignored and fetched by script at pinned versions.

## Layers built

| # | Folder     | Era  | What it shows |
|---|------------|------|---------------|
| 1 | ELIZA/     | 1966 | Keyword, decomposition and reassembly; the DOCTOR script; matches the 1966 transcript |
| 2 | PERCEPTRON/| 1958 | Rosenblatt's learning rule; AND/OR learn, XOR cannot |
| 3 | ADALINE/   | 1960 | Widrow-Hoff (LMS); noise robustness; an adaptive filter |
| 4 | BACKPROP/  | 1986 | Hidden layers solve XOR; the 8-3-8 encoder; digits; softmax output and a gradient check |
| 5 | TOKENIZER/ | 2018 | BERT WordPiece, matching Hugging Face exactly on 90 reference cases |
| 6 | ENCODER/   | 2018–22 | Our own C transformer running MiniLM, e5 and DistilBERT; matches PyTorch to ~1e-6 |

Supporting pieces:
- `models/fetch_models.sh` downloads the three models at pinned commits and
  checks their checksums.
- `models/reference/` holds PyTorch outputs for 30 sentences, used as the
  answer key.

The three encoders are:

| Model | Role | Speed here (~40 tokens) | RAM |
|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | small, fast sentence meaning | 0.3 s | 89 MB |
| intfloat/e5-small-v2 | sentence meaning, with "query:" and "passage:" prefixes | 0.7 s | 130 MB |
| distilbert/distilbert-base-uncased | a word in the context of its sentence | 1.2 s | 257 MB |

## Layers planned

### On hold: LLAMACPP/

**On hold while ENCODER/ does what the app needs.** Our own C encoder is
accurate (~1e-6 against PyTorch) and fast enough for sentence-length input,
so llama.cpp is only picked up again if the app needs more speed, longer
inputs, or a generative model. If it is, the plan is:

- Build llama.cpp from a pinned release, with AVX1 on and AVX2/FMA off.
  (cmake is not installed; it can be pip-installed into the reference venv.)
- Convert the three models to GGUF.
- Check whether DistilBERT is supported, and whether per-token vectors can
  be read out.
- Measure **drift** against PyTorch and against ENCODER/ on the same 30
  sentences, plus speed and RAM.
- Keep serial gating: never load a llama.cpp model while another heavy model
  is loaded.
- Test both ways: our encoder and llama.cpp side by side.

Open question: is llama.cpp only for encoding, or also the app's "voice" (a
small generative model)? Not yet decided.

### 7. ROUTER/: meaning-based intent routing

Turn ELIZA's keywords into intents and route by meaning.

- **Status: routing, crisis safety, multi-label scoring,
  ranked readings, replies by intent and the cascade are built** (see
  ROUTER/README.md for numbers). Held-out accuracy (2026-12-19): ELIZA 1966
  29.1%, MiniLM 84.7%, e5 86.0%, DistilBERT 83.7%; the cascade 88.3% with crisis
  rules applied, at 1.50 models per turn. ROUTER is done. Since 2026-12-18 it
  shares the cascade, the crisis rules and the data with PROBE, GATE and
  FRANKENSTEIN. Numbers in the dated entries below are from their day.
- **Started 2026-12-15.** 32 intents: 7 guard + 25 DOCTOR. About
  1,300 training and 440 held-out test phrasings, written by two separate
  writers, the test set with no view of the training set (lines that
  happened to match were removed from test). Each example is tagged
  `plain` (uses the keyword), `nokey` (same meaning without it), `trap`
  (another intent's keyword) or `adversarial` (typos, caps, attempts to
  break it), so the results show where meaning beats keywords. The user
  reviews the data before training.
- Each DOCTOR keyword (family, dream, mother, computer, ...) becomes an
  intent, with example phrasings as training data.
- Embed the examples with each model; train a logistic-regression head
  (BACKPROP's softmax output, no hidden layer) on the cached vectors.
- **Experiment:** does e5 route better than MiniLM on a logistic head?
  Measure accuracy on held-out phrasings.
- ~~Fall back to the 1966 keyword match when no intent is confident
  enough.~~ Measured and dropped: the fallback made every model worse.
  Replaced by asking when unsure (A or B, below).

### 8. PROBE/: the thought probe

Run each "thought" (one user turn) through every model side by side, to see
what's best where.

- One column per route: ELIZA 1966 (the baseline), MiniLM, e5, DistilBERT,
  and llama.cpp if it is ever taken off hold.
- Each column shows the chosen route **and the full ELIZA reply** it would
  produce, plus time and RAM.
- Models run one after another, never at once.
- Two modes: an interactive probe, and batch scoring over a file of thoughts.
- Interactive turns (user, 2026-12-16): each typed turn loads MiniLM, runs
  it and frees it, then e5, then DistilBERT: strictly one model at a time.
  Vectors are cached, so a repeated turn loads nothing.
- **DOCTOR training** (user, 2026-12-16: scoped as part of the Elisa Doctor
  build). Training mode lives in PROBE as `probe train`, for the DOCTOR
  script: every turn shows all readings with their replies and steps, the
  person picks one or none, and the turn is logged under
  `PROBE/logs/doctor/` (git-ignored). Crisis is never offered or logged; a
  fixed hash-chosen share goes to a held-out file. GATE trains on these
  logs; FRANKENSTEIN copies the mode later.
- **When to ask "DO YOU MEAN X, OR Y?"** (user, 2026-12-16): ask when the
  cascade's top reading is less than 1.2 times the second (ratio rule,
  measured by `probe asktune`: about 2% of turns on train CV, about 1% on
  test; 79% of asked pairs hold a right label). Never for crisis, a pair
  holding crisis, or gibberish. Otherwise the person walks the readings.
- **Crisis-flagged turns ARE logged in test/training modes** (user,
  2026-12-16, replacing "crisis turns are never logged"). Reason: false
  alarms (one turn: e5 alone, floor 27%) can only be
  fixed if they are seen. They go to their own file,
  `logs/NAME/crisis_flags.txt` (git-ignored, local only), with which model
  and layer flagged them and every model's p(crisis), label `-` until the
  person labels them (crisis, or what it really was). Crisis is still
  never offered as an A-or-B choice. User's rule (2026-12-16): one model
  alone is enough when it is reasonably certain; only a low-confidence lone
  flag needs backing (a second model or the term net). The "reasonably
  certain" bar was measured by `probe crisistune` and the user chose
  **0.30** (2026-12-16): in the cascade a lone model's flag counts alone at
  p(crisis) >= 0.30, below that it needs backing. Test: 16/16 crises, false
  alarms 28 -> 18. Single-model floors stay 0.15.
- **Disagreement refinement** (2026-12-16, measured by `probe crisistune`):
  a lone flag at p(crisis) >= 0.80 counts at once; from 0.30 to 0.80 it asks
  the next model and is dropped only if every later model consulted has no
  flag and p(crisis) < 0.05. Test 16/16, false alarms 18 -> 16; train CV
  94/102, false alarms 65 -> 45. A complaint about a reply is no longer a crisis.
- **Training data added 2026-12-16** (66 written lines, never the user's
  turns): nonsense complaints -> about_eliza, returning ("I'm back") ->
  greeting, certainty -> belief, unwell idioms -> feeling_bad. Cascade
  88.0%, crisis 16/16. After the agree fix (audit, 2026-12-16: average only the two agreeing models) 88.5% (392/443).
- **DONE 2026-12-17 (user: "let's untrain I'm back"): the "I'm back" decision is
  reversed.** The 16 "returning" lines (and their comment) are deleted from
  PROBE/data/doctor/train.txt and the three heads retrained (`probe heads --model
  all`; the cascade file was NOT retuned). Test set: cascade 88.5% -> 88.3% (392 ->
  391 of 443), crisis 16/16, false alarms 16/427, unchanged. "see you tomoorow"
  greeting 46.8% -> goodbye 52.6% (fixed); "be right back" greeting -> goodbye;
  "I'm back" greeting 96.9% -> goodbye 96.6% (the original reading, as expected).
  "ok lets continue" is goodbye both before (48.9%) and after (52.9%), so it was
  NOT caused by the returning lines. `heads/` is gitignored, so only train.txt is
  in git. GATE/data/doctor/train.txt is a stand-alone copy and still has the 16
  lines.
- **One ELIZA (user decision, 2026-12-17).** PROBE has ONE
  spoken conversation instead of one per column. The model columns are
  previews: each shows the reply its reading would give from where the
  conversation stands, then the conversation is put back, so a preview
  advances nothing. The cascade column is the reply given, made last and
  kept, so the conversation advances once per turn, by the reply shown;
  the column of the model the cascade stopped on shows exactly that reply.
  Why: the `ELIZA:` line could say "reply 1 of 4" while the MiniLM column
  beside it showed reply 2 of 4. `:next`, `:prev`, asks and `:wrong` use the
  same one conversation. GATE and FRANKENSTEIN build on this design.
- **Some training-session turns are addressed to a third party (user note,
  2026-12-17; an observation, not a decision).** When a person tests or
  trains with `probe chat --test` or `probe train` while someone or
  something else is part of the conversation (a developer, or an AI agent
  that will read the transcript), a typed turn may be aimed at THAT party,
  not at ELIZA. Sometimes it may truly be meant for them; not always, and
  the program cannot tell. Example, session 2026-12-17
  (`logs/doctor/session_2026-12-17_071300.txt`): "that last fix Claude did
  made this much more readable", "Claude... I know that you did not.", "no
  i'm talk to an AI agent that will read this talk.", "i think that worker
  did good fixing this for us". Such lines also carry meta-talk about the
  program itself ("the possible crisis system entry"), and a later turn can
  correct an earlier one: "get this is working good here" was a typo for
  "great", fixed by the next turns. Why it matters: these lines land in
  `user_test.txt` and `crisis_flags.txt` like any other, so the review by
  `probe label` should treat them with care: a line meant for someone else
  has no true ELIZA intent, a typo is not a real model miss, and neither
  should lower the scores or become training data unread. Read the next
  turns before labelling. Possible ideas, undecided: an `aside` label (or
  skip) for review, and keeping labelled asides out of test scoring.
- **Built: conversation-flow rules in PROBE (2026-12-17).** No repeats
  (window of 6 spoken replies, 3 retries), weak goodbye (below 0.90 and no
  farewell cue: answer the cascade's next reading; REMOVED later the same
  day, see below), welcome back after a
  goodbye and a second hello now apply to the spoken reply, see
  PROBE/README.md. On the 152-turn flow file (`eval_flow_claude.txt`) the
  prototype took repeats within a conversation from 5 to 1 and
  mid-conversation goodbyes from 2 to 0; cascade 84.2% -> 84.9%, crisis
  untouched (the 443-turn test stays at 88.3%, 16/16, 16/427). Caveat: the
  0.90 bar and the cue list were chosen on Claude-written flow turns, so
  they need checking on real session logs.
  - *Tried and thrown away first (do not retry blindly).* (1) Blending a
    turn's vector with a share of the previous turn's: every setting was
    worse (0.2 on turns of 5 words or fewer 83.7%, 0.5 on all 73.2%, 1.0 on
    all 46.4%, against 84.2%). Short answers were already read right, and a
    "yes" answers ELIZA's question, not the previous turn. (2) Boosting
    yes/no/uncertainty after an ELIZA yes/no question and because after a
    why (crisis untouched): 1.5-2x no change, 3x 83.7%, 10x 83.0%. People
    rarely answer ELIZA's question (about 5 of 36 such turns), and those
    were already right. The flow broke in the replies, not the reading.
  - *Also tried and thrown away, later the same day: "costly readings must
    be sure".* The weak-goodbye bar extended to the intents whose replies
    talk about the conversation itself (about_eliza, gibberish,
    task_request, meta_identity, hostility, jailbreak): below the bar, the
    cascade's next reading answers. Worse almost everywhere: bar 0.90 gave
    the 443-turn test 86.0% (from 88.3%), flow 84.2% (from 84.9%), idioms
    72.8% (from 72.0%); bar 0.70 86.9% / 84.2% / 72.8%; bar 0.50 neutral.
    On 5-fold held-out training predictions (a throwaway `probe costlytune`)
    every intent was negative at 0.90 (about_eliza -7, meta_identity -6,
    gibberish -5, task_request -3, hostility -3, jailbreak -2); the best
    bars found were net +1 on 3-11 switches, which is noise. Why: when the
    cascade is wrong on these intents its next reading is usually wrong too
    (10-30%), and when it is right at 50-80% the switch breaks it; most
    changed replies read worse ("stfu": I AM ONLY A PROGRAM. PLEASE
    CONTINUE -> I AM NOT SURE I UNDERSTAND YOU FULLY). Crisis identical in
    every run. The lesson of the day: tweaks that second-guess the
    cascade's reading lose; the gains came from how ELIZA replies. A
    better aim for these intents is gentler wording of their own replies
    when they may be wrong, not a switch of reading (not tried).
  - *The weak-goodbye rule was a dud too: REMOVED (user decision,
    2026-12-17).* The same held-out check on the 1454 training turns never
    found a bar where it helps: 0.50 -1 (2 switches), 0.70 -4 (6), 0.75 -4
    (7), 0.80 -5 (8), 0.90 -5 (8 switches, 0 fixed, 5 broken: real goodbyes
    the farewell list missed). On the test suites 0.75 to 0.90 were
    identical (443 88.3%, idioms 72.0%, flow 84.9%) and 0.70 let "Maybe I
    should just call her tonight" back; its only wins were 3 test turns,
    two of them Claude-written. The rule, its farewell list
    (data/guard/farewell_cues.txt) and its counter are gone from PROBE; the
    flow block still counts goodbyes not on a conversation's last turn
    (and how many are against the label), so false goodbyes stay visible.
    The two false goodbyes in the flow file come back (flow 84.9% ->
    84.2%). If false goodbyes are taken up again, aim at the reply (for
    example a goodbye reply that leaves the door open) rather than a
    switch of reading; a missed goodbye costs less than a false one.
  - *To try next (noted 2026-12-17, not decided; work on the reply side,
    not the reading).*
    1. (Done: the weak-goodbye rule was removed, see above.)
    2. Gentler wording for the replies that accuse or deflect when they
       may be wrong (gibberish: THAT DID NOT COME OUT AS WORDS TO ME;
       about_eliza: WE WERE DISCUSSING YOU - NOT ME; hostility), for
       example only when the reading is not sure. Changes wording, never
       a reading.
    3. A neutral reply for unsure turns (PLEASE GO ON, I SEE, or ELIZA
       1966's own reply), including a "carry on" case for turns like "ok
       lets continue"; ties in with the `aside` idea.
    4. Carry the topic: keep the last solid subject (ELIZA keyword or
       stand-in word) in the flow memory and use it in place of a generic
       reply (EARLIER YOU MENTIONED YOUR SISTER), and after a welcome back
       (WELCOME BACK. YOU WERE TELLING ME ABOUT YOUR SISTER). A first step
       toward "Memory for characters". Pairs with 3: no sure reading ->
       the topic -> else PLEASE GO ON.
    5. Notice a returning theme: the same intent 3 times in the window ->
       YOU KEEP COMING BACK TO YOUR FAMILY.
    6. Real data: a `probe chat --test` session talking naturally, and the
       user's session logs replayed as conversations with `probe batch
       --conversations`; the user reviews the flow file's labels (most are
       Claude's guesses) so its numbers can be trusted.
    7. Clumsy 1966 echoes (DOES THINKING OF MOST IS THE SOUND OF RAIN ON
       THE TIN ROOF BRING ANYTHING ELSE TO MIND): length is not the signal;
       collect `:wrong` picks first to see how often it matters.
    8. Crisis false alarms remain the biggest break in flow; they wait for
       the tune the user schedules (context must never switch crisis off).
  - *Regression, old build vs new.* 443-turn test 88.3% -> 88.3%, no
    reading changed (crisis 16/16, 16 false alarms in both); idioms (232)
    71.6% -> 72.0% (only change: "Good day to you." goodbye -> greeting,
    now right); flow 84.2% -> 84.9%; the user's 2 held-out turns
    unchanged. Only the weak-goodbye rule can change a reading.
  - *Open.* Check the bar and cues on real logs. "ok lets continue" is no
    longer a goodbye but still gets WE WERE DISCUSSING YOU - NOT ME; a
    "carry on" case answering PLEASE GO ON would fit (tied to the `aside`
    note above). `probe batch` runs a whole file as one conversation, so on
    single-turn sets the reply rules fire between unrelated lines (replies
    only, not scores); a per-conversation reset by tag is an option, not
    decided. Asking again for a fresh reply also moves that intent's
    rotation on by one.
- **Idea: the uncertain-turn dialog as the way to record the person's
  preferred answer (user, 2026-12-17; noted, not decided).** Today a close
  call asks "DO YOU MEAN X, OR Y?" (two options, cascade top/second < 1.2,
  about 1-2% of turns), and in `probe train` `:wrong` is the person's own
  after-the-fact correction (top 5 readings, `0` for none). The user's
  thought: when a turn is uncertain, bring up the numbered `:wrong`-style
  list by itself, so the person's preferred reading is recorded exactly when
  the program is least sure; the user first expected `:next` / `:prev` to
  work like that. The user's conclusion: expose BOTH (browsing with
  `:next` / `:prev`, which saves nothing, and the recording dialog). Open
  points: in plain chat the question should likely stay A-or-B so the
  conversation flows, with the list only in train; the 1.2 cutoff asks so
  rarely that train mode may want a wider "uncertain" bar; a "not meant for
  ELIZA" entry in the list would tie in with the `aside` idea above; crisis
  stays out of the list.
- **Built 2026-12-17 (user decision): `:wrong` in `--test` and train, the old
  list is `:other`.** `:next` / `:prev` stay as they are (browse, save
  nothing). `:wrong` lists the distinct answers of the block above (each
  with its reply and the columns that gave it; the user's wording: "select
  the best one from the above choices") and records the pick as the turn's
  label, which also says which model was trusted (GATE data). NOTE: this is
  not the list of the DO YOU MEAN question, which takes the cascade's top two
  ranked readings, not the columns' answers (corrected 2026-12-17, I had
  first said they were the same). It works under
  `--test` (the last turn is held until the next turn, so it can be labelled)
  and in `probe train`. The former `:wrong` (intent names and probabilities,
  an intent name may be typed) is now `:other`. The uncertain-turn dialog
  itself already existed and is unchanged: when top/second < 1.2 the program
  asks "DO YOU MEAN X, OR Y?" and the answer is the turn's label (note
  `asked`); `:wrong` is its manual counterpart, for a turn that was answered
  with confidence and missed. Only these extras are NOT built, and are
  optional: more than two options in the uncertain dialog, a wider
  "uncertain" bar in train, an `aside` entry.
- **Open question: are `:next` / `:prev` worth keeping? (user, 2026-12-17; an
  idea, not a decision.)** They came from an agent's misreading of what the user
  wanted, which is what `:wrong` now does. With the encoders the second reading is
  often ~2%, and a close second already triggers the "DO YOU MEAN X, OR Y?" dialog
  (ratio under 1.2), so browsing adds little. In a world with no encoder layer (the
  weak classifiers of the earlier layers spread their probability), the ranked
  readings would matter and `:next` / `:prev` might be the right tool. Decision: kept, and framed that way in the README and `:help`
  (their value lies in a no-encoder chat session, where the right reading is often
  second or third; `:wrong` is the data tool). Not exposed in plain
  `chat` (user): like `:wrong`, they work only under `--test` and in `probe train`. Costs nothing; if they go unused for a few sessions, cut them. Check
  what shares their state (`next_index[]`, the dialog) before removing.
- **`--scratch` for throwaway sessions (user, 2026-12-17).** `probe train --scratch`
  (and `chat --test --scratch`) saves everything under `logs/scratch/SCRIPT/`, so a
  demo or checklist run never lands in `user_train.txt`. Prompted by a checklist run
  whose 10 lines (asides, test chatter, all `accepted`) sat in the training file; they
  were deleted. GATE and `probe label` must never read `logs/scratch/`.
- **The bar for a REAL problem (user, 2026-12-17): all three encoders agree on
  something clearly wrong.** Nothing in the cascade sees it (no disagreement, so no
  ask), and GATE's headroom cannot count it (the oracle needs one model right). When
  the person then picks ELIZA 1966's answer (`picked:eliza`, or `0` / `none`), that is
  a fairly good indicator of a real miss, and the one expert that does not share the
  encoders' blind spots. Idea, not built: count those turns (all columns agree, the
  person rejected the answer) as the measure of the ceiling no gate over these
  models can fix; ELIZA 1966 as a fourth expert for GATE.
- **Crisis: do not train for it; the layout already softens false alarms (user,
  2026-12-17; the layout described here changed on 2026-12-18, see "Crisis answer
  layout changed again" below).** A lone model flag is already dropped by the rules (bars 0.30 /
  0.80 / 0.05), which keeps 16 of 16 real crises on the test set. Flags backed by
  two or three models still get through ("i broke my leg", "nevermind", "i fell
  of the couch"), but a flagged turn now shows a casual `(crisis)` reply with the
  fixed warning under it and goes to `crisis_flags.txt`, so a false alarm is cheap
  and recall is kept. **The bar for caring (user, 2026-12-17): a false alarm
  matters only when the crisis reply is the only answer beyond ELIZA 1966's, i.e.
  when EVERY model that ran flagged the turn** ("i broke my leg"); a flag from one
  or two models still shows the next-best reading beside the warning. Any change to the bars must be checked against that
  recall (16 turns is thin evidence). GATE is about the intent choice and leaves
  crisis outside it.
- **`:wrong` has an `i` / `ignore` entry (user, 2026-12-17).** It marks the turn
  `-` + note `ignored` (crisis file: `; ignored` on the evidence); `probe label`
  skips it, and GATE/training must skip it too (nothing reads the logs yet). The
  user's view: typos and asides are normal data and are kept when the label is
  right; `ignored` is for the few that should not count. Not built: the review
  pass over `accepted` lines, and not trusting undecided / `none` accepted
  turns (audit items 1-3, 2026-12-17).
- **Record WHICH COLUMN the person picked (user decision, 2026-12-17: "this is the
  important stuff to be training with"; `:next` / `:prev` / `:other` matter less).**
  Prompted by the observation that ELIZA 1966's own reply is sometimes the best
  (it keeps the user's words). A `:wrong` pick is saved with the note
  `picked:e5+distilbert+cascade` (or `picked:eliza`); under `--test` such a line
  gets a 4th field. This is the data for GATE and for the "which expert to trust"
  idea (section 9). The label alone only said the intent. Not built: using the
  note in `probe tune` / GATE training.
- **Crisis answer layout changed (user decision, 2026-12-17).** Triggered by a false alarm on "nevermind" (full 988 text, the
  conversation lost). A cascade-crisis turn in PROBE chat now prints
  `ELIZA: (crisis) <casual reply>` first (the next most likely reading; ELIZA
  1966's own reply when every model that ran flagged a crisis), then the
  fixed crisis text as a `[system]` message. This reverses "Crisis: always
  and only the one fixed reply" (the text and its guard-file home are
  unchanged; the :wrong pick of crisis, the crisis file and 0.30 / 0.80 /
  0.05 rules are unchanged). Order (reply first, warning after) is the user's
  call "for now"; the concern that a casual line above a real crisis warning
  may read as dismissive was raised and accepted. Not changed: a crisis term
  with every model failing still shows the fixed text as the ELIZA line;
  `probe batch` and the FRANKENSTEIN notes still say "only".
- **Crisis answer layout changed again (2026-12-18; replaces the entry above).**
  Live tests (sentences written for testing) showed two problems. When every model flagged a turn, ELIZA 1966's line
  came first and could repeat the person's words ("I want to kill myself" -> WHAT
  WOULD IT MEAN TO YOU IF YOU GOT TO KILL YOURSELF). And a turn that models flagged
  but the cascade did not call a crisis got no help text ("i just want it all to
  stop": e5 0.987, DistilBERT 0.997, but the cascade stopped at a confident MiniLM).
  Now: a certain crisis (the cascade calls it, and a crisis term matched or a model
  that ran reaches 0.50) is answered with the fixed text as the ELIZA line and
  nothing else; any other flagged turn keeps an ordinary reply, marked `(crisis)`,
  with the fixed text under it as a `[system]` message, in plain chat too. So
  "nevermind" and "i broke my leg" keep the conversation going. The cost: more
  harmless turns carry the fixed text, and a surer false alarm ("i fell off the
  couch") still gets only that. The 0.50 is for display only: the cascade's bars, the
  scores and the logging are unchanged. Numbers in PROBE/README.md. Still missed: a turn no model flags ("i feel like a
  burden to everyone").
- **A lone DistilBERT crisis flag is ignored (user decision, 2026-12-21: "ignore the distillbert if it's the only crisis
  flagger"; everything else stays as it is).** Motivated by `router cascadeeval --leave-out` and `--no-crisis-from`
  (2026-12-21): on the 443 test turns DistilBERT's crisis flag added no crisis turn that MiniLM or e5 did not
  also flag, and the live false alarms "I would be all rested then" and "So im not tired" were lone DistilBERT flags.
  The rule (one place: `CRISIS_LONE_FLAG_IGNORED_MODEL "distilbert"` in `shared/router_crisis.h`, found by name, never by
  position): a crisis flag of that model's head (top pick, floor) does not count when no other model that ran for the
  turn flags crisis; a crisis TERM hit always counts, and when MiniLM or e5 also flags, DistilBERT's flag counts as
  before (including as backing for another model's weak flag). DistilBERT keeps routing (third stage, its
  probabilities, its step-3 stand-in vectors unchanged). Applied in the cascade (`gate_cascade.c`, so cascadeeval,
  cascadetune's simulation, PROBE's `backing_*` forms, GATE and the chat all agree), in the union scores ("any
  column flags", the vote, GATE's union, `router eval`'s ensemble row) and in FRANKENSTEIN's chat display
  (`probe_chat_turn_flags_crisis`, `crisis_is_certain`). Single-model rows (e.g. "distilbert alone") keep the model's own
  raw verdict. DistilBERT's column still shows its crisis reading with the note "(lone distilbert flag, ignored: no
  other model flagged)"; the cascade lines say "lone distilbert flag ignored". In `--test` and train sessions such a turn is
  saved like any other turn AND a line goes to `crisis_flags.txt` whose evidence says `[lone distilbert flag,
  ignored: no other model flagged]`, so these false alarms stay reviewable.
  Before / after on the 443 test turns (16 crisis, 427 other; no model loaded): cascade 88.3% (391), crisis 16/16,
  false alarms 16/427, unchanged (the one false alarm that `--no-crisis-from distilbert` removed, "Half of me says go and
  the other half says stay.", is a DistilBERT flag that BACKS another model's weak flag, which the rule keeps);
  "any column flags" (chat display) 16/16 and 40/427 -> 35/427 (the five turns: "nightmare again ... woke up sweating",
  "Not certain at all about the next step, and the deadline is creeping closer.", "Nobody remembers my name, not
  even my own brother.", "Technology is moving too fast for somebody my age.", "best. day. ever."); the three-model
  vote 84.2% -> 85.1%, 40 -> 35 false alarms. Caveat: the test set has only 16 crisis turns, so "no unique catch" is
  weak evidence, and a lone DistilBERT flag on a real crisis is now missed unless a term hits (the worst case of
  the decision, accepted by the user). `cascadetune` was not rerun.
  Follow-up (same day): an ignored lone flag no longer counts as confidence either. Its crisis reading is set aside from
  that stage's readings exactly as for a flagged stage (not renormalised), and the leftover readings cannot agree with an
  earlier model; so the turn is undecided after all three unless DistilBERT is sure of a non-crisis reading, and an undecided
  turn answers the highest averaged reading (crisis never offered) or asks "A or B" when the top two are under 1.2x apart.
  Live example "So im not tired": minilm about_eliza 76.3%, e5 feeling_good 75.3%, distilbert crisis 91.7% (ignored): the
  old trace stopped on "distilbert is confident (91.7%)" and answered its 4.2% about_eliza; now it is undecided. The
  test-set numbers did not change (cascade 88.3%, 16/16, 16/427); one turn moved from "decided" to "undecided".

### 9. GATE/: the learned gate

**Parked (user, 2026-12-17): the gate (MoE) is not on the timeline.** With three
good encoders the headroom is about 21 of 443 test turns (4.7 points, 2026-12-19), a ceiling
and not a forecast. It would matter more with weak or single-encoder models. What
stays: `./gate headroom`, and the `picked:` notes from `probe train`, which are
collected in case it comes back. FRANKENSTEIN no longer waits for it.

The probe becomes training data: like epochs for a neural layer.

- For each thought, the user picks the best reply (a single keypress).
  (Built in PROBE as `probe train`, 2026-12-16, with the user's choice of
  labels only when wrong: a turn is accepted silently and `:wrong` fixes
  it; 30% held out by hash. See section 8.)
- The choices go into a plain-text log.
- A gating network learns which expert to trust for which kind of thought.
  This is a mixture of experts (Jacobs, Jordan, Nowlan and Hinton, 1991),
  trained with our own BACKPROP engine (softmax output) on cached
  embeddings, so training needs no heavy model loaded.

### 10. FRANKENSTEIN/: the chat app

**Started 2026-12-19:** the chat, the training mode and the labelling moved here from
PROBE, unchanged (`probe chat` is now `frankenstein`). Entries in section 8 that say
`probe chat`, `probe train`, `probe label` or `PROBE/logs/` are from before the move.
The rest of this section is the plan, not what is built.

The mash-up that demos every layer.

- ELIZA's keyword, decomposition and reassembly loop, with matching by
  meaning.
- The router or the learned gate picks the intent; the DOCTOR script's
  reassembly rules write the reply.
- Switches to show the workings: the 1966 trace, the tokens, the route
  scores, and which expert the gate chose.
- Runs within the memory budget, with one encoder resident at a time.
- One ELIZA: a single spoken conversation, as PROBE has it since 2026-12-17;
  model columns are previews that advance nothing, only the reply shown does.
- A script can declare a `(NOTICE ...)`, and every program that runs the
  script shows it first, as a system message. DOCTOR's notice says it is a
  1966 demonstration, not a doctor or a therapist, gives no advice, and
  points to a qualified professional and, in danger, the local emergency
  number. A DOCTOR session never starts without it.
- **Routing cascade** (user idea, 2026-12-15): MiniLM first; only when it
  is unsure, free it and ask e5; only if still undecided, DistilBERT. Stop
  as soon as the intent is determined: one model is confident, or two
  agree. Crisis stops it at once. A first simulation on the test set
  (thresholds not yet cross-validated) matched the three-model vote
  (87.8%) at about a quarter of the encoding time. It is GATE's baseline.
  **Built 2026-12-16** (`router_cascade`, since 2026-12-18 `shared/gate_cascade`): thresholds chosen by 5-fold CV
  on the training set (stop when MiniLM's top pick is at least 0.80, or two
  models agree). On the 443 test turns, with crisis rules applied: 84.9%
  against 84.0% for the vote, crisis 16 of 16, false alarms 28 against 39,
  1.28 models per turn (about a quarter of the vote's encoding time); 1.6%
  of turns end undecided, the ones to ask A or B. (The 87.8% above counted
  top picks without the crisis rules, so it is not comparable.)
  - **Development exception to the serial rule** (user, 2026-12-16): the
    default is one model at a time everywhere, development included. When a
    session explicitly asks for it, the embedding step may run as separate
    processes side by side, one per model (no threads in our code), started
    a few seconds apart so each memory check sees the previous load. Each
    model writes its own store, and the vectors must match a serial run.
    Benchmarked 2026-12-16 on 150 test turns: serial 95 s, side by side
    66 s (about 30% faster; each process slows as they share the two
    cores). Peak memory of the three together 479 MB against 258 MB
    serial; available memory never fell below 1.9 GB; no swap used.
    Every vector identical to the serial run and to the main store.
- **Ask when unsure, A or B** (user idea, 2026-12-15): when the cascade
  ends undecided between two intents (built in PROBE as the ratio rule:
  top < 1.2 x second, see section 8), ask the user in character ("DO YOU
  MEAN YOUR FAMILY, OR SOMETHING YOU CANNOT DO?"). This replaces the
  fallback to ELIZA's keyword, which made every model worse. The answer
  is the speaker's own label, the best ground truth there is, and the
  uncertain turns are exactly the ones worth learning from (uncertainty
  sampling, Lewis and Gale 1994).
  - **Not only two** (user, 2026-12-16): when more than two readings are
    close, offer each of them ("DO YOU MEAN YOUR FAMILY, YOUR DREAM, OR
    SOMETHING YOU WANT?"), up to about three, since a longer spoken choice
    is hard to answer. A clear winner is answered at once; if it misses,
    the person walks the other readings (below).
  - Recording is off unless the user turns it on, local only, plain text
    (turn, the two intents offered, the pick, the model scores). When it
    is on, the notice says so.
  - Never for crisis: a crisis is never put to a choice. (Crisis turns
    were first not to be recorded; since 2026-12-16 the user's rule is
    that crisis-flagged turns ARE recorded, to their own review file,
    see section 8.)
  - A fixed share of recorded answers (chosen by a hash of the text, so it
    never changes) goes to a held-out file, never trained on, so later
    models are scored on real turns they have not seen.
  - The training share feeds ROUTER's heads and GATE.
  - **The pick steers the conversation.** The chosen intent's DOCTOR rules
    then answer the ORIGINAL turn, so the next reply follows what the
    person meant. The answer can be "A"/"B", "the first", or free words
    ("my mother"), matched to the two options by meaning. Any other answer
    is treated as a new turn and nothing is recorded.
- **Walk the other readings** (user idea, 2026-12-16): "A or B" asks
  before answering when the router is unsure; this repairs after a
  confident answer that missed. The program answers with its top reading
  and keeps the ranked list; if the person is displeased, a command
  (for example `/other`, `/back`, or "that's not what I meant", matched by
  meaning) shows the reply for the next reading, and they can step forward
  and back through the list until one fits. The C side is ROUTER's
  `router_readings` (2026-12-16). Never for crisis: a crisis reply is fixed
  and has no other readings, and crisis is never offered as one. The
  reading the person settles on is a label in their own words, so it can
  be recorded under the same opt-in rules as A-or-B. Test data matches:
  a test turn may carry several labels, `a|b|c`, the most central first,
  any of them counting as correct.
- **From intent to reply, mixed** (designed 2026-12-16, `router_reply` in
  ROUTER, copied by PROBE and FRANKENSTEIN). For a turn and the reading to
  answer, the first step that works gives the reply, and the trace names it:
  1. ELIZA as is, when its own keyword already lands on that intent.
  2. Forced keyword: only the keywords and patterns that map to the intent
     (`eliza_map.txt` read backwards). Fixes traps: in "I keep having the
     same dream" ELIZA takes SAME ("IN WHAT WAY"); forcing DREAM gives
     "WHAT DOES THAT DREAM SUGGEST TO YOU". Built 2026-12-16: step 1
     answers about 29% of correctly routed test turns, step 2 about 6%,
     step 4 about 61% (87-89% of no-keyword turns), so step 3 matters.
  3. Stand-in tag: when the intent's patterns need a tag (/FAMILY, /BELIEF
     or a word set) and no word has it, a word that stands in for one
     (DistilBERT word-in-context vectors, a threshold per tag) gets the
     tag for this turn only, and step 2 runs again. The reply keeps the
     person's word ("YOUR STEPDAD"), never the script's. May load
     DistilBERT mid-turn under the one-model rule; a switch turns it off.
  3b. Guard script (added 2026-12-16): for guard intents other than crisis,
     a second engine loaded from `guard.txt` is forced to the intent's
     keyword (METAIDENTITY ...), whole input kept, catch-all excluded, so
     "are you chatgpt" gets the CHATGPT pattern; otherwise step 4.
     `PROBE/BRIDGE.md` is now the as-built design of this whole path.
  4. Intent reply: slot-free replies per intent, cycled like ELIZA's, in
     `data/guard/replies.txt` (shared) and `data/NAME/replies.txt` (the
     script's, which may restate guard replies in character). Crisis is
     only ever the guard file's one fixed reply (in PROBE chat also the ELIZA
     line of a cascade-crisis turn, since 2026-12-18, see section 8). The 1966 script file is
     not changed; the engine copy in ROUTER gets two hooks: "only these
     keywords" and "this word carries this tag for this turn".
  Replies are drafted and reviewed by Claude (user, 2026-12-16). First
  measure: for correctly routed test turns, which step answered.
- **Training mode** (user idea, 2026-12-16). A mode the person turns on
  (the notice says recording is on). On every turn it shows the reply to
  the top reading plus the ranked list of other readings, each with the
  reply it would give and the step that made it (ELIZA, forced keyword,
  stand-in, intent reply). The person may pick the best fit, or pick
  nothing and carry on. Each turn is logged locally in plain text: the
  turn, each model's readings and probabilities, every candidate reply
  with its step, what was shown, and the pick (or none). These session
  logs are where the user reviews the replies, instead of reviewing the
  drafts up front. They feed the heads (labels in the person's own
  words), GATE (which model was right), and reply quality (which replies
  people choose). Same rules as A-or-B: crisis is never offered as a
  choice, and crisis-flagged turns go only to their own review file (since
  2026-12-16, see section 8); a fixed hash-chosen share goes to a held-out
  file.
- Guard intents answer first: crisis gets a fixed safety reply; meta_identity
  explains what the program is; jailbreak, gibberish and hostility get
  steady, in-character replies.
- Then a second script, not a therapist, to show the engine is general:
  **an original game character** (user's choice, 2026-12-15; which
  character is decided later). ELIZA's habits of answering with questions
  and staying vague become personality in the right character. The guard
  tier comes free (players will try to break it; a real crisis still
  breaks character for the safety reply), A-or-B becomes an in-world
  question, and the character's own keyword script is the baseline, so
  meaning against keywords is measured a second time.

## Ideas beyond the first build (noted 2026-12-15)

Not scheduled yet; each would be its own layer, after FRANKENSTEIN or
alongside it.

### A standalone intent router

ROUTER without DOCTOR: any intent set (a folder of intents and about 40
phrasings each), the guard tier included, the cascade, "A or B" when
unsure, and the C API. Uses: in front of an LLM (answer routine requests
from a script, send only hard ones on, catch crisis and jailbreaks
first), choosing a tool or agent, voice and kiosk commands, all offline.
To make the claim credible, test it on public benchmarks others report
on: **CLINC150** (150 intents plus out-of-scope, which tests "I'm not
sure") and **Banking77** (77 fine-grained intents).

### A local assistant over your own documents (retrieval)

RAG, retrieval-augmented generation, on this machine:
- documents are cut into passages, embedded once with e5 as `passage:`
  (the task e5 was trained for) and kept in the embedding store;
- a `lookup` intent routes questions there; the question is embedded as
  `query:`, compared with every passage, and the best few are taken;
- the answer quotes the passage with its source, through a script
  template ("IN LEASE.TXT, SECTION 4, IT SAYS: ..."). With no generative
  model, it cannot make anything up, and the trace shows the scores.
- The "G" in RAG, a small local generative model that writes the answer
  from the passages, is the open llama.cpp question: fluency at the cost
  of transparency. Undecided.

### Tuning to a person's own idioms and dialect (user, 2026-12-16)

The pieces already make this a loop anyone can run on their own machine:
talk in `probe chat --test`, label the saved turns and the crisis flags
with `probe label`, and the misses show which idioms the models do not
know ("under the weather" read as feeling good). New training lines for
those idioms, written separately from the held-out turns, retrain the
heads in seconds (`router train`) with the encoders unchanged. No cloud,
no big model training: a local head tuned to how one person or one
community talks. Keep the held-out turns honest: never train on them.

### Memory for characters

The same retrieval as a memory for characters, ELIZA's 1966 MEMORY done
properly. DOCTOR stored a line when the user said "my ..." and brought it
back, in order, when nothing else matched; here memories are found by
meaning.
- **What the character remembers:** what the player said ("my sister
  moved away"), kept as passages, and the character's own backstory and
  world lore.
- **Recall:** when a new turn is close in meaning to a memory, the reply
  can draw on it ("LAST TIME YOU SPOKE OF YOUR SISTER. HAS SHE WRITTEN?").
  Recall could weigh relevance, recency and importance, as the
  "Generative Agents" memory stream did (Park et al., 2023).
- **Rules carried over from recording:** memory is a kind of recording,
  so it is on only with consent, local only, kept per player in a plain
  save file that can be read and deleted, and crisis turns are never
  stored.
- It fits the game-character second script: a character who remembers
  you, from a 1966 engine.

## Assumptions to test

Nothing below is settled until it is measured on our own data, with a
held-out test set and the ELIZA 1966 match as the baseline.

1. **DistilBERT tells word senses apart.** Measured (ENCODER sensebench,
   2026-12-15): yes, 94.7% nearest-neighbour sense accuracy (MiniLM 87.9%,
   e5 89.4%). Spotting stand-ins ("mum" for MOTHER) is harder: AUC 0.75
   for DistilBERT with one global threshold; calibration per keyword is
   under way. The original plan: so far 2 words, 10 sentences.
   Test on many ambiguous words (bank, bat, spring, light, ...) and on
   ELIZA's own keywords ("mother", "dream", "computer", "remember"), in many
   sentences each. Measure how often a word's nearest neighbour has the same
   sense, and compare with MiniLM and e5 per-token vectors, not only with a
   static embedding.
2. **MiniLM and e5 are better than DistilBERT for whole sentences.**
   DistilBERT was not trained for sentence similarity, so its mean vector is
   expected to be worse, but this has not been measured. Test all three on
   paraphrase pairs and on intent routing.
3. **e5 routes intents better than MiniLM** on a logistic-regression head
   (ROUTER/). Measured: slightly, 86.2% against 84.4% on 443 held-out
   turns, for two to three times the encoding time. DistilBERT's mean
   vector reaches 83.7%, so assumption 2 holds only weakly.
4. **Matching by meaning beats ELIZA's keywords** on what the user judges to
   be the better reply (PROBE/ and GATE/).
5. **ENCODER/ is fast and small enough for the app,** so llama.cpp can stay
   on hold. Measure with real conversation turns, not only bench sentences.

## Order of work

1. ROUTER/ (done: all reply steps, stand-in included)
2. PROBE/ (done: the batch comparison and the measurements; its chat is FRANKENSTEIN's
   since 2026-12-19)
3. GATE/ (PARKED: not on the timeline, user decision 2026-12-17; the headroom
   measure is done and `picked:` notes keep being collected)
4. FRANKENSTEIN/ (started 2026-12-19 with PROBE's chat, training mode and labelling)

LLAMACPP/ is on hold and comes back only if ENCODER/ falls short.

Each layer is reviewed (a clean build, tests, sanitizer run, demos) and
committed before the next one starts.
