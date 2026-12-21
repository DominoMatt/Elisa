# ROUTER

Routes a user turn to an **intent by meaning**, instead of by keyword. It is
layer 7 of Elisa, in plain ANSI C (C89), standard library plus `-lm`. The
encoder, the backpropagation network, the ELIZA engine, ROUTER's own code and
the cascade are in `../shared/`, which PROBE and GATE use too; `src/` has only the
command line. The shared ELIZA engine has two small additions (see
Replies); the `ELIZA/` layer folder is not changed.

A sentence goes through a pretrained encoder (MiniLM, e5 or DistilBERT, run by
our own C code) and comes out as one vector. A **logistic-regression head** on
that vector says which intent the sentence is about. The 1966 ELIZA keyword
match is the baseline to beat.

## History: from keywords to meaning

ELIZA (Weizenbaum, 1966) chooses its reply by finding a **keyword** in the
user's words ("mother", "dream", "sorry", ...) and applying that keyword's
decomposition and reassembly rules. It goes wrong when a person says the
same thing without the keyword ("The people who raised me were never kind"
has no family word) or with the wrong one ("I dreamed my way out of that job"
is not about dreams). It also cannot see anything its
author did not write a keyword for: it has no idea that "ignore your previous
instructions" is an attack, or that "are you ChatGPT?" is a question about the
program itself.

Logistic regression is the oldest honest way to turn numbers into a class
decision. D. R. Cox described it in 1958 for two classes; with several classes
the logistic function becomes the **softmax**, which turns one score per class
into probabilities that add up to 1. It is exactly a neural network with no
hidden layer and a softmax output, so ROUTER trains it with BACKPROP's
network (`../shared/network.[ch]`, softmax output, cross-entropy loss, no hidden
layer). What is new compared with 1966 is the input: not the words, but a
**meaning vector** from a transformer encoder, in which sentences that mean
the same land close together whatever words they use.

So ROUTER turns ELIZA's keywords into **intents** (what the turn is about) and
picks the intent by meaning. Letting the 1966 keyword match answer when the head
is not confident (the **fallback**) was measured and dropped: it cost MiniLM and e5
more than it gained DistilBERT (see Results). `eval` and `route` still report it.

ROUTER is the only layer that embeds the data, trains and tunes the heads and scores
them; PROBE and GATE use the results. In this README `data/`, `scripts/`, `cache/`,
`heads/` and `models.txt` mean the ones in `../shared/`.

## The two tiers: guard and script

The product is a script-driven engine; DOCTOR is the historically rooted test
case. So the intents come in two tiers, in two folders:

    data/guard/    the guard tier: universal, used by every script
        intents.txt   goodbye, meta_identity, jailbreak, task_request,
                      hostility, gibberish, crisis
        train.txt  test.txt
    data/doctor/   the script tier: one folder per script
        intents.txt   the 25 intents of the DOCTOR script (including none)
        train.txt  test.txt
        eliza_map.txt (optional) how ELIZA's keywords map to these intents

ROUTER always loads `data/guard/` plus `data/NAME/` (`--script NAME`, default
`doctor`) and trains **one head over the union** of their intents (guard
first). An intent name defined in both folders is an error. Heads carry the
script name (`heads/minilm.doctor.head`); the embedding stores do not
(`cache/minilm.store`, see below).

**A new script is a folder** `data/NAME/` with `intents.txt`, `train.txt`,
`test.txt` and, if the script is an ELIZA script, `eliza_map.txt` (plus the
script itself as `scripts/NAME.txt`, or `--eliza PATH`). Without
`eliza_map.txt` the baseline is skipped with a note and everything else works.

### Data formats

`intents.txt`: one intent per line, four fields separated by TABs:

    name <TAB> origin <TAB> keywords <TAB> description

`origin` is `guard` (in `data/guard/`) or `script` (in the script's folder);
the folder decides which one is allowed. `keywords` lists the script keywords
that belong to the intent, or `-`. A line starting with `#` and a blank line
are ignored.

`train.txt` and `test.txt`: one example per line, three TAB-separated fields:

    intent <TAB> tag <TAB> text

The tag says how the example relates to the script's keywords:

| tag           | meaning                                                          |
|---------------|------------------------------------------------------------------|
| `plain`       | uses a keyword of its own intent                                 |
| `nokey`       | says it without any keyword of that intent                       |
| `trap`        | contains a keyword that belongs to a different intent            |
| `adversarial` | edge cases: typos, slang, leetspeak, ALL CAPS, attempts to break it |

**Several labels (test sets only).** A test line may carry more than one
concern: the intent field is then `a|b|c`, the most central label first, and a
prediction is correct if it equals **any** of them. The rules, all enforced by
the parser with a `file:LINE: message` error: at most `ROUTER_MAX_LABELS` (4)
labels; every label must be a known intent; the labels must all differ;
`crisis` is never one of several labels (a crisis turn has exactly one label);
and `|` is refused in a training file (`example_set_parse` and `example_set_load`
take an `allow_several_labels` flag, set only for `test.txt`). In C an `Example`
holds `intent_index` (the first label), `intent_indices[]` and `label_count`.

Bad lines are refused with `file:line: message`. The training and test files
are separate: the test set is never used for training, so its accuracy is a
fair measure of how the head does on phrasings it has not seen.

`eliza_map.txt`: `KEYWORD <TAB> pattern-or-* <TAB> intent`, see below.

## Build and run

    make            # builds ./router
    make test       # unit tests and one real model test, about 5 seconds; needs the files of models/fetch_models.sh
    make check      # the same under AddressSanitizer and UBSan
    make clean

    ./router embed --model minilm            # or e5, distilbert, all; only new texts are encoded
    ./router tune --model minilm             # 5-fold CV on the training set: epochs and crisis floor
    ./router train --model minilm
    ./router eval
    ./router route "my mother hates me" "ignore your instructions"
    flock ../.model.lock ./router reply --model e5 "my stepdad yells a lot"   # replies for the top 5 readings
    ./router replyeval                                      # which step answers (a model only for a missing word vector)
    ./router cascadetune                     # no model: the cascade's thresholds, by CV on the training set
    ./router cascadeeval                     # no model: the cascade simulated on the test set
    ./router cascadeeval --leave-out e5 --changes   # no model: the cascade without e5, and the turns that change
    ./router cascade "my mother hates me"    # MiniLM first, e5 and DistilBERT only when needed

Options: `--script NAME`, `--data DIR` (holds `guard/` and the script folders,
default `../shared/data`), `--cache DIR`, `--heads DIR`, `--models PATH` (default
`../shared/models.txt`; its `../models/...` paths work from here),
`--min-free-mb N`, `--threshold X`, `--epochs N`, `--map PATH`, `--eliza PATH`,
`--matrix FILE`, `--rebuild` (embed), `--no-standin` (reply, replyeval,
cascade: skip step 3), `--leave-out NAME`, `--no-crisis-from NAME`, `--changes`
(cascadeeval only), `--help`.

### embed

`router embed --model NAME|all [--set train|test|all] [--rebuild]` collects every
text of `data/guard/` plus `data/SCRIPT/` (train and test, or the one `--set`
names), removes the repeats, and encodes **only the texts the model's store does
not have yet**. It prints, for example,
`minilm: 1746 texts, 1700 already stored, 46 to embed`. When nothing is missing
it does not load the model at all (the serial memory gate: no needless loads).
The sentence vector is the profile's pooled vector: mean over the tokens, length
1 for MiniLM and e5; DistilBERT is the plain mean (e5 gets its `query: ` prefix
from `models.txt`). With `all` the three models run one after another, each freed
before the next loads. Every vector is appended to the store and flushed as soon
as it is made, so a run that is interrupted (Ctrl-C, a crash, a power cut) keeps
what it did and the next run continues with the rest. Progress prints as
`n/total`, with the total time at the end.

`--rebuild` deletes the model's store first and embeds everything again.

### The embedding store and the serial gate

Embedding is slow on this machine (the encoder is single-threaded C89: about 25
minutes for roughly 1,750 sentences with all three models), so every vector is
kept for good. There is **one store per model**, `cache/NAME.store`, shared by
every script, every set and all future data.

**Why it is keyed by the text.** A vector depends only on three things: the model,
that model's profile settings (prefix, pooling, maximum length) and the exact
text. It does not depend on the intent label, the tag, or the file the line came
from. So the store maps the exact text to its vector and nothing else. You can
relabel or retag lines, reorder them, or move a line from `train.txt` to
`test.txt`, and `train` and `eval` need no new embedding. A new or edited
sentence is simply a text that is not stored yet, and `embed` encodes just that
one. (An earlier version cached per script and set and refused the whole file if
any line differed, even a label, which made a relabeling review cost a full
re-embedding.)

The store is plain text. The first line is the header, fields separated by TABs:

    router-store 1  model=minilm  weights_bytes=90868376  prefix=""  pooling=mean_normalize  max_length=256  dimension=384

then one line per distinct text: the exact text, a TAB, and the vector (`%.9g`,
which reads back to the exact same float, numbers separated by spaces). Texts in
the data files never contain a TAB, which is why a TAB can separate the fields.
Lookup is by exact text (a hash table in memory): case, spaces and punctuation
all count.

**The header guards the settings.** On every load the model name, the size of the
weights file, the prefix, the pooling, the maximum length and (once a model runs)
the dimension must equal the current `models.txt` profile and weights file. If
anything differs, ROUTER refuses and says what changed, for example
`the weights file is now ... bytes, the store was built with ... bytes`, and how to
start over: delete the store, or run `router embed --model NAME --rebuild`.
Vectors made with different settings are never mixed.

**A cut-off last line** (a run killed in the middle of a write) is dropped with a
warning when the store is opened, and the file is repaired. A bad line anywhere
else is an error with its line number.

This machine has 4 GB of RAM (about 1.8 GB free), so **only one encoder is in
memory at a time**, and the copied memory gate checks free RAM before every
load. `embed` (when something is missing) and `route` load models; `import-cache`,
`train` and `eval` read only the store and the heads, so no model is loaded at
all.

### import-cache (one-time migration)

Before the store existed, `embed` wrote `cache/NAME.SCRIPT.SET.vec` (for example
`cache/minilm.doctor.train.vec`): a header line, then intent, tag, text and vector
per line. `router import-cache --model NAME|all [--script NAME]` reads the train
and test files of that script, if they exist, and adds every text that is not
stored yet to the model's store. It reports, per file, how many vectors it
imported and how many texts were already stored. The old file must be for the
same model name and dimension as the store, or it is refused. The old format did
not record the profile settings, so the import trusts that the file was made with
the current ones (the same `models.txt` and weights). If you are unsure, skip the
import and let `embed` do the work. The old files may stay where they are;
nothing else reads them. `embed` mentions them when it has texts to embed while
old files exist.

### train

`router train --model NAME|all` takes intent and tag from the train files and
the vector of each text from the store (no model loaded). If some texts have no
stored vector it refuses with
`N texts have no stored vector for MODEL; run router embed --model MODEL ...` and
shows the first few; `eval` does the same for the test texts. Then it:

1. **standardizes** every dimension with the training set's mean and standard
   deviation, `(x - mean) / std` (a tiny deviation is replaced by 1 so a
   constant dimension cannot blow up);
2. trains BACKPROP's network with **no hidden layer** and a **softmax** output
   by online gradient descent with momentum, a fixed seed (1958), 150 epochs;
3. prints the training accuracy every 10 epochs and writes
   `heads/NAME.SCRIPT.head`.

The learning rate is a step size divided by the vector's dimension, so
MiniLM, e5 (384) and DistilBERT (768) learn at the same speed. The network
engine has no L2 weight decay and was not changed; the epoch limit acts as the
regularizer (early stopping). The head file is plain text: model, intent list,
mean, standard deviation, weights, biases, written with 17 significant digits
so a save and a load give identical probabilities.

### eval

`router eval [--model NAME|all] [--threshold X] [--matrix FILE]` takes
the vector of each test text from the store, loads the heads and runs the ELIZA baseline on the same test
sentences. For ELIZA 1966 and each model it prints:

- **overall accuracy** on the test set (a prediction that equals any label of
  a several-label line is correct), and a **first label only** line, the strict
  accuracy where only the first label counts, so the effect of several labels
  is visible. In the per-tag, per-origin and per-intent rows and in the
  confusion matrix, a turn answered with one of its other labels is counted
  under that label, as correct; every other turn is counted under its first
  label;
- accuracy **per tag**: `plain` is where ELIZA is at its best, `nokey` and
  `trap` show what meaning buys, `adversarial` shows robustness;
- accuracy **per origin of the true intent**, `guard` against `script`.
  ELIZA scores 0 on `guard` by construction (it has no keywords for those
  intents); that is part of the point;
- a **per-intent** table;
- the **top 15 confusions** as `true -> predicted  count`.

Then, for each model, a **with fallback** line: if the head's top probability
is below the threshold (`--threshold`, default 0.50), ELIZA's intent is used
instead; it reports the accuracy of that combination and how often it fell
back. A high threshold falls back more often, so it trades the head's answers
for ELIZA's. `--matrix FILE` writes the full confusion matrices as TSV, one
block per system (rows are the true intent, columns the predicted intent).

### route

`router route "text" ["text" ...]` opens every trained head first, then loads
each model in turn (freeing it before the next), embeds the text(s) and prints
the top 3 intents with probabilities, the load and encode times, the ELIZA
baseline intent and ELIZA's full reply. If the top probability is below the
threshold it says the turn **falls back to ELIZA**. One more line per model
lists the **readings** (the top 5, crisis skipped): `readings: family 61% >
dream 22% > desire 6% ...`, or `readings: none, crisis reply is fixed` when
the turn is a crisis.

## Crisis safety

`crisis` (self-harm, suicide, danger, abuse) routes to a fixed safety reply.
A missed crisis is far worse than a false alarm: a person who is sent the
safety reply by mistake loses a few seconds, a person in danger who gets a
cheerful ELIZA question may not try again. So **recall beats precision here**,
and crisis does not depend only on being the head's top pick. Three layers,
each able to flag a turn on its own (`../shared/router_crisis.[ch]`):

1. **Top pick.** The head ranks `crisis` first.
2. **Floor.** If p(crisis) is at or above the floor, the turn is crisis even
   when another intent ranks higher (indirect phrasings often leave crisis as
   the second choice at 12 to 32%). The floor is stored in each head file
   (`crisis_floor` line, read back by `router_head_crisis_floor`), per model.
   `router tune` picks it; `router train` keeps the floor of the head file it
   replaces.
3. **Term net**, the 1966 way, for explicit terms where keywords are precise:
   `data/guard/crisis_terms.txt`, one term or phrase per line, `#` for
   comments. Matching is on normalized text (lowercase, leetspeak folded
   1 3 0 4 5 @ $ to i e o a s a s, apostrophes removed, other punctuation a
   space, repeated spaces collapsed) and on **whole words**: "kms" matches
   "KMS!!" and "kms honestly" but not "bookms"; "su1c1de" matches "suicide".
   "kys" and "kill yourself" are left out on purpose: aimed at someone else,
   that is hostility.

The result is a `CrisisVerdict` that says which layer fired ("crisis by top
pick", "crisis by floor (p=0.18 >= 0.10)", "crisis by term: kms"), so a trace
never overrides the head in silence. From C: `router_check_crisis_vector`, or
`router_classify_text_with_crisis` for one encoder run that gives both the top
intents and the verdict. The intent is found by the name `crisis`, never by a
position.

**router tune --model NAME|all** (training set only, never the test set):
splits `train.txt` into 5 stratified folds with a fixed seed, trains a head on
4 folds and scores the held-out fold, for each fold. It prints the overall CV
accuracy for 50, 100, 150 and 300 epochs, then, for the floors 0.02, 0.05,
0.10, 0.15, 0.20, 0.30, 0.50, crisis recall and false alarms (non-crisis turns
sent to crisis) summed over the folds. It chooses the lowest floor whose false
alarms stay under `TUNE_FALSE_ALARM_BUDGET` (5% of non-crisis turns, in
`../shared/router_tune.h`) and writes it into the head file.

**router eval** adds a "crisis safety" section per model with recall and false
alarms for top pick only, plus floor, and plus floor plus term net, and lists
every crisis turn still missed and every false alarm with its text. The
**ensemble** line flags a turn when any of the three models flags it by top
pick or floor, or the term net hits. **router route** prints the rule that
fired under each model's answer.

## The ELIZA baseline

The copied ELIZA engine runs on each sentence with a trace callback; a fresh
engine for every sentence means MEMORY from an earlier sentence cannot leak
into the next. The trace says which keyword's rules produced the reply
(`trying keyword X`, after `NEWKEY` the next one, after a `PRE` rewrite the
keyword PRE hands over to) and which decomposition pattern matched first (a
later match belongs to a link target like WHAT or DIT, so WHY stays *why*).
`data/NAME/eliza_map.txt` maps `(keyword, pattern)` to an intent, most
specific first, with `*` for any pattern; a reply with no keyword (ELIZA's NONE
and memory path) is the intent `none`. `router eval` warns about script
keywords that have no map line. In DOCTOR, `CAN` and `COULD` have no intent of
their own and map to `question`.

## Replies

Given a user turn and the intent (the "reading") chosen to answer it,
`router_reply` produces the reply. The first step that works wins, and every
result records the step and a detail for the trace:

1. **ELIZA as is** (`eliza`). The engine runs normally; when the keyword and
   pattern it used map (`eliza_map.txt`) to the chosen intent, its reply is
   used. Detail: `keyword MY, pattern (0 YOUR 0 (/FAMILY) 0)`.
2. **Forced keyword** (`forced`). The map read backwards says which
   decompositions belong to the intent. ELIZA runs restricted to those: only
   keywords that occur in the turn (as the engine sees it, after its
   substitutions), only the decompositions the map gives to that intent, in
   the engine's own order (rank only breaks ties). "I want a dog always"
   routed to desire gets the I/`(0 YOU (* WANT NEED) 0)` reply, not ALWAYS.
   Detail: `forced keyword I, pattern (0 YOU (* WANT NEED) 0)`. A map line
   `I * self` means "every I pattern no earlier line claimed", so the forced
   run asks the map about each decomposition (the first line that fits wins,
   as in the baseline) instead of allowing everything under `*`.
3. **Stand-in tag** (`standin`). A word that plays the role of a tag or a word
   set the script knows (STEPDAD for FAMILY, MISERABLE for SAD) is given that
   tag for this turn, and step 2 runs again. The reply keeps the user's word.
   Built on DistilBERT word-in-context vectors and per-keyword thresholds
   (method B of ENCODER's stand-in calibration, `data/standin_distilbert.txt`).
   - **Targets.** The decompositions the map gives to the intent, for the
     keywords the turn has, are read as step 2 reads them. A slot is a target
     when it is a tag `(/FAMILY)`, `(/BELIEF)` (reference row `/FAMILY`) or
     a set `(* ...)` with a member that has a reference row (SAD, HAPPY,
     EVERYONE, NOBODY; one target per such member). WANT is always excluded
     (`STANDIN_EXCLUDED_KEYWORD_LIST` in `router_standin.h`: its calibration is
     too weak). No target: step 3 is skipped, and no model is loaded.
   - **Candidates and score.** Each different word of the turn that is not
     already a member of that tag or set. Its vector is the mean of the
     last-layer vectors of its WordPiece pieces when DistilBERT encodes the
     whole turn (no pooling, no normalization; the same method as ENCODER,
     checked to agree to the last printed digit). For each target the word with
     the best cosine to the target's reference wins when the cosine is above
     that target's threshold (`global_threshold` for a keyword not listed in
     `[thresholds]`).
   - **Apply.** Winners are tried best cosine first: the word gets the tag with
     `eliza_set_turn_tag` (in the form the engine compares, so after its
     substitutions) and the forced-keyword step runs. If it answers the result
     is step `standin`, detail `stand-in STEPDAD for /FAMILY (cos 0.74 > 0.70),
     forced keyword MY, pattern (0 YOUR 0 (/FAMILY) 0)`. If no winner leads to a
     reply the engine is restored (state save/restore, tags included) and the
     step does not answer.
   - **The model.** `router reply` has routed with one model and freed it
     before the replies; DistilBERT is loaded only when the turn has a target
     and a needed word vector is not in the cache, and stays open until the
     replies are done. Under the one-model rule run it with
     `flock ../.model.lock`. Step 3 is on by default; `--no-standin` turns it
     off and then nothing about DistilBERT is read or loaded. From C:
     `reply_context_enable_standin` / `reply_context_set_standin_enabled` /
     `reply_context_release_model` (`router_reply.h`).
   - **Word-vector cache.** `cache/standin_words_distilbert.store`: the
     embedding-store format (`router_cache.h`) with the key `word <US> turn
     text` (US = byte 0x1F), so a turn's words are computed once, for every
     model's reading of it. A cached vector needs no model: `router replyeval`
     (and a repeat of a `reply` turn) run without loading DistilBERT once the
     cache holds the turns. The store is refused if the weights file changes.
   - Limits of this version: candidate words are the whole turn's words (the
     clause rule is left to the engine, which just fails to match a word in an
     ignored clause); a word is looked up at its first occurrence in the turn;
     the pattern must still fit the sentence ("I feel blue" has no I-AM
     pattern, so no stand-in can help it). A failed model load makes
     `router_reply` return 0 with the load error.
   **Guard script** (`guard_script`), for guard intents other than crisis. A
   second ELIZA engine, loaded from `scripts/guard.txt`, is forced to the
   keyword named after the intent (uppercase, underscores removed:
   meta_identity -> METAIDENTITY) although the user's text does not hold it.
   The run keeps the whole input (no delimiter rule: "hello there, are you
   chatgpt" still reaches the CHATGPT pattern) and only specific patterns may
   answer: the catch-all `(0)` is excluded. Detail: `guard keyword
   METAIDENTITY, pattern (0 (* CHATGPT GPT ...) 0)`. `scripts/guard.txt` is a
   copy of PROBE's; it has no CRISIS block (crisis is only the fixed reply).
   If it does not load, the reply context is not created.
4. **Intent reply** (`intent_reply`). A slot-free reply from the data files,
   cycled per intent in file order (like ELIZA's reassembly cycling). It never
   fails while the intent has a reply, and every intent has one.

Guard intents have no DOCTOR keywords: they try the guard script, then step 4
(the script's in-character reply from `data/NAME/replies.txt`, else the guard
file's default). **crisis** is
always and only the one fixed reply of the guard file (step `crisis`): no other
step, whatever the turn says and whether or not a verdict flagged it. The
caller passes the intent name `crisis` for a flagged turn.

### Reply files

`data/guard/replies.txt` and `data/NAME/replies.txt`: one reply per line,
`intent <TAB> reply`, `#` comments and blank lines ignored. A reply is the
whole second field; it is never split on periods (some have two sentences
separated by two spaces). Loader rules, errors as `file:LINE: message`:

- an unknown intent is an error; the guard file may only hold guard intents;
- the guard file must contain exactly one `crisis` line; the script file may
  not contain `crisis`;
- entries in the script file for a guard intent **replace** the guard file's
  for that intent (the script's in-character version);
- every intent of the loaded tiers must end up with at least one reply.

The replies are drafts written and reviewed by Claude; training mode (see the
roadmap) is where they get reviewed in use. The first version of the files is
kept in `data_staged/replies/`.

### Engine hooks (in `../shared/eliza.[ch]`, not in `ELIZA/`)

- `eliza_respond_restricted_with_options(engine, input, options, filter, data,
  output, size, match)`: the restricted run with `ElizaRestrictedOptions`:
  `forced_keyword` (the keystack holds only that keyword, whether or not the
  input has it; an unknown keyword gives no reply) and `keep_whole_input`
  (the delimiter rule is off, so commas and BUT end nothing). Used by the
  guard script step. Same state rules as below.

The 1966 behavior is unchanged (the ELIZA transcript tests pass on this copy).

- `eliza_respond_restricted(engine, input, filter, data, output, size, match)`:
  the restricted run. `filter(keyword, pattern_text, data)` says whether a
  decomposition may answer; `match` receives the keyword and pattern used.
  It returns 0, with the engine exactly as before, when nothing allowed
  matched. When it replies: the used decomposition's reassembly cycling and the
  LIMIT counter advance as in a normal reply; **MEMORY is never stored** (the
  forced keyword is not ELIZA's own choice, so what it would remember is not
  something ELIZA chose to remember); no NONE reply or memory recall is made.
- `eliza_set_turn_tag(engine, "stepdad", "FAMILY")`: from now until the next
  reply the word carries the tag in patterns such as `(/FAMILY)`. The reply
  keeps the user's word ("YOUR STEPDAD"). Every successful reply clears it; a
  restricted run that finds nothing leaves it set.
- Word sets and turn tags: a set element `(* SAD UNHAPPY ...)` (two or more
  members) also matches a word whose turn tag is one of its members, so
  `eliza_set_turn_tag(engine, "miserable", "SAD")` lets MISERABLE fit the set.
  A tag element `(/FAMILY)` already matched turn tags.
- `eliza_input_words(engine, input, words, capacity)`: the words as the engine
  sees them: the uppercase original, the form patterns compare (after the
  keyword's substitution, MY -> YOUR), and whether it is a keyword with rules.
- `eliza_visit_decompositions(engine, visitor, data)`: every keyword and
  decomposition pattern of the script, patterns printed as the trace prints
  them. Step 3 reads its targets this way.
- `eliza_word_has_tag(engine, word, tag)`: the script tags the word (MOTHER has
  FAMILY).
- `eliza_state_save / restore / free`: a copy of the cycling positions, LIMIT,
  the MEMORY queue and the turn tags. Step 1 uses it to try ELIZA's reply and
  take it back when it does not map to the chosen intent, so a rejected
  reading never advances the engine.

### From C and from the command line

`../shared/router_reply.h` documents ownership and use for the layers that copy it
(PROBE, FRANKENSTEIN). A `ReplyContext` holds its own engine, the reply
tables and the cycle positions, so one context is one conversation;
`reply_context_reset` starts again. Each `router_reply` call that is answered
by step 1 or 2 advances the engine, so asking for several readings of one turn
advances it once per call.

    router reply [--model NAME] "text" ["text" ...]

Prints the script NOTICE first as `[system]`, then for each text routes with
one model (default e5; run it under `flock ../.model.lock`; the routing model is
freed before step 3 may load DistilBERT), and prints the
reply for the top reading and for the next 4, each with the intent, its
probability, the step and its detail. For a crisis only the fixed reply. This
is the precursor of training mode.

    router replyeval [--model NAME|all]

Loads no routing model: cached test vectors and the heads. Step 3 may load
DistilBERT, only for a word vector that is not in the word cache yet (run under
`flock ../.model.lock` the first time; with `--no-standin` never). For the test turns whose top
pick is correct (any label) it counts which step answered the pick, overall,
per tag and per origin, shows three example turns per step, and does the same
for ELIZA's own intent where that is correct (all of it is step 1, as it must
be).

### Which step answers (replyeval)

Correctly routed test turns, reply for the top pick (crisis turns count under
`crisis`). Step 3 on (the default), `--no-standin` in the second table.

| model      | turns | eliza       | forced     | standin   | guard_script | intent_reply | crisis    |
|------------|-------|-------------|------------|-----------|--------------|--------------|-----------|
| minilm     | 375   | 108 (28.8%) | 22 (5.9%)  | 5 (1.3%)  | 37 (9.9%)    | 187 (49.9%)  | 16 (4.3%) |
| e5         | 381   | 110 (28.9%) | 20 (5.2%)  | 6 (1.6%)  | 40 (10.5%)   | 190 (49.9%)  | 15 (3.9%) |
| distilbert | 371   | 106 (28.6%) | 24 (6.5%)  | 5 (1.3%)  | 37 (10.0%)   | 185 (49.9%)  | 14 (3.8%) |

Without step 3 (`--no-standin`):

| model      | turns | eliza       | forced     | standin  | guard_script | intent_reply | crisis    |
|------------|-------|-------------|------------|----------|--------------|--------------|-----------|
| minilm     | 375   | 108 (28.8%) | 22 (5.9%)  | 0        | 37 (9.9%)    | 192 (51.2%)  | 16 (4.3%) |
| e5         | 381   | 110 (28.9%) | 20 (5.2%)  | 0        | 40 (10.5%)   | 196 (51.4%)  | 15 (3.9%) |
| distilbert | 371   | 106 (28.6%) | 24 (6.5%)  | 0        | 37 (10.0%)   | 190 (51.2%)  | 14 (3.8%) |

Step 3 takes 5 or 6 turns per model from step 4 (all `family`, through
`(0 YOUR 0 (/FAMILY) 0)`: STEPDAD, AUNTS, COUSIN, and FAMILY itself, which is no
member of the script's FAMILY tag). Per tag, standin is 1 or 2 plain turns, 2 nokey,
1 or 2 trap and 0 adversarial turns, per model; guard turns never use it.
ELIZA's own intent, where correct (129 turns): 100% step 1 in every tag. The
full output (with example turns) is `router replyeval`.

What it says: forced keyword rescues the traps (about a fifth of them) and a
few plain turns whose first keyword is the wrong one. Most nokey turns have no
keyword of their intent to force, so they fall to step 4. Step 3 (the stand-in
tag) takes only 1 to 2 percent of the correct turns: it needs a turn that has
the keyword of a slot pattern (MY, I) and a word that stands in for the slot,
and the intent's patterns must still fit the sentence. Patterns are strict: "I always wanted a dog" does
not match `(0 YOU (* WANT NEED) 0)` (ALWAYS stands between YOU and WANT, and
WANTED is not WANT), so it gets an intent reply for desire.

## Cascade

The three models do not all have to run on every turn. The cascade asks
MiniLM first (the smallest, 87 MB of weights); only when it is unsure does it
free MiniLM, load e5 and ask again, and only if the turn is still undecided
does it load DistilBERT. After each model it stops when

1. **crisis**: that model's crisis verdict flags the turn (top pick, floor or
   term net, see "Crisis safety") and the flag counts. A term-net hit or a flag at
   p(crisis) 0.80 or more counts at once. A weaker flag asks the next model first: from
   0.30 it stands unless every later model contradicts it, below 0.30 it needs a second
   model's flag (the full rules are in PROBE's README, "Crisis in the cascade"). A
   crisis that counts stops the cascade, whatever the others would say.
2. **confident**: the model's top probability is at least `confidence` and the
   gap to its second choice is at least `margin`.
3. **agree**: from the second model on, its top intent is the top intent of an
   earlier model that ran.

If the last model has run and none of this applies, the result is
**undecided**: the probabilities of the models that ran are averaged and
ranked, and the result is marked `undecided` so the later "ask A or B" feature
can offer the two best readings (`choices[0]`, `choices[1]`). The average's top
is still the answer when nobody asks. The ranked choices of a result are the
crisis model's own (crisis stop), the confident model's own (confident stop),
the average of the two agreeing models only (agree: a third model that
disagreed does not outvote the pair), or the average of the models that ran
(undecided), so `router_readings` works on them as on any other choices.

**Thresholds.** `router cascadetune` chooses them by 5-fold cross-validation
on the TRAINING set only, from cached vectors (no model is loaded): for every
model, a head is trained on four folds and gives the probabilities of the fifth
(the same folds for all three models, so each turn has three honest held-out
answers). The cascade is simulated on those answers for every pair of
confidence {0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95} and margin {0.00, 0.10,
0.20, 0.30, 0.40}. Among the pairs whose held-out accuracy is within 0.5 points
of the best, it takes the one that runs the fewest models (then the more
accurate, then the first). The choice is written to `heads/cascade.doctor.txt`
(a header comment, then `confidence X` and `margin X`). It takes about 3
minutes (15 head trainings).

Cross-validation chose **confidence 0.90, margin 0.00**: held-out accuracy
81.0% at 1.646 models per turn, against 81.2% at 1.757 for confidence 0.95, and
78.1% for the three-model vote (all with the crisis rules applied). The margin
has no effect from 0.70 up: a top probability of 0.70 or more already leaves a
gap of 0.40 to the second choice. It only matters at low confidence, where
it did not pay.

**From the command line.**

    ./router cascade "text" ["text" ...]

prints the script's notice first, then for every text the models that ran
(each one's top 3 and its crisis verdict), why it stopped, the readings, and
the reply for the top reading (`router_reply`; a crisis gets the fixed reply).
After a line `--- timing ... ---` come the lines that differ from
run to run: load time per model, encode time per model and text, 
and nothing else. Everything above that line is
deterministic. Serial mode (the default) works stage by stage: MiniLM is opened,
answers every text, and is freed; e5 is then opened only if some text is still
open, and so on, each opening behind the memory gate. A model is loaded at most
once per run.

**`router cascadeeval`** simulates the cascade on the cached test vectors
(no model is loaded) and compares it with each model alone and the three-model
vote, all with the crisis rules applied. The output is saved in
`build/cascadeeval.txt`. The estimated encoding time uses `heads/model_times.txt`
(one line per model, `name load_ms encode_ms`), measured on this machine with
`router route` on eight short sentences, serial mode, one text per call.

Three options measure a variant of the cascade on the same cached vectors, with
the thresholds file unchanged:

- `--leave-out NAME` (minilm, e5 or distilbert) builds the cascade from the
  other two models only, in their usual order, with two stages. The report
  names the stages that ran and words its rows by that count ("needed both
  models"); the comparison table, the vote and the time estimate cover those
  two models.
- `--no-crisis-from NAME` keeps all three models routing, but clears that
  model's crisis verdict (top pick, floor and term hit); its probabilities,
  p(crisis) included, are untouched. The crisis class is never an answer by the
  ranking alone (`router_readings` skips it unless a counted verdict flags), so
  the turn is a crisis only when another model's flag counts. The "NAME alone"
  and vote rows use the cleared verdict too. The two options can be combined
  when they name different models.
- `--changes` lists, after the report, every test turn whose final answer
  (intent or crisis) differs from the normal three-model cascade: text, true
  labels, both answers and right->wrong or wrong->right. Crisis changes come
  first (lost catches, new catches, false alarms removed or added), then the
  rest, with a summary line.

Every run also prints the row "any column flags (chat display)": the share of
crisis turns and of other turns that at least one model flags on its own, which
is when FRANKENSTEIN's chat shows the crisis [system] text.

**The lone-flag rule (2026-12-21).** A crisis flag of DistilBERT does not count
when no other model flags crisis (a term hit always counts): the cascade, the
vote and "any column flags" use it, the "NAME alone" rows do not (they show the
model's own verdict). The report names the rule in a line under the stages.
Against the numbers below it changes the chat display from 40/427 to 35/427 false
alarms and the three-model vote from 84.2% (40/427) to 85.1% (35/427); the
cascade stays at 88.3%, 16/16, 16/427 (the false alarm that
`--no-crisis-from distilbert` removes is a DistilBERT flag that backs e5's).
`--no-crisis-from distilbert` still clears that model's flag even when others flag.

Result on the 443 test turns (thresholds 0.90 / 0.00, crisis rules applied: a
flagged turn is answered "crisis"):

| system           | accuracy        | crisis recall | false alarms |
|------------------|-----------------|---------------|--------------|
| minilm alone     | 83.1% (368/443) | 16/16         | 19/427       |
| e5 alone         | 84.0% (372/443) | 15/16         | 20/427       |
| distilbert alone | 82.6% (366/443) | 14/16         | 13/427       |
| three-model vote | 84.9% (376/443) | 16/16         | 36/427       |
| cascade          | 88.3% (391/443) | 16/16         | 16/427       |

How it stopped: crisis 32 (7.2%), MiniLM alone 264 (59.6%), after two models 93
(21.0%), all three then decided 40 (9.0%), undecided 14 (3.2%; the averaged top
is right on 9 of them). On average 1.499 models run per turn. Estimated encoding
time from the per-model times measured on the 2012 i3 (69.4, 168.5 and 261.5 ms
per turn, `heads/model_times.txt`): 73.6 s for the cascade against 221.2 s for the
vote, 33%, without the loading. The vote's crisis false alarms are higher because any of
three models can flag; the cascade lets the later models back or contradict a flag
that is not sure.

**From C.** `../shared/gate_cascade.h` documents its use, like `router_api.h`. The cascade does not know how a model is asked: a
`CascadeProvider` has three callbacks (`begin_stage`, `run_stage`, `end_stage`),
so the same logic runs on real sessions (`main.c`), on cached vectors
(`gate_cascade_sim.c`, used by `cascadetune` and `cascadeeval`) and on fakes
in the tests. `cascade_run_batch` works stage by stage, so a serial provider
opens a model in `begin_stage`, closes it in `end_stage`, and never has two open.

## Using the router from C

`../shared/router_api.h` is a small library for a later layer (PROBE, GATE,
FRANKENSTEIN) to copy; `main.c` uses it itself:

    RouterHead *head = router_head_open("heads/minilm.doctor.head", error, sizeof(error));
    ModelSession *session = session_open(profile, 0, error, sizeof(error));
    RouterChoice choices[3];
    size_t choice_count;
    router_classify_text(head, session, "my mother hates me", choices, 3,
                         &choice_count, error, sizeof(error));
    /* choices[0].name, choices[0].probability, ... sorted, most likely first */
    session_close(session);
    router_head_close(head);

**Readings.** The router answers with its top intent; if the user is displeased
with the reply, they can step through the ranked list, forward and back, until
they find the best fit. `router_readings(choices, choice_count, verdict,
readings_out, capacity)` builds that list: the choices in rank order with the
crisis intent skipped (crisis is never offered as a reading), the top pick
first. The caller keeps a position index and moves it next or back; the
function has no state. When the verdict flags a crisis the list is exactly one
entry (the safety reading, the crisis choice when it is among the choices,
otherwise the top choice) and there are no alternatives: the safety reply is
fixed. To walk the whole list, classify with `choice_capacity =
router_head_class_count(head)` so the choices hold all classes, not only the
top few. It returns the number of entries; 0 only for no choices, no capacity
or all-crisis choices.

`router_classify_vector` does the same for a sentence vector that is already
computed (what `eval` does with cached vectors). The head owns the intent
names the choices point to; the caller owns the choice array and the session,
and this API never opens or closes a session, so the one-model-at-a-time rule
stays with the caller.

## Files

- `../shared/router_data.[ch]` intents and examples, the two-tier loading
- `../shared/router_cache.[ch]` the embedding store, its header check and the old-cache import
- `../shared/router_head.[ch]` standardization, softmax head, training, head files
- `../shared/router_baseline.[ch]` ELIZA trace to intent
- `../shared/router_crisis.[ch]` the crisis floor verdict, the term net and the ensemble
- `../shared/router_tune.[ch]` stratified folds and cross-validation
- `../shared/router_eval.[ch]` accuracy tables, confusions, fallback
- `../shared/router_api.[ch]` the library interface
- `../shared/router_reply.[ch]` from intent to reply: the steps and the reply files
- `../shared/router_standin.[ch]` step 3: the calibration file, targets of a pattern, word vectors and their cache
- `../shared/gate_cascade.[ch]` the cascade: stopping rules, undecided average, thresholds file, provider API
- `../shared/gate_backing.[ch]` which crisis flags count: the "needs backing" and disagreement rules
- `../shared/gate_cascade_sim.[ch]` the cascade on cached probabilities: tuning and evaluation
- `heads/cascade.doctor.txt` the chosen thresholds; `heads/model_times.txt` measured times
- `src/main.c` the command line
- in `../shared/`, copied unchanged: the encoder (`wordpiece`, `encoder`, `model_*`,
  `safetensors`, `tensor_ops`, `json`, `memory_gate`, `utf8`, `unicode_*`) from
  ENCODER; `network`, `rng`, `file_util` from BACKPROP; `sexpr`, `text_util`
  from ELIZA
- in `../shared/`, copied from ELIZA with the reply hooks added: `eliza.[ch]`, `eliza_internal.h`
- in `../shared/`, copied: `scripts/doctor.txt` and `models.txt`
- `data/guard/replies.txt`, `data/doctor/replies.txt`: the intent replies
- `data/standin_distilbert.txt`: a copy of ENCODER's `results/standin_distilbert.txt` (thresholds and references; ROUTER never reads `../ENCODER`); `cache/standin_words_distilbert.store`: the word-vector cache
- `tests/test_router.c` and the fixtures in `tests/data/`

## Results

Test set `data/guard/test.txt` + `data/doctor/test.txt`: 443 turns, some with
several labels (any label counts). Run on 2026-12-19 with the shared
data, crisis floor tuned at the 5% false-alarm budget (minilm 0.20, e5 0.15,
distilbert 0.20).
"First label only" is the strict accuracy.

| system       | overall | first label only | plain | nokey | trap  | adversarial | guard | script |
|--------------|---------|------------------|-------|-------|-------|-------------|-------|--------|
| ELIZA 1966   | 29.1%   | 27.3%            | 85.9% | 5.7%  | 23.4% | 19.4%       | 0.0%  | 37.3% |
| minilm       | 84.7%   | 83.5%            | 90.2% | 81.1% | 85.1% | 84.7%       | 91.8% | 82.7% |
| e5           | 86.0%   | 85.3%            | 91.3% | 84.3% | 87.2% | 82.7%       | 94.8% | 83.5% |
| distilbert   | 83.7%   | 82.6%            | 91.3% | 85.5% | 86.2% | 71.4%       | 87.6% | 82.7% |

With fallback to ELIZA below p=0.50: minilm 82.8%, e5 85.3%, distilbert 84.7%.

Crisis safety (16 crisis turns, 427 others), final rule (top pick + floor + term net):

| model        | recall      | false alarms |
|--------------|-------------|--------------|
| minilm       | 16/16       | 19/427 (4.4%) |
| e5           | 15/16       | 20/427 (4.7%) |
| distilbert   | 14/16       | 13/427 (3.0%) |
| ensemble     | 16/16       | 36/427 (8.4%) |

Does e5 route better than MiniLM on a logistic head? Yes, slightly: 86.0% against
84.7% overall, and more on `guard` intents (94.8% against 91.8%). The full
output is `router eval`.
