# The bridge: from a routed intent to an ELIZA reply

Written 2026-12-15 as a design, rewritten 2026-12-16 as **as built, plus
what is still to build**. The first half of the design now exists in
ROUTER (`router_reply`); PROBE and FRANKENSTEIN copy it. Every decision
that changed is marked 2026-12-16 with its reason.

## The problem

ROUTER says what a turn is about ("my mum never listens to me" is
`family`). That is not a reply yet. DOCTOR's family rule is

    (0 YOUR 0 (/FAMILY) 0)  ->  TELL ME MORE ABOUT YOUR FAMILY

and it fires only when a word in the turn is tagged FAMILY. "mum" is not
on DOCTOR's list, so the 1966 engine answers through `MY` instead:
"YOUR MUM NEVER LISTENS TO YOU". The bridge has to make the script's own
rules fire for what the person meant, without rewriting the script.

## The idea: fill 1966's own mechanisms by meaning

DOCTOR already has the two tools needed. Only their contents were fixed
in 1966:

- **Substitutions** `(DREAMT = DREAMED)`: one word stands for another.
- **Tags** `(MOTHER DLIST(/NOUN FAMILY))`: a word belongs to a class
  that patterns can test with `(/FAMILY)`.

The bridge adds **per-turn** substitutions and tags, chosen by meaning:
for this turn only, "mum" is tagged FAMILY, or "nightmare" stands for
DREAM. Then the unchanged 1966 decomposition and reassembly rules run.
The trace shows each one, with its score, as a 1966 operation with a
modern source. ("stand-in: MUM tagged /FAMILY, cosine 0.81, DistilBERT")

## As built (ROUTER, 2026-12-16)

`router_reply(context, turn, intent)` in `shared/router_reply.[ch]`. The
first step that works gives the reply, and the result names the step and a
detail for the trace:

1. **ELIZA as is** (`eliza`). The engine runs normally; its reply is used
   when its own keyword and pattern map (`eliza_map.txt`) to the chosen
   intent.
2. **Forced keyword** (`forced`). Only the keywords found in the turn and
   the decompositions the map gives to the intent may answer.
3. **Stand-in tag** (`standin`). **Seam only, not built.** The engine hook
   `eliza_set_turn_tag()` exists; ENCODER's calibration is done (see
   below). ROUTER copies `ENCODER/results/standin_distilbert.txt` when this
   step is built.
3b. **Guard script** (`guard_script`), for guard intents other than crisis.
   A second engine loaded from `scripts/guard.txt` is forced to the intent's
   keyword (METAIDENTITY, JAILBREAK, ...), with the whole input kept and the
   catch-all `(0)` excluded: only specific patterns answer ("are you
   chatgpt" reaches the CHATGPT pattern). Detail: `guard keyword
   METAIDENTITY, pattern (...)`. If `guard.txt` does not load, the context
   is not created.
4. **Intent reply** (`intent_reply`). A slot-free reply from
   `data/guard/replies.txt` or the script's `data/NAME/replies.txt`
   (in-character version first), cycled in file order. Also the answer
   when the guard script has no specific pattern.
- **Crisis** (`crisis`). Always and only the one fixed text, the `crisis`
  line of `shared/data/guard/replies.txt`. Never an engine reply, never a
  question, nothing recorded.

### Where the hooks live

The shared copy of the engine (`shared/eliza.[ch]`) only. **`ELIZA/`
is unchanged, and stays 1966.** This replaces the 2026-12-15 plan to add
an `ElizaTurnHints` API to `ELIZA/`: layers are self-contained, so each copy
carries the hooks it needs, and the 1966 layer keeps its transcript tests
untouched. The hooks, in the form they were built:

- `eliza_respond_restricted()`: a filter says which decompositions may
  answer; the run reports keyword and pattern; MEMORY is never stored; when
  nothing matches the engine is exactly as before.
- `eliza_respond_restricted_with_options()` with `forced_keyword` (the
  keystack holds only that keyword, whether or not the text has it) and
  `keep_whole_input` (the delimiter rule is off; this is BRIDGE's old name
  for the same idea). Used by the guard script step.
- `eliza_set_turn_tag()` / `eliza_clear_turn_tags()`: a word carries a tag
  for the next reply only. The reply keeps the user's word.
- `eliza_state_save/restore`: try a reply and take it back.

### Decisions changed on 2026-12-16

- **Crisis text in one place.** The 2026-12-15 plan had a CRISIS keyword
  block in `guard.txt`. Now `guard.txt` has none; the one user-approved
  text is the `crisis` line of `shared/data/guard/replies.txt` (PROBE copies
  it). Why: two texts would drift, and a safety text must not be a
  pattern the engine can cycle or skip.
- **Guard script as a step, not the whole answer.** BRIDGE planned to force
  the guard keyword and let its catch-all answer. Now only specific
  patterns answer, and otherwise the script's in-character reply
  (`data/doctor/replies.txt`) comes first. Why: the catch-alls are
  generic, and a script's own voice is better when no specific words are
  present.
- **Forced keyword, not an API in ELIZA/**: see "Where the hooks live".
- **Order of work.** Step 5 (guard intents) and 6 (script intents) of the
  old list are now the order above: script intents try ELIZA as is first,
  because 29% of correctly routed turns already land on the right intent.

### The cascade (built)

MiniLM, then e5, then DistilBERT only when needed; determined = one model at
or above the threshold, or two models agreeing; one model in memory at a
time, under the shared lock. Thresholds come from `router cascadetune`.
Crisis safety (term net, floor, any model flagging it) runs before it.

## Still to build (PROBE and later)

- **A-or-B asking.** When the cascade is undetermined between two intents,
  ask with `data/clarify.txt` ("DO YOU MEAN YOUR FAMILY, OR SOMETHING YOU
  CANNOT DO?"), hold the turn as pending, match the next input to A or B
  (first by words: A, B, first, second, 1, 2, the option's words; then by
  meaning), answer the ORIGINAL turn with the chosen intent. Not matched:
  drop the pending turn, nothing logged. Never offered for crisis.
- **Walking readings and training mode.** Several readings per turn, ranked,
  and a mode that records the person's choices (see ROADMAP). The notice
  says when recording is on.
- **Per-turn substitutions** (nightmare -> DREAM): **not built.** Only tags
  are (`eliza_set_turn_tag`). A substitution would be applied like a 1966
  `(DREAMT = DREAMED)` for this turn only.
- **The stand-in step** (step 3): spot the word that stands in for an
  intent's tag or keyword, tag it for this turn, run step 2 again. Method
  and numbers are below; the anchor rule applies (the clause kept is the
  one holding the stand-in word).
- Every hint used shown in the trace, with its score and source
  ("stand-in: MUM tagged /FAMILY, cosine 0.81, DistilBERT").

## Which model spots stand-ins: measured

Spotting needs per-token vectors, so it needs the model that has them
loaded. ENCODER measured it (`./encoder sensebench`, `./encoder standincal`;
README "Word senses and stand-ins" and "Stand-in calibration"), calibrated
only on `standins_train.txt` (558 lines) and reported on the held-out
`standins.txt` (320 lines, 62.5% are stand-ins).

| model | method | held-out AUC | precision | recall | F0.5 |
|---|---|---|---|---|---|
| MiniLM | per-keyword threshold | 0.52 | 67.6% | 74.0% | 0.688 |
| e5 | learned head | 0.69 | 72.6% | 81.0% | 0.742 |
| DistilBERT | global threshold | 0.74 | 81.1% | 64.5% | 0.772 |
| **DistilBERT** | **per-keyword threshold** | 0.75 | **83.1%** | 74.0% | **0.811** |

- **MiniLM cannot spot stand-ins** (AUC about 0.5): do not use it for step 6.
  Reusing the cascade's last model is not free of consequences: if that
  model is MiniLM, a stand-in found with it is noise.
- **DistilBERT with per-keyword thresholds is the choice.** Loading it only
  for spotting costs about 0.85 s. It is also the only model whose
  held-out numbers are above the always-yes baseline by a margin that
  matters. On the lines whose word is not the keyword itself (the only
  ones step 6 needs: a literal keyword is forced by exact match), its
  precision is 96.1% and recall 74.0%.
- **e5 with the learned head** is the cheaper fallback (held-out F0.5
  0.742; 0.869 off the keyword-itself lines).
- The thresholds, references and head weights are plain text in
  `ENCODER/results/standin_<model>.txt` (header documents how to apply
  them): ROUTER copies the file, not ENCODER's code. The reference vectors
  are in the file, so nothing is rebuilt from templates.
- The word-set keywords (SAD, HAPPY, WANT) are calibrated too but have only
  train cross-validation numbers (18 lines each), not held-out ones.
- Held-out lines show where it fails: the keyword itself in another sense
  ("do you know **if** he called") scores as a stand-in, and a misspelling
  ("noone") is missed. A literal keyword is handled by exact match first,
  so the first case is mostly moot for step 6.

The stand-in threshold comes from this calibration, never from PROBE's own
test turns.

## Files the bridge reads

All of them are in `shared/` since 2026-12-18; the table says which layer they came from.

| File | From | What |
|---|---|---|
| `scripts/doctor.txt` | ELIZA | the script, NOTICE included |
| `scripts/guard.txt` | ROUTER (copy of PROBE's, 2026-12-16) | guard patterns; no crisis block |
| `data/guard/replies.txt` | ROUTER | the fixed crisis text and guard defaults |
| `data/clarify.txt` | PROBE | "do you mean" phrases |
| `data/guard/`, `data/doctor/` intents | ROUTER | intent → keywords |
| `heads/*.head`, crisis terms | ROUTER | routing |
| keyword reference vectors, per-keyword thresholds | `ENCODER/results/standin_<model>.txt` (from `standincal`) | spotting |

## How PROBE shows it

For each thought, one column per route:
- ELIZA 1966 (no hints);
- each single model;
- the cascade.

Each column shows the intent, the hints the bridge used, the **full
reply**, the time and the peak RAM. A person can then see when meaning
helped, when a stand-in made the reply better, and when it made it worse.

## Open questions (decide with measurements)

- **Stand-in quality in PROBE's own turns.** The held-out precision is
  83% (96% off the keyword itself): about one tag in six may be wrong on a
  general set. PROBE's columns show how often that spoils the reply.
- **One stand-in or several.** "my mum and dad argue" has two family
  words: tag both, or only the best?
- **Turns that were never 1966's.** When the forced keyword's
  decomposition fails and NEWKEY falls through to the turn's own
  keywords, is that better than the catch-all? PROBE will show both.
- **Tone of the reply.** Reassembly copies the person's words back. With
  stand-ins it may say "MUM" where DOCTOR said "MOTHER". That is probably
  right, and PROBE will show it.
