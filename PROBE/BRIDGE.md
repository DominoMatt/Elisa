# The bridge: from a routed intent to an ELIZA reply

Design spec, written 2026-12-15, before any code. PROBE builds it first;
FRANKENSTEIN copies it. Nothing here is measured yet: where a choice
depends on a measurement, the measurement is named.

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

## Engine API (added to ELIZA/, copied unchanged elsewhere)

ELIZA's own `main.c` never uses this, so the ELIZA layer still behaves
exactly as in 1966. The API lives there so every copy stays
byte-identical.

    typedef struct {
        const char *forced_keyword;        /* NULL: normal keystack */
        const char *const *standin_words;  /* words of this turn ...      */
        const char *const *standin_targets;/* ... and the keyword they stand for */
        size_t standin_count;
        const char *const *tag_words;      /* words of this turn ...      */
        const char *const *tag_names;      /* ... and the tag they get ("FAMILY") */
        size_t tag_count;
        int keep_whole_input;              /* 1: ignore the delimiter rule */
    } ElizaTurnHints;

    int eliza_respond_with_hints(ElizaEngine *engine, const char *input,
                                 const ElizaTurnHints *hints,
                                 char *output, size_t output_size);

- **Forced keyword.** It goes on top of the keystack whatever its rank,
  and the normal keywords of the turn stay below it, so `NEWKEY` still
  falls through to them. It is never inserted as a word of the text. The
  guard writer found the problem with inserting it: the delimiter rule
  would cut the text there.
- **Delimiter rule with a forced keyword.** The clause kept is the one
  holding the **anchor**: the stand-in word, the tagged word, or the
  keyword itself if it is literally present. With no anchor (most guard
  intents), `keep_whole_input` drops the delimiter rule, so "hello there,
  are you ChatGPT" still reaches the `(0 CHATGPT 0)` pattern.
- **Stand-ins** are applied like 1966 substitutions, but for this turn
  only. **Tags** are added to the word's tag list for this turn only.
  Neither changes the loaded script.
- Every hint used is traced.

## Order of work for one turn

1. **Session start.** Print the script's `(NOTICE ...)` as `[system]`
   (already built). When recording is on, the notice says so.
2. **Crisis first**, from ROUTER's crisis safety: the term net, the
   floor, and any model in the cascade flagging it. A crisis gets the
   fixed CRISIS reply from `guard.txt`, and the turn ends there: no
   cascade continues, no question is asked, nothing is recorded.
3. **The cascade** (ROUTER): MiniLM; if not determined, free it, load
   e5; then DistilBERT. Determined = one model at or above the confidence
   threshold, or two models agreeing. The threshold comes from
   cross-validation on the training data. One model in memory at a time,
   under the shared lock.
4. **Undetermined between A and B:** ask, using `data/clarify.txt`:
   "DO YOU MEAN YOUR FAMILY, OR SOMETHING YOU CANNOT DO?"
   - The turn is held as **pending**.
   - The next input is matched to A or B: first by the words (A, B,
     first, second, 1, 2, the option's own words), then by meaning
     (cosine against the two phrases, with the model already loaded).
   - Matched: the ORIGINAL turn is answered with the chosen intent (step
     5 on), and if recording is on, the choice is logged.
   - Not matched: the pending turn is dropped and the input is a new turn.
     Nothing is logged.
   - Never offered: crisis. Pairs with `none` or `gibberish` follow the
     notes in `clarify.txt`.
5. **Guard intents** other than crisis: force that intent's keyword
   (METAIDENTITY, JAILBREAK, ...) from `guard.txt` with
   `keep_whole_input = 1`.
6. **Script intents:** look up the intent's DOCTOR keywords in
   `intents.txt`.
   - If one of them, or a word with the right tag, is literally in the
     turn, force that keyword. No stand-in is needed.
   - Otherwise **spot a stand-in**: compare each content word's
     contextual vector with the intent's keyword references. Take the
     best word above the stand-in threshold as a per-turn stand-in (for
     keywords) or tag (for `/FAMILY`, `/BELIEF`), and force the keyword.
   - If no word passes the threshold, force the keyword anyway, with no
     anchor. Its catch-all `(0)` rule answers ("TELL ME MORE ABOUT YOUR
     FAMILY" still fits).
7. **Reply**, then the trace when it is switched on: crisis checks,
   cascade stages and scores, the question if one was asked, stand-ins
   and tags, the keyword, the decomposition, the reassembly rule.

## Which model spots stand-ins: to be measured

Spotting needs per-token vectors.
- The cheapest is to reuse the cascade's last loaded model, which costs
  no extra load.
- DistilBERT is the model for words in context, but loading it only for
  spotting costs about 0.85 s.

`./encoder sensebench` (ENCODER/, being built) measures stand-in AUC per
model on `data/standins.txt`. Choose:
- the cheapest model whose held-out precision is good enough, and use it
  only when step 6 needs a stand-in;
- the stand-in threshold from that benchmark's held-out split, never from
  PROBE's own test turns.

## Files the bridge reads

| File | From | What |
|---|---|---|
| `scripts/doctor.txt` | ELIZA | the script, NOTICE included |
| `scripts/guard.txt` | PROBE | guard replies |
| `data/clarify.txt` | PROBE | "do you mean" phrases |
| `data/guard/`, `data/doctor/` intents | ROUTER | intent → keywords |
| `heads/*.head`, crisis terms | ROUTER | routing |
| keyword reference vectors | built from ENCODER's stand-in method | spotting |

## How PROBE shows it

For each thought, one column per route:
- ELIZA 1966 (no hints);
- each single model;
- the cascade.

Each column shows the intent, the hints the bridge used, the **full
reply**, the time and the peak RAM. A person can then see when meaning
helped, when a stand-in made the reply better, and when it made it worse.

## Open questions (decide with measurements)

- **The stand-in threshold, and which model spots** (sensebench).
- **One stand-in or several.** "my mum and dad argue" has two family
  words: tag both, or only the best?
- **Turns that were never 1966's.** When the forced keyword's
  decomposition fails and NEWKEY falls through to the turn's own
  keywords, is that better than the catch-all? PROBE will show both.
- **Tone of the reply.** Reassembly copies the person's words back. With
  stand-ins it may say "MUM" where DOCTOR said "MOTHER". That is probably
  right, and PROBE will show it.
