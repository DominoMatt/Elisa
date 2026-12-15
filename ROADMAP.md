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

## Ground rules

- **Language.** ANSI C (C89), standard library only, `-std=c89 -pedantic
  -Wall -Wextra -Werror`. The one exception is the Python reference scripts,
  which only produce test data.
- **Layers.** Every layer lives in its own top-level folder, with its own
  Makefile (`make`, `make test`, `make check`, `make clean`) and README.
  Shared helpers are copied into each layer, not linked.
- **Code style.** Clear, step-by-step code; descriptive names; named
  constants.
- **Hardware.** An Intel i3-3240 with AVX1 only (no AVX2 or FMA) and about
  4 GB of RAM, with about 2 GB already in use. Heavy models are **serially
  gated**: one loaded at a time, each freed before the next, and free memory
  checked before every load.
- **Local only.** The git repo has no remote. Model weights and llama.cpp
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

- Each DOCTOR keyword (family, dream, mother, computer, ...) becomes an
  intent, with example phrasings as training data.
- Embed the examples with each model; train a logistic-regression head
  (BACKPROP's softmax output, no hidden layer) on the cached vectors.
- **Experiment:** does e5 route better than MiniLM on a logistic head?
  Measure accuracy on held-out phrasings.
- Fall back to the 1966 keyword match when no intent is confident enough.

### 8. PROBE/: the thought probe

Run each "thought" (one user turn) through every model side by side, to see
what's best where.

- One column per route: ELIZA 1966 (the baseline), MiniLM, e5, DistilBERT,
  and llama.cpp if it is ever taken off hold.
- Each column shows the chosen route **and the full ELIZA reply** it would
  produce, plus time and RAM.
- Models run one after another, never at once.
- Two modes: an interactive probe, and batch scoring over a file of thoughts.

### 9. GATE/: the learned gate

The probe becomes training data: like epochs for a neural layer.

- For each thought, the user picks the best reply (a single keypress).
- The choices go into a plain-text log.
- A gating network learns which expert to trust for which kind of thought.
  This is a mixture of experts (Jacobs, Jordan, Nowlan and Hinton, 1991),
  trained with our own BACKPROP engine (softmax output) on cached
  embeddings, so training needs no heavy model loaded.

### 10. FRANKENSTEIN/: the chat app

The mash-up that demos every layer.

- ELIZA's keyword, decomposition and reassembly loop, with matching by
  meaning.
- The router or the learned gate picks the intent; the DOCTOR script's
  reassembly rules write the reply.
- Switches to show the workings: the 1966 trace, the tokens, the route
  scores, and which expert the gate chose.
- Runs within the memory budget, with one encoder resident at a time.

## Assumptions to test

Nothing below is settled until it is measured on our own data, with a
held-out test set and the ELIZA 1966 match as the baseline.

1. **DistilBERT tells word senses apart.** So far: 2 words, 10 sentences.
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
   (ROUTER/).
4. **Matching by meaning beats ELIZA's keywords** on what the user judges to
   be the better reply (PROBE/ and GATE/).
5. **ENCODER/ is fast and small enough for the app,** so llama.cpp can stay
   on hold. Measure with real conversation turns, not only bench sentences.

## Order of work

1. ROUTER/ (next)
2. PROBE/
3. GATE/
4. FRANKENSTEIN/

LLAMACPP/ is on hold and comes back only if ENCODER/ falls short.

Each layer is reviewed (a clean build, tests, sanitizer run, demos) and
committed before the next one starts.
