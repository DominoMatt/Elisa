# ENCODER

A **transformer encoder** built from scratch in plain ANSI C (C89), standard
library plus `-lm`. It reads three pretrained models straight from their
`safetensors` files and turns text into vectors:

| Name         | Model                        | Layers | Hidden | For                                   |
|--------------|------------------------------|--------|--------|---------------------------------------|
| `minilm`     | all-MiniLM-L6-v2             | 6      | 384    | sentence meaning                      |
| `e5`         | e5-small-v2                  | 12     | 384    | sentence meaning (queries / passages) |
| `distilbert` | distilbert-base-uncased      | 6      | 768    | words in context                      |

The tokenizer of the previous layer (`../TOKENIZER/`) is copied into `src/`
unchanged, so this folder stands on its own. The encoder is the readable
reference layer: the code names things the way the papers do (query, key,
value, attention scores, residual) and keeps each step visible.

The test suite compares every layer's hidden states and all 30 reference
sentence vectors with what PyTorch produced; the largest differences are of
the order of 1e-6 (see "Tests").

## History

- **2017, *Attention Is All You Need*** (Vaswani et al.). Replaces
  recurrent networks with *self-attention*: every word looks at every
  other word in one step. Stacks of attention + feed-forward layers
  became the transformer.
- **2018, BERT** (Devlin et al.). Keeps only the *encoder* half, trains it
  on huge amounts of text by hiding words and guessing them, and gets one
  vector per token that depends on the whole sentence.
- **2019, DistilBERT** (Sanh et al.). *Distillation*: a small student
  (6 layers) learns to imitate the big BERT teacher (12 layers) and keeps
  most of its quality at about half the size and twice the speed.
- **2019, Sentence-BERT** (Reimers and Gurevych). BERT's token vectors are
  not good sentence vectors as they are. Fine-tuning on pairs of similar
  sentences and averaging the token vectors makes sentences with similar
  meaning land close together, so a sentence can be compared by cosine
  similarity.
- **all-MiniLM-L6-v2** (sentence-transformers, 2021). A small 6-layer,
  384-wide model (distilled from a larger one, by Microsoft's MiniLM
  method) trained for sentence similarity on over a billion sentence
  pairs.
- **2022, e5** (Wang et al., "Text Embeddings by Weakly-Supervised
  Contrastive Pre-training"). A 12-layer, 384-wide model trained to match
  queries with their passages.

## The encoder step by step

Everything below is `src/encoder.c`; the small numeric pieces (dot
product, softmax, LayerNorm, GELU) are in `src/tensor_ops.c`.

**1. Tokens to vectors.** The tokenizer gives a list of token ids, for
example `[CLS] men are all alike . [SEP]`. Each id selects one row of the
*word embedding table* (30,522 rows). A second table adds a *position
vector* so the model knows the order (position 0, 1, 2, ...). BERT models
also add a *token type* row (always row 0 here, since we encode one sentence
at a time); DistilBERT has no such table. The sum goes through
**LayerNorm**, which rescales each token's vector to mean 0 and variance 1
and then applies a learned gain and bias.

**2. Self-attention.** Each layer first makes three versions of every
token's vector with three learned linear maps (`out = W x + b`, with `W`
stored as [out, in]):

- the **query** (what this token is looking for),
- the **key** (what this token offers),
- the **value** (what it passes on when someone attends to it).

The vectors are cut into heads (12 heads of 32 or 64 numbers), and every
head does this on its own slice:

    attention_scores = query . key^T / sqrt(head_dim)
    weights          = softmax(attention_scores)       (each row sums to 1)
    context          = weights . value

So each token gets a weighted average of all the value vectors, the weights
saying how much it listens to each other token. Dividing by
sqrt(head_dim) keeps the scores from growing with the head size; softmax
subtracts the largest score first so `exp` cannot overflow. There is no
padding mask because sentences are encoded one at a time.

**3. Output projection, residual, LayerNorm.** The heads are glued together
and passed through one more linear map. The result is *added* to the layer's
input (the **residual** connection, which lets information and gradients
skip a layer) and normalized:

    hidden = LayerNorm(hidden + attention_output)

**4. Feed-forward.** Each token's vector is expanded (384 to 1536, or 768 to
3072), passed through the **GELU** non-linearity, and projected back:

    feed_forward = linear2(GELU(linear1(hidden)))
    hidden       = LayerNorm(hidden + feed_forward)

GELU is `0.5 x (1 + erf(x / sqrt(2)))`, the exact form. C89 has no `erf`,
so `tensor_ops.c` has its own: a power series for small |x| and a continued
fraction for large |x|, accurate to about 1e-15 (the tests demand 1e-12).
This is the "post-LN" layout of the original BERT (normalize after adding).

**5. Repeat.** Steps 2 to 4 repeat for every layer (6 or 12). The output is
one vector per token. Every sum is accumulated in `double`; activations are
stored as `float`.

**6. From tokens to one sentence vector.** For `minilm` and `e5` the
sentence vector is the **mean over all tokens** (including `[CLS]` and
`[SEP]`), then scaled to length 1 (L2 normalization). Two such vectors can
be compared with a dot product, which equals their cosine similarity.
DistilBERT's reference vector is the plain mean, not normalized.

One engine runs both families. The only difference is the table of weight
names (`BERT_NAMES` and `DISTILBERT_NAMES` in `src/encoder.c`):
`encoder.layer.N.attention.self.query` for BERT, versus
`distilbert.transformer.layer.N.attention.q_lin` for DistilBERT.

## What each model is for

- **MiniLM and e5: sentence meaning.** Compare whole sentences:
  search, de-duplication, clustering.
- **e5 wants prefixes.** It was trained with `"query: "` in front of a
  search query and `"passage: "` in front of a document. The profile in
  `models.txt` puts `"query: "` in front of every input; for documents use
  `--prefix "passage: "`.
- **DistilBERT: words in context.** Its per-token vectors depend on the
  surrounding sentence, which is what the `sense` demo shows.

## Firth and the `sense` demo

> "You shall know a word by the company it keeps." (J. R. Firth, 1957)

`./encoder sense` embeds "bank" in three river sentences and three money
sentences, and "bat" in two animal and two sport sentences, with DistilBERT.
It takes the vector of that word's token from the last layer and prints the
cosine similarity of every pair. Then, for comparison, it prints the same
table for MiniLM's *static* input embedding of the word (the raw row of the
embedding table), which cannot depend on the sentence.

    The word "bank" -- contextual vectors (DistilBERT, last layer), cosine similarity:
               1     2     3     4     5     6
       1 river   1.00  0.90  0.87  0.67  0.69  0.60
       2 river   0.90  1.00  0.94  0.60  0.63  0.54
       3 river   0.87  0.94  1.00  0.60  0.63  0.56
       4 money   0.67  0.60  0.60  1.00  0.91  0.85
       5 money   0.69  0.63  0.63  0.91  1.00  0.88
       6 money   0.60  0.54  0.56  0.85  0.88  1.00
      same sense, average:      0.893
      different sense, average: 0.614
    Static input embedding of "bank" (MiniLM), the same table:
       (every entry 1.00)

The contextual "bank" clusters by sense: river banks are close to river
banks (0.87 to 0.94), money banks to money banks (0.85 to 0.91), and a
river bank to a money bank much less (0.54 to 0.69). "bat" does the same
(animal 0.90 and sport 0.93 inside, 0.67 to 0.74 across). The static
embedding is a single vector per word, so it gives 1.00 everywhere: that is
exactly what ELIZA-style whole-word handling, and the pre-2013 word vectors,
could not get past.

## Word senses and stand-ins

`./encoder sensebench` is the larger version of the `sense` demo. It tests
ROADMAP.md assumption 1 and decides whether "soft keyword spotting" can
work: using a word's context vector to decide that "mum" plays DOCTOR's
MOTHER role.

    ./encoder sensebench [--model NAME|all] [--senses PATH] [--standins PATH] [--templates PATH]

It reads three TAB-separated files in `data/` (`#` lines and blank lines are
ignored; a bad line is refused with `file:line: expected ...`):

- `senses.txt`: `word`, `sense`, `sentence`. 568 lines, 28 words with 2 or 3
  senses and 8 sentences per sense, including DOCTOR keywords ("mother",
  "dream", "remember", "brother", ...).
- `standins.txt`: `keyword`, `role`, `word`, `sentence`. 320 lines. The
  role is `standin` (the word plays that keyword's role: "My mum never
  listens to me" for MOTHER) or `not` (it does not: "Keep mum about the
  party", or the keyword itself in another sense: "Necessity is the mother
  of invention"). A keyword may be a tag such as `/FAMILY` or `/BELIEF`.
- `templates.txt`: `KEYWORD`, `sentence`. Three plain sentences per
  keyword, used to build reference vectors (below).

**The word vector.** The sentence is tokenized, the word is tokenized alone,
and its WordPiece pieces are looked up in the sentence's token list (so
matching happens after the tokenizer's normalization, lowercasing included,
and a word split into several pieces is found as a run). A match must not be
followed by a `##` continuation piece, so "mum" is not found inside
"mummy" when that splits as `mum ##my`. For e5 the profile prefix `query: `
shifts every position, so the search starts after the prefix's own pieces. A
word that cannot be found is an error naming the file and line. The word
vector is the mean of the last-layer vectors of its pieces. The static
baseline is the mean of the same pieces' rows of the input embedding table.

**Sense test.** For each occurrence of a word, is its most similar *other*
occurrence of the same word (by cosine) of the same sense? Also the average
cosine of same-sense pairs and of different-sense pairs, and the gap
between them. The static vector gives the same vector to every occurrence,
so every other occurrence ties; ties are scored as the share of tied
neighbours with the same sense (the expected result of a random pick), which
is chance for the data: 30.4% for 3-sense words and 46.7% for 2-sense words,
36.4% overall. That the static baseline lands exactly there is the check that
the test measures what it claims to.

**Stand-in test.** Each line is scored by the cosine between the word's
vector in its sentence and the keyword's reference vector. The reference is
the average of the keyword's own context vectors in `standin` sentences
where the word is the keyword itself; if there are none it is the average
over the keyword's three template sentences. The answer key has no such
lines (the keyword itself never appears as a stand-in), so **every
reference here comes from `templates.txt`**. A tag uses the pooled vectors of
its member keywords in the DOCTOR script (`/FAMILY`: MOTHER, MOM, FATHER, DAD,
SISTER, BROTHER, WIFE, HUSBAND, CHILDREN, SON, DAUGHTER; `/BELIEF`: FEELING,
THINK, BELIEVE, WISH). Reported: ROC AUC of standin against not, the best
accuracy over all thresholds (chosen on the same lines, so optimistic), and
precision and recall on held-out lines. For the held-out numbers the lines are
shuffled with a fixed seed (1966), a threshold is chosen on the first half
and then applied unchanged to the second half. Nothing is tuned on the
lines that are reported. The ten worst errors are listed with their
sentences.

**Memory.** Like `sense`, it loads one model, collects all its word vectors,
frees the model, and only then analyses and loads the next. Run it under the
shared lock when another job may be loading models:
`flock ../.model.lock ./encoder sensebench`.

### Results

Run on this machine with `./encoder sensebench` (fixed data, deterministic).
Times are CPU seconds for loading the model and embedding 984 sentences, one
sentence at a time.

| model | NN accuracy | same-sense cos | different-sense cos | gap | static NN | time |
|---|---|---|---|---|---|---|
| minilm | 87.9% | 0.785 | 0.673 | 0.112 | 36.4% | 98 s |
| e5 | 89.4% | 0.869 | 0.804 | 0.065 | 36.4% | 227 s |
| distilbert | **94.7%** | 0.772 | 0.623 | **0.149** | 36.4% | 363 s |

| model | AUC | best accuracy | held-out precision | held-out recall |
|---|---|---|---|---|
| minilm | 0.517 | 63.4% | 64.4% | 100.0% |
| e5 | 0.602 | 67.2% | 66.4% | 92.2% |
| distilbert | **0.745** | 73.4% | 81.0% | 78.6% |

Always answering "stand-in" scores 62.5% on this data (200 of 320 lines),
which is the accuracy to beat; MiniLM's 63.4% is barely above it, and its
held-out threshold (-1.03) is degenerate: it accepts everything, hence
recall 100.0% and precision just the base rate.

Hardest words for the sense test: ring, crane, bow, brother (MiniLM, e5);
sorry, pitch, brother, ring, mother (DistilBERT). The easiest are words whose
senses sit in different kinds of sentence (can, think, watch, bank, bat).

Telling stand-in errors (DistilBERT; cosine to the keyword reference):

    IF     not  if       0.82  I wonder if the store is open.
    PERHAPS not perhaps  0.87  Perhaps you would like some tea?
    CHILDREN not kids    0.80  The goat gave birth to two kids on the farm last night.
    HELLO  not  hello    0.83  Tell Anna I said hello when you see her.

In e5, "My pop taught me how to fish" (FATHER, a real stand-in) scores only
0.46.

### What the numbers show, and what they do not

- **Context vectors do tell senses apart, and static ones cannot.** All three
  models are far above the 36.4% chance level of the static baseline, and
  DistilBERT is clearly best (94.7%), with the largest gap between same-sense and
  different-sense cosines. This supports the working assumption that
  DistilBERT is the model for a word's sense in its sentence. e5 has the
  highest raw cosines because its vectors are squeezed into a narrow cone, so
  its gap is small even though its nearest-neighbour accuracy is good; raw
  cosine values are not comparable between models, only each model against
  itself.
- **Telling senses of one word apart is easy compared with the stand-in
  task.** Here a single global threshold must work across 28 keywords and
  a mixed bag of words, and the cosines of different keywords sit at very
  different levels. AUC is 0.52 (MiniLM), 0.60 (e5) and 0.75 (DistilBERT).
  Only DistilBERT is clearly informative, and even it is wrong on roughly one
  line in four (best accuracy 73.4% against a 62.5% majority baseline).
- **The main failure is the keyword itself in a non-role use**, and function
  words in general: "if" in "I wonder if the store is open", "hello" as a
  greeting reported in speech, "perhaps" in a question. The context vector
  carries a lot of the word's identity, so a word that is the keyword
  scores high whatever it is doing, which is exactly the case the test is
  built to catch. The word-in-sentence signal is not by itself enough to
  separate the role from the word.
- **Limits.** The reference vectors come from only three template sentences
  per keyword, written by us, so the test measures a particular choice of
  references as well as the models. The sentences were written for this
  test, are in a similar register and were not checked by anyone else. One
  split and one seed: the held-out figures have a sampling error of several
  points on 160 lines. Per-keyword thresholds, better references (more
  sentences, or the keyword's stand-in sentences themselves) and a trained
  classifier on the vectors were not tried; they may do much better, and
  this benchmark would measure them.
- **Verdict.** Soft keyword spotting with a single cosine threshold against a
  small reference is not reliable enough to replace ELIZA's exact match, but
  DistilBERT is the only model with a usable signal and is worth
  carrying forward to the next step (per-keyword thresholds or a small
  trained head, as in ROUTER/).

## The serial memory gate

The machine has 4 GB of RAM (about 1.8 GB free). The rule everywhere, in
every program and test, is:

1. **Only one model is in memory at a time.** `sense` loads DistilBERT,
   uses it, frees it, and only then loads MiniLM. The benchmark runs each
   model in its own child process. The tests load, check and free each
   model in turn.
2. **Check first.** Before loading, `src/memory_gate.c` reads `MemAvailable`
   from `/proc/meminfo`. If it is below the threshold, the load is refused
   with a message such as `refusing to load: only 312 MB available, need at
   least 468 MB`. Default threshold: the weights file size plus 200 MB;
   change it with `--min-free-mb N`. Where `/proc/meminfo` does not exist
   (not Linux), it prints a warning and goes on.
3. **Load only what is needed.** The BERT `pooler.*`, the int64
   `embeddings.position_ids` and DistilBERT's masked-language-model head
   (`vocab_transform`, `vocab_layer_norm`, `vocab_projector`) are never read,
   and only row 0 of the token type table is kept.

Build products stay in this folder (`build/`), not in `/tmp` (a RAM disk).

## Reading safetensors

`src/safetensors.c` reads the format directly: an 8-byte little-endian
header length, a JSON header (parsed by `src/json.c`), then the raw data.
Integers and F32 values are rebuilt byte by byte, so it works on any
endianness. C89 has no 64-bit integer type, so lengths and offsets are
`unsigned long`; the 8-byte header length and every offset must be below
2^32 (4 GB) and larger values are rejected with a clear message (our
files are at most 268 MB). Every offset and shape is checked against the
file size; truncated files, reversed or oversized offsets, a size that does
not equal shape times dtype size, unknown dtypes, duplicate names, bad JSON,
NaN and infinity are all refused. Errors read like `file: expected ...`
(JSON errors add `line:column`).

## Build and run

The weights must be downloaded first: `sh ../models/fetch_models.sh`.

    make            # builds ./encoder
    make test       # builds and runs tests/test_encoder.c (about 1.5 minutes)
    make check      # the same under AddressSanitizer + UBSan (skips s29, s30)
    make clean

Run from the `ENCODER/` folder so `models.txt` and its relative model paths resolve.

    ./encoder --model minilm "Men are all alike."
    ./encoder --model e5 --similar "how much protein should a female eat" "As a general guideline, the CDC's average requirement of protein for women is 46 grams per day." "Definition of summit for English Language Learners"
    ./encoder --model e5 --prefix "passage: " "A document to be searched."
    ./encoder sense
    ./encoder sensebench
    ./encoder bench

Options: `--model NAME` (default `minilm`), `--similar`, `--prefix TEXT`,
`--models PATH` (profile file), `--min-free-mb N`, `--help`.

### Model profiles: `models.txt`

    [e5]
    directory  = ../models/e5-small-v2
    prefix     = "query: "
    pooling    = mean_normalize
    max_length = 512

`;` starts a comment line. `pooling` is `mean_normalize` (MiniLM, e5),
`mean` (DistilBERT) or `none` (token vectors only). `max_length` counts
`[CLS]`, `[SEP]` and the prefix (256 for MiniLM, 512 for the others).

## Tests

`tests/test_encoder.c` has unit tests (erf and GELU against Python's
`math.erf`, softmax, LayerNorm, linear layer, JSON parser, safetensors reader
on tiny hand-made files, valid and malformed, the memory-gate decision logic
with an injected reading, profile and config parsing), and reference checks
against `../models/reference/`, with each model loaded and freed in turn:

- the hidden states after the embeddings and after every layer, for s01, all
  three models (tolerance 1e-4);
- all 30 sentence vectors for MiniLM and e5 (tolerance 1e-4);
- DistilBERT's per-token vectors (6 sentences) and mean vectors (30
  sentences) (tolerance 1e-3);
- the token ids from the tokenizer against `tokens.txt`.

Largest errors seen on this machine:

| Check                                   | Max abs error |
|-----------------------------------------|---------------|
| minilm layers (s01)                     | 1.9e-06       |
| minilm sentence vectors (30)            | 1.6e-07       |
| e5 layers (s01)                         | 4.4e-06       |
| e5 sentence vectors (30)                | 2.1e-07       |
| distilbert layers (s01)                 | 7.6e-06       |
| distilbert per-token vectors            | 5.2e-06       |
| distilbert mean vectors (30)            | 1.2e-06       |

`make check` passes `--skip-long` and prints a note: the sanitizers make the
two very long sentences (s29: 408 tokens, s30: truncated to 512) too slow.

## Speed: `bench`

`./encoder bench` runs each model in a child process of the same binary
(hidden flag `--bench-child`), so the peak memory (`VmHWM`) belongs to one
model. Times are CPU milliseconds, encoding is averaged over 3 runs. A short
sentence is about 12 words' worth of tokens, a medium one about 40. Results
on this machine (a 2012 Intel i3, no AVX2, one thread, `-O2`):

    model         load ms  short ms   tok  medium ms   tok   peak MB
    minilm            209     107.4    14      321.6    42        89
    e5                328     248.7    16      683.6    44       130
    distilbert        552     398.5    14     1188.8    42       257

(e5 has two more tokens because of the `query: ` prefix.) Even on this old
CPU a sentence takes a fraction of a second and the peak memory is no more
than the weights file, so plain C is fast enough for interactive use here.
Long inputs cost more: attention grows with the square of the length.

## Layout

    models.txt              model profiles
    src/json.[ch]           small JSON parser
    src/safetensors.[ch]    portable safetensors reader
    src/model_config.[ch]   config.json (BERT and DistilBERT field names)
    src/model_profile.[ch]  models.txt
    src/memory_gate.[ch]    MemAvailable gate, VmHWM
    src/tensor_ops.[ch]     erf, GELU, softmax, LayerNorm, linear, pooling
    src/encoder.[ch]        the transformer
    src/model_session.[ch]  tokenizer + encoder + profile
    src/main.c              the command line
    src/wordpiece.* utf8.* unicode_*   the tokenizer, copied unchanged from ../TOKENIZER
    tests/test_encoder.c    unit and reference tests
