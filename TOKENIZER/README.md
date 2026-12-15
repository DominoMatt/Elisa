# TOKENIZER

BERT's **WordPiece tokenizer**, rebuilt in plain ANSI C (C89), standard
library only. It turns text into the exact token IDs that Hugging Face's
`BertTokenizer` produces for the three pretrained models of the next layer
(`models/minilm-l6-v2`, `models/e5-small-v2`, `models/distilbert-base-uncased`).
All three share one byte-identical `vocab.txt` (30,522 entries) and the same
tokenizer settings, so one tokenizer serves them all. The test suite checks
this against 90 reference tokenizations (30 sentences, 3 variants each),
ID for ID and piece for piece.

`src/wordpiece.[ch]` is a library the transformer encoder calls directly;
`src/main.c` is only a command line around it.

## History

ELIZA (`ELIZA/`) cuts the input at spaces and reacts to whole keywords. It
does not tokenize; it "turn-izes": a word it has not been told about does
not exist for it. That is fine for a script of a few dozen keywords and
fatal for a model that has to read any text.

**WordPiece** was invented by Mike Schuster and Kaisuke Nakajima at Google
for Japanese and Korean voice search ("Japanese and Korean Voice Search",
ICASSP 2012). Those languages are written without spaces between words, so
the usual "split on spaces, keep a dictionary of words" approach does not
work; they needed a fixed-size inventory of pieces that could spell
anything. Google used it again in its 2016 neural translation system, and in
2018 BERT (Devlin et al.) made it the standard front end of language
models. (Related: Sennrich et al. 2016 did the same with byte-pair
encoding. WordPiece differs in how the vocabulary is trained; the
*encoding* shown here is a plain greedy longest match.)

This project only does the encoding half. The vocabulary was learned by
Google; we load it from `vocab.txt`.

## Why subword tokens beat whole words

- **No out-of-vocabulary words.** A word-level vocabulary has to answer
  "what is `zorgblatt`?" with "unknown". WordPiece can always fall back to
  smaller pieces (down to single characters), so the model sees something
  meaningful, not a hole: `zorgblatt` becomes `z ##org ##bla ##tt`.
- **Shared roots.** Related words share pieces, so what the model learns
  about one transfers to the others. `unbelievably` becomes
  `un ##bel ##ie ##va ##bly`: `un` is the same prefix as in `unhappy`.
- **A small, fixed vocabulary** (30,522 here) instead of hundreds of
  thousands of word forms.

The `##` marks a piece that continues the previous one (no space before
it). A word that cannot be spelled at all (an emoji, say, that is not in the
vocabulary) becomes a single `[UNK]`.

## Build and run

    make            # builds ./tokenizer
    make test       # builds and runs tests/test_tokenizer.c
    make check      # the same tests under AddressSanitizer + UBSan
    make clean

The tests and the CLI need the pretrained files; if they are missing, run
`sh ../models/fetch_models.sh` first.

    ./tokenizer "I sat on the river bank."
    ./tokenizer --ids-only "I sat on the river bank."
    ./tokenizer --prefix "query: " --max-length 512 "Men are all alike."
    ./tokenizer --compare "I sat on the river bank, unbelievably bored."
    echo "one line per text" | ./tokenizer       # no argument: reads stdin

Options:

    --vocab PATH       vocabulary file (default ../models/minilm-l6-v2/vocab.txt)
    --max-length N     keep at most N ids, [CLS] and [SEP] included (default: no limit)
    --prefix TEXT      put TEXT in front of the input ("query: " for e5)
    --ids-only         print only the IDs, one line per input
    --compare          ELIZA's whole-word split next to the WordPiece pieces
    --help

Errors read `file:line: expected ...` (for example a bad vocabulary file:
`vocab.txt:5: expected a new token, found a repeat of hi`). Run it from the
`TOKENIZER/` folder so the default vocabulary path resolves.

### ELIZA turn-izes, WordPiece tokenizes

    $ ./tokenizer --compare "I sat on the river bank, unbelievably bored."
    Text:       I sat on the river bank, unbelievably bored.

    ELIZA turn-izes (whole upper-case words, cut on spaces):
      I | SAT | ON | THE | RIVER | BANK, | UNBELIEVABLY | BORED.

    WordPiece tokenizes (16 pieces; ## continues the piece before it):
      [CLS] i sat on the river bank , un ##bel ##ie ##va ##bly bored . [SEP]

ELIZA's chunks are whole words in capitals, with the comma still glued to
`BANK,`, so `BANK,` and `BANK` would be different things to a model.
WordPiece lowercases, splits the punctuation off, and breaks the rare word
`unbelievably` into known pieces. Each piece has an ID, and those IDs are
what the transformer reads.

## The algorithm in plain words

For one text, in this order (this is Hugging Face's `BertNormalizer`,
`BertPreTokenizer`, `WordPiece` and the `[CLS] A [SEP]` template):

1. **Decode UTF-8.** Strictly. A byte that is not part of a well-formed
   character (stray continuation, truncated or overlong sequence,
   surrogate, value past U+10FFFF) becomes U+FFFD, one per bad byte, and
   decoding goes on. Step 2 deletes U+FFFD, so bad bytes simply vanish,
   like Python's "replace" handler followed by BERT's clean-up. The decoder
   never reads past the end of the input.
2. **Clean the text.** Delete U+0000, U+FFFD and control/format/unassigned
   characters (categories Cc, Cf, Cs, Co, Cn). Tab, newline and carriage
   return are the exception: like every other white-space character they
   become a plain space.
3. **Space out CJK.** Put a space on both sides of every CJK ideograph
   (BERT's ranges: 4E00-9FFF, 3400-4DBF, 20000-2A6DF, 2A700-2B73F,
   2B740-2B81F, 2B820-2CEAF, F900-FAFF, 2F800-2FA1F), so each becomes its
   own word. Kana and Hangul are not in these ranges.
4. **Strip accents, then lowercase.** BERT's settings say `lowercase: true`
   and `strip_accents: null`, and null means "do whatever lowercase does":
   accents *are* stripped. Decompose each character (NFD, so `é` becomes
   `e` plus a combining acute accent), drop the combining marks (category
   Mn), then lowercase. Hugging Face strips first and lowercases second, so
   we do too (it matters for `İ`, which decomposes to `I` and a dot before
   it is lowercased).
5. **Pre-tokenize.** Split on white space, and make every punctuation
   character a word of its own. Punctuation is ASCII 33-47, 58-64, 91-96,
   123-126 (so `$`, `+`, `<`, `^`, `|` count) plus Unicode category P*.
   `don't` becomes `don`, `'`, `t`.
6. **WordPiece each word.** A word of more than 100 characters is one
   `[UNK]`. Otherwise: from the start of the word, find the longest piece
   that is in the vocabulary; then continue from where it ended, with `##`
   in front of the candidates; repeat. The match is greedy and never goes
   back: if at any position nothing matches, the **whole word** becomes
   `[UNK]`, not just the bad part.
7. **Add `[CLS]` and `[SEP]`,** the start and end markers (IDs 101 and 102).
   If a maximum length is set, keep the first `max_length - 2` pieces and
   then add `[SEP]`, so the total is `max_length`. The library also reports
   the untruncated count.

## What is in `src/`

| File | Job |
|---|---|
| `wordpiece.[ch]` | The library: load a vocabulary, normalize, encode, free. |
| `utf8.[ch]` | Strict UTF-8 decoding and encoding. |
| `unicode_tables.[ch]` | Lookups: category tests, lowercase, accent-stripping decomposition. |
| `unicode_data.[ch]` | The **generated** Unicode tables (see below). |
| `main.c` | The command line. |

**Vocabulary lookup is a hash table** (open addressing with linear
probing, FNV-1a hash, at least twice as many slots as tokens). WordPiece
asks "is this exact string a token?" for many candidate pieces per word, so
an O(1) lookup fits better than the O(log n) of a sorted array. The file is
also in id order, not alphabetical order, so a sorted array would need an
extra sorting pass and a second table to get back to the ids. Loading
`vocab.txt` takes a few milliseconds.

Using the library:

    WordPiece *tokenizer = wordpiece_load("vocab.txt", error_text, sizeof(error_text));
    WordPieceEncoding encoding;

    wordpiece_encode(tokenizer, text, strlen(text), 512, &encoding);
    /* encoding.ids[0 .. encoding.count - 1], encoding.untruncated_count */
    wordpiece_encoding_free(&encoding);
    wordpiece_free(tokenizer);

`wordpiece_token_text()` gives the piece string for an id, and
`wordpiece_normalize()` returns the text after steps 1-4.

## The generated Unicode table

C89 has no Unicode support (no `towlower`, no normalization), so
`src/unicode_data.c` holds what the tokenizer needs as plain data. It is
**generated**; do not edit it by hand:

    python3 tools/gen_unicode_tables.py > src/unicode_data.c

The script uses only Python's standard `unicodedata` module. Python is not
part of the tokenizer: the C code never calls it, and you only need it to
regenerate the table. The generated file records the Python and Unicode
version it came from: **Unicode 15.1.0** (Python 3.13). Size: about 87 KB of
source, about 24 KB of data in the binary. It holds:

- the ranges of removed characters (Cc, Cf, Cs, Co, Cn): 712 ranges;
- the punctuation (P*) ranges: 191;
- the combining-mark (Mn) ranges: 346;
- lowercase mappings, packed into 162 runs of `(first, last, stride, delta)`;
- 2,043 canonical decompositions (Latin, Greek, Cyrillic, Arabic, Indic,
  compatibility ideographs and the rest), with the Mn marks already left
  out since they would be dropped anyway.

Hangul syllables decompose by arithmetic in the C code, and the white-space
and CJK lists are short fixed tables in `unicode_tables.c`.

Because the tables are from one Unicode version, characters added to Unicode
later than 15.1 count as unassigned (and are deleted). Hugging Face's Rust
tokenizers use their own Unicode tables, which may be a version off; none of
the 30 reference sentences is affected.

## Tests

`tests/test_tokenizer.c` is a plain test runner (PASS/FAIL lines, non-zero
exit on failure). It checks, among others:

- **all 30 reference sentences x 3 variants** (`models/reference/tokens.txt`:
  MiniLM truncated to 256, e5 with the `query: ` prefix at 512, DistilBERT
  at 512): IDs, untruncated count and the piece strings (decoded from `%XX`);
- UTF-8 decoding, including invalid, overlong and truncated input;
- accent stripping (Latin, Greek, Cyrillic, Hangul), lowercasing, clean-up;
- CJK splitting and punctuation splitting;
- the 100-character rule, `[UNK]` for an unmatched word, greedy matching
  (on a tiny vocabulary), truncation and the empty string;
- missing and malformed vocabulary files.

## References

- M. Schuster and K. Nakajima, "Japanese and Korean Voice Search", IEEE
  ICASSP 2012.
- Y. Wu et al., "Google's Neural Machine Translation System", 2016.
- J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of
  Deep Bidirectional Transformers for Language Understanding", 2018.
