# Reference files for the tokenizer and encoder tests

These plain-text files were produced ONCE by `make_reference.py` (Python, torch,
transformers, sentence-transformers). Python is not part of Elisa. The C tests
compare their own output against these files.

Generated on 2026-12-15, CPU, float32.

## Versions and models

- Python 3.13.5, torch 2.15.0+cpu, transformers 5.27.1, sentence-transformers 6.3.0
- minilm-l6-v2: sentence-transformers/all-MiniLM-L6-v2 @ 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
- e5-small-v2: intfloat/e5-small-v2 @ ffb93f3bd4047442299a41ebb6fa998a38507c52
- distilbert-base-uncased: distilbert/distilbert-base-uncased @ 12040accade4e8a0f71eabdb258fecc2e7e948be

## Files

| File | Content |
|---|---|
| `sentences.txt` | 30 test sentences, `<id><TAB><text>`. UTF-8 (not ASCII). |
| `tokens.txt` | Reference WordPiece tokenization of every sentence, for all three models. |
| `minilm-l6-v2.sentence.txt` | Final sentence embedding (384) for every sentence. |
| `e5-small-v2.sentence.txt` | Same for e5, text fed as `"query: " + text`. |
| `distilbert-base-uncased.tokens.txt` | Per-token last hidden states (768) for 6 sentences, plus the mean vector for every sentence. |
| `<model>.layers.txt` (3 files) | Hidden states after the embedding layer and after every transformer layer, for sentence `s01` ("Men are all alike."; e5 uses the `query: ` prefix). |
| `tensors.txt` | Tensor names, dtypes and shapes from each `model.safetensors` header. |
| `make_reference.py`, `make_reference.sh` | Generator and serial driver. |
| `run_log.txt` | Peak memory and cross-check output of the last run. |

## Formats

All files: plain ASCII (except `sentences.txt`), lines starting with `#` are
comments, fields separated by single spaces, floats written `%.9e`.

- `sentences.txt`: `<id>\t<text>`. Split at the FIRST tab only. The text is
  UTF-8 and may contain tabs, leading/trailing/repeated spaces (keep them),
  CJK, emoji. `s22` has an empty text (line is `s22<TAB>`). Ids are `s01`..`s30`.
  `s29` is 408 WordPieces (exceeds MiniLM's 256, not 512). `s30` is 872 (exceeds both).
- `tokens.txt`:
  - `tokens <id> <variant> <untruncated_count> <count> <tokenid> ...`
  - `strings <id> <variant> <count> <token> ...`
  - `variant` is `minilm` (truncate to 256), `e5` (text prefixed `query: `, truncate
    to 512) or `distilbert` (no prefix, truncate to 512). `[CLS]` (101) and `[SEP]`
    (102) are included; truncation keeps `[SEP]` last (total length is the limit).
  - Token strings: every byte outside printable ASCII 0x21..0x7E, and `%`, is
    written `%XX` (uppercase hex of each UTF-8 byte). Tokens contain no spaces.
    Example: `%E4%B8%96` is the CJK character U+4E16, which is in the vocab. In `s20`
    the next character (界) is not in the vocab and becomes `[UNK]`; `s21` has emoji as `[UNK]`.
- `*.sentence.txt`: `vector <id> -1 <dim> v1 ... v384`
- `distilbert-base-uncased.tokens.txt`:
  - `vector <id> <token_index> <768> ...`: per-token last hidden state, for
    `s03 s05 s06 s07 s08 s12` only. Token index 0 is `[CLS]`.
  - `vector <id> -1 <768> ...`: mean over ALL tokens including `[CLS]`/`[SEP]`
    (attention mask applied, no padding used), NOT normalized. All 30 sentences.
- `*.layers.txt`: `hidden <id> <layer> <token_index> <dim> v ...`.
  Layer 0 = embeddings after their LayerNorm (word + position + token-type, then
  LayerNorm; for DistilBERT no token-type). Layer k = output of transformer layer
  k (6 layers for MiniLM and DistilBERT, 12 for e5). Header comments list tokens and ids.
- `tensors.txt`: `tensor <model> <name> <dtype> <ndim> <dims...>`.

## Confirmed pipeline details

- The three models share a byte-identical `vocab.txt` (30522 entries) and
  identical tokenizer settings: BertNormalizer(clean_text, handle_chinese_chars,
  lowercase, strip_accents=null which means strip accents because lowercase is
  on), BertPreTokenizer, `[CLS] A [SEP]`. The produced IDs are identical on all
  30 sentences. So one `tokens.txt` serves all three; only truncation length
  and the e5 prefix differ (hence the `variant` column).
- Sentence-transformers max_seq_length: MiniLM 256, e5 512. DistilBERT: no
  sentence config; 512 used (position-embedding limit).
- Pooling for MiniLM and e5: mean over all tokens INCLUDING `[CLS]` and `[SEP]`
  (and for e5 the `query: ` prefix tokens), then L2 normalize (modules.json
  `2_Normalize`). Cross-check: pooling + normalizing the raw transformers
  `AutoModel` output (float32) gives the same vectors as `encode()`; max abs
  difference over all 30 sentences was 0 for both models (identical float ops).
- Note: sentences were encoded one at a time (batch 1, no padding) so padding
  cannot affect the result. A C implementation also works without padding.
- DistilBERT is the base `DistilBertModel` (the MLM head weights were unused).
- Weight names are in `tensors.txt`. MiniLM and e5 are BertModel without a
  `bert.` prefix (`embeddings.word_embeddings.weight`, `encoder.layer.N.attention.self.query.weight`,
  ...; also `pooler.*` and an int64 `embeddings.position_ids`, both unused).
  DistilBERT names carry the `distilbert.` prefix, plus the MLM head
  (`vocab_transform`, `vocab_layer_norm`, `vocab_projector`) which we ignore.
  Layer names: `distilbert.transformer.layer.N.attention.{q,k,v,out}_lin`,
  `sa_layer_norm`, `ffn.lin1/lin2`, `output_layer_norm`.

## Tolerances

Float32 reference. Largest absolute values seen: sentence vectors 0.41 (MiniLM),
0.21 (e5); DistilBERT per-token and mean vectors up to 10.3; hidden states in the
layer dumps up to 10.5 (MiniLM), 9.9 (e5), 15.5 (DistilBERT). Suggested C
comparison: absolute 1e-4 on normalized sentence vectors, and 1e-3 absolute (or
1e-4 relative to the largest value) on raw hidden states. Cosine similarity
should match to about 1e-6. Tokenizer IDs must match exactly. (A float64
comparison of the reference was not done.)

## Regenerating (memory rule)

The machine has 4 GB RAM, so models are loaded one per process, serially, never
in parallel. Each model step reads MemAvailable from `/proc/meminfo` and stops if
below 900 MB. Torch runs with 2 threads under `inference_mode`.

    sh models/reference/make_reference.sh

The driver sets TMPDIR and HF_HOME to disk folders under `~/.cache/`
(`/tmp` is a RAM disk), offline mode, and a lock directory so two runs cannot
overlap. Peak memory of the last run (RSS): MiniLM 515 MB, e5 571 MB,
DistilBERT 621 MB; MemAvailable at start 2052, 2143, 2138 MB.

`models/minilm-l6-v2/2_Normalize` and `models/e5-small-v2/2_Normalize` are
empty folders that sentence-transformers requires; `fetch_models.sh` creates them.
