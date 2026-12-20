/* BERT's WordPiece tokenizer, matching Hugging Face's BertTokenizer
 * (BertNormalizer + BertPreTokenizer + WordPiece + [CLS] A [SEP]).
 *
 * Steps for one text:
 *   1. decode UTF-8 (bad bytes become U+FFFD, see utf8.h)
 *   2. clean: drop U+0000, U+FFFD and control characters; any white space
 *      becomes a plain space
 *   3. put spaces around CJK ideographs
 *   4. strip accents (NFD, drop Mn marks), then lowercase
 *   5. split on white space, and every punctuation character is a word
 *   6. WordPiece each word: greedy longest match, "##" for continuations;
 *      a word of more than 100 characters, or one that cannot be matched,
 *      is a single [UNK]
 *   7. add [CLS] and [SEP]; truncate to max_length if asked
 *
 * Vocabulary lookup is a hash table (open addressing, FNV-1a). WordPiece
 * asks "is this exact string a token?" many times per word, so an O(1)
 * lookup beats a sorted array's binary search; the file is not sorted
 * anyway (line number = token id), so no sorting pass is needed at load.
 *
 * Errors from loading read "file:line: expected ...".
 */
#ifndef WORDPIECE_H
#define WORDPIECE_H

#include <stddef.h>

#define WORDPIECE_ERROR_TEXT_SIZE 256
#define WORDPIECE_MAX_CHARS_PER_WORD 100
#define WORDPIECE_NOT_FOUND ((unsigned long)-1)

#define WORDPIECE_UNK_TOKEN "[UNK]"
#define WORDPIECE_CLS_TOKEN "[CLS]"
#define WORDPIECE_SEP_TOKEN "[SEP]"
#define WORDPIECE_CONTINUATION_PREFIX "##"

typedef struct WordPiece WordPiece;

typedef struct {
    unsigned long *ids;          /* token ids, [CLS] first and [SEP] last */
    size_t count;                /* how many ids (after truncation) */
    size_t untruncated_count;    /* how many there would be without a limit */
} WordPieceEncoding;

/* Loads a vocab.txt: one token per line, the line number (from 0) is the
 * id. [UNK], [CLS] and [SEP] must be in it. On failure returns NULL and
 * writes "file:line: expected ..." (or "cannot open PATH") to error_text. */
WordPiece *wordpiece_load(const char *path, char *error_text, size_t error_text_size);

/* Same, from text already in memory. name is only used in error messages. */
WordPiece *wordpiece_load_from_string(const char *text,
                                      size_t text_length,
                                      const char *name,
                                      char *error_text,
                                      size_t error_text_size);

void wordpiece_free(WordPiece *tokenizer);

size_t wordpiece_vocab_size(const WordPiece *tokenizer);
unsigned long wordpiece_unk_id(const WordPiece *tokenizer);
unsigned long wordpiece_cls_id(const WordPiece *tokenizer);
unsigned long wordpiece_sep_id(const WordPiece *tokenizer);

/* The id of the token with exactly this text, or WORDPIECE_NOT_FOUND. */
unsigned long wordpiece_token_id(const WordPiece *tokenizer, const char *token_text);

/* The text of a token (valid while the tokenizer lives), or NULL if the id is out of range. */
const char *wordpiece_token_text(const WordPiece *tokenizer, unsigned long id);

/* Steps 1 to 4 only: returns the normalized text as a new NUL-terminated
 * UTF-8 string (free() it), or NULL when memory runs out. */
char *wordpiece_normalize(const char *text, size_t text_length);

/* Tokenizes text (text_length bytes, no NUL needed). max_length 0 means
 * no limit; otherwise the result keeps the first (max_length - 2) pieces
 * between [CLS] and [SEP], so it has at most max_length ids (never fewer
 * than the two special ones, even for a max_length below 2). Returns 1 on success, or
 * 0 when memory runs out. Free the result with wordpiece_encoding_free. */
int wordpiece_encode(const WordPiece *tokenizer,
                     const char *text,
                     size_t text_length,
                     size_t max_length,
                     WordPieceEncoding *encoding);

void wordpiece_encoding_free(WordPieceEncoding *encoding);

#endif
