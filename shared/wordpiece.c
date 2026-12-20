/* BERT's WordPiece tokenizer. See wordpiece.h for the steps. */

#include "wordpiece.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "unicode_tables.h"
#include "utf8.h"

#define NO_SLOT ((unsigned long)-1)
#define MINIMUM_SLOT_COUNT 16
#define FNV_OFFSET_BASIS 2166136261UL
#define FNV_PRIME 16777619UL
#define HASH_MASK_32_BITS 0xFFFFFFFFUL

#define SPACE_CHARACTER 0x20UL
#define TAB_CHARACTER 0x09UL
#define NEWLINE_CHARACTER 0x0AUL
#define CARRIAGE_RETURN_CHARACTER 0x0DUL
#define NUL_CHARACTER 0UL

#define ERROR_NAME_LIMIT 100
#define ERROR_DETAIL_LIMIT 60
#define ERROR_BUFFER_SIZE 512
#define CONTINUATION_PREFIX_LENGTH 2
#define WORD_BYTES_CAPACITY (WORDPIECE_MAX_CHARS_PER_WORD * UTF8_MAX_ENCODED_LENGTH)
#define CANDIDATE_CAPACITY (CONTINUATION_PREFIX_LENGTH + WORD_BYTES_CAPACITY + 1)
#define INITIAL_LIST_CAPACITY 64

struct WordPiece {
    char *text_storage;          /* the vocab file, newlines turned into NULs */
    char **tokens;               /* tokens[id] points into text_storage */
    size_t token_count;
    unsigned long *slots;        /* hash table: a token id or NO_SLOT */
    size_t slot_count;           /* a power of two */
    unsigned long unk_id;
    unsigned long cls_id;
    unsigned long sep_id;
};

/* A growing list of code points or token ids. */
typedef struct {
    unsigned long *items;
    size_t count;
    size_t capacity;
} NumberList;

/* ------------------------------------------------------------------ */
/* Growing list                                                         */
/* ------------------------------------------------------------------ */

static void number_list_init(NumberList *list)
{
    list->items = NULL;
    list->count = 0;
    list->capacity = 0;
}

static void number_list_free(NumberList *list)
{
    free(list->items);
    number_list_init(list);
}

static int number_list_push(NumberList *list, unsigned long value)
{
    if (list->count == list->capacity) {
        size_t new_capacity = list->capacity * 2;
        unsigned long *new_items;

        if (new_capacity == 0) {
            new_capacity = INITIAL_LIST_CAPACITY;
        }
        new_items = (unsigned long *)realloc(list->items, new_capacity * sizeof(unsigned long));
        if (new_items == NULL) {
            return 0;
        }
        list->items = new_items;
        list->capacity = new_capacity;
    }
    list->items[list->count] = value;
    list->count = list->count + 1;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Vocabulary: hash table                                               */
/* ------------------------------------------------------------------ */

static unsigned long hash_bytes(const char *bytes, size_t length)
{
    unsigned long hash = FNV_OFFSET_BASIS;
    size_t index;

    for (index = 0; index < length; index++) {
        hash = hash ^ (unsigned char)bytes[index];
        hash = (hash * FNV_PRIME) & HASH_MASK_32_BITS;
    }
    return hash;
}

static unsigned long lookup_bytes(const WordPiece *tokenizer, const char *bytes, size_t length)
{
    size_t slot_mask = tokenizer->slot_count - 1;
    size_t slot = (size_t)hash_bytes(bytes, length) & slot_mask;

    for (;;) {
        unsigned long id = tokenizer->slots[slot];
        const char *candidate;

        if (id == NO_SLOT) {
            return WORDPIECE_NOT_FOUND;
        }
        candidate = tokenizer->tokens[id];
        if (strlen(candidate) == length && memcmp(candidate, bytes, length) == 0) {
            return id;
        }
        slot = (slot + 1) & slot_mask;
    }
}

static void insert_token(WordPiece *tokenizer, unsigned long id)
{
    const char *token = tokenizer->tokens[id];
    size_t slot_mask = tokenizer->slot_count - 1;
    size_t slot = (size_t)hash_bytes(token, strlen(token)) & slot_mask;

    while (tokenizer->slots[slot] != NO_SLOT) {
        slot = (slot + 1) & slot_mask;
    }
    tokenizer->slots[slot] = id;
}

/* ------------------------------------------------------------------ */
/* Loading                                                              */
/* ------------------------------------------------------------------ */

static void set_error(char *error_text,
                      size_t error_text_size,
                      const char *name,
                      unsigned long line_number,
                      const char *message,
                      const char *detail)
{
    char buffer[ERROR_BUFFER_SIZE];
    size_t length;

    if (error_text == NULL || error_text_size == 0) {
        return;
    }
    if (line_number == 0) {
        sprintf(buffer, "%s%.*s", message, ERROR_NAME_LIMIT, name);
    } else {
        sprintf(buffer, "%.*s:%lu: %s%.*s", ERROR_NAME_LIMIT, name, line_number, message,
                ERROR_DETAIL_LIMIT, detail);
    }
    length = strlen(buffer);
    if (length >= error_text_size) {
        length = error_text_size - 1;
    }
    memcpy(error_text, buffer, length);
    error_text[length] = '\0';
}

static size_t count_lines(const char *text, size_t text_length)
{
    size_t line_count = 0;
    size_t index;

    for (index = 0; index < text_length; index++) {
        if (text[index] == '\n') {
            line_count = line_count + 1;
        }
    }
    if (text_length > 0 && text[text_length - 1] != '\n') {
        line_count = line_count + 1;
    }
    return line_count;
}

static size_t slot_count_for(size_t token_count)
{
    size_t slot_count = MINIMUM_SLOT_COUNT;

    while (slot_count < token_count * 2) {
        slot_count = slot_count * 2;
    }
    return slot_count;
}

static unsigned long find_nul_line(const char *text, size_t text_length)
{
    unsigned long line_number = 1;
    size_t index;

    for (index = 0; index < text_length; index++) {
        if (text[index] == '\0') {
            return line_number;
        }
        if (text[index] == '\n') {
            line_number = line_number + 1;
        }
    }
    return 0;
}

static void wordpiece_free_partial(WordPiece *tokenizer)
{
    free(tokenizer->text_storage);
    free(tokenizer->tokens);
    free(tokenizer->slots);
    free(tokenizer);
}

static WordPiece *allocate_tokenizer(const char *text, size_t text_length, size_t line_count)
{
    WordPiece *tokenizer = (WordPiece *)calloc(1, sizeof(WordPiece));

    if (tokenizer == NULL) {
        return NULL;
    }
    tokenizer->text_storage = (char *)malloc(text_length + 1);
    tokenizer->tokens = (char **)malloc(line_count * sizeof(char *));
    tokenizer->slot_count = slot_count_for(line_count);
    tokenizer->slots = (unsigned long *)malloc(tokenizer->slot_count * sizeof(unsigned long));
    if (tokenizer->text_storage == NULL || tokenizer->tokens == NULL || tokenizer->slots == NULL) {
        wordpiece_free_partial(tokenizer);
        return NULL;
    }
    memcpy(tokenizer->text_storage, text, text_length);
    tokenizer->text_storage[text_length] = '\0';
    memset(tokenizer->slots, 0xFF, tokenizer->slot_count * sizeof(unsigned long));
    return tokenizer;
}

/* Splits the stored text into lines, one token each. Returns 0 and sets
 * the error for an empty line or a repeated token. */
static int read_tokens(WordPiece *tokenizer,
                       size_t text_length,
                       size_t line_count,
                       const char *name,
                       char *error_text,
                       size_t error_text_size)
{
    char *line_start = tokenizer->text_storage;
    char *text_end = tokenizer->text_storage + text_length;
    size_t line_index;

    for (line_index = 0; line_index < line_count; line_index++) {
        char *newline = (char *)memchr(line_start, '\n', (size_t)(text_end - line_start));
        char *line_end = newline;
        size_t line_length;

        if (line_end == NULL) {
            line_end = text_end;
        }
        if (line_end > line_start && line_end[-1] == '\r') {
            line_end = line_end - 1;
        }
        line_length = (size_t)(line_end - line_start);
        if (line_length == 0) {
            set_error(error_text, error_text_size, name, (unsigned long)line_index + 1,
                      "expected a token, found an empty line", "");
            return 0;
        }

        if (newline != NULL) {
            *newline = '\0';
        }
        *line_end = '\0';
        if (lookup_bytes(tokenizer, line_start, line_length) != WORDPIECE_NOT_FOUND) {
            set_error(error_text, error_text_size, name, (unsigned long)line_index + 1,
                      "expected a new token, found a repeat of ", line_start);
            return 0;
        }
        tokenizer->tokens[line_index] = line_start;
        tokenizer->token_count = line_index + 1;
        insert_token(tokenizer, (unsigned long)line_index);

        if (newline != NULL) {
            line_start = newline + 1;
        }
    }
    return 1;
}

static int find_required_token(WordPiece *tokenizer,
                               const char *token_text,
                               unsigned long *id,
                               const char *name,
                               char *error_text,
                               size_t error_text_size)
{
    *id = wordpiece_token_id(tokenizer, token_text);
    if (*id == WORDPIECE_NOT_FOUND) {
        set_error(error_text, error_text_size, name, 1, "expected the special token ", token_text);
        return 0;
    }
    return 1;
}

WordPiece *wordpiece_load_from_string(const char *text,
                                      size_t text_length,
                                      const char *name,
                                      char *error_text,
                                      size_t error_text_size)
{
    WordPiece *tokenizer;
    size_t line_count = count_lines(text, text_length);
    unsigned long nul_line = find_nul_line(text, text_length);

    if (nul_line != 0) {
        set_error(error_text, error_text_size, name, nul_line, "expected text, found a NUL byte", "");
        return NULL;
    }
    if (line_count == 0) {
        set_error(error_text, error_text_size, name, 1, "expected a vocabulary, the file is empty", "");
        return NULL;
    }
    tokenizer = allocate_tokenizer(text, text_length, line_count);
    if (tokenizer == NULL) {
        set_error(error_text, error_text_size, name, 1, "out of memory", "");
        return NULL;
    }
    if (!read_tokens(tokenizer, text_length, line_count, name, error_text, error_text_size)) {
        wordpiece_free_partial(tokenizer);
        return NULL;
    }
    if (!find_required_token(tokenizer, WORDPIECE_UNK_TOKEN, &tokenizer->unk_id, name, error_text, error_text_size)
        || !find_required_token(tokenizer, WORDPIECE_CLS_TOKEN, &tokenizer->cls_id, name, error_text, error_text_size)
        || !find_required_token(tokenizer, WORDPIECE_SEP_TOKEN, &tokenizer->sep_id, name, error_text, error_text_size)) {
        wordpiece_free_partial(tokenizer);
        return NULL;
    }
    return tokenizer;
}

/* Returns a new buffer holding the whole file, or NULL with the error set. */
static char *read_whole_file(const char *path, size_t *length, char *error_text, size_t error_text_size)
{
    FILE *file = fopen(path, "rb");
    size_t capacity = 1 << 20;
    size_t used = 0;
    char *buffer;

    if (file == NULL) {
        set_error(error_text, error_text_size, path, 0, "cannot open ", "");
        return NULL;
    }
    buffer = (char *)malloc(capacity);
    while (buffer != NULL) {
        size_t bytes_read = fread(buffer + used, 1, capacity - used, file);
        char *bigger;

        used = used + bytes_read;
        if (used < capacity) {
            break;
        }
        capacity = capacity * 2;
        bigger = (char *)realloc(buffer, capacity);
        if (bigger == NULL) {
            free(buffer);
            buffer = NULL;
        } else {
            buffer = bigger;
        }
    }
    fclose(file);
    if (buffer == NULL) {
        set_error(error_text, error_text_size, path, 0, "out of memory reading ", "");
        return NULL;
    }
    *length = used;
    return buffer;
}

WordPiece *wordpiece_load(const char *path, char *error_text, size_t error_text_size)
{
    size_t length = 0;
    char *contents = read_whole_file(path, &length, error_text, error_text_size);
    WordPiece *tokenizer;

    if (contents == NULL) {
        return NULL;
    }
    tokenizer = wordpiece_load_from_string(contents, length, path, error_text, error_text_size);
    free(contents);
    return tokenizer;
}

void wordpiece_free(WordPiece *tokenizer)
{
    if (tokenizer == NULL) {
        return;
    }
    wordpiece_free_partial(tokenizer);
}

size_t wordpiece_vocab_size(const WordPiece *tokenizer)
{
    return tokenizer->token_count;
}

unsigned long wordpiece_unk_id(const WordPiece *tokenizer)
{
    return tokenizer->unk_id;
}

unsigned long wordpiece_cls_id(const WordPiece *tokenizer)
{
    return tokenizer->cls_id;
}

unsigned long wordpiece_sep_id(const WordPiece *tokenizer)
{
    return tokenizer->sep_id;
}

unsigned long wordpiece_token_id(const WordPiece *tokenizer, const char *token_text)
{
    return lookup_bytes(tokenizer, token_text, strlen(token_text));
}

const char *wordpiece_token_text(const WordPiece *tokenizer, unsigned long id)
{
    if (id >= tokenizer->token_count) {
        return NULL;
    }
    return tokenizer->tokens[id];
}

/* ------------------------------------------------------------------ */
/* Normalization (steps 1 to 4)                                         */
/* ------------------------------------------------------------------ */

static int is_removed_by_clean_text(unsigned long code_point)
{
    if (code_point == NUL_CHARACTER || code_point == UTF8_REPLACEMENT_CHARACTER) {
        return 1;
    }
    if (code_point == TAB_CHARACTER || code_point == NEWLINE_CHARACTER || code_point == CARRIAGE_RETURN_CHARACTER) {
        return 0;
    }
    return unicode_is_other(code_point);
}

/* Hugging Face strips accents first and lowercases second; so do we. */
static int append_without_accents_lowercase(NumberList *out, unsigned long code_point)
{
    unsigned long parts[UNICODE_MAX_DECOMPOSITION];
    size_t part_count;
    size_t index;

    if (unicode_is_nonspacing_mark(code_point)) {
        return 1;
    }
    part_count = unicode_decompose(code_point, parts);
    for (index = 0; index < part_count; index++) {
        unsigned long lowered = unicode_to_lowercase(parts[index]);

        if (!number_list_push(out, lowered)) {
            return 0;
        }
    }
    return 1;
}

static int append_normalized(NumberList *out, unsigned long code_point)
{
    if (is_removed_by_clean_text(code_point)) {
        return 1;
    }
    if (unicode_is_whitespace(code_point)) {
        return number_list_push(out, SPACE_CHARACTER);
    }
    if (unicode_is_chinese(code_point)) {
        if (!number_list_push(out, SPACE_CHARACTER)) {
            return 0;
        }
        if (!append_without_accents_lowercase(out, code_point)) {
            return 0;
        }
        return number_list_push(out, SPACE_CHARACTER);
    }
    return append_without_accents_lowercase(out, code_point);
}

static int normalize_to_code_points(const char *text, size_t text_length, NumberList *out)
{
    const unsigned char *bytes = (const unsigned char *)text;
    size_t position = 0;

    while (position < text_length) {
        unsigned long code_point;

        utf8_decode_next(bytes, text_length, &position, &code_point);
        if (!append_normalized(out, code_point)) {
            return 0;
        }
    }
    return 1;
}

char *wordpiece_normalize(const char *text, size_t text_length)
{
    NumberList code_points;
    char *result;
    size_t used = 0;
    size_t index;

    number_list_init(&code_points);
    if (!normalize_to_code_points(text, text_length, &code_points)) {
        number_list_free(&code_points);
        return NULL;
    }
    result = (char *)malloc(code_points.count * UTF8_MAX_ENCODED_LENGTH + 1);
    if (result == NULL) {
        number_list_free(&code_points);
        return NULL;
    }
    for (index = 0; index < code_points.count; index++) {
        used = used + utf8_encode(code_points.items[index], result + used);
    }
    result[used] = '\0';
    number_list_free(&code_points);
    return result;
}

/* ------------------------------------------------------------------ */
/* WordPiece (step 6)                                                   */
/* ------------------------------------------------------------------ */

/* Finds the longest token that starts the characters from start_char
 * (with "##" in front unless it is the first piece of the word). Returns
 * the id and sets *end_char, or WORDPIECE_NOT_FOUND. */
static unsigned long longest_match(const WordPiece *tokenizer,
                                   const char *word_bytes,
                                   const size_t *char_offsets,
                                   size_t char_count,
                                   size_t start_char,
                                   size_t *end_char)
{
    char candidate[CANDIDATE_CAPACITY];
    size_t prefix_length = 0;
    size_t end;

    if (start_char > 0) {
        memcpy(candidate, WORDPIECE_CONTINUATION_PREFIX, CONTINUATION_PREFIX_LENGTH);
        prefix_length = CONTINUATION_PREFIX_LENGTH;
    }
    for (end = char_count; end > start_char; end--) {
        size_t piece_bytes = char_offsets[end] - char_offsets[start_char];
        unsigned long id;

        memcpy(candidate + prefix_length, word_bytes + char_offsets[start_char], piece_bytes);
        id = lookup_bytes(tokenizer, candidate, prefix_length + piece_bytes);
        if (id != WORDPIECE_NOT_FOUND) {
            *end_char = end;
            return id;
        }
    }
    return WORDPIECE_NOT_FOUND;
}

/* Turns one word into its piece ids and appends them to pieces. */
static int encode_word(const WordPiece *tokenizer,
                       const unsigned long *word_chars,
                       size_t char_count,
                       NumberList *pieces)
{
    char word_bytes[WORD_BYTES_CAPACITY];
    size_t char_offsets[WORDPIECE_MAX_CHARS_PER_WORD + 1];
    unsigned long word_piece_ids[WORDPIECE_MAX_CHARS_PER_WORD];
    size_t word_piece_count = 0;
    size_t byte_count = 0;
    size_t start_char = 0;
    size_t index;

    if (char_count > WORDPIECE_MAX_CHARS_PER_WORD) {
        return number_list_push(pieces, tokenizer->unk_id);
    }
    for (index = 0; index < char_count; index++) {
        char_offsets[index] = byte_count;
        byte_count = byte_count + utf8_encode(word_chars[index], word_bytes + byte_count);
    }
    char_offsets[char_count] = byte_count;

    while (start_char < char_count) {
        size_t end_char = 0;
        unsigned long id = longest_match(tokenizer, word_bytes, char_offsets, char_count, start_char, &end_char);

        if (id == WORDPIECE_NOT_FOUND) {
            return number_list_push(pieces, tokenizer->unk_id);
        }
        word_piece_ids[word_piece_count] = id;
        word_piece_count = word_piece_count + 1;
        start_char = end_char;
    }
    for (index = 0; index < word_piece_count; index++) {
        if (!number_list_push(pieces, word_piece_ids[index])) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Pre-tokenization (step 5) and encoding                               */
/* ------------------------------------------------------------------ */

static int encode_pending_word(const WordPiece *tokenizer,
                               const NumberList *chars,
                               size_t word_start,
                               size_t word_end,
                               NumberList *pieces)
{
    if (word_end == word_start) {
        return 1;
    }
    return encode_word(tokenizer, chars->items + word_start, word_end - word_start, pieces);
}

static int encode_all_words(const WordPiece *tokenizer, const NumberList *chars, NumberList *pieces)
{
    size_t word_start = 0;
    size_t index;

    for (index = 0; index < chars->count; index++) {
        unsigned long code_point = chars->items[index];

        if (unicode_is_whitespace(code_point)) {
            if (!encode_pending_word(tokenizer, chars, word_start, index, pieces)) {
                return 0;
            }
            word_start = index + 1;
        } else if (unicode_is_bert_punctuation(code_point)) {
            if (!encode_pending_word(tokenizer, chars, word_start, index, pieces)) {
                return 0;
            }
            if (!encode_word(tokenizer, chars->items + index, 1, pieces)) {
                return 0;
            }
            word_start = index + 1;
        }
    }
    return encode_pending_word(tokenizer, chars, word_start, chars->count, pieces);
}

static size_t pieces_allowed_for(size_t max_length, size_t piece_count)
{
    size_t special_token_count = 2;

    if (max_length == 0) {
        return piece_count;
    }
    if (max_length <= special_token_count) {
        return 0;
    }
    if (piece_count > max_length - special_token_count) {
        return max_length - special_token_count;
    }
    return piece_count;
}

int wordpiece_encode(const WordPiece *tokenizer,
                     const char *text,
                     size_t text_length,
                     size_t max_length,
                     WordPieceEncoding *encoding)
{
    NumberList chars;
    NumberList pieces;
    size_t kept_piece_count;
    size_t index;

    encoding->ids = NULL;
    encoding->count = 0;
    encoding->untruncated_count = 0;
    number_list_init(&chars);
    number_list_init(&pieces);

    if (!normalize_to_code_points(text, text_length, &chars)
        || !encode_all_words(tokenizer, &chars, &pieces)) {
        number_list_free(&chars);
        number_list_free(&pieces);
        return 0;
    }
    number_list_free(&chars);

    kept_piece_count = pieces_allowed_for(max_length, pieces.count);
    encoding->ids = (unsigned long *)malloc((kept_piece_count + 2) * sizeof(unsigned long));
    if (encoding->ids == NULL) {
        number_list_free(&pieces);
        return 0;
    }
    encoding->ids[0] = tokenizer->cls_id;
    for (index = 0; index < kept_piece_count; index++) {
        encoding->ids[index + 1] = pieces.items[index];
    }
    encoding->ids[kept_piece_count + 1] = tokenizer->sep_id;
    encoding->count = kept_piece_count + 2;
    encoding->untruncated_count = pieces.count + 2;
    number_list_free(&pieces);
    return 1;
}

void wordpiece_encoding_free(WordPieceEncoding *encoding)
{
    free(encoding->ids);
    encoding->ids = NULL;
    encoding->count = 0;
    encoding->untruncated_count = 0;
}
