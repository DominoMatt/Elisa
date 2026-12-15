/* Self-contained tests for the WordPiece tokenizer. No framework: each
 * check prints PASS or FAIL, and the exit status is non-zero if any
 * failed. Run from the TOKENIZER folder (make test) so the ../models
 * paths resolve. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "unicode_tables.h"
#include "utf8.h"
#include "wordpiece.h"

#define VOCAB_PATH "../models/minilm-l6-v2/vocab.txt"
#define SENTENCES_PATH "../models/reference/sentences.txt"
#define TOKENS_PATH "../models/reference/tokens.txt"
#define FETCH_HINT "run: sh ../models/fetch_models.sh"

#define EXPECTED_VOCAB_SIZE 30522
#define EXPECTED_PAD_ID 0
#define EXPECTED_UNK_ID 100
#define EXPECTED_CLS_ID 101
#define EXPECTED_SEP_ID 102
#define EXPECTED_MASK_ID 103

#define MAX_SENTENCES 64
#define SENTENCE_ID_SIZE 16
#define VARIANT_SIZE 32
#define MAX_REFERENCE_IDS 1024
#define MAX_REFERENCE_TOKEN_SIZE 128
#define MINILM_MAX_LENGTH 256
#define E5_MAX_LENGTH 512
#define DISTILBERT_MAX_LENGTH 512
#define E5_PREFIX "query: "
#define EXPECTED_REFERENCE_CHECKS 90
#define DETAIL_SIZE 512
#define LONG_WORD_LIMIT WORDPIECE_MAX_CHARS_PER_WORD

static int passed_check_count = 0;
static int failed_check_count = 0;
static WordPiece *vocabulary = NULL;

/* ------------------------------------------------------------------ */
/* Reporting helpers                                                    */
/* ------------------------------------------------------------------ */

static void report_check(const char *test_name, int check_passed, const char *expected, const char *actual)
{
    if (check_passed) {
        passed_check_count = passed_check_count + 1;
        printf("PASS  %s\n", test_name);
        return;
    }
    failed_check_count = failed_check_count + 1;
    printf("FAIL  %s\n", test_name);
    if (expected != NULL && actual != NULL) {
        printf("        expected: %s\n", expected);
        printf("        actual:   %s\n", actual);
    }
}

static void check_text(const char *test_name, const char *expected, const char *actual)
{
    int texts_match = strcmp(expected, actual) == 0;

    report_check(test_name, texts_match, expected, actual);
}

static void check_true(const char *test_name, int condition)
{
    report_check(test_name, condition, NULL, NULL);
}

static void check_whole(const char *test_name, unsigned long expected, unsigned long actual)
{
    char expected_text[64];
    char actual_text[64];

    sprintf(expected_text, "%lu", expected);
    sprintf(actual_text, "%lu", actual);
    report_check(test_name, expected == actual, expected_text, actual_text);
}

static void check_contains(const char *test_name, const char *text, const char *needle)
{
    report_check(test_name, strstr(text, needle) != NULL, needle, text);
}

/* ------------------------------------------------------------------ */
/* Encoding helpers                                                     */
/* ------------------------------------------------------------------ */

/* Encodes text and writes the pieces joined by single spaces, e.g.
 * "[CLS] un ##believ [SEP]". */
static void pieces_of_with(const WordPiece *tokenizer,
                           const char *text,
                           size_t max_length,
                           char *out,
                           size_t out_size)
{
    WordPieceEncoding encoding;
    size_t used = 0;
    size_t index;

    out[0] = '\0';
    if (!wordpiece_encode(tokenizer, text, strlen(text), max_length, &encoding)) {
        strcpy(out, "(out of memory)");
        return;
    }
    for (index = 0; index < encoding.count; index++) {
        const char *piece = wordpiece_token_text(tokenizer, encoding.ids[index]);
        size_t piece_length = strlen(piece);

        if (used + piece_length + 2 >= out_size) {
            break;
        }
        if (index > 0) {
            out[used] = ' ';
            used = used + 1;
        }
        memcpy(out + used, piece, piece_length);
        used = used + piece_length;
        out[used] = '\0';
    }
    wordpiece_encoding_free(&encoding);
}

static void check_pieces(const char *test_name, const char *text, const char *expected_pieces)
{
    char actual[DETAIL_SIZE];

    pieces_of_with(vocabulary, text, 0, actual, sizeof(actual));
    check_text(test_name, expected_pieces, actual);
}

static void check_normalized(const char *test_name, const char *text, size_t length, const char *expected)
{
    char *normalized = wordpiece_normalize(text, length);

    if (normalized == NULL) {
        report_check(test_name, 0, expected, "(out of memory)");
        return;
    }
    check_text(test_name, expected, normalized);
    free(normalized);
}

/* ------------------------------------------------------------------ */
/* File reading                                                         */
/* ------------------------------------------------------------------ */

static char *read_file_or_exit(const char *path)
{
    FILE *file = fopen(path, "rb");
    long size;
    char *buffer;

    if (file == NULL) {
        printf("cannot open %s\n%s\n", path, FETCH_HINT);
        exit(1);
    }
    fseek(file, 0, SEEK_END);
    size = ftell(file);
    fseek(file, 0, SEEK_SET);
    buffer = (char *)malloc((size_t)size + 1);
    if (buffer == NULL || fread(buffer, 1, (size_t)size, file) != (size_t)size) {
        printf("cannot read %s\n", path);
        exit(1);
    }
    buffer[size] = '\0';
    fclose(file);
    return buffer;
}

/* Moves *position to the next line, cuts it at its newline and returns
 * its start, or NULL at the end of the file. */
static char *next_line(char *text, size_t *position)
{
    char *line_start = text + *position;
    char *newline;

    if (*line_start == '\0') {
        return NULL;
    }
    newline = strchr(line_start, '\n');
    if (newline == NULL) {
        *position = *position + strlen(line_start);
        return line_start;
    }
    *newline = '\0';
    *position = (size_t)(newline + 1 - text);
    return line_start;
}

static int hex_digit_value(char digit)
{
    if (digit >= '0' && digit <= '9') {
        return digit - '0';
    }
    if (digit >= 'A' && digit <= 'F') {
        return digit - 'A' + 10;
    }
    return -1;
}

/* Reference tokens write %XX for bytes outside printable ASCII and for '%'. */
static void percent_decode(const char *encoded, char *decoded)
{
    size_t out = 0;
    size_t index = 0;

    while (encoded[index] != '\0') {
        if (encoded[index] == '%') {
            int high = hex_digit_value(encoded[index + 1]);
            int low = hex_digit_value(encoded[index + 2]);

            decoded[out] = (char)(high * 16 + low);
            index = index + 3;
        } else {
            decoded[out] = encoded[index];
            index = index + 1;
        }
        out = out + 1;
    }
    decoded[out] = '\0';
}

/* ------------------------------------------------------------------ */
/* The 90 reference tokenizations                                       */
/* ------------------------------------------------------------------ */

typedef struct {
    char id[SENTENCE_ID_SIZE];
    char *text;
} Sentence;

static Sentence sentences[MAX_SENTENCES];
static size_t sentence_count = 0;

/* What the "tokens" line said, kept until its "strings" line arrives. */
typedef struct {
    char sentence_id[SENTENCE_ID_SIZE];
    char variant[VARIANT_SIZE];
    unsigned long untruncated_count;
    size_t count;
    unsigned long ids[MAX_REFERENCE_IDS];
} ReferenceTokens;

static void load_sentences(void)
{
    char *file_text = read_file_or_exit(SENTENCES_PATH);
    size_t position = 0;
    char *line = next_line(file_text, &position);

    while (line != NULL) {
        char *tab = strchr(line, '\t');

        if (line[0] != '#' && tab != NULL && sentence_count < MAX_SENTENCES) {
            Sentence *sentence = &sentences[sentence_count];

            *tab = '\0';
            strncpy(sentence->id, line, SENTENCE_ID_SIZE - 1);
            sentence->id[SENTENCE_ID_SIZE - 1] = '\0';
            sentence->text = (char *)malloc(strlen(tab + 1) + 1);
            strcpy(sentence->text, tab + 1);
            sentence_count = sentence_count + 1;
        }
        line = next_line(file_text, &position);
    }
    free(file_text);
}

static const char *sentence_text(const char *sentence_id)
{
    size_t index;

    for (index = 0; index < sentence_count; index++) {
        if (strcmp(sentences[index].id, sentence_id) == 0) {
            return sentences[index].text;
        }
    }
    return NULL;
}

static size_t max_length_for_variant(const char *variant)
{
    if (strcmp(variant, "minilm") == 0) {
        return MINILM_MAX_LENGTH;
    }
    if (strcmp(variant, "e5") == 0) {
        return E5_MAX_LENGTH;
    }
    return DISTILBERT_MAX_LENGTH;
}

/* Parses "tokens <id> <variant> <untruncated> <count> <tokenid>...". */
static void parse_tokens_line(char *line, ReferenceTokens *reference)
{
    char *field = strtok(line, " ");
    size_t index;

    field = strtok(NULL, " ");
    strcpy(reference->sentence_id, field);
    field = strtok(NULL, " ");
    strcpy(reference->variant, field);
    field = strtok(NULL, " ");
    reference->untruncated_count = strtoul(field, NULL, 10);
    field = strtok(NULL, " ");
    reference->count = (size_t)strtoul(field, NULL, 10);
    for (index = 0; index < reference->count; index++) {
        field = strtok(NULL, " ");
        reference->ids[index] = strtoul(field, NULL, 10);
    }
}

/* Compares one encoding with the reference ids and the "strings" line.
 * Returns a description of the first difference, or NULL if all match. */
static const char *find_difference(const WordPieceEncoding *encoding,
                                   const ReferenceTokens *reference,
                                   char *strings_line,
                                   char *detail)
{
    char *field = strtok(strings_line, " ");
    size_t index;

    if (encoding->untruncated_count != reference->untruncated_count) {
        sprintf(detail, "untruncated count %lu, expected %lu",
                (unsigned long)encoding->untruncated_count, reference->untruncated_count);
        return detail;
    }
    if (encoding->count != reference->count) {
        sprintf(detail, "count %lu, expected %lu", (unsigned long)encoding->count, (unsigned long)reference->count);
        return detail;
    }
    for (index = 0; index < reference->count; index++) {
        if (encoding->ids[index] != reference->ids[index]) {
            sprintf(detail, "id at position %lu is %lu, expected %lu",
                    (unsigned long)index, encoding->ids[index], reference->ids[index]);
            return detail;
        }
    }

    /* skip "strings", id, variant, count */
    for (index = 0; index < 3; index++) {
        field = strtok(NULL, " ");
    }
    for (index = 0; index < reference->count; index++) {
        char expected_piece[MAX_REFERENCE_TOKEN_SIZE];
        const char *actual_piece = wordpiece_token_text(vocabulary, encoding->ids[index]);

        field = strtok(NULL, " ");
        percent_decode(field, expected_piece);
        if (strcmp(expected_piece, actual_piece) != 0) {
            sprintf(detail, "piece at position %lu is \"%s\", expected \"%s\"",
                    (unsigned long)index, actual_piece, expected_piece);
            return detail;
        }
    }
    return NULL;
}

static void check_one_reference(const ReferenceTokens *reference, char *strings_line)
{
    char test_name[DETAIL_SIZE];
    char detail[DETAIL_SIZE];
    const char *text = sentence_text(reference->sentence_id);
    const char *prefix = "";
    char *full_text;
    WordPieceEncoding encoding;
    const char *difference;

    sprintf(test_name, "reference %s %s", reference->sentence_id, reference->variant);
    if (text == NULL) {
        report_check(test_name, 0, "a sentence with this id", "none");
        return;
    }
    if (strcmp(reference->variant, "e5") == 0) {
        prefix = E5_PREFIX;
    }
    full_text = (char *)malloc(strlen(prefix) + strlen(text) + 1);
    strcpy(full_text, prefix);
    strcat(full_text, text);
    if (!wordpiece_encode(vocabulary, full_text, strlen(full_text),
                          max_length_for_variant(reference->variant), &encoding)) {
        report_check(test_name, 0, "an encoding", "out of memory");
        free(full_text);
        return;
    }
    difference = find_difference(&encoding, reference, strings_line, detail);
    if (difference == NULL) {
        check_true(test_name, 1);
    } else {
        report_check(test_name, 0, "the reference tokens", difference);
    }
    wordpiece_encoding_free(&encoding);
    free(full_text);
}

static void test_reference_tokenizations(void)
{
    char *file_text = read_file_or_exit(TOKENS_PATH);
    size_t position = 0;
    char *line = next_line(file_text, &position);
    ReferenceTokens *reference = (ReferenceTokens *)malloc(sizeof(ReferenceTokens));
    int checked_count = 0;

    load_sentences();
    check_whole("reference: 30 sentences loaded", 30, sentence_count);
    while (line != NULL) {
        if (strncmp(line, "tokens ", 7) == 0) {
            parse_tokens_line(line, reference);
        } else if (strncmp(line, "strings ", 8) == 0) {
            check_one_reference(reference, line);
            checked_count = checked_count + 1;
        }
        line = next_line(file_text, &position);
    }
    check_whole("reference: 30 sentences x 3 variants checked", EXPECTED_REFERENCE_CHECKS, (unsigned long)checked_count);
    free(reference);
    free(file_text);
}

/* ------------------------------------------------------------------ */
/* Vocabulary and special tokens                                        */
/* ------------------------------------------------------------------ */

static void test_vocabulary_facts(void)
{
    check_whole("vocab size", EXPECTED_VOCAB_SIZE, wordpiece_vocab_size(vocabulary));
    check_whole("[PAD] id", EXPECTED_PAD_ID, wordpiece_token_id(vocabulary, "[PAD]"));
    check_whole("[UNK] id", EXPECTED_UNK_ID, wordpiece_unk_id(vocabulary));
    check_whole("[CLS] id", EXPECTED_CLS_ID, wordpiece_cls_id(vocabulary));
    check_whole("[SEP] id", EXPECTED_SEP_ID, wordpiece_sep_id(vocabulary));
    check_whole("[MASK] id", EXPECTED_MASK_ID, wordpiece_token_id(vocabulary, "[MASK]"));
    check_text("token text of id 101", "[CLS]", wordpiece_token_text(vocabulary, EXPECTED_CLS_ID));
    check_true("an id past the end has no text", wordpiece_token_text(vocabulary, EXPECTED_VOCAB_SIZE) == NULL);
    check_whole("a missing token is not found", WORDPIECE_NOT_FOUND,
                wordpiece_token_id(vocabulary, "zorgblatt"));
}

/* ------------------------------------------------------------------ */
/* UTF-8                                                                */
/* ------------------------------------------------------------------ */

static unsigned long decode_first(const char *bytes, size_t length, int *well_formed, size_t *used)
{
    size_t position = 0;
    unsigned long code_point = 0;

    *well_formed = utf8_decode_next((const unsigned char *)bytes, length, &position, &code_point);
    *used = position;
    return code_point;
}

static void check_decode(const char *test_name,
                         const char *bytes,
                         size_t length,
                         unsigned long expected_code_point,
                         int expected_well_formed,
                         size_t expected_used)
{
    int well_formed;
    size_t used;
    unsigned long code_point = decode_first(bytes, length, &well_formed, &used);
    int everything_matches = code_point == expected_code_point
                             && well_formed == expected_well_formed
                             && used == expected_used;

    report_check(test_name, everything_matches, NULL, NULL);
}

static void test_utf8_decoding(void)
{
    char encoded[UTF8_MAX_ENCODED_LENGTH];
    unsigned long sample_code_points[5];
    size_t index;

    check_decode("utf8: ASCII", "A", 1, 0x41, 1, 1);
    check_decode("utf8: two bytes (e acute)", "\xC3\xA9", 2, 0xE9, 1, 2);
    check_decode("utf8: three bytes (euro sign)", "\xE2\x82\xAC", 3, 0x20AC, 1, 3);
    check_decode("utf8: four bytes (grinning face)", "\xF0\x9F\x98\x80", 4, 0x1F600, 1, 4);
    check_decode("utf8: stray continuation byte", "\x80", 1, 0xFFFD, 0, 1);
    check_decode("utf8: truncated sequence at the end", "\xE2\x82", 2, 0xFFFD, 0, 1);
    check_decode("utf8: lead byte then ASCII", "\xE2" "A", 2, 0xFFFD, 0, 1);
    check_decode("utf8: overlong slash", "\xC0\xAF", 2, 0xFFFD, 0, 1);
    check_decode("utf8: overlong three-byte form", "\xE0\x80\x80", 3, 0xFFFD, 0, 1);
    check_decode("utf8: surrogate", "\xED\xA0\x80", 3, 0xFFFD, 0, 1);
    check_decode("utf8: above U+10FFFF", "\xF4\x90\x80\x80", 4, 0xFFFD, 0, 1);
    check_decode("utf8: byte 0xFF", "\xFF", 1, 0xFFFD, 0, 1);

    sample_code_points[0] = 0x41;
    sample_code_points[1] = 0xE9;
    sample_code_points[2] = 0x20AC;
    sample_code_points[3] = 0x1F600;
    sample_code_points[4] = 0x10FFFF;
    for (index = 0; index < 5; index++) {
        size_t length = utf8_encode(sample_code_points[index], encoded);
        int well_formed;
        size_t used;
        unsigned long decoded = decode_first(encoded, length, &well_formed, &used);

        check_true("utf8: encode then decode gives the same code point",
                   well_formed && decoded == sample_code_points[index] && used == length);
    }
    check_whole("utf8: encoding a surrogate gives U+FFFD (3 bytes)", 3, utf8_encode(0xD800, encoded));

    check_normalized("utf8: bad bytes vanish from the text", "a\xFF" "b\x80" "c", 5, "abc");
    check_pieces("utf8: invalid input still tokenizes", "ab\xC0\xAF" "cd", "[CLS] abc ##d [SEP]");
}

/* ------------------------------------------------------------------ */
/* Normalization, CJK, punctuation                                      */
/* ------------------------------------------------------------------ */

static void test_normalization(void)
{
    check_normalized("accents: Latin", "Caf\xC3\xA9 \xC3\x91" "and\xC3\xBA \xC3\x85ngstr\xC3\xB6m",
                     strlen("Caf\xC3\xA9 \xC3\x91" "and\xC3\xBA \xC3\x85ngstr\xC3\xB6m"),
                     "cafe nandu angstrom");
    check_normalized("accents: Greek tonos", "\xCE\x86\xCE\xBB\xCF\x86\xCE\xB1", 8,
                     "\xCE\xB1\xCE\xBB\xCF\x86\xCE\xB1");
    check_normalized("accents: Cyrillic short i", "\xD0\x99", 2, "\xD0\xB8");
    check_normalized("accents: a combining mark alone is dropped", "e\xCC\x81", 3, "e");
    check_normalized("accents: Hangul syllable becomes jamo", "\xED\x95\x9C", 3, "\xE1\x84\x92\xE1\x85\xA1\xE1\x86\xAB");
    check_normalized("lowercase: ASCII and Latin", "HELLO \xC3\x89", 8, "hello e");
    check_normalized("lowercase: Greek and Cyrillic", "\xCE\xA3\xD0\x96", 4, "\xCF\x83\xD0\xB6");
    check_normalized("lowercase: U+0130 (I with dot) becomes i", "\xC4\xB0", 2, "i");
    check_normalized("clean: control characters vanish", "a\x01" "b\x7F" "c", 5, "abc");
    check_normalized("clean: NUL byte inside the text vanishes", "a\0b", 3, "ab");
    check_normalized("clean: tab, newline and CR become spaces", "a\tb\nc\rd", 7, "a b c d");
    check_normalized("clean: no-break space is a space", "a\xC2\xA0" "b", 4, "a b");
    check_normalized("clean: zero-width space (a format character) vanishes", "a\xE2\x80\x8B" "b", 5, "ab");
    check_normalized("clean: U+FFFD vanishes", "a\xEF\xBF\xBD" "b", 5, "ab");
    check_normalized("empty text", "", 0, "");
    check_true("unicode version is set", strlen(unicode_version()) > 0);
}

static void test_cjk_and_punctuation(void)
{
    check_normalized("cjk: spaces around an ideograph", "a\xE4\xB8\xAD" "b", 5, "a \xE4\xB8\xAD b");
    check_normalized("cjk: neighbours each get spaces", "\xE4\xB8\x96\xE7\x95\x8C", 6,
                     " \xE4\xB8\x96  \xE7\x95\x8C ");
    check_pieces("cjk: ideograph in the vocab is its own piece", "a\xE4\xB8\x96" "b", "[CLS] a \xE4\xB8\x96 b [SEP]");
    check_pieces("cjk: ideograph not in the vocab is [UNK]", "a\xE7\x95\x8C" "b", "[CLS] a [UNK] b [SEP]");
    check_true("cjk: the Chinese test knows U+20000", unicode_is_chinese(0x20000));
    check_true("cjk: kana is not Chinese", !unicode_is_chinese(0x3042));

    check_pieces("punctuation: every mark is its own token", "a,b!c", "[CLS] a , b ! c [SEP]");
    check_pieces("punctuation: apostrophe splits", "don't", "[CLS] don ' t [SEP]");
    check_pieces("punctuation: ASCII symbols count", "$5+x", "[CLS] $ 5 + x [SEP]");
    check_pieces("punctuation: runs split one by one", "?!?!", "[CLS] ? ! ? ! [SEP]");
    check_pieces("punctuation: Unicode quotes count", "\xC2\xAB" "hi\xC2\xBB", "[CLS] \xC2\xAB hi \xC2\xBB [SEP]");
    check_true("punctuation: underscore is ASCII punctuation", unicode_is_bert_punctuation('_'));
    check_true("punctuation: digits and letters are not", !unicode_is_bert_punctuation('a') && !unicode_is_bert_punctuation('7'));
    check_pieces("white space: runs collapse", "  a \t b\n\n c  ", "[CLS] a b c [SEP]");
}

/* ------------------------------------------------------------------ */
/* WordPiece rules                                                      */
/* ------------------------------------------------------------------ */

static void encode_repeated_a(size_t repeat_count, WordPieceEncoding *encoding)
{
    char *text = (char *)malloc(repeat_count + 1);

    memset(text, 'a', repeat_count);
    text[repeat_count] = '\0';
    wordpiece_encode(vocabulary, text, repeat_count, 0, encoding);
    free(text);
}

static void test_word_length_rule(void)
{
    WordPieceEncoding at_limit;
    WordPieceEncoding over_limit;

    encode_repeated_a(LONG_WORD_LIMIT, &at_limit);
    check_true("100-char word is split into several pieces", at_limit.count > 3);
    check_true("100-char word: no [UNK] piece", at_limit.ids[1] != wordpiece_unk_id(vocabulary));

    encode_repeated_a(LONG_WORD_LIMIT + 1, &over_limit);
    check_whole("101-char word is one [UNK]: count", 3, over_limit.count);
    check_whole("101-char word: the piece is [UNK]", wordpiece_unk_id(vocabulary), over_limit.ids[1]);
    wordpiece_encoding_free(&at_limit);
    wordpiece_encoding_free(&over_limit);
}

static void test_unknown_words(void)
{
    check_pieces("unmatched character makes the whole word [UNK]", "hello a\xF0\x9F\x98\x80 world",
                 "[CLS] hello [UNK] world [SEP]");
    check_pieces("a word with no matching start is [UNK]", "\xF0\x9F\x98\x80", "[CLS] [UNK] [SEP]");
    check_pieces("unknown word from the reference set", "zorgblatt", "[CLS] z ##org ##bla ##tt [SEP]");
}

static void test_truncation(void)
{
    char actual[DETAIL_SIZE];
    WordPieceEncoding encoding;
    const char *text = "a b c d e";

    pieces_of_with(vocabulary, text, 4, actual, sizeof(actual));
    check_text("truncation: max 4 keeps two pieces and [SEP]", "[CLS] a b [SEP]", actual);
    pieces_of_with(vocabulary, text, 7, actual, sizeof(actual));
    check_text("truncation: exact fit changes nothing", "[CLS] a b c d e [SEP]", actual);
    pieces_of_with(vocabulary, text, 100, actual, sizeof(actual));
    check_text("truncation: a long limit changes nothing", "[CLS] a b c d e [SEP]", actual);
    pieces_of_with(vocabulary, text, 2, actual, sizeof(actual));
    check_text("truncation: max 2 leaves [CLS] [SEP]", "[CLS] [SEP]", actual);
    pieces_of_with(vocabulary, text, 1, actual, sizeof(actual));
    check_text("truncation: a limit below 2 still keeps both special tokens", "[CLS] [SEP]", actual);

    wordpiece_encode(vocabulary, text, strlen(text), 4, &encoding);
    check_whole("truncation: count after", 4, encoding.count);
    check_whole("truncation: untruncated count", 7, encoding.untruncated_count);
    check_whole("truncation: [SEP] stays last", EXPECTED_SEP_ID, encoding.ids[encoding.count - 1]);
    wordpiece_encoding_free(&encoding);
}

static void test_empty_input(void)
{
    WordPieceEncoding encoding;

    wordpiece_encode(vocabulary, "", 0, 0, &encoding);
    check_whole("empty text: two ids", 2, encoding.count);
    check_whole("empty text: [CLS] first", EXPECTED_CLS_ID, encoding.ids[0]);
    check_whole("empty text: [SEP] last", EXPECTED_SEP_ID, encoding.ids[1]);
    wordpiece_encoding_free(&encoding);
    check_pieces("only white space is empty too", " \t\n ", "[CLS] [SEP]");
}

/* A tiny vocabulary shows the greedy longest-match rule clearly. */
static void test_greedy_matching(void)
{
    const char *tiny_vocabulary =
        "[UNK]\n[CLS]\n[SEP]\nun\n##believ\n##able\n##ably\n##a\n##b\n##bly\nab\na\n##c\n##bc\nx\n";
    char error_text[WORDPIECE_ERROR_TEXT_SIZE];
    WordPiece *tiny = wordpiece_load_from_string(tiny_vocabulary, strlen(tiny_vocabulary), "tiny",
                                                 error_text, sizeof(error_text));
    char actual[DETAIL_SIZE];

    check_true("greedy: tiny vocabulary loads", tiny != NULL);
    if (tiny == NULL) {
        return;
    }
    pieces_of_with(tiny, "unbelievable", 0, actual, sizeof(actual));
    check_text("greedy: unbelievable", "[CLS] un ##believ ##able [SEP]", actual);
    pieces_of_with(tiny, "Unbelievably", 0, actual, sizeof(actual));
    check_text("greedy: Unbelievably, lower-cased first", "[CLS] un ##believ ##ably [SEP]", actual);
    pieces_of_with(tiny, "unbe", 0, actual, sizeof(actual));
    check_text("greedy: ##b matches but ##e does not, so [UNK]", "[CLS] [UNK] [SEP]", actual);
    pieces_of_with(tiny, "un", 0, actual, sizeof(actual));
    check_text("greedy: whole word", "[CLS] un [SEP]", actual);
    pieces_of_with(tiny, "unable", 0, actual, sizeof(actual));
    check_text("greedy: un + ##able", "[CLS] un ##able [SEP]", actual);
    pieces_of_with(tiny, "abc", 0, actual, sizeof(actual));
    check_text("greedy: longest first, ab beats a ##bc", "[CLS] ab ##c [SEP]", actual);
    pieces_of_with(tiny, "abd", 0, actual, sizeof(actual));
    check_text("greedy: one unmatched position makes the whole word [UNK]", "[CLS] [UNK] [SEP]", actual);
    pieces_of_with(tiny, "abbly x", 0, actual, sizeof(actual));
    check_text("greedy: longest continuation ##bly beats ##b", "[CLS] ab ##bly x [SEP]", actual);
    pieces_of_with(tiny, "ably", 0, actual, sizeof(actual));
    check_text("greedy: no backtracking, ab then ##ly fails", "[CLS] [UNK] [SEP]", actual);
    wordpiece_free(tiny);
}

/* ------------------------------------------------------------------ */
/* Vocabulary files that cannot be used                                 */
/* ------------------------------------------------------------------ */

static void check_load_fails(const char *test_name, const char *text, size_t length, const char *expected_message)
{
    char error_text[WORDPIECE_ERROR_TEXT_SIZE];
    WordPiece *loaded;

    error_text[0] = '\0';
    loaded = wordpiece_load_from_string(text, length, "vocab.txt", error_text, sizeof(error_text));
    if (loaded != NULL) {
        wordpiece_free(loaded);
        report_check(test_name, 0, expected_message, "(loaded)");
        return;
    }
    check_contains(test_name, error_text, expected_message);
}

static void test_bad_vocabularies(void)
{
    char error_text[WORDPIECE_ERROR_TEXT_SIZE];
    WordPiece *missing = wordpiece_load("no/such/vocab.txt", error_text, sizeof(error_text));
    const char *crlf_text = "[UNK]\r\n[CLS]\r\n[SEP]\r\nhi\r\n";
    WordPiece *crlf;

    check_true("missing vocab file: NULL", missing == NULL);
    check_contains("missing vocab file: message", error_text, "cannot open no/such/vocab.txt");

    check_load_fails("malformed vocab: empty file", "", 0, "vocab.txt:1: expected a vocabulary");
    check_load_fails("malformed vocab: empty line", "[UNK]\n\n[CLS]\n", 13, "vocab.txt:2: expected a token");
    check_load_fails("malformed vocab: repeated token", "[UNK]\n[CLS]\n[SEP]\nhi\nhi\n", 23,
                     "vocab.txt:5: expected a new token, found a repeat of hi");
    check_load_fails("malformed vocab: no [UNK]", "[CLS]\n[SEP]\nhi\n", 15, "expected the special token [UNK]");
    check_load_fails("malformed vocab: no [SEP]", "[UNK]\n[CLS]\nhi\n", 15, "expected the special token [SEP]");
    check_load_fails("malformed vocab: NUL byte", "[UNK]\n[CL\0S]\n", 13, "vocab.txt:2: expected text, found a NUL byte");

    crlf = wordpiece_load_from_string(crlf_text, strlen(crlf_text), "crlf", error_text, sizeof(error_text));
    check_true("vocab with CRLF line ends loads", crlf != NULL);
    if (crlf != NULL) {
        check_whole("CRLF vocab: token count", 4, wordpiece_vocab_size(crlf));
        check_text("CRLF vocab: no carriage return left in a token", "hi", wordpiece_token_text(crlf, 3));
        wordpiece_free(crlf);
    }
}

int main(void)
{
    char error_text[WORDPIECE_ERROR_TEXT_SIZE];

    vocabulary = wordpiece_load(VOCAB_PATH, error_text, sizeof(error_text));
    if (vocabulary == NULL) {
        printf("%s\n", error_text);
        printf("The pretrained models are missing. %s\n", FETCH_HINT);
        return 1;
    }

    test_vocabulary_facts();
    test_utf8_decoding();
    test_normalization();
    test_cjk_and_punctuation();
    test_word_length_rule();
    test_unknown_words();
    test_truncation();
    test_empty_input();
    test_greedy_matching();
    test_bad_vocabularies();
    test_reference_tokenizations();

    wordpiece_free(vocabulary);
    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    if (failed_check_count > 0) {
        return 1;
    }
    return 0;
}
