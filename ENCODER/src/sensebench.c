/* The word-sense and stand-in benchmark. See sensebench.h. */

#include "sensebench.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model_session.h"
#include "tensor_ops.h"

#define MAX_WORDS 256
#define MAX_GROUP_MEMBERS 16
#define KEYWORD_SIZE 32
#define WORD_SIZE 64
#define CONTINUATION_PREFIX_LENGTH 2
#define TIE_TOLERANCE 1e-9
#define SPLIT_SEED 1966UL
#define SPLIT_RANDOM_MULTIPLIER 1103515245UL
#define SPLIT_RANDOM_INCREMENT 12345UL
#define SPLIT_RANDOM_MASK 0x7fffffffUL
#define SPLIT_RANDOM_SHIFT 8
#define WORST_ERROR_COUNT 10
#define HARDEST_WORD_COUNT 5
#define MS_PER_SECOND 1000.0
#define MIN_ROW_CAPACITY 64
#define MAX_PREFIX_LENGTH 256

static void set_error(char *error_text, size_t error_text_size, const char *message)
{
    strncpy(error_text, message, error_text_size - 1);
    error_text[error_text_size - 1] = '\0';
}

/* ------------------------------------------------------------------ */
/* Data tables                                                          */
/* ------------------------------------------------------------------ */

static void set_line_error(char *error_text, size_t error_text_size, const char *name,
                           unsigned long line_number, const char *what)
{
    char message[SENSEBENCH_ERROR_TEXT_SIZE];

    sprintf(message, "%.200s:%lu: expected %.200s", name, line_number, what);
    set_error(error_text, error_text_size, message);
}

static int add_row(DataTable *table, size_t *capacity, const TableRow *row)
{
    if (table->count == *capacity) {
        size_t new_capacity = *capacity == 0 ? MIN_ROW_CAPACITY : *capacity * 2;
        TableRow *grown = (TableRow *)realloc(table->rows, new_capacity * sizeof(TableRow));

        if (grown == NULL) {
            return 0;
        }
        table->rows = grown;
        *capacity = new_capacity;
    }
    table->rows[table->count] = *row;
    table->count = table->count + 1;
    return 1;
}

/* Splits one line (NUL-terminated, edited in place) at its TABs. Returns the number of
 * fields found, or 0 when there are more than SENSEBENCH_MAX_FIELDS. */
static size_t split_fields(char *line, const char **fields)
{
    size_t field_count = 0;
    char *cursor = line;

    fields[field_count] = cursor;
    field_count = 1;
    while (*cursor != '\0') {
        if (*cursor == '\t') {
            *cursor = '\0';
            if (field_count == SENSEBENCH_MAX_FIELDS) {
                return 0;
            }
            fields[field_count] = cursor + 1;
            field_count = field_count + 1;
        }
        cursor = cursor + 1;
    }
    return field_count;
}

static int table_parse(const char *text, size_t length, const char *name, size_t field_count,
                       const char *shape_description, DataTable *table,
                       char *error_text, size_t error_text_size)
{
    size_t capacity = 0;
    size_t position = 0;
    unsigned long line_number = 0;

    memset(table, 0, sizeof(*table));
    table->field_count = field_count;
    strncpy(table->name, name, sizeof(table->name) - 1);
    table->text = (char *)malloc(length + 1);
    if (table->text == NULL) {
        set_error(error_text, error_text_size, "not enough memory for the data file");
        return 0;
    }
    memcpy(table->text, text, length);
    table->text[length] = '\0';

    while (position < length) {
        char *line = table->text + position;
        size_t line_length = 0;
        const char *fields[SENSEBENCH_MAX_FIELDS];
        TableRow row;
        size_t found;
        size_t field_index;

        while (position + line_length < length && line[line_length] != '\n') {
            line_length = line_length + 1;
        }
        position = position + line_length + 1;
        line[line_length] = '\0';
        if (line_length > 0 && line[line_length - 1] == '\r') {
            line[line_length - 1] = '\0';
        }
        line_number = line_number + 1;
        if (line[0] == '\0' || line[0] == '#') {
            continue;
        }

        found = split_fields(line, fields);
        if (found != field_count) {
            set_line_error(error_text, error_text_size, name, line_number, shape_description);
            data_table_free(table);
            return 0;
        }
        memset(&row, 0, sizeof(row));
        for (field_index = 0; field_index < field_count; field_index++) {
            if (fields[field_index][0] == '\0') {
                set_line_error(error_text, error_text_size, name, line_number, "no empty field");
                data_table_free(table);
                return 0;
            }
            row.fields[field_index] = fields[field_index];
        }
        row.line_number = line_number;
        if (!add_row(table, &capacity, &row)) {
            set_error(error_text, error_text_size, "not enough memory for the data rows");
            data_table_free(table);
            return 0;
        }
    }
    return 1;
}

void data_table_free(DataTable *table)
{
    free(table->rows);
    free(table->text);
    memset(table, 0, sizeof(*table));
}

int senses_parse(const char *text, size_t length, const char *name,
                 DataTable *table, char *error_text, size_t error_text_size)
{
    return table_parse(text, length, name, SENSES_FIELD_COUNT, "word TAB sense TAB sentence",
                       table, error_text, error_text_size);
}

int standins_parse(const char *text, size_t length, const char *name,
                   DataTable *table, char *error_text, size_t error_text_size)
{
    size_t row_index;

    if (!table_parse(text, length, name, STANDINS_FIELD_COUNT,
                     "keyword TAB role TAB word TAB sentence", table, error_text, error_text_size)) {
        return 0;
    }
    for (row_index = 0; row_index < table->count; row_index++) {
        const TableRow *row = &table->rows[row_index];
        const char *role = row->fields[STANDINS_FIELD_ROLE];

        if (strcmp(role, STANDINS_ROLE_STANDIN) != 0 && strcmp(role, STANDINS_ROLE_NOT) != 0) {
            set_line_error(error_text, error_text_size, name, row->line_number,
                           "the role \"standin\" or \"not\"");
            data_table_free(table);
            return 0;
        }
    }
    return 1;
}

int templates_parse(const char *text, size_t length, const char *name,
                    DataTable *table, char *error_text, size_t error_text_size)
{
    return table_parse(text, length, name, TEMPLATES_FIELD_COUNT, "KEYWORD TAB sentence",
                       table, error_text, error_text_size);
}

static char *read_whole_file(const char *path, size_t *length, char *error_text, size_t error_text_size)
{
    FILE *stream = fopen(path, "rb");
    long file_size;
    char *contents;
    size_t read_count;

    if (stream == NULL) {
        char message[SENSEBENCH_ERROR_TEXT_SIZE];

        sprintf(message, "cannot open %.300s", path);
        set_error(error_text, error_text_size, message);
        return NULL;
    }
    fseek(stream, 0L, SEEK_END);
    file_size = ftell(stream);
    fseek(stream, 0L, SEEK_SET);
    if (file_size < 0) {
        fclose(stream);
        set_error(error_text, error_text_size, "cannot read the size of a data file");
        return NULL;
    }
    contents = (char *)malloc((size_t)file_size + 1);
    if (contents == NULL) {
        fclose(stream);
        set_error(error_text, error_text_size, "not enough memory for the data file");
        return NULL;
    }
    read_count = fread(contents, 1, (size_t)file_size, stream);
    fclose(stream);
    contents[read_count] = '\0';
    *length = read_count;
    return contents;
}

typedef int (*ParseFunction)(const char *, size_t, const char *, DataTable *, char *, size_t);

static int load_with(ParseFunction parse, const char *path, DataTable *table,
                     char *error_text, size_t error_text_size)
{
    size_t length = 0;
    char *contents = read_whole_file(path, &length, error_text, error_text_size);
    int parsed;

    if (contents == NULL) {
        return 0;
    }
    parsed = parse(contents, length, path, table, error_text, error_text_size);
    free(contents);
    return parsed;
}

int senses_load(const char *path, DataTable *table, char *error_text, size_t error_text_size)
{
    return load_with(senses_parse, path, table, error_text, error_text_size);
}

int standins_load(const char *path, DataTable *table, char *error_text, size_t error_text_size)
{
    return load_with(standins_parse, path, table, error_text, error_text_size);
}

int templates_load(const char *path, DataTable *table, char *error_text, size_t error_text_size)
{
    return load_with(templates_parse, path, table, error_text, error_text_size);
}

/* ------------------------------------------------------------------ */
/* Locating a word                                                      */
/* ------------------------------------------------------------------ */

static char *join_prefix_and_sentence(const char *prefix, const char *sentence)
{
    size_t prefix_length = strlen(prefix);
    size_t sentence_length = strlen(sentence);
    char *joined = (char *)malloc(prefix_length + sentence_length + 1);

    if (joined == NULL) {
        return NULL;
    }
    memcpy(joined, prefix, prefix_length);
    memcpy(joined + prefix_length, sentence, sentence_length + 1);
    return joined;
}

static int token_is_continuation(const WordPiece *tokenizer, unsigned long token_id)
{
    const char *text = wordpiece_token_text(tokenizer, token_id);

    if (text == NULL) {
        return 0;
    }
    return strncmp(text, WORDPIECE_CONTINUATION_PREFIX, CONTINUATION_PREFIX_LENGTH) == 0;
}

static int pieces_match_at(const WordPieceEncoding *sentence, size_t position,
                           const WordPieceEncoding *word, size_t word_piece_count)
{
    size_t index;

    for (index = 0; index < word_piece_count; index++) {
        unsigned long sentence_id = sentence->ids[position + index];
        unsigned long word_id = word->ids[1 + index];

        if (sentence_id != word_id) {
            return 0;
        }
    }
    return 1;
}

int sensebench_locate_word(const WordPiece *tokenizer,
                           const char *prefix,
                           const char *word,
                           const char *sentence,
                           size_t *first_position,
                           size_t *piece_count,
                           char *error_text,
                           size_t error_text_size)
{
    WordPieceEncoding sentence_pieces;
    WordPieceEncoding word_pieces;
    WordPieceEncoding prefix_pieces;
    char *full_text = join_prefix_and_sentence(prefix, sentence);
    size_t word_piece_count;
    size_t prefix_piece_count;
    size_t search_start;
    size_t search_end;
    size_t position;
    int found = 0;

    if (full_text == NULL) {
        set_error(error_text, error_text_size, "not enough memory for the text");
        return 0;
    }
    if (!wordpiece_encode(tokenizer, full_text, strlen(full_text), 0, &sentence_pieces)) {
        free(full_text);
        set_error(error_text, error_text_size, "not enough memory for the tokens");
        return 0;
    }
    free(full_text);
    if (!wordpiece_encode(tokenizer, word, strlen(word), 0, &word_pieces)) {
        wordpiece_encoding_free(&sentence_pieces);
        set_error(error_text, error_text_size, "not enough memory for the tokens");
        return 0;
    }
    if (!wordpiece_encode(tokenizer, prefix, strlen(prefix), 0, &prefix_pieces)) {
        wordpiece_encoding_free(&sentence_pieces);
        wordpiece_encoding_free(&word_pieces);
        set_error(error_text, error_text_size, "not enough memory for the tokens");
        return 0;
    }

    /* Every encoding has [CLS] first and [SEP] last. */
    word_piece_count = word_pieces.count - 2;
    prefix_piece_count = prefix_pieces.count - 2;
    search_start = 1 + prefix_piece_count;
    search_end = sentence_pieces.count - 1;

    if (word_piece_count > 0 && search_end >= search_start + word_piece_count) {
        for (position = search_start; position + word_piece_count <= search_end; position++) {
            size_t after = position + word_piece_count;
            int followed_by_continuation = after < search_end
                                           && token_is_continuation(tokenizer, sentence_pieces.ids[after]);

            if (followed_by_continuation) {
                continue;
            }
            if (pieces_match_at(&sentence_pieces, position, &word_pieces, word_piece_count)) {
                *first_position = position;
                *piece_count = word_piece_count;
                found = 1;
                break;
            }
        }
    }
    wordpiece_encoding_free(&sentence_pieces);
    wordpiece_encoding_free(&word_pieces);
    wordpiece_encoding_free(&prefix_pieces);
    if (!found) {
        char message[SENSEBENCH_ERROR_TEXT_SIZE];

        sprintf(message, "the word \"%.60s\" was not found as a whole word in: %.250s", word, sentence);
        set_error(error_text, error_text_size, message);
    }
    return found;
}

/* ------------------------------------------------------------------ */
/* Statistics                                                           */
/* ------------------------------------------------------------------ */

double sensebench_auc(const double *scores, const int *labels, size_t count)
{
    double wins = 0.0;
    double pair_count = 0.0;
    size_t positive_index;
    size_t negative_index;

    for (positive_index = 0; positive_index < count; positive_index++) {
        if (!labels[positive_index]) {
            continue;
        }
        for (negative_index = 0; negative_index < count; negative_index++) {
            if (labels[negative_index]) {
                continue;
            }
            pair_count = pair_count + 1.0;
            if (scores[positive_index] > scores[negative_index]) {
                wins = wins + 1.0;
            } else if (scores[positive_index] == scores[negative_index]) {
                wins = wins + 0.5;
            }
        }
    }
    if (pair_count == 0.0) {
        return -1.0;
    }
    return wins / pair_count;
}

static double accuracy_at_threshold(const double *scores, const int *labels, size_t count, double threshold)
{
    size_t correct = 0;
    size_t index;

    for (index = 0; index < count; index++) {
        int predicted_positive = scores[index] > threshold;

        if (predicted_positive == (labels[index] != 0)) {
            correct = correct + 1;
        }
    }
    return (double)correct / (double)count;
}

static int compare_doubles(const void *first, const void *second)
{
    double first_value = *(const double *)first;
    double second_value = *(const double *)second;

    if (first_value < second_value) {
        return -1;
    }
    if (first_value > second_value) {
        return 1;
    }
    return 0;
}

double sensebench_best_threshold(const double *scores, const int *labels, size_t count, double *accuracy)
{
    double *sorted = (double *)malloc(count * sizeof(double));
    double best_threshold;
    double best_accuracy;
    size_t index;

    if (sorted == NULL || count == 0) {
        free(sorted);
        *accuracy = 0.0;
        return 0.0;
    }
    memcpy(sorted, scores, count * sizeof(double));
    qsort(sorted, count, sizeof(double), compare_doubles);

    /* Start below every score (everything positive), then try the midpoint
     * between each pair of neighbouring distinct scores. */
    best_threshold = sorted[0] - 1.0;
    best_accuracy = accuracy_at_threshold(scores, labels, count, best_threshold);
    for (index = 0; index + 1 < count; index++) {
        double midpoint;
        double candidate_accuracy;

        if (sorted[index] == sorted[index + 1]) {
            continue;
        }
        midpoint = 0.5 * (sorted[index] + sorted[index + 1]);
        candidate_accuracy = accuracy_at_threshold(scores, labels, count, midpoint);
        if (candidate_accuracy > best_accuracy) {
            best_accuracy = candidate_accuracy;
            best_threshold = midpoint;
        }
    }
    {
        double above_all = sorted[count - 1] + 1.0;
        double candidate_accuracy = accuracy_at_threshold(scores, labels, count, above_all);

        if (candidate_accuracy > best_accuracy) {
            best_accuracy = candidate_accuracy;
            best_threshold = above_all;
        }
    }
    free(sorted);
    *accuracy = best_accuracy;
    return best_threshold;
}

void sensebench_shuffled_indices(size_t count, unsigned long seed, size_t *indices)
{
    unsigned long state = seed & SPLIT_RANDOM_MASK;
    size_t index;

    for (index = 0; index < count; index++) {
        indices[index] = index;
    }
    for (index = count; index > 1; index--) {
        unsigned long random_value;
        size_t swap_with;
        size_t held;

        state = (state * SPLIT_RANDOM_MULTIPLIER + SPLIT_RANDOM_INCREMENT) & SPLIT_RANDOM_MASK;
        random_value = state >> SPLIT_RANDOM_SHIFT;
        swap_with = (size_t)(random_value % (unsigned long)index);
        held = indices[index - 1];
        indices[index - 1] = indices[swap_with];
        indices[swap_with] = held;
    }
}

/* ------------------------------------------------------------------ */
/* Keyword groups                                                       */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *tag;
    const char *members[MAX_GROUP_MEMBERS];
} KeywordGroup;

/* The DOCTOR script's tags and the keywords that carry them. */
static const KeywordGroup KEYWORD_GROUPS[] = {
    {"/FAMILY", {"MOTHER", "MOM", "FATHER", "DAD", "SISTER", "BROTHER", "WIFE", "HUSBAND",
                 "CHILDREN", "SON", "DAUGHTER", NULL}},
    {"/BELIEF", {"FEELING", "THINK", "BELIEVE", "WISH", NULL}}
};

#define KEYWORD_GROUP_COUNT (sizeof(KEYWORD_GROUPS) / sizeof(KEYWORD_GROUPS[0]))

/* The keywords a data-file keyword stands for: itself, or a tag's members. Returns the count, or 0 for an unknown tag. */
static size_t keyword_members(const char *keyword, const char **members)
{
    size_t group_index;

    if (keyword[0] != '/') {
        members[0] = keyword;
        return 1;
    }
    for (group_index = 0; group_index < KEYWORD_GROUP_COUNT; group_index++) {
        if (strcmp(KEYWORD_GROUPS[group_index].tag, keyword) == 0) {
            size_t member_count = 0;

            while (KEYWORD_GROUPS[group_index].members[member_count] != NULL) {
                members[member_count] = KEYWORD_GROUPS[group_index].members[member_count];
                member_count = member_count + 1;
            }
            return member_count;
        }
    }
    return 0;
}

static int word_equals_keyword(const char *word, const char *keyword)
{
    while (*word != '\0' && *keyword != '\0') {
        if (tolower((unsigned char)*word) != tolower((unsigned char)*keyword)) {
            return 0;
        }
        word = word + 1;
        keyword = keyword + 1;
    }
    return *word == '\0' && *keyword == '\0';
}

static void lowercase_into(const char *text, char *out, size_t out_size)
{
    size_t index = 0;

    while (text[index] != '\0' && index + 1 < out_size) {
        out[index] = (char)tolower((unsigned char)text[index]);
        index = index + 1;
    }
    out[index] = '\0';
}

/* ------------------------------------------------------------------ */
/* Word vectors                                                         */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t dimension;
    float *sense_contextual;     /* senses rows x dimension */
    float *sense_static;
    float *standin_vectors;      /* standins rows x dimension */
    float *template_vectors;     /* templates rows x dimension */
} ModelVectors;

static void model_vectors_free(ModelVectors *vectors)
{
    free(vectors->sense_contextual);
    free(vectors->sense_static);
    free(vectors->standin_vectors);
    free(vectors->template_vectors);
    memset(vectors, 0, sizeof(*vectors));
}

static float *allocate_vectors(size_t rows, size_t dimension)
{
    size_t floats = rows * dimension;

    return (float *)calloc(floats > 0 ? floats : 1, sizeof(float));
}

/* The word's vector in its sentence (mean of its pieces' last-layer vectors) and, when
 * static_out is not NULL, its static vector (mean of its pieces' input embedding rows). */
static int embed_word(const ModelSession *session, const char *file_name, unsigned long line_number,
                      const char *word, const char *sentence,
                      float *contextual_out, float *static_out,
                      char *error_text, size_t error_text_size)
{
    SentenceResult result;
    char session_error[SESSION_ERROR_TEXT_SIZE];
    char locate_error[SENSEBENCH_ERROR_TEXT_SIZE];
    char message[SENSEBENCH_ERROR_TEXT_SIZE];
    size_t dimension = encoder_config(session->encoder)->hidden_size;
    size_t first_position = 0;
    size_t piece_count = 0;
    size_t piece_index;

    if (!session_encode(session, NULL, sentence, NULL, NULL, &result, session_error, sizeof(session_error))) {
        sprintf(message, "%.100s:%lu: %.300s", file_name, line_number, session_error);
        set_error(error_text, error_text_size, message);
        return 0;
    }
    if (!sensebench_locate_word(session->tokenizer, session->profile.prefix, word, sentence,
                                &first_position, &piece_count, locate_error, sizeof(locate_error))) {
        sprintf(message, "%.100s:%lu: %.340s", file_name, line_number, locate_error);
        set_error(error_text, error_text_size, message);
        sentence_result_free(&result);
        return 0;
    }
    /* [SEP] is the last token; the word must lie before it, inside what the model saw. */
    if (first_position + piece_count > result.token_count - 1) {
        sprintf(message, "%.100s:%lu: the word \"%.60s\" lies beyond the model's maximum length",
                file_name, line_number, word);
        set_error(error_text, error_text_size, message);
        sentence_result_free(&result);
        return 0;
    }
    mean_over_rows(result.hidden_states + first_position * dimension, piece_count, dimension, contextual_out);

    if (static_out != NULL) {
        size_t dimension_index;

        for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
            static_out[dimension_index] = 0.0f;
        }
        for (piece_index = 0; piece_index < piece_count; piece_index++) {
            unsigned long token_id = result.token_ids[first_position + piece_index];
            const float *row = encoder_word_embedding(session->encoder, token_id);

            if (row == NULL) {
                sprintf(message, "%.100s:%lu: a piece of \"%.60s\" is not in the vocabulary",
                        file_name, line_number, word);
                set_error(error_text, error_text_size, message);
                sentence_result_free(&result);
                return 0;
            }
            add_in_place(static_out, row, dimension);
        }
        for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
            static_out[dimension_index] = static_out[dimension_index] / (float)piece_count;
        }
    }
    sentence_result_free(&result);
    return 1;
}

/* Exported for the stand-in calibration (standincal.c): the same word vector as the benchmark uses. */
int sensebench_embed_word(const ModelSession *session, const char *file_name, unsigned long line_number,
                          const char *word, const char *sentence, float *contextual_out,
                          char *error_text, size_t error_text_size)
{
    return embed_word(session, file_name, line_number, word, sentence, contextual_out, NULL,
                      error_text, error_text_size);
}

size_t sensebench_keyword_members(const char *keyword, const char **members)
{
    return keyword_members(keyword, members);
}

static int collect_vectors(const ModelSession *session, const DataTable *senses, const DataTable *standins,
                           const DataTable *templates, ModelVectors *vectors,
                           char *error_text, size_t error_text_size)
{
    size_t row_index;

    vectors->dimension = encoder_config(session->encoder)->hidden_size;
    vectors->sense_contextual = allocate_vectors(senses->count, vectors->dimension);
    vectors->sense_static = allocate_vectors(senses->count, vectors->dimension);
    vectors->standin_vectors = allocate_vectors(standins->count, vectors->dimension);
    vectors->template_vectors = allocate_vectors(templates->count, vectors->dimension);
    if (vectors->sense_contextual == NULL || vectors->sense_static == NULL
        || vectors->standin_vectors == NULL || vectors->template_vectors == NULL) {
        set_error(error_text, error_text_size, "not enough memory for the word vectors");
        return 0;
    }
    for (row_index = 0; row_index < senses->count; row_index++) {
        const TableRow *row = &senses->rows[row_index];
        size_t offset = row_index * vectors->dimension;

        if (!embed_word(session, senses->name, row->line_number,
                        row->fields[SENSES_FIELD_WORD], row->fields[SENSES_FIELD_SENTENCE],
                        vectors->sense_contextual + offset, vectors->sense_static + offset,
                        error_text, error_text_size)) {
            return 0;
        }
    }
    for (row_index = 0; row_index < standins->count; row_index++) {
        const TableRow *row = &standins->rows[row_index];
        size_t offset = row_index * vectors->dimension;

        if (!embed_word(session, standins->name, row->line_number,
                        row->fields[STANDINS_FIELD_WORD], row->fields[STANDINS_FIELD_SENTENCE],
                        vectors->standin_vectors + offset, NULL, error_text, error_text_size)) {
            return 0;
        }
    }
    for (row_index = 0; row_index < templates->count; row_index++) {
        const TableRow *row = &templates->rows[row_index];
        size_t offset = row_index * vectors->dimension;
        char word[WORD_SIZE];

        lowercase_into(row->fields[TEMPLATES_FIELD_KEYWORD], word, sizeof(word));
        if (!embed_word(session, templates->name, row->line_number,
                        word, row->fields[TEMPLATES_FIELD_SENTENCE],
                        vectors->template_vectors + offset, NULL, error_text, error_text_size)) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Sense test                                                           */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *word;
    size_t occurrence_count;
    double nn_score_sum;        /* contextual: share of the tied nearest neighbours of the same sense */
    double static_nn_score_sum;
    double same_total;
    double same_pairs;
    double different_total;
    double different_pairs;
} WordStats;

typedef struct {
    double nn_accuracy;
    double same_cosine;
    double different_cosine;
    double static_nn_accuracy;
} SenseSummary;

static int senses_share_label(const DataTable *senses, size_t first, size_t second)
{
    return strcmp(senses->rows[first].fields[SENSES_FIELD_SENSE],
                  senses->rows[second].fields[SENSES_FIELD_SENSE]) == 0;
}

static int senses_share_word(const DataTable *senses, size_t first, size_t second)
{
    return strcmp(senses->rows[first].fields[SENSES_FIELD_WORD],
                  senses->rows[second].fields[SENSES_FIELD_WORD]) == 0;
}

/* The nearest other occurrence of the same word by cosine; when several tie, the share of
 * them with the same sense (the expected score of a random tie-break, so a static
 * vector, which ties everywhere, scores chance and not an accident of file order). */
static double nearest_neighbour_score(const DataTable *senses, const float *vectors, size_t dimension, size_t index)
{
    double best_cosine = -2.0;
    double same_sense_ties = 0.0;
    double tie_count = 0.0;
    size_t other;

    for (other = 0; other < senses->count; other++) {
        double cosine;

        if (other == index || !senses_share_word(senses, index, other)) {
            continue;
        }
        cosine = cosine_similarity(vectors + index * dimension, vectors + other * dimension, dimension);
        if (cosine > best_cosine + TIE_TOLERANCE) {
            best_cosine = cosine;
            same_sense_ties = 0.0;
            tie_count = 0.0;
        }
        if (cosine >= best_cosine - TIE_TOLERANCE) {
            tie_count = tie_count + 1.0;
            if (senses_share_label(senses, index, other)) {
                same_sense_ties = same_sense_ties + 1.0;
            }
        }
    }
    if (tie_count == 0.0) {
        return 0.0;
    }
    return same_sense_ties / tie_count;
}

static size_t find_or_add_word(WordStats *stats, size_t *word_count, const char *word)
{
    size_t index;

    for (index = 0; index < *word_count; index++) {
        if (strcmp(stats[index].word, word) == 0) {
            return index;
        }
    }
    memset(&stats[*word_count], 0, sizeof(WordStats));
    stats[*word_count].word = word;
    *word_count = *word_count + 1;
    return *word_count - 1;
}

static double ratio_or_zero(double numerator, double denominator)
{
    if (denominator == 0.0) {
        return 0.0;
    }
    return numerator / denominator;
}

static void print_word_row(const WordStats *entry)
{
    double occurrences = (double)entry->occurrence_count;
    double same = ratio_or_zero(entry->same_total, entry->same_pairs);
    double different = ratio_or_zero(entry->different_total, entry->different_pairs);

    printf("  %-10s %3lu %8.1f%% %8.3f %8.3f %7.3f %10.1f%%\n", entry->word,
           (unsigned long)entry->occurrence_count, 100.0 * entry->nn_score_sum / occurrences,
           same, different, same - different, 100.0 * entry->static_nn_score_sum / occurrences);
}

static void print_hardest_words(const WordStats *stats, size_t word_count)
{
    int *printed = (int *)calloc(word_count, sizeof(int));
    size_t rank;

    if (printed == NULL) {
        return;
    }
    printf("  hardest words (lowest nearest-neighbour accuracy):");
    for (rank = 0; rank < HARDEST_WORD_COUNT && rank < word_count; rank++) {
        size_t worst = word_count;
        size_t index;

        for (index = 0; index < word_count; index++) {
            double accuracy;

            if (printed[index]) {
                continue;
            }
            accuracy = stats[index].nn_score_sum / (double)stats[index].occurrence_count;
            if (worst == word_count
                || accuracy < stats[worst].nn_score_sum / (double)stats[worst].occurrence_count) {
                worst = index;
            }
        }
        printed[worst] = 1;
        printf(" %s (%.0f%%)", stats[worst].word,
               100.0 * stats[worst].nn_score_sum / (double)stats[worst].occurrence_count);
    }
    printf("\n");
    free(printed);
}

static int run_sense_test(const DataTable *senses, const ModelVectors *vectors, SenseSummary *summary)
{
    WordStats *stats = (WordStats *)calloc(MAX_WORDS, sizeof(WordStats));
    size_t word_count = 0;
    size_t first;
    size_t second;
    double nn_total = 0.0;
    double static_nn_total = 0.0;
    double same_total = 0.0;
    double same_pairs = 0.0;
    double different_total = 0.0;
    double different_pairs = 0.0;
    size_t dimension = vectors->dimension;
    size_t index;

    if (stats == NULL) {
        fprintf(stderr, "not enough memory\n");
        return 0;
    }
    for (first = 0; first < senses->count; first++) {
        size_t slot;

        if (word_count == MAX_WORDS) {
            fprintf(stderr, "expected at most %d different words in the senses file\n", MAX_WORDS);
            free(stats);
            return 0;
        }
        slot = find_or_add_word(stats, &word_count, senses->rows[first].fields[SENSES_FIELD_WORD]);
        stats[slot].occurrence_count = stats[slot].occurrence_count + 1;
        stats[slot].nn_score_sum = stats[slot].nn_score_sum
            + nearest_neighbour_score(senses, vectors->sense_contextual, dimension, first);
        stats[slot].static_nn_score_sum = stats[slot].static_nn_score_sum
            + nearest_neighbour_score(senses, vectors->sense_static, dimension, first);

        for (second = first + 1; second < senses->count; second++) {
            double cosine;

            if (!senses_share_word(senses, first, second)) {
                continue;
            }
            cosine = cosine_similarity(vectors->sense_contextual + first * dimension,
                                       vectors->sense_contextual + second * dimension, dimension);
            if (senses_share_label(senses, first, second)) {
                stats[slot].same_total = stats[slot].same_total + cosine;
                stats[slot].same_pairs = stats[slot].same_pairs + 1.0;
            } else {
                stats[slot].different_total = stats[slot].different_total + cosine;
                stats[slot].different_pairs = stats[slot].different_pairs + 1.0;
            }
        }
    }

    printf("\n  Sense test: is the nearest other occurrence of the same word of the same sense?\n");
    printf("  %-10s %3s %9s %8s %8s %7s %11s\n", "word", "n", "NN acc", "same", "different", "gap", "static NN");
    for (index = 0; index < word_count; index++) {
        print_word_row(&stats[index]);
        nn_total = nn_total + stats[index].nn_score_sum;
        static_nn_total = static_nn_total + stats[index].static_nn_score_sum;
        same_total = same_total + stats[index].same_total;
        same_pairs = same_pairs + stats[index].same_pairs;
        different_total = different_total + stats[index].different_total;
        different_pairs = different_pairs + stats[index].different_pairs;
    }
    summary->nn_accuracy = nn_total / (double)senses->count;
    summary->static_nn_accuracy = static_nn_total / (double)senses->count;
    summary->same_cosine = ratio_or_zero(same_total, same_pairs);
    summary->different_cosine = ratio_or_zero(different_total, different_pairs);
    printf("  all %lu occurrences of %lu words: NN accuracy %.1f%%, same-sense cosine %.3f, "
           "different-sense cosine %.3f, gap %.3f\n",
           (unsigned long)senses->count, (unsigned long)word_count, 100.0 * summary->nn_accuracy,
           summary->same_cosine, summary->different_cosine, summary->same_cosine - summary->different_cosine);
    printf("  static input embedding (same test): NN accuracy %.1f%%\n", 100.0 * summary->static_nn_accuracy);
    print_hardest_words(stats, word_count);
    free(stats);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Stand-in test                                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    double auc;
    double best_accuracy;
    double held_out_precision;
    double held_out_recall;
    double majority_share;
} StandinSummary;

/* Adds to pool the reference vectors of one keyword member: the member's own contextual
 * vectors in "standin" lines (except the line being scored), or, when the answer key has
 * none, the template sentences. Returns the number of vectors added, 0 if there were none. */
static size_t add_member_vectors(const DataTable *standins, const DataTable *templates,
                                 const ModelVectors *vectors, const char *member,
                                 size_t scored_line, double *pool, int *used_templates)
{
    size_t added = 0;
    size_t row_index;
    size_t dimension_index;

    for (row_index = 0; row_index < standins->count; row_index++) {
        const TableRow *row = &standins->rows[row_index];
        const float *vector = vectors->standin_vectors + row_index * vectors->dimension;

        if (row_index == scored_line || strcmp(row->fields[STANDINS_FIELD_ROLE], STANDINS_ROLE_STANDIN) != 0
            || !word_equals_keyword(row->fields[STANDINS_FIELD_WORD], member)) {
            continue;
        }
        for (dimension_index = 0; dimension_index < vectors->dimension; dimension_index++) {
            pool[dimension_index] = pool[dimension_index] + (double)vector[dimension_index];
        }
        added = added + 1;
    }
    if (added > 0) {
        return added;
    }
    for (row_index = 0; row_index < templates->count; row_index++) {
        const TableRow *row = &templates->rows[row_index];
        const float *vector = vectors->template_vectors + row_index * vectors->dimension;

        if (strcmp(row->fields[TEMPLATES_FIELD_KEYWORD], member) != 0) {
            continue;
        }
        for (dimension_index = 0; dimension_index < vectors->dimension; dimension_index++) {
            pool[dimension_index] = pool[dimension_index] + (double)vector[dimension_index];
        }
        added = added + 1;
        *used_templates = 1;
    }
    return added;
}

static int score_standins(const DataTable *standins, const DataTable *templates, const ModelVectors *vectors,
                          double *scores, int *labels)
{
    size_t dimension = vectors->dimension;
    double *pool = (double *)malloc(dimension * sizeof(double));
    float *reference = (float *)malloc(dimension * sizeof(float));
    size_t line_index;
    int ok = 1;

    if (pool == NULL || reference == NULL) {
        free(pool);
        free(reference);
        fprintf(stderr, "not enough memory\n");
        return 0;
    }
    for (line_index = 0; line_index < standins->count && ok; line_index++) {
        const TableRow *row = &standins->rows[line_index];
        const char *members[MAX_GROUP_MEMBERS];
        size_t member_count = keyword_members(row->fields[STANDINS_FIELD_KEYWORD], members);
        size_t member_index;
        size_t vector_count = 0;
        size_t dimension_index;
        int used_templates = 0;

        if (member_count == 0) {
            fprintf(stderr, "%s:%lu: unknown tag %s (add it to KEYWORD_GROUPS)\n", standins->name,
                    row->line_number, row->fields[STANDINS_FIELD_KEYWORD]);
            ok = 0;
            break;
        }
        for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
            pool[dimension_index] = 0.0;
        }
        for (member_index = 0; member_index < member_count; member_index++) {
            size_t added = add_member_vectors(standins, templates, vectors, members[member_index],
                                              line_index, pool, &used_templates);

            if (added == 0) {
                fprintf(stderr, "%s:%lu: no template sentences for keyword %s in %s\n", standins->name,
                        row->line_number, members[member_index], templates->name);
                ok = 0;
                break;
            }
            vector_count = vector_count + added;
        }
        if (!ok) {
            break;
        }
        for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
            reference[dimension_index] = (float)(pool[dimension_index] / (double)vector_count);
        }
        scores[line_index] = cosine_similarity(vectors->standin_vectors + line_index * dimension,
                                               reference, dimension);
        labels[line_index] = strcmp(row->fields[STANDINS_FIELD_ROLE], STANDINS_ROLE_STANDIN) == 0;
    }
    free(pool);
    free(reference);
    return ok;
}

static void print_worst_errors(const DataTable *standins, const double *scores, const int *labels, double threshold)
{
    size_t count = standins->count;
    int *printed = (int *)calloc(count, sizeof(int));
    size_t rank;

    if (printed == NULL) {
        return;
    }
    printf("  The %d worst errors at threshold %.3f (distance from the threshold):\n", WORST_ERROR_COUNT, threshold);
    for (rank = 0; rank < WORST_ERROR_COUNT; rank++) {
        size_t worst = count;
        double worst_distance = 0.0;
        size_t index;

        for (index = 0; index < count; index++) {
            int predicted_positive = scores[index] > threshold;
            double distance = fabs(scores[index] - threshold);

            if (printed[index] || predicted_positive == (labels[index] != 0)) {
                continue;
            }
            if (worst == count || distance > worst_distance) {
                worst = index;
                worst_distance = distance;
            }
        }
        if (worst == count) {
            break;
        }
        printed[worst] = 1;
        printf("    %-8s %-7s %-12s cos %.3f (%.3f %s)  %s\n",
               standins->rows[worst].fields[STANDINS_FIELD_KEYWORD],
               standins->rows[worst].fields[STANDINS_FIELD_ROLE],
               standins->rows[worst].fields[STANDINS_FIELD_WORD], scores[worst], worst_distance,
               labels[worst] ? "too low" : "too high", standins->rows[worst].fields[STANDINS_FIELD_SENTENCE]);
    }
    free(printed);
}

static void held_out_precision_recall(const double *scores, const int *labels, const size_t *indices,
                                      size_t start, size_t end, double threshold,
                                      double *precision, double *recall)
{
    double true_positive = 0.0;
    double false_positive = 0.0;
    double false_negative = 0.0;
    size_t position;

    for (position = start; position < end; position++) {
        size_t line_index = indices[position];
        int predicted_positive = scores[line_index] > threshold;
        int actually_positive = labels[line_index] != 0;

        if (predicted_positive && actually_positive) {
            true_positive = true_positive + 1.0;
        } else if (predicted_positive) {
            false_positive = false_positive + 1.0;
        } else if (actually_positive) {
            false_negative = false_negative + 1.0;
        }
    }
    *precision = ratio_or_zero(true_positive, true_positive + false_positive);
    *recall = ratio_or_zero(true_positive, true_positive + false_negative);
}

static int run_standin_test(const DataTable *standins, const DataTable *templates, const ModelVectors *vectors,
                            StandinSummary *summary)
{
    size_t count = standins->count;
    double *scores = (double *)malloc(count * sizeof(double));
    int *labels = (int *)malloc(count * sizeof(int));
    size_t *indices = (size_t *)malloc(count * sizeof(size_t));
    double *tuning_scores = (double *)malloc(count * sizeof(double));
    int *tuning_labels = (int *)malloc(count * sizeof(int));
    size_t half = count / 2;
    size_t index;
    size_t positive_count = 0;
    double all_threshold = 0.0;
    double tuned_threshold = 0.0;
    double tuned_accuracy = 0.0;
    int ok = 0;

    if (scores == NULL || labels == NULL || indices == NULL || tuning_scores == NULL || tuning_labels == NULL) {
        fprintf(stderr, "not enough memory\n");
    } else if (score_standins(standins, templates, vectors, scores, labels)) {
        ok = 1;
    }
    if (ok) {
        for (index = 0; index < count; index++) {
            if (labels[index]) {
                positive_count = positive_count + 1;
            }
        }
        summary->auc = sensebench_auc(scores, labels, count);
        all_threshold = sensebench_best_threshold(scores, labels, count, &summary->best_accuracy);
        summary->majority_share = (double)(positive_count > count - positive_count
                                           ? positive_count : count - positive_count) / (double)count;

        sensebench_shuffled_indices(count, SPLIT_SEED, indices);
        for (index = 0; index < half; index++) {
            tuning_scores[index] = scores[indices[index]];
            tuning_labels[index] = labels[indices[index]];
        }
        tuned_threshold = sensebench_best_threshold(tuning_scores, tuning_labels, half, &tuned_accuracy);
        held_out_precision_recall(scores, labels, indices, half, count, tuned_threshold,
                                  &summary->held_out_precision, &summary->held_out_recall);

        printf("\n  Stand-in test: does the word's vector match the keyword's reference vector?\n");
        printf("  %lu lines, %lu stand-ins, %lu not (always saying the majority class scores %.1f%%)\n",
               (unsigned long)count, (unsigned long)positive_count, (unsigned long)(count - positive_count),
               100.0 * summary->majority_share);
        printf("  ROC AUC %.3f; best accuracy %.1f%% at threshold %.3f (chosen on all lines, so optimistic)\n",
               summary->auc, 100.0 * summary->best_accuracy, all_threshold);
        printf("  Fixed split (seed %lu): threshold %.3f chosen on %lu lines (accuracy there %.1f%%); "
               "on the other %lu lines: precision %.1f%%, recall %.1f%%\n",
               SPLIT_SEED, tuned_threshold, (unsigned long)half, 100.0 * tuned_accuracy,
               (unsigned long)(count - half), 100.0 * summary->held_out_precision,
               100.0 * summary->held_out_recall);
        print_worst_errors(standins, scores, labels, all_threshold);
    }
    free(scores);
    free(labels);
    free(indices);
    free(tuning_scores);
    free(tuning_labels);
    return ok;
}

/* ------------------------------------------------------------------ */
/* The run                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    char name[PROFILE_NAME_SIZE];
    SenseSummary senses;
    StandinSummary standins;
    double seconds;
} ModelSummary;

static int run_one_model(const SenseBenchConfig *config, const ModelProfile *profile,
                         const DataTable *senses, const DataTable *standins, const DataTable *templates,
                         ModelSummary *summary)
{
    char error_text[SESSION_ERROR_TEXT_SIZE];
    ModelSession *session;
    ModelVectors vectors;
    clock_t start = clock();
    clock_t end;
    int ok;

    memset(&vectors, 0, sizeof(vectors));
    memset(summary, 0, sizeof(*summary));
    strcpy(summary->name, profile->name);
    printf("\n== %s (prefix \"%s\")\n", profile->name, profile->prefix);
    fflush(stdout);

    session = session_open(profile, config->min_free_mb, error_text, sizeof(error_text));
    if (session == NULL) {
        fprintf(stderr, "%s: %s\n", profile->name, error_text);
        return 0;
    }
    ok = collect_vectors(session, senses, standins, templates, &vectors, error_text, sizeof(error_text));
    session_close(session);       /* the model is freed before any analysis */
    if (!ok) {
        fprintf(stderr, "%s: %s\n", profile->name, error_text);
        model_vectors_free(&vectors);
        return 0;
    }
    ok = run_sense_test(senses, &vectors, &summary->senses)
         && run_standin_test(standins, templates, &vectors, &summary->standins);
    model_vectors_free(&vectors);
    end = clock();
    summary->seconds = (double)(end - start) / (double)CLOCKS_PER_SEC;
    printf("\n  run time: %.1f s (CPU, loading included)\n", summary->seconds);
    fflush(stdout);
    return ok;
}

static void print_summary_table(const ModelSummary *summaries, size_t count)
{
    size_t index;

    printf("\n== Summary\n");
    printf("%-11s %7s %7s %8s | %6s %7s %9s %9s | %8s\n", "model", "NN acc", "gap", "static", "AUC",
           "best", "precision", "recall", "time s");
    for (index = 0; index < count; index++) {
        const ModelSummary *entry = &summaries[index];

        printf("%-11s %6.1f%% %7.3f %7.1f%% | %6.3f %6.1f%% %8.1f%% %8.1f%% | %8.1f\n", entry->name,
               100.0 * entry->senses.nn_accuracy, entry->senses.same_cosine - entry->senses.different_cosine,
               100.0 * entry->senses.static_nn_accuracy, entry->standins.auc,
               100.0 * entry->standins.best_accuracy, 100.0 * entry->standins.held_out_precision,
               100.0 * entry->standins.held_out_recall, entry->seconds);
    }
    printf("(NN acc, gap, static: sense test. AUC, best: all stand-in lines. precision, recall: held-out half.)\n");
}

int sensebench_run(const SenseBenchConfig *config, const ProfileTable *profiles)
{
    char error_text[SENSEBENCH_ERROR_TEXT_SIZE];
    DataTable senses;
    DataTable standins;
    DataTable templates;
    ModelSummary summaries[PROFILE_MAX_COUNT];
    size_t summary_count = 0;
    size_t profile_index;
    int status = 0;

    if (!senses_load(config->senses_path, &senses, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (!standins_load(config->standins_path, &standins, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        data_table_free(&senses);
        return 1;
    }
    if (!templates_load(config->templates_path, &templates, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        data_table_free(&senses);
        data_table_free(&standins);
        return 1;
    }
    if (config->model_name != NULL && profile_table_find(profiles, config->model_name) == NULL) {
        fprintf(stderr, "unknown model \"%s\"\n", config->model_name);
        status = 1;
    }
    printf("Word senses and stand-ins: %lu sense lines, %lu stand-in lines, %lu template lines\n",
           (unsigned long)senses.count, (unsigned long)standins.count, (unsigned long)templates.count);

    /* One model at a time: each is loaded, used for all its vectors and freed before the next. */
    for (profile_index = 0; profile_index < profiles->count && status == 0; profile_index++) {
        const ModelProfile *profile = &profiles->profiles[profile_index];

        if (config->model_name != NULL && strcmp(config->model_name, profile->name) != 0) {
            continue;
        }
        if (!run_one_model(config, profile, &senses, &standins, &templates, &summaries[summary_count])) {
            status = 1;
            break;
        }
        summary_count = summary_count + 1;
    }
    if (status == 0) {
        print_summary_table(summaries, summary_count);
    }
    data_table_free(&senses);
    data_table_free(&standins);
    data_table_free(&templates);
    return status;
}
