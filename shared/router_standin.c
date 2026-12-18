#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "file_util.h"
#include "model_config.h"
#include "router_standin.h"

#define TAB_CHARACTER '\t'
#define LINE_BUFFER_SIZE 262144
#define MAX_TAB_FIELDS 4
#define MESSAGE_SIZE 480
#define PATH_BUFFER_SIZE 1024
#define KEY_SEPARATOR '\037'
#define CONTINUATION_PREFIX_LENGTH 2
#define SECTION_THRESHOLDS_NAME "[thresholds]"
#define SECTION_REFERENCES_NAME "[references]"
#define SECTION_HEAD_NAME "[head]"
#define TAG_REFERENCE_PREFIX '/'

typedef enum {
    SECTION_HEADER,
    SECTION_THRESHOLDS,
    SECTION_REFERENCES,
    SECTION_HEAD
} Section;

static void copy_bounded(char *destination, size_t destination_size, const char *source)
{
    size_t copy_length = strlen(source);

    if (copy_length >= destination_size) {
        copy_length = destination_size - 1;
    }
    memcpy(destination, source, copy_length);
    destination[copy_length] = '\0';
}

/* ------------------------------------------------------------------ */
/* The calibration file                                                 */
/* ------------------------------------------------------------------ */

void standin_calibration_free(StandinCalibration *calibration)
{
    size_t reference_index;

    for (reference_index = 0; reference_index < calibration->reference_count; reference_index++) {
        free(calibration->references[reference_index].vector);
        calibration->references[reference_index].vector = NULL;
    }
    calibration->reference_count = 0;
    calibration->threshold_count = 0;
}

static size_t split_tabs(char *line, char **fields, size_t max_fields)
{
    size_t count = 0;
    char *position = line;

    while (count < max_fields) {
        fields[count] = position;
        count = count + 1;
        position = strchr(position, TAB_CHARACTER);
        if (position == NULL) {
            break;
        }
        *position = '\0';
        position = position + 1;
    }
    return count;
}

/* Parses exactly count numbers, separated by spaces, and nothing after them. */
static int parse_numbers(const char *text, float *out, size_t count)
{
    const char *position = text;
    size_t index;

    for (index = 0; index < count; index++) {
        char *end = NULL;
        double value = strtod(position, &end);

        if (end == position) {
            return 0;
        }
        out[index] = (float)value;
        position = end;
    }
    while (*position == ' ') {
        position = position + 1;
    }
    return *position == '\0';
}

static int read_header_line(StandinCalibration *calibration, char *line, const char *name, int line_number,
                            char *error_text, size_t error_text_size)
{
    char *value = strchr(line, ' ');

    if (value == NULL) {
        file_util_set_error(error_text, error_text_size, name, line_number, "expected \"key value\"");
        return 0;
    }
    *value = '\0';
    value = value + 1;
    if (strcmp(line, STANDIN_FORMAT_NAME) == 0) {
        if (atoi(value) != STANDIN_FORMAT_VERSION) {
            file_util_set_error(error_text, error_text_size, name, line_number, "unsupported format version");
            return 0;
        }
    } else if (strcmp(line, "model") == 0) {
        copy_bounded(calibration->model_name, sizeof(calibration->model_name), value);
    } else if (strcmp(line, "dimension") == 0) {
        calibration->dimension = (size_t)atol(value);
    } else if (strcmp(line, "global_threshold") == 0) {
        if (!file_util_parse_double(value, &calibration->global_threshold)) {
            file_util_set_error(error_text, error_text_size, name, line_number,
                                "expected a number for global_threshold");
            return 0;
        }
    } else if (strcmp(line, "recommended") == 0 || strcmp(line, "prior_lines") == 0) {
        /* Not needed here: the method is B, and the thresholds are already blended. */
    } else {
        file_util_set_error(error_text, error_text_size, name, line_number, "unknown header key");
        return 0;
    }
    return 1;
}

static int read_threshold_line(StandinCalibration *calibration, char *line, const char *name, int line_number,
                               char *error_text, size_t error_text_size)
{
    char *fields[MAX_TAB_FIELDS];
    size_t field_count = split_tabs(line, fields, MAX_TAB_FIELDS);
    StandinThreshold *entry;
    double threshold;

    if (field_count != 3) {
        file_util_set_error(error_text, error_text_size, name, line_number,
                            "expected KEYWORD <TAB> threshold <TAB> reference-source");
        return 0;
    }
    if (calibration->threshold_count >= STANDIN_MAX_ENTRIES) {
        file_util_set_error(error_text, error_text_size, name, line_number, "too many thresholds");
        return 0;
    }
    if (!file_util_parse_double(fields[1], &threshold)) {
        file_util_set_error(error_text, error_text_size, name, line_number, "expected a number as the threshold");
        return 0;
    }
    entry = &calibration->thresholds[calibration->threshold_count];
    copy_bounded(entry->name, sizeof(entry->name), fields[0]);
    entry->threshold = threshold;
    calibration->threshold_count = calibration->threshold_count + 1;
    return 1;
}

static int read_reference_line(StandinCalibration *calibration, char *line, const char *name, int line_number,
                               char *error_text, size_t error_text_size)
{
    char *fields[MAX_TAB_FIELDS];
    size_t field_count = split_tabs(line, fields, MAX_TAB_FIELDS);
    StandinReference *entry;
    float *vector;

    if (field_count != 3 || calibration->dimension == 0) {
        file_util_set_error(error_text, error_text_size, name, line_number,
                            "expected KEYWORD <TAB> reference-source <TAB> numbers (after the dimension line)");
        return 0;
    }
    if (calibration->reference_count >= STANDIN_MAX_ENTRIES) {
        file_util_set_error(error_text, error_text_size, name, line_number, "too many references");
        return 0;
    }
    vector = (float *)calloc(calibration->dimension, sizeof(float));
    if (vector == NULL) {
        file_util_set_error(error_text, error_text_size, name, line_number, "not enough memory");
        return 0;
    }
    if (!parse_numbers(fields[2], vector, calibration->dimension)) {
        free(vector);
        file_util_set_error(error_text, error_text_size, name, line_number, "expected one number per dimension");
        return 0;
    }
    entry = &calibration->references[calibration->reference_count];
    copy_bounded(entry->name, sizeof(entry->name), fields[0]);
    entry->vector = vector;
    calibration->reference_count = calibration->reference_count + 1;
    return 1;
}

/* Returns 1 when the line was a section marker (and moves *section). */
static int read_section_marker(const char *content, Section *section, const char *name, int line_number,
                               char *error_text, size_t error_text_size, int *ok)
{
    if (content[0] != '[') {
        return 0;
    }
    if (strcmp(content, SECTION_THRESHOLDS_NAME) == 0) {
        *section = SECTION_THRESHOLDS;
    } else if (strcmp(content, SECTION_REFERENCES_NAME) == 0) {
        *section = SECTION_REFERENCES;
    } else if (strcmp(content, SECTION_HEAD_NAME) == 0) {
        *section = SECTION_HEAD;
    } else {
        file_util_set_error(error_text, error_text_size, name, line_number, "unknown section");
        *ok = 0;
    }
    return 1;
}

int standin_calibration_parse(const char *text, const char *name, StandinCalibration *calibration,
                              char *error_text, size_t error_text_size)
{
    char *line = (char *)malloc(LINE_BUFFER_SIZE);
    size_t position = 0;
    int line_number = 0;
    Section section = SECTION_HEADER;
    int ok = 1;

    memset(calibration, 0, sizeof(*calibration));
    if (line == NULL) {
        file_util_set_error(error_text, error_text_size, name, 0, "not enough memory");
        return 0;
    }
    while (ok && file_util_next_line(text, &position, line, LINE_BUFFER_SIZE)) {
        char *content = file_util_trim(line);

        line_number = line_number + 1;
        if (content[0] == '\0' || content[0] == '#') {
            continue;
        }
        if (read_section_marker(content, &section, name, line_number, error_text, error_text_size, &ok)) {
            continue;
        }
        if (section == SECTION_HEADER) {
            ok = read_header_line(calibration, content, name, line_number, error_text, error_text_size);
        } else if (section == SECTION_THRESHOLDS) {
            ok = read_threshold_line(calibration, content, name, line_number, error_text, error_text_size);
        } else if (section == SECTION_REFERENCES) {
            ok = read_reference_line(calibration, content, name, line_number, error_text, error_text_size);
        }
    }
    free(line);
    if (ok && (calibration->model_name[0] == '\0' || calibration->dimension == 0)) {
        file_util_set_error(error_text, error_text_size, name, 0, "expected the lines \"model\" and \"dimension\"");
        ok = 0;
    }
    if (ok && calibration->reference_count == 0) {
        file_util_set_error(error_text, error_text_size, name, 0, "expected a [references] section");
        ok = 0;
    }
    if (!ok) {
        standin_calibration_free(calibration);
    }
    return ok;
}

int standin_calibration_load(const char *path, StandinCalibration *calibration, char *error_text,
                             size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    int parsed;

    if (text == NULL) {
        return 0;
    }
    parsed = standin_calibration_parse(text, path, calibration, error_text, error_text_size);
    free(text);
    return parsed;
}

const float *standin_reference_vector(const StandinCalibration *calibration, const char *name)
{
    size_t reference_index;

    for (reference_index = 0; reference_index < calibration->reference_count; reference_index++) {
        if (strcmp(calibration->references[reference_index].name, name) == 0) {
            return calibration->references[reference_index].vector;
        }
    }
    return NULL;
}

double standin_threshold_for(const StandinCalibration *calibration, const char *name)
{
    size_t threshold_index;

    for (threshold_index = 0; threshold_index < calibration->threshold_count; threshold_index++) {
        if (strcmp(calibration->thresholds[threshold_index].name, name) == 0) {
            return calibration->thresholds[threshold_index].threshold;
        }
    }
    return calibration->global_threshold;
}

int standin_keyword_is_excluded(const char *keyword)
{
    static const char *const EXCLUDED[] = STANDIN_EXCLUDED_KEYWORD_LIST;
    size_t index;

    for (index = 0; EXCLUDED[index] != NULL; index++) {
        if (strcmp(EXCLUDED[index], keyword) == 0) {
            return 1;
        }
    }
    return 0;
}

double standin_cosine(const float *first, const float *second, size_t dimension)
{
    double dot = 0.0;
    double first_squares = 0.0;
    double second_squares = 0.0;
    size_t index;

    for (index = 0; index < dimension; index++) {
        double first_value = (double)first[index];
        double second_value = (double)second[index];

        dot = dot + first_value * second_value;
        first_squares = first_squares + first_value * first_value;
        second_squares = second_squares + second_value * second_value;
    }
    if (first_squares <= 0.0 || second_squares <= 0.0) {
        return 0.0;
    }
    return dot / (sqrt(first_squares) * sqrt(second_squares));
}

/* ------------------------------------------------------------------ */
/* Targets of a pattern                                                 */
/* ------------------------------------------------------------------ */

static int list_has_reference(const StandinTargetList *list, const char *reference_name)
{
    size_t target_index;

    for (target_index = 0; target_index < list->count; target_index++) {
        if (strcmp(list->items[target_index].reference_name, reference_name) == 0) {
            return 1;
        }
    }
    return 0;
}

static StandinTarget *list_add_target(StandinTargetList *list, const char *reference_name, const char *tag_name,
                                      int is_tag_element)
{
    StandinTarget *target;

    if (list->count >= STANDIN_MAX_TARGETS || list_has_reference(list, reference_name)) {
        return NULL;
    }
    target = &list->items[list->count];
    memset(target, 0, sizeof(*target));
    copy_bounded(target->reference_name, sizeof(target->reference_name), reference_name);
    copy_bounded(target->tag_name, sizeof(target->tag_name), tag_name);
    target->is_tag_element = is_tag_element;
    list->count = list->count + 1;
    return target;
}

/* inner is the text between the brackets of "(/FAMILY)". */
static void add_tag_target(const StandinCalibration *calibration, const char *inner, StandinTargetList *list)
{
    char reference_name[STANDIN_NAME_SIZE];
    const char *tag_name = inner + 1;

    if (strlen(tag_name) + 2 > sizeof(reference_name)) {
        return;
    }
    reference_name[0] = TAG_REFERENCE_PREFIX;
    copy_bounded(reference_name + 1, sizeof(reference_name) - 1, tag_name);
    if (standin_reference_vector(calibration, reference_name) == NULL) {
        return;
    }
    list_add_target(list, reference_name, tag_name, 1);
}

/* inner is the text between the brackets of "(* SAD UNHAPPY)", starting at the star. */
static void add_set_targets(const StandinCalibration *calibration, const char *inner, StandinTargetList *list)
{
    char members[STANDIN_MAX_SET_MEMBERS][STANDIN_WORD_SIZE];
    int member_count = 0;
    int member_index;
    const char *position = inner + 1;

    while (*position != '\0' && member_count < STANDIN_MAX_SET_MEMBERS) {
        size_t length = 0;

        while (*position == ' ') {
            position = position + 1;
        }
        while (position[length] != '\0' && position[length] != ' ') {
            length = length + 1;
        }
        if (length == 0) {
            break;
        }
        if (length >= STANDIN_WORD_SIZE) {
            length = STANDIN_WORD_SIZE - 1;
        }
        memcpy(members[member_count], position, length);
        members[member_count][length] = '\0';
        member_count = member_count + 1;
        while (*position != '\0' && *position != ' ') {
            position = position + 1;
        }
    }
    for (member_index = 0; member_index < member_count; member_index++) {
        const char *member = members[member_index];
        StandinTarget *target;
        int copy_index;

        if (standin_keyword_is_excluded(member) || standin_reference_vector(calibration, member) == NULL) {
            continue;
        }
        target = list_add_target(list, member, member, 0);
        if (target == NULL) {
            continue;
        }
        for (copy_index = 0; copy_index < member_count; copy_index++) {
            copy_bounded(target->members[copy_index], STANDIN_WORD_SIZE, members[copy_index]);
        }
        target->member_count = member_count;
    }
}

void standin_targets_from_pattern(const StandinCalibration *calibration, const char *pattern_text,
                                  StandinTargetList *list)
{
    const char *position = pattern_text;

    if (*position != '(') {
        return;
    }
    position = position + 1;
    while (*position != '\0' && *position != ')') {
        if (*position == ' ') {
            position = position + 1;
            continue;
        }
        if (*position == '(') {
            char inner[PATH_BUFFER_SIZE];
            size_t length = 0;

            position = position + 1;
            while (position[length] != '\0' && position[length] != ')' && length + 1 < sizeof(inner)) {
                inner[length] = position[length];
                length = length + 1;
            }
            inner[length] = '\0';
            position = position + length;
            if (*position == ')') {
                position = position + 1;
            }
            if (inner[0] == '/') {
                add_tag_target(calibration, inner, list);
            } else if (inner[0] == '*') {
                add_set_targets(calibration, inner, list);
            }
            continue;
        }
        while (*position != '\0' && *position != ' ' && *position != ')') {
            position = position + 1;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Locating a word in a sentence                                        */
/* ------------------------------------------------------------------ */

static int token_is_continuation(const WordPiece *tokenizer, unsigned long token_id)
{
    const char *text = wordpiece_token_text(tokenizer, token_id);

    if (text == NULL) {
        return 0;
    }
    return strncmp(text, WORDPIECE_CONTINUATION_PREFIX, CONTINUATION_PREFIX_LENGTH) == 0;
}

static int pieces_match_at(const WordPieceEncoding *sentence, size_t position, const WordPieceEncoding *word,
                           size_t word_piece_count)
{
    size_t index;

    for (index = 0; index < word_piece_count; index++) {
        if (sentence->ids[position + index] != word->ids[1 + index]) {
            return 0;
        }
    }
    return 1;
}

/* Finds the pieces of a whole word in prefix + sentence, after the prefix's own pieces and not
 * running into a following "##" piece. Returns 1 with the position of the first piece in the
 * encoded sentence and how many pieces there are. The model sees at most max_length tokens, the
 * last being [SEP], so a word that reaches it counts as not found. */
static int locate_word(const WordPiece *tokenizer, const char *prefix, const char *word, const char *sentence,
                       unsigned long max_length, size_t *first_position, size_t *piece_count)
{
    WordPieceEncoding sentence_pieces;
    WordPieceEncoding word_pieces;
    WordPieceEncoding prefix_pieces;
    size_t full_length = strlen(prefix) + strlen(sentence);
    char *full_text = (char *)malloc(full_length + 1);
    size_t word_piece_count;
    size_t search_start;
    size_t search_end;
    size_t position;
    int found = 0;

    if (full_text == NULL) {
        return 0;
    }
    sprintf(full_text, "%s%s", prefix, sentence);
    if (!wordpiece_encode(tokenizer, full_text, strlen(full_text), 0, &sentence_pieces)) {
        free(full_text);
        return 0;
    }
    free(full_text);
    if (!wordpiece_encode(tokenizer, word, strlen(word), 0, &word_pieces)) {
        wordpiece_encoding_free(&sentence_pieces);
        return 0;
    }
    if (!wordpiece_encode(tokenizer, prefix, strlen(prefix), 0, &prefix_pieces)) {
        wordpiece_encoding_free(&sentence_pieces);
        wordpiece_encoding_free(&word_pieces);
        return 0;
    }
    /* Every encoding has [CLS] first and [SEP] last. */
    word_piece_count = word_pieces.count - 2;
    search_start = 1 + (prefix_pieces.count - 2);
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
    if (found && max_length > 0 && *first_position + *piece_count + 1 > max_length) {
        found = 0;
    }
    return found;
}

/* ------------------------------------------------------------------ */
/* The context: calibration, tokenizer, word cache, model              */
/* ------------------------------------------------------------------ */

struct StandinContext {
    StandinCalibration calibration;
    ModelProfile profile;
    WordPiece *tokenizer;
    EmbeddingStore store;
    int store_is_open;
    ModelSession *session;
    unsigned long min_free_mb;
};

void standin_context_release_model(StandinContext *context)
{
    if (context != NULL && context->session != NULL) {
        session_close(context->session);
        context->session = NULL;
    }
}

void standin_context_close(StandinContext *context)
{
    if (context == NULL) {
        return;
    }
    standin_context_release_model(context);
    if (context->store_is_open) {
        store_close(&context->store);
    }
    wordpiece_free(context->tokenizer);
    standin_calibration_free(&context->calibration);
    free(context);
}

const StandinCalibration *standin_context_calibration(const StandinContext *context)
{
    return &context->calibration;
}

/* The calibration must be for the profile's model and for the size of its vectors. */
static int check_calibration_fits_model(const StandinCalibration *calibration, const ModelProfile *profile,
                                        const char *calibration_name, char *error_text, size_t error_text_size)
{
    char config_path[PATH_BUFFER_SIZE];
    char config_error[MODEL_CONFIG_ERROR_TEXT_SIZE];
    char message[MESSAGE_SIZE];
    ModelConfig config;

    if (strcmp(calibration->model_name, profile->name) != 0) {
        sprintf(message, "the calibration is for model %.40s, not %.40s", calibration->model_name, profile->name);
        file_util_set_error(error_text, error_text_size, calibration_name, 0, message);
        return 0;
    }
    if (strlen(profile->directory) + strlen(ENCODER_CONFIG_FILE) + 2 > sizeof(config_path)) {
        file_util_set_error(error_text, error_text_size, profile->name, 0, "the model directory path is too long");
        return 0;
    }
    sprintf(config_path, "%s/%s", profile->directory, ENCODER_CONFIG_FILE);
    if (!model_config_load(config_path, &config, config_error, sizeof(config_error))) {
        file_util_set_error(error_text, error_text_size, config_path, 0, config_error);
        return 0;
    }
    if ((size_t)config.hidden_size != calibration->dimension) {
        sprintf(message, "the calibration has %lu dimensions, the model %lu", (unsigned long)calibration->dimension,
                config.hidden_size);
        file_util_set_error(error_text, error_text_size, calibration_name, 0, message);
        return 0;
    }
    return 1;
}

static int open_word_cache(StandinContext *context, const char *word_cache_path, char *error_text,
                           size_t error_text_size)
{
    StoreIdentity identity;
    char warning_text[STORE_WARNING_TEXT_SIZE];

    if (word_cache_path == NULL) {
        return 1;
    }
    if (!store_identity_from_profile(&context->profile, &identity, error_text, error_text_size)) {
        return 0;
    }
    identity.dimension = context->calibration.dimension;
    if (!store_open(&context->store, word_cache_path, &identity, warning_text, sizeof(warning_text), error_text,
                    error_text_size)) {
        return 0;
    }
    context->store_is_open = 1;
    if (warning_text[0] != '\0') {
        fprintf(stderr, "%s\n", warning_text);
    }
    return 1;
}

StandinContext *standin_context_open(const char *calibration_path, const ModelProfile *profile,
                                     const char *word_cache_path, unsigned long min_free_mb, char *error_text,
                                     size_t error_text_size)
{
    StandinContext *context = (StandinContext *)calloc(1, sizeof(StandinContext));
    char vocab_path[PATH_BUFFER_SIZE];

    if (context == NULL) {
        file_util_set_error(error_text, error_text_size, calibration_path, 0, "not enough memory");
        return NULL;
    }
    context->profile = *profile;
    context->min_free_mb = min_free_mb;
    if (!standin_calibration_load(calibration_path, &context->calibration, error_text, error_text_size)) {
        free(context);
        return NULL;
    }
    if (!check_calibration_fits_model(&context->calibration, profile, calibration_path, error_text,
                                      error_text_size)) {
        standin_context_close(context);
        return NULL;
    }
    if (strlen(profile->directory) + strlen(SESSION_VOCAB_FILE) + 2 > sizeof(vocab_path)) {
        file_util_set_error(error_text, error_text_size, profile->name, 0, "the model directory path is too long");
        standin_context_close(context);
        return NULL;
    }
    sprintf(vocab_path, "%s/%s", profile->directory, SESSION_VOCAB_FILE);
    context->tokenizer = wordpiece_load(vocab_path, error_text, error_text_size);
    if (context->tokenizer == NULL || !open_word_cache(context, word_cache_path, error_text, error_text_size)) {
        standin_context_close(context);
        return NULL;
    }
    return context;
}

/* word, the separator and the sentence: the cache key. Returns 0 when it does not fit the store's text rules. */
static char *make_cache_key(const char *word, const char *sentence)
{
    size_t word_length = strlen(word);
    size_t sentence_length = strlen(sentence);
    char *key;

    if (strchr(word, TAB_CHARACTER) != NULL || strchr(sentence, TAB_CHARACTER) != NULL
        || strchr(sentence, '\n') != NULL || strchr(sentence, '\r') != NULL) {
        return NULL;
    }
    key = (char *)malloc(word_length + sentence_length + 2);
    if (key == NULL) {
        return NULL;
    }
    memcpy(key, word, word_length);
    key[word_length] = KEY_SEPARATOR;
    memcpy(key + word_length + 1, sentence, sentence_length + 1);
    return key;
}

static void mean_of_rows(const float *rows, size_t row_count, size_t dimension, float *out)
{
    size_t row_index;
    size_t dimension_index;

    for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
        out[dimension_index] = 0.0f;
    }
    for (row_index = 0; row_index < row_count; row_index++) {
        for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
            out[dimension_index] = out[dimension_index] + rows[row_index * dimension + dimension_index];
        }
    }
    for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
        out[dimension_index] = out[dimension_index] / (float)row_count;
    }
}

static int ensure_session(StandinContext *context, char *error_text, size_t error_text_size)
{
    if (context->session != NULL) {
        return 1;
    }
    context->session = session_open(&context->profile, context->min_free_mb, error_text, error_text_size);
    return context->session != NULL;
}

/* Encodes the sentence once and fills the vectors of the words that are still missing. */
static int compute_missing_vectors(StandinContext *context, const char *sentence, const char *const *words,
                                   size_t word_count, const size_t *first_positions, const size_t *piece_counts,
                                   float *vectors, int *available, const int *is_missing, char *error_text,
                                   size_t error_text_size)
{
    SentenceResult result;
    size_t dimension = context->calibration.dimension;
    size_t word_index;

    if (!ensure_session(context, error_text, error_text_size)) {
        return 0;
    }
    if (!session_encode(context->session, NULL, sentence, NULL, NULL, &result, error_text, error_text_size)) {
        return 0;
    }
    for (word_index = 0; word_index < word_count; word_index++) {
        float *vector = vectors + word_index * dimension;
        char *key;

        if (!is_missing[word_index]) {
            continue;
        }
        mean_of_rows(result.hidden_states + first_positions[word_index] * dimension, piece_counts[word_index],
                     dimension, vector);
        available[word_index] = 1;
        key = make_cache_key(words[word_index], sentence);
        if (key != NULL && context->store_is_open) {
            char ignored_error[MESSAGE_SIZE];

            /* A failed cache write only costs a recomputation later. */
            store_append(&context->store, key, vector, ignored_error, sizeof(ignored_error));
        }
        free(key);
    }
    sentence_result_free(&result);
    return 1;
}

int standin_word_vectors(StandinContext *context, const char *sentence, const char *const *words,
                         size_t word_count, float *vectors, int *available, char *error_text,
                         size_t error_text_size)
{
    size_t dimension = context->calibration.dimension;
    size_t *first_positions = (size_t *)calloc(word_count + 1, sizeof(size_t));
    size_t *piece_counts = (size_t *)calloc(word_count + 1, sizeof(size_t));
    int *is_missing = (int *)calloc(word_count + 1, sizeof(int));
    size_t missing_count = 0;
    size_t word_index;
    int succeeded = 1;

    if (first_positions == NULL || piece_counts == NULL || is_missing == NULL) {
        free(first_positions);
        free(piece_counts);
        free(is_missing);
        file_util_set_error(error_text, error_text_size, "standin", 0, "not enough memory");
        return 0;
    }
    for (word_index = 0; word_index < word_count; word_index++) {
        char *key;
        const float *cached = NULL;

        available[word_index] = 0;
        if (!locate_word(context->tokenizer, context->profile.prefix, words[word_index], sentence,
                         context->profile.max_length, &first_positions[word_index], &piece_counts[word_index])) {
            continue;
        }
        key = make_cache_key(words[word_index], sentence);
        if (key != NULL && context->store_is_open) {
            cached = store_find(&context->store, key);
        }
        free(key);
        if (cached != NULL) {
            memcpy(vectors + word_index * dimension, cached, dimension * sizeof(float));
            available[word_index] = 1;
        } else {
            is_missing[word_index] = 1;
            missing_count = missing_count + 1;
        }
    }
    if (missing_count > 0) {
        succeeded = compute_missing_vectors(context, sentence, words, word_count, first_positions, piece_counts,
                                            vectors, available, is_missing, error_text, error_text_size);
    }
    free(first_positions);
    free(piece_counts);
    free(is_missing);
    return succeeded;
}
