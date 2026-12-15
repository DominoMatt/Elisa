#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "file_util.h"

#define MAX_INPUTS_PER_EXAMPLE (DATASET_MAX_IMAGE_SIDE * DATASET_MAX_IMAGE_SIDE)
#define IMAGE_KEYWORD "image"
#define EXAMPLE_KEYWORD "example"
#define INK_VALUE 1.0
#define BLANK_VALUE 0.0
/* A line holds at most FILE_UTIL_LINE_SIZE characters, so no more tokens than that. */
#define MAX_TOKENS_PER_LINE FILE_UTIL_LINE_SIZE

typedef struct {
    const char *name;
    char *error_text;
    size_t error_text_size;
    int line_number;
    const char *text;
    size_t position;
} Reader;

static void fail(const Reader *reader, const char *message)
{
    file_util_set_error(reader->error_text, reader->error_text_size,
                        reader->name, reader->line_number, message);
}

/* Reads the next line that has content after comments and white space
 * are removed. Returns 0 at the end of the text. */
static int next_content_line(Reader *reader, char *line_storage, char **content)
{
    for (;;) {
        char *trimmed_line;
        int has_line = file_util_next_line(reader->text, &reader->position,
                                           line_storage, FILE_UTIL_LINE_SIZE);

        if (!has_line) {
            reader->line_number = reader->line_number + 1;
            return 0;
        }
        reader->line_number = reader->line_number + 1;
        file_util_strip_comment(line_storage);
        trimmed_line = file_util_trim(line_storage);
        if (trimmed_line[0] != '\0') {
            *content = trimmed_line;
            return 1;
        }
    }
}

/* Splits a line at white space, in place. Returns the token count. */
static size_t split_tokens(char *line, char **tokens, size_t max_tokens)
{
    size_t token_count = 0;
    char *scan = line;

    for (;;) {
        while (*scan == ' ' || *scan == '\t') {
            scan = scan + 1;
        }
        if (*scan == '\0' || token_count == max_tokens) {
            break;
        }
        tokens[token_count] = scan;
        token_count = token_count + 1;
        while (*scan != '\0' && *scan != ' ' && *scan != '\t') {
            scan = scan + 1;
        }
        if (*scan == '\0') {
            break;
        }
        *scan = '\0';
        scan = scan + 1;
    }
    return token_count;
}

/* ------------------------------------------------------------------ */
/* Building the dataset                                                 */
/* ------------------------------------------------------------------ */

void dataset_free(Dataset *dataset)
{
    if (dataset == NULL) {
        return;
    }
    free(dataset->inputs);
    free(dataset->targets);
    free(dataset->names);
    free(dataset);
}

static Dataset *create_empty_dataset(size_t input_count)
{
    Dataset *dataset = (Dataset *)malloc(sizeof(Dataset));

    if (dataset == NULL) {
        return NULL;
    }
    dataset->input_count = input_count;
    dataset->example_count = 0;
    dataset->image_width = 0;
    dataset->image_height = 0;
    dataset->inputs = (double *)malloc(DATASET_MAX_EXAMPLES * input_count * sizeof(double));
    dataset->targets = (int *)malloc(DATASET_MAX_EXAMPLES * sizeof(int));
    dataset->names = (char (*)[DATASET_NAME_SIZE])malloc(DATASET_MAX_EXAMPLES * DATASET_NAME_SIZE);
    if (dataset->inputs == NULL || dataset->targets == NULL || dataset->names == NULL) {
        dataset_free(dataset);
        return NULL;
    }
    return dataset;
}

static int check_example_room(const Reader *reader, const Dataset *dataset)
{
    char message[DATASET_ERROR_TEXT_SIZE];

    if (dataset->example_count < DATASET_MAX_EXAMPLES) {
        return 1;
    }
    sprintf(message, "expected at most %d examples", DATASET_MAX_EXAMPLES);
    fail(reader, message);
    return 0;
}

/* Parses "0" or "1" into a target. */
static int parse_target(const char *token, int *target)
{
    if (strcmp(token, "0") == 0) {
        *target = 0;
        return 1;
    }
    if (strcmp(token, "1") == 0) {
        *target = 1;
        return 1;
    }
    return 0;
}

static void set_out_of_memory(char *error_text, size_t error_text_size)
{
    file_util_set_error(error_text, error_text_size, "dataset", 0, "out of memory");
}

/* ------------------------------------------------------------------ */
/* Numeric rows                                                         */
/* ------------------------------------------------------------------ */

static int add_numeric_row(Reader *reader, Dataset *dataset, char **tokens, size_t token_count)
{
    size_t input_index;
    int target;
    size_t example_index = dataset->example_count;
    double *row_inputs = dataset->inputs + example_index * dataset->input_count;
    char message[DATASET_ERROR_TEXT_SIZE];
    int target_is_valid;

    if (!check_example_room(reader, dataset)) {
        return 0;
    }
    if (token_count != dataset->input_count + 1) {
        sprintf(message, "expected %lu inputs and a target (%lu numbers), found %lu",
                (unsigned long)dataset->input_count,
                (unsigned long)(dataset->input_count + 1),
                (unsigned long)token_count);
        fail(reader, message);
        return 0;
    }
    for (input_index = 0; input_index < dataset->input_count; input_index++) {
        double value;
        int is_number = file_util_parse_double(tokens[input_index], &value);

        if (!is_number) {
            sprintf(message, "expected a number, found '%.40s'", tokens[input_index]);
            fail(reader, message);
            return 0;
        }
        row_inputs[input_index] = value;
    }
    target_is_valid = parse_target(tokens[dataset->input_count], &target);
    if (!target_is_valid) {
        sprintf(message, "expected target 0 or 1, found '%.40s'", tokens[dataset->input_count]);
        fail(reader, message);
        return 0;
    }
    dataset->targets[example_index] = target;
    dataset->names[example_index][0] = '\0';
    dataset->example_count = example_index + 1;
    return 1;
}

static Dataset *load_numeric(Reader *reader, char *first_line)
{
    char *tokens[MAX_TOKENS_PER_LINE];
    size_t token_count = split_tokens(first_line, tokens, MAX_TOKENS_PER_LINE);
    size_t input_count;
    Dataset *dataset;
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *line;
    char message[DATASET_ERROR_TEXT_SIZE];

    if (token_count < 2) {
        sprintf(message, "expected inputs followed by a target, or 'image WIDTH HEIGHT', found '%.40s'",
                first_line);
        fail(reader, message);
        return NULL;
    }
    input_count = token_count - 1;
    if (input_count > MAX_INPUTS_PER_EXAMPLE) {
        sprintf(message, "expected at most %d inputs per row", MAX_INPUTS_PER_EXAMPLE);
        fail(reader, message);
        return NULL;
    }
    dataset = create_empty_dataset(input_count);
    if (dataset == NULL) {
        set_out_of_memory(reader->error_text, reader->error_text_size);
        return NULL;
    }
    if (!add_numeric_row(reader, dataset, tokens, token_count)) {
        dataset_free(dataset);
        return NULL;
    }
    while (next_content_line(reader, line_storage, &line)) {
        token_count = split_tokens(line, tokens, MAX_TOKENS_PER_LINE);
        if (!add_numeric_row(reader, dataset, tokens, token_count)) {
            dataset_free(dataset);
            return NULL;
        }
    }
    return dataset;
}

/* ------------------------------------------------------------------ */
/* Images                                                               */
/* ------------------------------------------------------------------ */

static int parse_side(const char *token, size_t *side)
{
    double parsed_value;
    int is_number = file_util_parse_double(token, &parsed_value);
    unsigned long whole_value;

    if (!is_number) {
        return 0;
    }
    if (parsed_value < 1.0 || parsed_value > (double)DATASET_MAX_IMAGE_SIDE) {
        return 0;
    }
    whole_value = (unsigned long)parsed_value;
    if ((double)whole_value != parsed_value) {
        return 0;
    }
    *side = (size_t)whole_value;
    return 1;
}

static int parse_image_header(Reader *reader, char *line, size_t *width, size_t *height)
{
    char *tokens[MAX_TOKENS_PER_LINE];
    size_t token_count = split_tokens(line, tokens, MAX_TOKENS_PER_LINE);
    char message[DATASET_ERROR_TEXT_SIZE];

    sprintf(message, "expected '%s WIDTH HEIGHT' with both from 1 to %d",
            IMAGE_KEYWORD, DATASET_MAX_IMAGE_SIDE);
    if (token_count != 3) {
        fail(reader, message);
        return 0;
    }
    if (!parse_side(tokens[1], width) || !parse_side(tokens[2], height)) {
        fail(reader, message);
        return 0;
    }
    return 1;
}

static int read_image_rows(Reader *reader, Dataset *dataset, double *row_inputs)
{
    size_t row_index;
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *line;
    char message[DATASET_ERROR_TEXT_SIZE];

    for (row_index = 0; row_index < dataset->image_height; row_index++) {
        size_t column_index;
        size_t row_length;

        if (!next_content_line(reader, line_storage, &line)) {
            sprintf(message, "expected image row %lu of %lu, found the end of the file",
                    (unsigned long)(row_index + 1), (unsigned long)dataset->image_height);
            fail(reader, message);
            return 0;
        }
        row_length = strlen(line);
        if (row_length != dataset->image_width) {
            sprintf(message, "expected a row of %lu characters '%c' or '%c', found %lu",
                    (unsigned long)dataset->image_width, DATASET_INK_CHARACTER,
                    DATASET_BLANK_CHARACTER, (unsigned long)row_length);
            fail(reader, message);
            return 0;
        }
        for (column_index = 0; column_index < dataset->image_width; column_index++) {
            char pixel = line[column_index];
            double *input_slot = row_inputs + row_index * dataset->image_width + column_index;

            if (pixel == DATASET_INK_CHARACTER) {
                *input_slot = INK_VALUE;
            } else if (pixel == DATASET_BLANK_CHARACTER) {
                *input_slot = BLANK_VALUE;
            } else {
                sprintf(message, "expected '%c' or '%c', found '%c'",
                        DATASET_INK_CHARACTER, DATASET_BLANK_CHARACTER, pixel);
                fail(reader, message);
                return 0;
            }
        }
    }
    return 1;
}

/* Handles the line "example NAME TARGET" and the rows below it. */
static int add_image_example(Reader *reader, Dataset *dataset, char *header_line)
{
    char *tokens[MAX_TOKENS_PER_LINE];
    size_t token_count = split_tokens(header_line, tokens, MAX_TOKENS_PER_LINE);
    size_t example_index = dataset->example_count;
    double *row_inputs = dataset->inputs + example_index * dataset->input_count;
    int target;
    char message[DATASET_ERROR_TEXT_SIZE];

    if (!check_example_room(reader, dataset)) {
        return 0;
    }
    if (token_count != 3 || strcmp(tokens[0], EXAMPLE_KEYWORD) != 0) {
        sprintf(message, "expected '%s NAME TARGET', found '%.40s'", EXAMPLE_KEYWORD, tokens[0]);
        fail(reader, message);
        return 0;
    }
    if (strlen(tokens[1]) >= DATASET_NAME_SIZE) {
        sprintf(message, "expected an example name shorter than %d characters", DATASET_NAME_SIZE);
        fail(reader, message);
        return 0;
    }
    if (!parse_target(tokens[2], &target)) {
        sprintf(message, "expected target 0 or 1, found '%.40s'", tokens[2]);
        fail(reader, message);
        return 0;
    }
    if (!read_image_rows(reader, dataset, row_inputs)) {
        return 0;
    }
    strcpy(dataset->names[example_index], tokens[1]);
    dataset->targets[example_index] = target;
    dataset->example_count = example_index + 1;
    return 1;
}

static Dataset *load_image(Reader *reader, char *header_line)
{
    size_t width;
    size_t height;
    Dataset *dataset;
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *line;

    if (!parse_image_header(reader, header_line, &width, &height)) {
        return NULL;
    }
    dataset = create_empty_dataset(width * height);
    if (dataset == NULL) {
        set_out_of_memory(reader->error_text, reader->error_text_size);
        return NULL;
    }
    dataset->image_width = width;
    dataset->image_height = height;
    while (next_content_line(reader, line_storage, &line)) {
        if (!add_image_example(reader, dataset, line)) {
            dataset_free(dataset);
            return NULL;
        }
    }
    return dataset;
}

/* ------------------------------------------------------------------ */
/* Public functions                                                     */
/* ------------------------------------------------------------------ */

static int line_starts_with_word(const char *line, const char *word)
{
    size_t word_length = strlen(word);
    char character_after_word;

    if (strncmp(line, word, word_length) != 0) {
        return 0;
    }
    character_after_word = line[word_length];
    return character_after_word == '\0' || character_after_word == ' ' || character_after_word == '\t';
}

Dataset *dataset_load_from_string(const char *text,
                                  const char *name,
                                  char *error_text,
                                  size_t error_text_size)
{
    Reader reader;
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *first_line;
    Dataset *dataset;

    reader.name = name;
    reader.error_text = error_text;
    reader.error_text_size = error_text_size;
    reader.line_number = 0;
    reader.text = text;
    reader.position = 0;
    if (!next_content_line(&reader, line_storage, &first_line)) {
        fail(&reader, "expected at least one example, found an empty file");
        return NULL;
    }
    if (line_starts_with_word(first_line, IMAGE_KEYWORD)) {
        dataset = load_image(&reader, first_line);
    } else {
        dataset = load_numeric(&reader, first_line);
    }
    if (dataset != NULL && dataset->example_count == 0) {
        fail(&reader, "expected at least one example");
        dataset_free(dataset);
        return NULL;
    }
    return dataset;
}

Dataset *dataset_load(const char *path, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    Dataset *dataset;

    if (text == NULL) {
        return NULL;
    }
    dataset = dataset_load_from_string(text, path, error_text, error_text_size);
    free(text);
    return dataset;
}

int dataset_is_image(const Dataset *dataset)
{
    return dataset->image_width > 0;
}

const double *dataset_example_inputs(const Dataset *dataset, size_t example_index)
{
    if (example_index >= dataset->example_count) {
        return NULL;
    }
    return dataset->inputs + example_index * dataset->input_count;
}

const char *dataset_name_for_target(const Dataset *dataset, int target)
{
    size_t example_index;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        if (dataset->targets[example_index] == target) {
            return dataset->names[example_index];
        }
    }
    return NULL;
}
