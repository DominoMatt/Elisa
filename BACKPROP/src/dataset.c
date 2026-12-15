#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "file_util.h"

#define MAX_INPUTS_PER_EXAMPLE (DATASET_MAX_IMAGE_SIDE * DATASET_MAX_IMAGE_SIDE)
#define IMAGE_KEYWORD "image"
#define EXAMPLE_KEYWORD "example"
#define OUTPUTS_KEYWORD "outputs"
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
    free(dataset->outputs);
    free(dataset->targets);
    free(dataset->names);
    free(dataset);
}

static Dataset *create_empty_dataset(size_t input_count, size_t output_count)
{
    Dataset *dataset = (Dataset *)malloc(sizeof(Dataset));

    if (dataset == NULL) {
        return NULL;
    }
    dataset->input_count = input_count;
    dataset->output_count = output_count;
    dataset->example_count = 0;
    dataset->image_width = 0;
    dataset->image_height = 0;
    dataset->inputs = (double *)malloc(DATASET_MAX_EXAMPLES * input_count * sizeof(double));
    dataset->outputs = (double *)malloc(DATASET_MAX_EXAMPLES * output_count * sizeof(double));
    dataset->targets = (int *)malloc(DATASET_MAX_EXAMPLES * sizeof(int));
    dataset->names = (char (*)[DATASET_NAME_SIZE])malloc(DATASET_MAX_EXAMPLES * DATASET_NAME_SIZE);
    if (dataset->inputs == NULL || dataset->outputs == NULL
        || dataset->targets == NULL || dataset->names == NULL) {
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

/* Parses a whole number from minimum to maximum. */
static int parse_whole_number(const char *token, size_t minimum, size_t maximum, size_t *whole_number)
{
    double parsed_value;
    int is_number = file_util_parse_double(token, &parsed_value);
    unsigned long whole_value;

    if (!is_number) {
        return 0;
    }
    if (parsed_value < (double)minimum || parsed_value > (double)maximum) {
        return 0;
    }
    whole_value = (unsigned long)parsed_value;
    if ((double)whole_value != parsed_value) {
        return 0;
    }
    *whole_number = (size_t)whole_value;
    return 1;
}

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

/* Handles the line "outputs N". */
static int parse_outputs_line(Reader *reader, char *line, size_t *output_count)
{
    char *tokens[MAX_TOKENS_PER_LINE];
    size_t token_count = split_tokens(line, tokens, MAX_TOKENS_PER_LINE);
    char message[DATASET_ERROR_TEXT_SIZE];

    sprintf(message, "expected '%s N' with N from 1 to %d", OUTPUTS_KEYWORD, DATASET_MAX_OUTPUTS);
    if (token_count != 2) {
        fail(reader, message);
        return 0;
    }
    if (!parse_whole_number(tokens[1], 1, DATASET_MAX_OUTPUTS, output_count)) {
        fail(reader, message);
        return 0;
    }
    return 1;
}

/* The class of an example: the target for one output, otherwise the
 * index of the largest output. */
static int class_of_outputs(const double *outputs, size_t output_count)
{
    size_t output_index;
    size_t largest_index = 0;

    if (output_count == 1) {
        return (int)outputs[0];
    }

    for (output_index = 1; output_index < output_count; output_index++) {
        if (outputs[output_index] > outputs[largest_index]) {
            largest_index = output_index;
        }
    }
    return (int)largest_index;
}

/* ------------------------------------------------------------------ */
/* Numeric rows                                                         */
/* ------------------------------------------------------------------ */

/* Reads the output values of a row: one target 0 or 1, or several
 * numbers from 0 to 1. */
static int read_row_outputs(Reader *reader, char **output_tokens, size_t output_count, double *row_outputs)
{
    size_t output_index;
    char message[DATASET_ERROR_TEXT_SIZE];

    for (output_index = 0; output_index < output_count; output_index++) {
        const char *token = output_tokens[output_index];
        double value;
        int is_number;

        if (output_count == 1) {
            int target;

            if (!parse_target(token, &target)) {
                sprintf(message, "expected target 0 or 1, found '%.40s'", token);
                fail(reader, message);
                return 0;
            }
            row_outputs[0] = (double)target;
            continue;
        }
        is_number = file_util_parse_double(token, &value);
        if (!is_number || value < 0.0 || value > 1.0) {
            sprintf(message, "expected an output from 0 to 1, found '%.40s'", token);
            fail(reader, message);
            return 0;
        }
        row_outputs[output_index] = value;
    }
    return 1;
}

static int add_numeric_row(Reader *reader, Dataset *dataset, char **tokens, size_t token_count)
{
    size_t input_index;
    size_t example_index = dataset->example_count;
    double *row_inputs = dataset->inputs + example_index * dataset->input_count;
    double *row_outputs = dataset->outputs + example_index * dataset->output_count;
    size_t expected_count = dataset->input_count + dataset->output_count;
    char message[DATASET_ERROR_TEXT_SIZE];

    if (!check_example_room(reader, dataset)) {
        return 0;
    }
    if (token_count != expected_count) {
        if (dataset->output_count == 1) {
            sprintf(message, "expected %lu inputs and a target (%lu numbers), found %lu",
                    (unsigned long)dataset->input_count, (unsigned long)expected_count,
                    (unsigned long)token_count);
        } else {
            sprintf(message, "expected %lu inputs and %lu outputs (%lu numbers), found %lu",
                    (unsigned long)dataset->input_count, (unsigned long)dataset->output_count,
                    (unsigned long)expected_count, (unsigned long)token_count);
        }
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
    if (!read_row_outputs(reader, tokens + dataset->input_count, dataset->output_count, row_outputs)) {
        return 0;
    }
    dataset->targets[example_index] = class_of_outputs(row_outputs, dataset->output_count);
    dataset->names[example_index][0] = '\0';
    dataset->example_count = example_index + 1;
    return 1;
}

static Dataset *load_numeric(Reader *reader, char *first_line, size_t output_count)
{
    char *tokens[MAX_TOKENS_PER_LINE];
    size_t token_count = split_tokens(first_line, tokens, MAX_TOKENS_PER_LINE);
    size_t input_count;
    Dataset *dataset;
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *line;
    char message[DATASET_ERROR_TEXT_SIZE];

    if (token_count < output_count + 1) {
        if (output_count == 1) {
            sprintf(message, "expected inputs followed by a target, or 'image WIDTH HEIGHT', found '%.40s'",
                    first_line);
        } else {
            sprintf(message, "expected inputs followed by %lu outputs, found %lu numbers",
                    (unsigned long)output_count, (unsigned long)token_count);
        }
        fail(reader, message);
        return NULL;
    }
    input_count = token_count - output_count;
    if (input_count > MAX_INPUTS_PER_EXAMPLE) {
        sprintf(message, "expected at most %d inputs per row", MAX_INPUTS_PER_EXAMPLE);
        fail(reader, message);
        return NULL;
    }
    dataset = create_empty_dataset(input_count, output_count);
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

/* A numeric file, possibly starting with "outputs N". */
static Dataset *load_numeric_file(Reader *reader, char *first_line)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *row_line;
    size_t output_count = 1;

    if (!line_starts_with_word(first_line, OUTPUTS_KEYWORD)) {
        return load_numeric(reader, first_line, output_count);
    }
    if (!parse_outputs_line(reader, first_line, &output_count)) {
        return NULL;
    }
    if (!next_content_line(reader, line_storage, &row_line)) {
        fail(reader, "expected at least one example");
        return NULL;
    }
    return load_numeric(reader, row_line, output_count);
}

/* ------------------------------------------------------------------ */
/* Images                                                               */
/* ------------------------------------------------------------------ */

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
    if (!parse_whole_number(tokens[1], 1, DATASET_MAX_IMAGE_SIDE, width)
        || !parse_whole_number(tokens[2], 1, DATASET_MAX_IMAGE_SIDE, height)) {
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

/* Turns the TARGET of an example into its outputs: the target itself for
 * one output, a one-hot row (a class number) for several. Returns the
 * class in *class_number. */
static int read_example_target(Reader *reader, const Dataset *dataset, const char *token,
                               double *row_outputs, int *class_number)
{
    size_t output_index;
    size_t class_index;
    char message[DATASET_ERROR_TEXT_SIZE];

    if (dataset->output_count == 1) {
        if (!parse_target(token, class_number)) {
            sprintf(message, "expected target 0 or 1, found '%.40s'", token);
            fail(reader, message);
            return 0;
        }
        row_outputs[0] = (double)*class_number;
        return 1;
    }
    if (!parse_whole_number(token, 0, dataset->output_count - 1, &class_index)) {
        sprintf(message, "expected a class number from 0 to %lu, found '%.40s'",
                (unsigned long)(dataset->output_count - 1), token);
        fail(reader, message);
        return 0;
    }
    for (output_index = 0; output_index < dataset->output_count; output_index++) {
        row_outputs[output_index] = 0.0;
    }
    row_outputs[class_index] = 1.0;
    *class_number = (int)class_index;
    return 1;
}

/* Handles the line "example NAME TARGET" and the rows below it. */
static int add_image_example(Reader *reader, Dataset *dataset, char *header_line)
{
    char *tokens[MAX_TOKENS_PER_LINE];
    size_t token_count = split_tokens(header_line, tokens, MAX_TOKENS_PER_LINE);
    size_t example_index = dataset->example_count;
    double *row_inputs = dataset->inputs + example_index * dataset->input_count;
    double *row_outputs = dataset->outputs + example_index * dataset->output_count;
    int class_number;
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
    if (!read_example_target(reader, dataset, tokens[2], row_outputs, &class_number)) {
        return 0;
    }
    if (!read_image_rows(reader, dataset, row_inputs)) {
        return 0;
    }
    strcpy(dataset->names[example_index], tokens[1]);
    dataset->targets[example_index] = class_number;
    dataset->example_count = example_index + 1;
    return 1;
}

static Dataset *load_image(Reader *reader, char *header_line)
{
    size_t width;
    size_t height;
    size_t output_count = 1;
    Dataset *dataset;
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *line = NULL;
    int has_line;

    if (!parse_image_header(reader, header_line, &width, &height)) {
        return NULL;
    }
    has_line = next_content_line(reader, line_storage, &line);
    if (has_line && line_starts_with_word(line, OUTPUTS_KEYWORD)) {
        if (!parse_outputs_line(reader, line, &output_count)) {
            return NULL;
        }
        has_line = next_content_line(reader, line_storage, &line);
    }
    dataset = create_empty_dataset(width * height, output_count);
    if (dataset == NULL) {
        set_out_of_memory(reader->error_text, reader->error_text_size);
        return NULL;
    }
    dataset->image_width = width;
    dataset->image_height = height;
    while (has_line) {
        if (!add_image_example(reader, dataset, line)) {
            dataset_free(dataset);
            return NULL;
        }
        has_line = next_content_line(reader, line_storage, &line);
    }
    return dataset;
}

/* ------------------------------------------------------------------ */
/* Public functions                                                     */
/* ------------------------------------------------------------------ */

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
        dataset = load_numeric_file(&reader, first_line);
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

const double *dataset_example_outputs(const Dataset *dataset, size_t example_index)
{
    if (example_index >= dataset->example_count) {
        return NULL;
    }
    return dataset->outputs + example_index * dataset->output_count;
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
