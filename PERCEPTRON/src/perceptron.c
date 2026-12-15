#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "perceptron.h"

#define STEP_THRESHOLD 0.0
#define TRACE_LINE_SIZE 2048
#define NUMBER_TEXT_SIZE 64
#define WEIGHTS_FILE_MAGIC "perceptron-weights"
#define WEIGHTS_FILE_VERSION 1
#define NUMBER_FORMAT_EXACT "%.17g"
#define NUMBER_FORMAT_SHORT "%g"

struct Perceptron {
    size_t input_count;
    double *weights;
    double bias;
    PerceptronTraceFunction trace_function;
    void *trace_user_data;
};

/* ------------------------------------------------------------------ */
/* Creation and access                                                  */
/* ------------------------------------------------------------------ */

Perceptron *perceptron_create(size_t input_count)
{
    Perceptron *perceptron;
    size_t weight_index;

    if (input_count == 0 || input_count > PERCEPTRON_MAX_INPUTS) {
        return NULL;
    }
    perceptron = (Perceptron *)malloc(sizeof(Perceptron));
    if (perceptron == NULL) {
        return NULL;
    }
    perceptron->weights = (double *)malloc(input_count * sizeof(double));
    if (perceptron->weights == NULL) {
        free(perceptron);
        return NULL;
    }
    for (weight_index = 0; weight_index < input_count; weight_index++) {
        perceptron->weights[weight_index] = 0.0;
    }
    perceptron->input_count = input_count;
    perceptron->bias = 0.0;
    perceptron->trace_function = NULL;
    perceptron->trace_user_data = NULL;
    return perceptron;
}

void perceptron_free(Perceptron *perceptron)
{
    if (perceptron == NULL) {
        return;
    }
    free(perceptron->weights);
    free(perceptron);
}

void perceptron_randomize(Perceptron *perceptron, Rng *rng, double range)
{
    size_t weight_index;
    double negative_range = -range;

    for (weight_index = 0; weight_index < perceptron->input_count; weight_index++) {
        perceptron->weights[weight_index] = rng_next_range(rng, negative_range, range);
    }
    perceptron->bias = rng_next_range(rng, negative_range, range);
}

size_t perceptron_input_count(const Perceptron *perceptron)
{
    return perceptron->input_count;
}

double perceptron_bias(const Perceptron *perceptron)
{
    return perceptron->bias;
}

void perceptron_set_bias(Perceptron *perceptron, double bias)
{
    perceptron->bias = bias;
}

double perceptron_weight(const Perceptron *perceptron, size_t index)
{
    if (index >= perceptron->input_count) {
        return 0.0;
    }
    return perceptron->weights[index];
}

int perceptron_set_weight(Perceptron *perceptron, size_t index, double weight)
{
    if (index >= perceptron->input_count) {
        return 0;
    }
    perceptron->weights[index] = weight;
    return 1;
}

void perceptron_set_trace(Perceptron *perceptron,
                          PerceptronTraceFunction trace_function,
                          void *user_data)
{
    perceptron->trace_function = trace_function;
    perceptron->trace_user_data = user_data;
}

/* ------------------------------------------------------------------ */
/* Prediction                                                           */
/* ------------------------------------------------------------------ */

int perceptron_step(double weighted_sum)
{
    if (weighted_sum >= STEP_THRESHOLD) {
        return 1;
    }
    return 0;
}

int perceptron_weighted_sum(const Perceptron *perceptron,
                            const double *inputs,
                            size_t input_count,
                            double *weighted_sum)
{
    double sum = perceptron->bias;
    size_t input_index;

    if (input_count != perceptron->input_count) {
        return 0;
    }
    for (input_index = 0; input_index < input_count; input_index++) {
        double contribution = perceptron->weights[input_index] * inputs[input_index];

        sum = sum + contribution;
    }
    *weighted_sum = sum;
    return 1;
}

int perceptron_predict(const Perceptron *perceptron, const double *inputs, size_t input_count)
{
    double sum;
    int sum_is_valid = perceptron_weighted_sum(perceptron, inputs, input_count, &sum);

    if (!sum_is_valid) {
        return -1;
    }
    return perceptron_step(sum);
}

/* ------------------------------------------------------------------ */
/* Training                                                             */
/* ------------------------------------------------------------------ */

/* Appends text to a trace line, silently stopping when the line is full. */
static void append_text(char *line, size_t line_size, const char *text)
{
    size_t line_length = strlen(line);
    size_t text_length = strlen(text);
    size_t free_size = line_size - line_length - 1;

    if (text_length > free_size) {
        text_length = free_size;
    }
    memcpy(line + line_length, text, text_length);
    line[line_length + text_length] = '\0';
}

static void append_number(char *line, size_t line_size, double number)
{
    char number_text[NUMBER_TEXT_SIZE];

    sprintf(number_text, NUMBER_FORMAT_SHORT, number);
    append_text(line, line_size, number_text);
}

static void append_number_list(char *line, size_t line_size, const double *numbers, size_t number_count)
{
    size_t number_index;

    append_text(line, line_size, "[");
    for (number_index = 0; number_index < number_count; number_index++) {
        if (number_index > 0) {
            append_text(line, line_size, " ");
        }
        append_number(line, line_size, numbers[number_index]);
    }
    append_text(line, line_size, "]");
}

static void send_trace_line(const Perceptron *perceptron, const char *trace_line)
{
    perceptron->trace_function(trace_line, perceptron->trace_user_data);
}

static void trace_mistake(const Perceptron *perceptron,
                          const double *inputs,
                          int target,
                          int output,
                          double learning_rate)
{
    char trace_line[TRACE_LINE_SIZE];
    int error_value = target - output;
    char number_text[NUMBER_TEXT_SIZE];

    if (perceptron->trace_function == NULL) {
        return;
    }
    trace_line[0] = '\0';
    append_text(trace_line, sizeof(trace_line), "mistake: inputs ");
    append_number_list(trace_line, sizeof(trace_line), inputs, perceptron->input_count);
    sprintf(number_text, " target %d, answered %d, error %+d", target, output, error_value);
    append_text(trace_line, sizeof(trace_line), number_text);
    send_trace_line(perceptron, trace_line);

    trace_line[0] = '\0';
    append_text(trace_line, sizeof(trace_line), "  rate ");
    append_number(trace_line, sizeof(trace_line), learning_rate);
    append_text(trace_line, sizeof(trace_line), ": weight += rate * error * input, bias += rate * error");
    send_trace_line(perceptron, trace_line);

    trace_line[0] = '\0';
    append_text(trace_line, sizeof(trace_line), "  weights now ");
    append_number_list(trace_line, sizeof(trace_line), perceptron->weights, perceptron->input_count);
    append_text(trace_line, sizeof(trace_line), ", bias now ");
    append_number(trace_line, sizeof(trace_line), perceptron->bias);
    send_trace_line(perceptron, trace_line);
}

int perceptron_train_example(Perceptron *perceptron,
                             const double *inputs,
                             size_t input_count,
                             int target,
                             double learning_rate)
{
    int output;
    int error_value;
    double weight_step;
    size_t weight_index;

    if (input_count != perceptron->input_count) {
        return -1;
    }
    if (target != 0 && target != 1) {
        return -1;
    }
    if (learning_rate <= 0.0) {
        return -1;
    }
    output = perceptron_predict(perceptron, inputs, input_count);
    if (output == target) {
        return 0;
    }
    error_value = target - output;
    weight_step = learning_rate * (double)error_value;
    for (weight_index = 0; weight_index < input_count; weight_index++) {
        double weight_change = weight_step * inputs[weight_index];

        perceptron->weights[weight_index] = perceptron->weights[weight_index] + weight_change;
    }
    perceptron->bias = perceptron->bias + weight_step;
    trace_mistake(perceptron, inputs, target, output, learning_rate);
    return 1;
}

static void shuffle_order(size_t *order, size_t example_count, Rng *rng)
{
    size_t position;

    for (position = example_count; position > 1; position--) {
        size_t swap_with = rng_next_below(rng, position);
        size_t last_position = position - 1;
        size_t held_value = order[last_position];

        order[last_position] = order[swap_with];
        order[swap_with] = held_value;
    }
}

static int training_arguments_are_valid(const double *inputs,
                                        const int *targets,
                                        size_t example_count,
                                        size_t input_count,
                                        const Perceptron *perceptron,
                                        const PerceptronTrainSettings *settings)
{
    size_t example_index;

    if (inputs == NULL || targets == NULL || settings == NULL) {
        return 0;
    }
    if (example_count == 0 || input_count != perceptron->input_count) {
        return 0;
    }
    if (settings->learning_rate <= 0.0 || settings->max_epochs == 0) {
        return 0;
    }
    for (example_index = 0; example_index < example_count; example_index++) {
        int target = targets[example_index];

        if (target != 0 && target != 1) {
            return 0;
        }
    }
    return 1;
}

int perceptron_train(Perceptron *perceptron,
                     const double *inputs,
                     const int *targets,
                     size_t example_count,
                     size_t input_count,
                     const PerceptronTrainSettings *settings,
                     PerceptronTrainResult *result)
{
    size_t *order;
    size_t order_index;
    size_t epoch_number;
    int arguments_are_valid;

    arguments_are_valid = training_arguments_are_valid(inputs, targets, example_count,
                                                       input_count, perceptron, settings);
    if (!arguments_are_valid || result == NULL) {
        return 0;
    }
    order = (size_t *)malloc(example_count * sizeof(size_t));
    if (order == NULL) {
        return 0;
    }
    for (order_index = 0; order_index < example_count; order_index++) {
        order[order_index] = order_index;
    }
    result->epochs_run = 0;
    result->errors_in_last_epoch = 0;
    result->converged = 0;
    for (epoch_number = 1; epoch_number <= settings->max_epochs; epoch_number++) {
        size_t error_count = 0;

        if (settings->shuffle_rng != NULL) {
            shuffle_order(order, example_count, settings->shuffle_rng);
        }
        for (order_index = 0; order_index < example_count; order_index++) {
            size_t example_index = order[order_index];
            const double *example_inputs = inputs + example_index * input_count;
            int target = targets[example_index];
            int was_updated = perceptron_train_example(perceptron, example_inputs, input_count,
                                                       target, settings->learning_rate);

            if (was_updated == 1) {
                error_count = error_count + 1;
            }
        }
        result->epochs_run = epoch_number;
        result->errors_in_last_epoch = error_count;
        if (settings->epoch_function != NULL) {
            settings->epoch_function(epoch_number, error_count, settings->epoch_user_data);
        }
        if (error_count == 0) {
            result->converged = 1;
            break;
        }
    }
    free(order);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Saving                                                               */
/* ------------------------------------------------------------------ */

static void set_plain_error(char *error_text, size_t error_text_size, const char *message)
{
    size_t message_length = strlen(message);

    if (error_text_size == 0) {
        return;
    }
    if (message_length > error_text_size - 1) {
        message_length = error_text_size - 1;
    }
    memcpy(error_text, message, message_length);
    error_text[message_length] = '\0';
}

int perceptron_save_weights(const Perceptron *perceptron,
                            const char *path,
                            char *error_text,
                            size_t error_text_size)
{
    FILE *file = fopen(path, "w");
    size_t weight_index;
    int close_result;
    char message[PERCEPTRON_ERROR_TEXT_SIZE];

    if (file == NULL) {
        sprintf(message, "cannot write %.200s", path);
        set_plain_error(error_text, error_text_size, message);
        return 0;
    }
    fprintf(file, "; Perceptron weights. See README.md for the format.\n");
    fprintf(file, "%s %d\n", WEIGHTS_FILE_MAGIC, WEIGHTS_FILE_VERSION);
    fprintf(file, "inputs %lu\n", (unsigned long)perceptron->input_count);
    fprintf(file, "bias " NUMBER_FORMAT_EXACT "\n", perceptron->bias);
    for (weight_index = 0; weight_index < perceptron->input_count; weight_index++) {
        fprintf(file, "weight " NUMBER_FORMAT_EXACT "\n", perceptron->weights[weight_index]);
    }
    close_result = fclose(file);
    if (close_result != 0) {
        sprintf(message, "cannot write %.200s", path);
        set_plain_error(error_text, error_text_size, message);
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Loading                                                              */
/* ------------------------------------------------------------------ */

#define MAX_WORDS_PER_LINE 3

/* Splits a line into at most MAX_WORDS_PER_LINE words (in place).
 * Returns the word count, or MAX_WORDS_PER_LINE + 1 when there are more. */
static int split_words(char *line, char **words)
{
    int word_count = 0;
    char *scan = line;

    for (;;) {
        while (*scan == ' ' || *scan == '\t') {
            scan = scan + 1;
        }
        if (*scan == '\0') {
            break;
        }
        if (word_count == MAX_WORDS_PER_LINE) {
            return MAX_WORDS_PER_LINE + 1;
        }
        words[word_count] = scan;
        word_count = word_count + 1;
        while (*scan != '\0' && *scan != ' ' && *scan != '\t') {
            scan = scan + 1;
        }
        if (*scan == '\0') {
            break;
        }
        *scan = '\0';
        scan = scan + 1;
    }
    return word_count;
}

typedef struct {
    const char *name;
    char *error_text;
    size_t error_text_size;
    int line_number;
} LoadContext;

static void fail_expected(const LoadContext *context, const char *message)
{
    file_util_set_error(context->error_text, context->error_text_size,
                        context->name, context->line_number, message);
}

/* Reads the next non-empty, non-comment line, split into words.
 * Returns the word count, or -1 at the end of the text. */
static int read_words_line(const char *text, size_t *position, LoadContext *context, char *words_storage, char **words)
{
    for (;;) {
        char *trimmed_line;
        int has_line = file_util_next_line(text, position, words_storage, FILE_UTIL_LINE_SIZE);

        if (!has_line) {
            /* Errors about a missing line point just past the last line. */
            context->line_number = context->line_number + 1;
            return -1;
        }
        context->line_number = context->line_number + 1;
        file_util_strip_comment(words_storage);
        trimmed_line = file_util_trim(words_storage);
        if (trimmed_line[0] != '\0') {
            return split_words(trimmed_line, words);
        }
    }
}

static int parse_input_count(const char *token, size_t *input_count)
{
    double parsed_value;
    int is_number = file_util_parse_double(token, &parsed_value);
    unsigned long whole_value;

    if (!is_number) {
        return 0;
    }
    if (parsed_value < 1.0 || parsed_value > (double)PERCEPTRON_MAX_INPUTS) {
        return 0;
    }
    whole_value = (unsigned long)parsed_value;
    if ((double)whole_value != parsed_value) {
        return 0;
    }
    *input_count = (size_t)whole_value;
    return 1;
}

static int read_header(const char *text, size_t *position, LoadContext *context)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(text, position, context, line_storage, words);
    char message[PERCEPTRON_ERROR_TEXT_SIZE];

    if (word_count < 0) {
        sprintf(message, "expected '%s %d' but the file has no content",
                WEIGHTS_FILE_MAGIC, WEIGHTS_FILE_VERSION);
        fail_expected(context, message);
        return 0;
    }
    if (word_count != 2 || strcmp(words[0], WEIGHTS_FILE_MAGIC) != 0) {
        sprintf(message, "expected '%s %d'", WEIGHTS_FILE_MAGIC, WEIGHTS_FILE_VERSION);
        fail_expected(context, message);
        return 0;
    }
    if (strcmp(words[1], "1") != 0) {
        sprintf(message, "expected version %d, found '%.40s'", WEIGHTS_FILE_VERSION, words[1]);
        fail_expected(context, message);
        return 0;
    }
    return 1;
}

static int read_input_count_line(const char *text, size_t *position, LoadContext *context, size_t *input_count)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(text, position, context, line_storage, words);
    char message[PERCEPTRON_ERROR_TEXT_SIZE];

    if (word_count != 2 || strcmp(words[0], "inputs") != 0) {
        fail_expected(context, "expected 'inputs N'");
        return 0;
    }
    if (!parse_input_count(words[1], input_count)) {
        sprintf(message, "expected a whole number from 1 to %d after 'inputs', found '%.40s'",
                PERCEPTRON_MAX_INPUTS, words[1]);
        fail_expected(context, message);
        return 0;
    }
    return 1;
}

static int read_number_line(const char *text,
                            size_t *position,
                            LoadContext *context,
                            const char *keyword,
                            double *value)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(text, position, context, line_storage, words);
    char message[PERCEPTRON_ERROR_TEXT_SIZE];

    if (word_count != 2 || strcmp(words[0], keyword) != 0) {
        sprintf(message, "expected '%s NUMBER'", keyword);
        fail_expected(context, message);
        return 0;
    }
    if (!file_util_parse_double(words[1], value)) {
        sprintf(message, "expected a number after '%s', found '%.40s'", keyword, words[1]);
        fail_expected(context, message);
        return 0;
    }
    return 1;
}

static int has_extra_content(const char *text, size_t *position, LoadContext *context)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(text, position, context, line_storage, words);

    if (word_count < 0) {
        return 0;
    }
    fail_expected(context, "expected the end of the file after the last weight");
    return 1;
}

Perceptron *perceptron_load_weights_from_string(const char *text,
                                                const char *name,
                                                char *error_text,
                                                size_t error_text_size)
{
    LoadContext context;
    size_t position = 0;
    size_t input_count;
    size_t weight_index;
    double bias;
    Perceptron *perceptron;

    context.name = name;
    context.error_text = error_text;
    context.error_text_size = error_text_size;
    context.line_number = 0;
    if (!read_header(text, &position, &context)) {
        return NULL;
    }
    if (!read_input_count_line(text, &position, &context, &input_count)) {
        return NULL;
    }
    if (!read_number_line(text, &position, &context, "bias", &bias)) {
        return NULL;
    }
    perceptron = perceptron_create(input_count);
    if (perceptron == NULL) {
        set_plain_error(error_text, error_text_size, "out of memory");
        return NULL;
    }
    perceptron->bias = bias;
    for (weight_index = 0; weight_index < input_count; weight_index++) {
        double weight;

        if (!read_number_line(text, &position, &context, "weight", &weight)) {
            perceptron_free(perceptron);
            return NULL;
        }
        perceptron->weights[weight_index] = weight;
    }
    if (has_extra_content(text, &position, &context)) {
        perceptron_free(perceptron);
        return NULL;
    }
    return perceptron;
}

Perceptron *perceptron_load_weights(const char *path, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    Perceptron *perceptron;

    if (text == NULL) {
        return NULL;
    }
    perceptron = perceptron_load_weights_from_string(text, path, error_text, error_text_size);
    free(text);
    return perceptron;
}
