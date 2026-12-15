#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "adaline.h"
#include "file_util.h"

#define NET_THRESHOLD 0.0
/* Stuck at more than this times the starting MSE counts as divergence. */
#define STUCK_WORSE_RATIO 2.0
#define TRACE_LINE_SIZE 2048
#define NUMBER_TEXT_SIZE 64
#define WEIGHTS_FILE_MAGIC "adaline-weights"
#define WEIGHTS_FILE_VERSION 1
#define NUMBER_FORMAT_EXACT "%.17g"
#define NUMBER_FORMAT_SHORT "%g"

struct Adaline {
    size_t input_count;
    double *weights;
    double bias;
    AdalineTraceFunction trace_function;
    void *trace_user_data;
};

/* ------------------------------------------------------------------ */
/* Creation and access                                                  */
/* ------------------------------------------------------------------ */

void adaline_default_train_settings(AdalineTrainSettings *settings)
{
    settings->learning_rate = ADALINE_DEFAULT_LEARNING_RATE;
    settings->max_epochs = ADALINE_DEFAULT_MAX_EPOCHS;
    settings->mse_tolerance = ADALINE_DEFAULT_MSE_TOLERANCE;
    settings->min_improvement = ADALINE_DEFAULT_MIN_IMPROVEMENT;
    settings->patience_epochs = ADALINE_DEFAULT_PATIENCE_EPOCHS;
    settings->divergence_epochs = ADALINE_DEFAULT_DIVERGENCE_EPOCHS;
    settings->weight_limit = ADALINE_DEFAULT_WEIGHT_LIMIT;
    settings->shuffle_rng = NULL;
    settings->epoch_function = NULL;
    settings->epoch_user_data = NULL;
}

Adaline *adaline_create(size_t input_count)
{
    Adaline *adaline;
    size_t weight_index;

    if (input_count == 0 || input_count > ADALINE_MAX_INPUTS) {
        return NULL;
    }
    adaline = (Adaline *)malloc(sizeof(Adaline));
    if (adaline == NULL) {
        return NULL;
    }
    adaline->weights = (double *)malloc(input_count * sizeof(double));
    if (adaline->weights == NULL) {
        free(adaline);
        return NULL;
    }
    for (weight_index = 0; weight_index < input_count; weight_index++) {
        adaline->weights[weight_index] = 0.0;
    }
    adaline->input_count = input_count;
    adaline->bias = 0.0;
    adaline->trace_function = NULL;
    adaline->trace_user_data = NULL;
    return adaline;
}

void adaline_free(Adaline *adaline)
{
    if (adaline == NULL) {
        return;
    }
    free(adaline->weights);
    free(adaline);
}

void adaline_randomize(Adaline *adaline, Rng *rng, double range)
{
    size_t weight_index;
    double negative_range = -range;

    for (weight_index = 0; weight_index < adaline->input_count; weight_index++) {
        adaline->weights[weight_index] = rng_next_range(rng, negative_range, range);
    }
    adaline->bias = rng_next_range(rng, negative_range, range);
}

size_t adaline_input_count(const Adaline *adaline)
{
    return adaline->input_count;
}

double adaline_bias(const Adaline *adaline)
{
    return adaline->bias;
}

void adaline_set_bias(Adaline *adaline, double bias)
{
    adaline->bias = bias;
}

double adaline_weight(const Adaline *adaline, size_t index)
{
    if (index >= adaline->input_count) {
        return 0.0;
    }
    return adaline->weights[index];
}

int adaline_set_weight(Adaline *adaline, size_t index, double weight)
{
    if (index >= adaline->input_count) {
        return 0;
    }
    adaline->weights[index] = weight;
    return 1;
}

void adaline_set_trace(Adaline *adaline, AdalineTraceFunction trace_function, void *user_data)
{
    adaline->trace_function = trace_function;
    adaline->trace_user_data = user_data;
}

/* ------------------------------------------------------------------ */
/* Output, classes and labels                                           */
/* ------------------------------------------------------------------ */

int adaline_net(const Adaline *adaline,
                const double *inputs,
                size_t input_count,
                double *net)
{
    double sum = adaline->bias;
    size_t input_index;

    if (input_count != adaline->input_count) {
        return 0;
    }
    for (input_index = 0; input_index < input_count; input_index++) {
        double contribution = adaline->weights[input_index] * inputs[input_index];

        sum = sum + contribution;
    }
    *net = sum;
    return 1;
}

int adaline_classify(const Adaline *adaline, const double *inputs, size_t input_count)
{
    double net;
    int net_is_valid = adaline_net(adaline, inputs, input_count, &net);

    if (!net_is_valid) {
        return 0;
    }
    if (net >= NET_THRESHOLD) {
        return 1;
    }
    return -1;
}

int adaline_labels_to_targets(const int *labels, double *targets, size_t count)
{
    size_t label_index;
    int all_labels_valid = 1;

    for (label_index = 0; label_index < count; label_index++) {
        int label = labels[label_index];

        if (label == 1) {
            targets[label_index] = ADALINE_TARGET_POSITIVE;
        } else if (label == 0) {
            targets[label_index] = ADALINE_TARGET_NEGATIVE;
        } else {
            targets[label_index] = ADALINE_TARGET_NEGATIVE;
            all_labels_valid = 0;
        }
    }
    return all_labels_valid;
}

int adaline_label_from_answer(int answer)
{
    if (answer == 1) {
        return 1;
    }
    return 0;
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

static void send_trace_line(const Adaline *adaline, const char *trace_line)
{
    adaline->trace_function(trace_line, adaline->trace_user_data);
}

static void trace_update(const Adaline *adaline,
                         const double *inputs,
                         double target,
                         double net,
                         double error_value,
                         double learning_rate)
{
    char trace_line[TRACE_LINE_SIZE];

    if (adaline->trace_function == NULL) {
        return;
    }
    trace_line[0] = '\0';
    append_text(trace_line, sizeof(trace_line), "example: inputs ");
    append_number_list(trace_line, sizeof(trace_line), inputs, adaline->input_count);
    append_text(trace_line, sizeof(trace_line), " target ");
    append_number(trace_line, sizeof(trace_line), target);
    append_text(trace_line, sizeof(trace_line), ", net ");
    append_number(trace_line, sizeof(trace_line), net);
    append_text(trace_line, sizeof(trace_line), ", error = target - net = ");
    append_number(trace_line, sizeof(trace_line), error_value);
    send_trace_line(adaline, trace_line);

    trace_line[0] = '\0';
    append_text(trace_line, sizeof(trace_line), "  rate ");
    append_number(trace_line, sizeof(trace_line), learning_rate);
    append_text(trace_line, sizeof(trace_line), ": weight += rate * error * input, bias += rate * error");
    send_trace_line(adaline, trace_line);

    trace_line[0] = '\0';
    append_text(trace_line, sizeof(trace_line), "  weights now ");
    append_number_list(trace_line, sizeof(trace_line), adaline->weights, adaline->input_count);
    append_text(trace_line, sizeof(trace_line), ", bias now ");
    append_number(trace_line, sizeof(trace_line), adaline->bias);
    send_trace_line(adaline, trace_line);
}

int adaline_train_example(Adaline *adaline,
                          const double *inputs,
                          size_t input_count,
                          double target,
                          double learning_rate,
                          double *error_before_update)
{
    double net;
    double error_value;
    double weight_step;
    size_t weight_index;
    int net_is_valid;

    if (learning_rate <= 0.0) {
        return 0;
    }
    net_is_valid = adaline_net(adaline, inputs, input_count, &net);
    if (!net_is_valid) {
        return 0;
    }
    error_value = target - net;
    weight_step = learning_rate * error_value;
    for (weight_index = 0; weight_index < input_count; weight_index++) {
        double weight_change = weight_step * inputs[weight_index];

        adaline->weights[weight_index] = adaline->weights[weight_index] + weight_change;
    }
    adaline->bias = adaline->bias + weight_step;
    trace_update(adaline, inputs, target, net, error_value, learning_rate);
    if (error_before_update != NULL) {
        *error_before_update = error_value;
    }
    return 1;
}

int adaline_mean_squared_error(const Adaline *adaline,
                               const double *inputs,
                               const double *targets,
                               size_t example_count,
                               size_t input_count,
                               double *mean_squared_error)
{
    double sum_of_squares = 0.0;
    size_t example_index;

    if (inputs == NULL || targets == NULL || example_count == 0) {
        return 0;
    }
    if (input_count != adaline->input_count) {
        return 0;
    }
    for (example_index = 0; example_index < example_count; example_index++) {
        const double *example_inputs = inputs + example_index * input_count;
        double net;
        double error_value;

        adaline_net(adaline, example_inputs, input_count, &net);
        error_value = targets[example_index] - net;
        sum_of_squares = sum_of_squares + error_value * error_value;
    }
    *mean_squared_error = sum_of_squares / (double)example_count;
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
                                        const double *targets,
                                        size_t example_count,
                                        size_t input_count,
                                        const Adaline *adaline,
                                        const AdalineTrainSettings *settings)
{
    if (inputs == NULL || targets == NULL || settings == NULL) {
        return 0;
    }
    if (example_count == 0 || input_count != adaline->input_count) {
        return 0;
    }
    if (settings->learning_rate <= 0.0 || settings->max_epochs == 0) {
        return 0;
    }
    if (settings->mse_tolerance < 0.0 || settings->min_improvement < 0.0) {
        return 0;
    }
    if (settings->patience_epochs == 0 || settings->divergence_epochs == 0 || settings->weight_limit <= 0.0) {
        return 0;
    }
    return 1;
}

/* A number is finite when it is not NaN (NaN is never equal to itself)
 * and not infinite (infinity minus itself is NaN, not 0). C89 has no
 * isfinite(). */
static int number_is_finite(double value)
{
    double difference_with_itself = value - value;

    if (value != value) {
        return 0;
    }
    if (difference_with_itself != 0.0) {
        return 0;
    }
    return 1;
}

static int number_is_within_limit(double value, double limit)
{
    if (!number_is_finite(value)) {
        return 0;
    }
    if (value > limit || value < -limit) {
        return 0;
    }
    return 1;
}

static int weights_are_within_limit(const Adaline *adaline, double limit)
{
    size_t weight_index;

    if (!number_is_within_limit(adaline->bias, limit)) {
        return 0;
    }
    for (weight_index = 0; weight_index < adaline->input_count; weight_index++) {
        if (!number_is_within_limit(adaline->weights[weight_index], limit)) {
            return 0;
        }
    }
    return 1;
}

/* A copy of the weights and the bias (the bias is the last number). */
static void save_snapshot(const Adaline *adaline, double *snapshot)
{
    memcpy(snapshot, adaline->weights, adaline->input_count * sizeof(double));
    snapshot[adaline->input_count] = adaline->bias;
}

static void restore_snapshot(Adaline *adaline, const double *snapshot)
{
    memcpy(adaline->weights, snapshot, adaline->input_count * sizeof(double));
    adaline->bias = snapshot[adaline->input_count];
}

/* What the stopping rules remember between epochs. */
typedef struct {
    double previous_mse;
    size_t growth_streak;
    double best_mse;
    double initial_mse;
    size_t epochs_without_improvement;
} StopTracker;

/* Counts epochs where the MSE grew clearly (more than 2 percent). */
static void update_growth_streak(StopTracker *tracker, double mse)
{
    double growth_limit = tracker->previous_mse * ADALINE_DIVERGENCE_GROWTH_RATIO;

    if (mse > growth_limit) {
        tracker->growth_streak = tracker->growth_streak + 1;
    } else {
        tracker->growth_streak = 0;
    }
    tracker->previous_mse = mse;
}

/* Counts epochs that did not beat the best MSE by min_improvement. */
static void update_improvement_count(StopTracker *tracker, double mse, double min_improvement)
{
    double improvement_needed = tracker->best_mse - min_improvement;

    if (mse < improvement_needed) {
        tracker->best_mse = mse;
        tracker->epochs_without_improvement = 0;
    } else {
        tracker->epochs_without_improvement = tracker->epochs_without_improvement + 1;
    }
}

/* Applies the stopping rules to the MSE of the epoch that just ended.
 * Returns 1 and sets *reason when training should stop. The order
 * matters: divergence first, then tolerance, then no improvement. */
static int should_stop(const Adaline *adaline,
                       const AdalineTrainSettings *settings,
                       StopTracker *tracker,
                       double mse,
                       AdalineStopReason *reason)
{
    if (!number_is_finite(mse) || !weights_are_within_limit(adaline, settings->weight_limit)) {
        *reason = ADALINE_STOPPED_BY_DIVERGENCE;
        return 1;
    }
    update_growth_streak(tracker, mse);
    update_improvement_count(tracker, mse, settings->min_improvement);
    if (tracker->growth_streak >= settings->divergence_epochs) {
        *reason = ADALINE_STOPPED_BY_DIVERGENCE;
        return 1;
    }
    if (mse <= settings->mse_tolerance) {
        *reason = ADALINE_STOPPED_BY_TOLERANCE;
        return 1;
    }
    if (tracker->epochs_without_improvement >= settings->patience_epochs) {
        /* Stuck far above the starting error is not "settled": learning
         * made things worse, which is what a too-high rate does. */
        if (mse > tracker->initial_mse * STUCK_WORSE_RATIO) {
            *reason = ADALINE_STOPPED_BY_DIVERGENCE;
        } else {
            *reason = ADALINE_STOPPED_BY_NO_IMPROVEMENT;
        }
        return 1;
    }
    return 0;
}

static void run_one_epoch(Adaline *adaline,
                          const double *inputs,
                          const double *targets,
                          const size_t *order,
                          size_t example_count,
                          size_t input_count,
                          double learning_rate)
{
    size_t order_index;

    for (order_index = 0; order_index < example_count; order_index++) {
        size_t example_index = order[order_index];
        const double *example_inputs = inputs + example_index * input_count;

        adaline_train_example(adaline, example_inputs, input_count, targets[example_index],
                              learning_rate, NULL);
    }
}

int adaline_train(Adaline *adaline,
                  const double *inputs,
                  const double *targets,
                  size_t example_count,
                  size_t input_count,
                  const AdalineTrainSettings *settings,
                  AdalineTrainResult *result)
{
    size_t *order;
    double *best_snapshot;
    size_t order_index;
    size_t epoch_number;
    double best_mse;
    StopTracker tracker;
    int arguments_are_valid;

    arguments_are_valid = training_arguments_are_valid(inputs, targets, example_count,
                                                       input_count, adaline, settings);
    if (!arguments_are_valid || result == NULL) {
        return 0;
    }
    order = (size_t *)malloc(example_count * sizeof(size_t));
    best_snapshot = (double *)malloc((input_count + 1) * sizeof(double));
    if (order == NULL || best_snapshot == NULL) {
        free(order);
        free(best_snapshot);
        return 0;
    }
    for (order_index = 0; order_index < example_count; order_index++) {
        order[order_index] = order_index;
    }
    adaline_mean_squared_error(adaline, inputs, targets, example_count, input_count, &best_mse);
    save_snapshot(adaline, best_snapshot);
    tracker.previous_mse = best_mse;
    tracker.growth_streak = 0;
    tracker.best_mse = best_mse;
    tracker.initial_mse = best_mse;
    tracker.epochs_without_improvement = 0;
    result->epochs_run = 0;
    result->initial_mse = best_mse;
    result->final_mse = best_mse;
    result->stop_reason = ADALINE_STOPPED_BY_EPOCH_LIMIT;
    for (epoch_number = 1; epoch_number <= settings->max_epochs; epoch_number++) {
        double mse;
        int stop_now;

        if (settings->shuffle_rng != NULL) {
            shuffle_order(order, example_count, settings->shuffle_rng);
        }
        run_one_epoch(adaline, inputs, targets, order, example_count, input_count, settings->learning_rate);
        adaline_mean_squared_error(adaline, inputs, targets, example_count, input_count, &mse);
        result->epochs_run = epoch_number;
        result->final_mse = mse;
        if (settings->epoch_function != NULL) {
            settings->epoch_function(epoch_number, mse, settings->epoch_user_data);
        }
        if (number_is_finite(mse) && mse < best_mse) {
            best_mse = mse;
            save_snapshot(adaline, best_snapshot);
        }
        stop_now = should_stop(adaline, settings, &tracker, mse, &result->stop_reason);
        if (stop_now) {
            break;
        }
    }
    if (result->stop_reason == ADALINE_STOPPED_BY_DIVERGENCE) {
        restore_snapshot(adaline, best_snapshot);
    }
    free(order);
    free(best_snapshot);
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

int adaline_save_weights(const Adaline *adaline,
                            const char *path,
                            char *error_text,
                            size_t error_text_size)
{
    FILE *file = fopen(path, "w");
    size_t weight_index;
    int close_result;
    char message[ADALINE_ERROR_TEXT_SIZE];

    if (file == NULL) {
        sprintf(message, "cannot write %.200s", path);
        set_plain_error(error_text, error_text_size, message);
        return 0;
    }
    fprintf(file, "; ADALINE weights. See README.md for the format.\n");
    fprintf(file, "%s %d\n", WEIGHTS_FILE_MAGIC, WEIGHTS_FILE_VERSION);
    fprintf(file, "inputs %lu\n", (unsigned long)adaline->input_count);
    fprintf(file, "bias " NUMBER_FORMAT_EXACT "\n", adaline->bias);
    for (weight_index = 0; weight_index < adaline->input_count; weight_index++) {
        fprintf(file, "weight " NUMBER_FORMAT_EXACT "\n", adaline->weights[weight_index]);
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
    if (parsed_value < 1.0 || parsed_value > (double)ADALINE_MAX_INPUTS) {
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
    char message[ADALINE_ERROR_TEXT_SIZE];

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
    char message[ADALINE_ERROR_TEXT_SIZE];

    if (word_count != 2 || strcmp(words[0], "inputs") != 0) {
        fail_expected(context, "expected 'inputs N'");
        return 0;
    }
    if (!parse_input_count(words[1], input_count)) {
        sprintf(message, "expected a whole number from 1 to %d after 'inputs', found '%.40s'",
                ADALINE_MAX_INPUTS, words[1]);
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
    char message[ADALINE_ERROR_TEXT_SIZE];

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

Adaline *adaline_load_weights_from_string(const char *text,
                                                const char *name,
                                                char *error_text,
                                                size_t error_text_size)
{
    LoadContext context;
    size_t position = 0;
    size_t input_count;
    size_t weight_index;
    double bias;
    Adaline *adaline;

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
    adaline = adaline_create(input_count);
    if (adaline == NULL) {
        set_plain_error(error_text, error_text_size, "out of memory");
        return NULL;
    }
    adaline->bias = bias;
    for (weight_index = 0; weight_index < input_count; weight_index++) {
        double weight;

        if (!read_number_line(text, &position, &context, "weight", &weight)) {
            adaline_free(adaline);
            return NULL;
        }
        adaline->weights[weight_index] = weight;
    }
    if (has_extra_content(text, &position, &context)) {
        adaline_free(adaline);
        return NULL;
    }
    return adaline;
}

Adaline *adaline_load_weights(const char *path, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    Adaline *adaline;

    if (text == NULL) {
        return NULL;
    }
    adaline = adaline_load_weights_from_string(text, path, error_text, error_text_size);
    free(text);
    return adaline;
}
