#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "network.h"
#include "router_head.h"

#define NETWORK_OUTPUT_LAYER 1
#define STOP_REASON_EPOCH_LIMIT "epoch limit reached"
#define STOP_REASON_CONVERGED "converged (no more improvement)"
#define STOP_REASON_TOLERANCE "error below tolerance"
#define STOP_REASON_DIVERGED "diverged (best epoch kept)"
#define MESSAGE_SIZE 320
#define TOKEN_SIZE 128

void head_default_train_settings(HeadTrainSettings *settings)
{
    settings->seed = HEAD_DEFAULT_SEED;
    settings->epochs = HEAD_DEFAULT_EPOCHS;
    settings->progress_every = HEAD_DEFAULT_PROGRESS_EVERY;
}

void head_free(Head *head)
{
    free(head->mean);
    free(head->standard_deviation);
    free(head->weights);
    free(head->biases);
    head->mean = NULL;
    head->standard_deviation = NULL;
    head->weights = NULL;
    head->biases = NULL;
    head->crisis_floor = HEAD_DEFAULT_CRISIS_FLOOR;
    head->dimension = 0;
    head->class_count = 0;
}

static int head_allocate(Head *head, size_t dimension, size_t class_count)
{
    head->dimension = dimension;
    head->class_count = class_count;
    head->crisis_floor = HEAD_DEFAULT_CRISIS_FLOOR;
    head->mean = (double *)calloc(dimension, sizeof(double));
    head->standard_deviation = (double *)calloc(dimension, sizeof(double));
    head->weights = (double *)calloc(dimension * class_count, sizeof(double));
    head->biases = (double *)calloc(class_count, sizeof(double));
    if (head->mean == NULL || head->standard_deviation == NULL
        || head->weights == NULL || head->biases == NULL) {
        head_free(head);
        return 0;
    }
    return 1;
}

void head_compute_standardization(const float *vectors,
                                  size_t count,
                                  size_t dimension,
                                  double *mean,
                                  double *standard_deviation)
{
    size_t component;
    size_t row;

    for (component = 0; component < dimension; component++) {
        double sum = 0.0;
        double squared_sum = 0.0;
        double component_mean;
        double variance;
        double deviation;

        for (row = 0; row < count; row++) {
            double value = (double)vectors[row * dimension + component];

            sum = sum + value;
        }
        component_mean = sum / (double)count;
        for (row = 0; row < count; row++) {
            double value = (double)vectors[row * dimension + component];
            double difference = value - component_mean;

            squared_sum = squared_sum + difference * difference;
        }
        variance = squared_sum / (double)count;
        deviation = sqrt(variance);
        if (deviation < HEAD_MIN_STANDARD_DEVIATION) {
            deviation = 1.0;
        }
        mean[component] = component_mean;
        standard_deviation[component] = deviation;
    }
}

static void standardize_vector(const Head *head, const float *vector, double *standardized)
{
    size_t component;

    for (component = 0; component < head->dimension; component++) {
        double centered = (double)vector[component] - head->mean[component];

        standardized[component] = centered / head->standard_deviation[component];
    }
}

/* Softmax with the largest logit subtracted first, so exp() cannot overflow. */
static void softmax_in_place(double *values, size_t count)
{
    size_t index;
    double largest = values[0];
    double total = 0.0;

    for (index = 1; index < count; index++) {
        if (values[index] > largest) {
            largest = values[index];
        }
    }
    for (index = 0; index < count; index++) {
        values[index] = exp(values[index] - largest);
        total = total + values[index];
    }
    for (index = 0; index < count; index++) {
        values[index] = values[index] / total;
    }
}

void head_probabilities(const Head *head, const float *vector, double *probabilities)
{
    double *standardized = (double *)malloc(head->dimension * sizeof(double));
    size_t class_index;
    size_t component;

    if (standardized == NULL) {
        for (class_index = 0; class_index < head->class_count; class_index++) {
            probabilities[class_index] = 1.0 / (double)head->class_count;
        }
        return;
    }
    standardize_vector(head, vector, standardized);
    for (class_index = 0; class_index < head->class_count; class_index++) {
        const double *class_weights = head->weights + class_index * head->dimension;
        double logit = head->biases[class_index];

        for (component = 0; component < head->dimension; component++) {
            logit = logit + class_weights[component] * standardized[component];
        }
        probabilities[class_index] = logit;
    }
    free(standardized);
    softmax_in_place(probabilities, head->class_count);
}

size_t head_classify(const Head *head, const float *vector, double *top_probability)
{
    double probabilities[ROUTER_MAX_INTENTS];
    size_t class_index;
    size_t best_index = 0;

    head_probabilities(head, vector, probabilities);
    for (class_index = 1; class_index < head->class_count; class_index++) {
        if (probabilities[class_index] > probabilities[best_index]) {
            best_index = class_index;
        }
    }
    if (top_probability != NULL) {
        *top_probability = probabilities[best_index];
    }
    return best_index;
}

/* What the epoch callback needs to report accuracy. */
typedef struct {
    Network *network;
    const double *inputs;
    const size_t *labels;
    size_t example_count;
    size_t dimension;
    size_t progress_every;
    HeadProgressFunction progress;
    void *progress_user_data;
} ProgressState;

static double network_accuracy(ProgressState *state)
{
    size_t correct_count = 0;
    size_t example_index;

    for (example_index = 0; example_index < state->example_count; example_index++) {
        const double *input = state->inputs + example_index * state->dimension;
        int predicted = network_classify(state->network, input, state->dimension);

        if (predicted >= 0 && (size_t)predicted == state->labels[example_index]) {
            correct_count = correct_count + 1;
        }
    }
    return (double)correct_count / (double)state->example_count;
}

static void epoch_callback(size_t epoch_number, double mean_squared_error, void *user_data)
{
    ProgressState *state = (ProgressState *)user_data;
    int is_report_epoch;

    if (state->progress == NULL || state->progress_every == 0) {
        return;
    }
    is_report_epoch = (epoch_number % state->progress_every) == 0 || epoch_number == 1;
    if (is_report_epoch) {
        double accuracy = network_accuracy(state);

        state->progress(epoch_number, mean_squared_error, accuracy, state->progress_user_data);
    }
}

static const char *stop_reason_text(NetworkStopReason reason)
{
    switch (reason) {
    case NETWORK_STOPPED_BY_TOLERANCE:
        return STOP_REASON_TOLERANCE;
    case NETWORK_STOPPED_BY_NO_IMPROVEMENT:
        return STOP_REASON_CONVERGED;
    case NETWORK_STOPPED_BY_DIVERGENCE:
        return STOP_REASON_DIVERGED;
    case NETWORK_STOPPED_BY_EPOCH_LIMIT:
    default:
        return STOP_REASON_EPOCH_LIMIT;
    }
}

static void copy_weights_from_network(const Network *network, Head *head)
{
    size_t class_index;
    size_t component;

    for (class_index = 0; class_index < head->class_count; class_index++) {
        head->biases[class_index] = network_bias(network, NETWORK_OUTPUT_LAYER, class_index);
        for (component = 0; component < head->dimension; component++) {
            double weight = network_weight(network, NETWORK_OUTPUT_LAYER, class_index, component);

            head->weights[class_index * head->dimension + component] = weight;
        }
    }
}

int head_train(Head *head,
               const char *model_name,
               const IntentTable *table,
               const ExampleSet *set,
               const float *vectors,
               size_t dimension,
               const HeadTrainSettings *settings,
               HeadProgressFunction progress,
               void *progress_user_data,
               HeadTrainOutcome *outcome,
               char *error_text,
               size_t error_text_size)
{
    size_t layer_sizes[2];
    size_t example_index;
    size_t class_index;
    size_t *labels = NULL;
    double *inputs = NULL;
    double *targets = NULL;
    Network *network = NULL;
    Rng rng;
    NetworkTrainSettings network_settings;
    NetworkTrainResult network_result;
    ProgressState state;
    int succeeded = 0;

    memset(head, 0, sizeof(*head));
    if (set->count == 0 || table->count < 2 || dimension == 0) {
        file_util_set_error(error_text, error_text_size, "head", 0, "needs at least 1 example and 2 intents");
        return 0;
    }
    if (strlen(model_name) >= HEAD_MODEL_NAME_SIZE) {
        file_util_set_error(error_text, error_text_size, "head", 0, "model name too long");
        return 0;
    }
    if (!head_allocate(head, dimension, table->count)) {
        file_util_set_error(error_text, error_text_size, "head", 0, "out of memory");
        return 0;
    }
    strcpy(head->model_name, model_name);
    for (class_index = 0; class_index < table->count; class_index++) {
        strcpy(head->class_names[class_index], table->intents[class_index].name);
    }
    head_compute_standardization(vectors, set->count, dimension, head->mean, head->standard_deviation);

    labels = (size_t *)malloc(set->count * sizeof(size_t));
    inputs = (double *)malloc(set->count * dimension * sizeof(double));
    targets = (double *)calloc(set->count * table->count, sizeof(double));
    if (labels == NULL || inputs == NULL || targets == NULL) {
        file_util_set_error(error_text, error_text_size, "head", 0, "out of memory");
        goto cleanup;
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        size_t label = set->items[example_index].intent_index;

        labels[example_index] = label;
        targets[example_index * table->count + label] = 1.0;
        standardize_vector(head, vectors + example_index * dimension, inputs + example_index * dimension);
    }

    /* No hidden layer: inputs go straight to the softmax output units. */
    layer_sizes[0] = dimension;
    layer_sizes[1] = table->count;
    network = network_create(layer_sizes, 2, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SOFTMAX);
    if (network == NULL) {
        file_util_set_error(error_text, error_text_size, "head", 0, "cannot create the network");
        goto cleanup;
    }
    network_seed_rng(&rng, settings->seed);
    network_randomize(network, &rng, HEAD_INIT_RANGE);

    network_default_train_settings(&network_settings);
    network_settings.learning_rate = HEAD_STEP_SIZE / (double)dimension;
    network_settings.momentum = HEAD_MOMENTUM;
    network_settings.max_epochs = settings->epochs;
    network_settings.mse_tolerance = 0.0;
    network_settings.min_improvement = HEAD_STOP_MIN_IMPROVEMENT;
    network_settings.patience_epochs = HEAD_STOP_PATIENCE_EPOCHS;
    network_settings.shuffle_rng = &rng;

    state.network = network;
    state.inputs = inputs;
    state.labels = labels;
    state.example_count = set->count;
    state.dimension = dimension;
    state.progress_every = settings->progress_every;
    state.progress = progress;
    state.progress_user_data = progress_user_data;
    network_settings.epoch_function = epoch_callback;
    network_settings.epoch_user_data = &state;

    if (!network_train(network, inputs, targets, set->count, &network_settings, &network_result)) {
        file_util_set_error(error_text, error_text_size, "head", 0, "training was refused (bad settings)");
        goto cleanup;
    }
    copy_weights_from_network(network, head);
    outcome->epochs_run = network_result.epochs_run;
    outcome->final_mean_squared_error = network_result.final_mse;
    outcome->stop_reason = stop_reason_text(network_result.stop_reason);
    succeeded = 1;

cleanup:
    network_free(network);
    free(labels);
    free(inputs);
    free(targets);
    if (!succeeded) {
        head_free(head);
    }
    return succeeded;
}

/* ------------------------------------------------------------------ */
/* Saving and loading                                                   */
/* ------------------------------------------------------------------ */

static void write_numbers(FILE *file, const char *label, const double *values, size_t count)
{
    size_t index;

    fprintf(file, "%s", label);
    for (index = 0; index < count; index++) {
        fprintf(file, " %.17g", values[index]);
    }
    fprintf(file, "\n");
}

int head_save(const Head *head, const char *path, char *error_text, size_t error_text_size)
{
    FILE *file = fopen(path, "wb");
    size_t class_index;

    if (file == NULL) {
        char message[MESSAGE_SIZE];

        sprintf(message, "cannot write %.200s (does the folder exist?)", path);
        file_util_set_error(error_text, error_text_size, "head", 0, message);
        return 0;
    }
    fprintf(file, "%s %d\n", HEAD_FORMAT_NAME, HEAD_FORMAT_VERSION);
    fprintf(file, "model %s\n", head->model_name);
    fprintf(file, "dimension %lu\n", (unsigned long)head->dimension);
    fprintf(file, "classes %lu\n", (unsigned long)head->class_count);
    for (class_index = 0; class_index < head->class_count; class_index++) {
        fprintf(file, "class %s\n", head->class_names[class_index]);
    }
    write_numbers(file, "mean", head->mean, head->dimension);
    write_numbers(file, "std", head->standard_deviation, head->dimension);
    write_numbers(file, "weights", head->weights, head->class_count * head->dimension);
    write_numbers(file, "biases", head->biases, head->class_count);
    write_numbers(file, HEAD_CRISIS_FLOOR_WORD, &head->crisis_floor, 1);
    if (fclose(file) != 0) {
        file_util_set_error(error_text, error_text_size, "head", 0, "write failed");
        return 0;
    }
    return 1;
}

/* A word-by-word reader that remembers the line number for messages. */
typedef struct {
    const char *text;
    size_t position;
    int line_number;
    const char *file_name;
    char *error_text;
    size_t error_text_size;
} Reader;

static int read_word(Reader *reader, char *word, size_t word_size)
{
    size_t length = 0;

    while (reader->text[reader->position] == ' ' || reader->text[reader->position] == '\n'
           || reader->text[reader->position] == '\r' || reader->text[reader->position] == '\t') {
        if (reader->text[reader->position] == '\n') {
            reader->line_number = reader->line_number + 1;
        }
        reader->position = reader->position + 1;
    }
    while (reader->text[reader->position] != '\0' && reader->text[reader->position] != ' '
           && reader->text[reader->position] != '\n' && reader->text[reader->position] != '\r'
           && reader->text[reader->position] != '\t') {
        if (length + 1 >= word_size) {
            return 0;
        }
        word[length] = reader->text[reader->position];
        length++;
        reader->position = reader->position + 1;
    }
    word[length] = '\0';
    return length > 0;
}

static int fail_expected(Reader *reader, const char *what)
{
    char message[MESSAGE_SIZE];

    sprintf(message, "expected %.200s", what);
    file_util_set_error(reader->error_text, reader->error_text_size, reader->file_name,
                        reader->line_number, message);
    return 0;
}

static int expect_word(Reader *reader, const char *expected)
{
    char word[TOKEN_SIZE];

    if (!read_word(reader, word, sizeof(word)) || strcmp(word, expected) != 0) {
        return fail_expected(reader, expected);
    }
    return 1;
}

static int read_whole_number(Reader *reader, const char *what, size_t *number)
{
    char word[TOKEN_SIZE];
    char *end = NULL;
    unsigned long value;

    if (!read_word(reader, word, sizeof(word))) {
        return fail_expected(reader, what);
    }
    value = strtoul(word, &end, 10);
    if (*end != '\0') {
        return fail_expected(reader, what);
    }
    *number = (size_t)value;
    return 1;
}

static int read_numbers(Reader *reader, const char *label, double *values, size_t count)
{
    size_t index;
    char word[TOKEN_SIZE];

    if (!expect_word(reader, label)) {
        return 0;
    }
    for (index = 0; index < count; index++) {
        double value;

        if (!read_word(reader, word, sizeof(word)) || !file_util_parse_double(word, &value)) {
            return fail_expected(reader, "a number");
        }
        values[index] = value;
    }
    return 1;
}

/* Heads written before the floor existed end after the biases; they keep
 * the default floor. */
static int read_optional_crisis_floor(Reader *reader, Head *head)
{
    char word[TOKEN_SIZE];
    double floor_value;

    if (!read_word(reader, word, sizeof(word))) {
        return 1;
    }
    if (strcmp(word, HEAD_CRISIS_FLOOR_WORD) != 0) {
        return fail_expected(reader, HEAD_CRISIS_FLOOR_WORD);
    }
    if (!read_word(reader, word, sizeof(word)) || !file_util_parse_double(word, &floor_value)) {
        return fail_expected(reader, "a number");
    }
    if (floor_value < 0.0 || floor_value > 1.0) {
        return fail_expected(reader, "a crisis floor from 0 to 1");
    }
    head->crisis_floor = floor_value;
    return 1;
}

static int read_head_text(Reader *reader, Head *head)
{
    char word[TOKEN_SIZE];
    size_t dimension;
    size_t class_count;
    size_t class_index;
    size_t version;

    if (!expect_word(reader, HEAD_FORMAT_NAME) || !read_whole_number(reader, "the version 1", &version)
        || version != HEAD_FORMAT_VERSION) {
        return fail_expected(reader, "router-head 1");
    }
    if (!expect_word(reader, "model") || !read_word(reader, word, sizeof(word))
        || strlen(word) >= HEAD_MODEL_NAME_SIZE) {
        return fail_expected(reader, "model NAME");
    }
    strcpy(head->model_name, word);
    if (!expect_word(reader, "dimension") || !read_whole_number(reader, "a dimension", &dimension)
        || dimension == 0) {
        return fail_expected(reader, "dimension N");
    }
    if (!expect_word(reader, "classes") || !read_whole_number(reader, "a class count", &class_count)
        || class_count < 2 || class_count > ROUTER_MAX_INTENTS) {
        return fail_expected(reader, "classes N (2 to 64)");
    }
    if (!head_allocate(head, dimension, class_count)) {
        file_util_set_error(reader->error_text, reader->error_text_size, reader->file_name, 0, "out of memory");
        return 0;
    }
    for (class_index = 0; class_index < class_count; class_index++) {
        if (!expect_word(reader, "class") || !read_word(reader, word, sizeof(word))
            || strlen(word) >= INTENT_NAME_SIZE) {
            return fail_expected(reader, "class NAME");
        }
        strcpy(head->class_names[class_index], word);
    }
    if (!read_numbers(reader, "mean", head->mean, dimension)
        || !read_numbers(reader, "std", head->standard_deviation, dimension)
        || !read_numbers(reader, "weights", head->weights, class_count * dimension)
        || !read_numbers(reader, "biases", head->biases, class_count)) {
        return 0;
    }
    return read_optional_crisis_floor(reader, head);
}

int head_load(const char *path, Head *head, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    Reader reader;
    int loaded;

    memset(head, 0, sizeof(*head));
    if (text == NULL) {
        return 0;
    }
    reader.text = text;
    reader.position = 0;
    reader.line_number = 1;
    reader.file_name = path;
    reader.error_text = error_text;
    reader.error_text_size = error_text_size;
    loaded = read_head_text(&reader, head);
    free(text);
    if (!loaded) {
        head_free(head);
    }
    return loaded;
}
