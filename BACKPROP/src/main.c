/* Command line demos for backpropagation. See README.md. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "file_util.h"
#include "network.h"
#include "report.h"
#include "rng.h"

#define DEFAULT_GATE_RATE 0.5
#define DEFAULT_ENCODER_RATE 0.5
#define DEFAULT_DIGITS_RATE 0.1
#define DEFAULT_DIGITS_TOLERANCE 0.0005
#define DEFAULT_DIGITS_INIT_RANGE 0.1
#define DEFAULT_GENERIC_HIDDEN_UNITS 4
#define SOFTMAX_RATE_ADVICE 0.05
#define MAX_EPOCHS_LIMIT 1000000
#define MAX_SWEEP_RUNS 10000
#define TRACE_PREFIX "  [trace] "
#define TRACE_PARAMETER_LIMIT 100
#define XOR_SWEEP_RUNS 100
#define STUCK_SEEDS_SHOWN 12
#define LAYER_TEXT_SIZE 128

typedef enum {
    DEMO_KIND_GATE,         /* AND: one neuron is enough */
    DEMO_KIND_XOR,          /* needs a hidden layer */
    DEMO_KIND_ENCODER,      /* 8-3-8 */
    DEMO_KIND_DIGITS,       /* images, one-hot classes */
    DEMO_KIND_GENERIC       /* --data FILE only */
} DemoKind;

typedef struct {
    const char *name;
    const char *title;
    const char *train_path;
    const char *test_path;       /* NULL when the demo has no test file */
    const char *layers_text;     /* default --layers */
    double default_rate;
    double default_tolerance;
    double default_init_range;
    size_t default_sweep_runs;
    DemoKind kind;
} Demo;

static const Demo DEMOS[] = {
    { "xor", "XOR", "data/xor.txt", NULL, "2,2,1", DEFAULT_GATE_RATE,
      NETWORK_DEFAULT_MSE_TOLERANCE, NETWORK_DEFAULT_INIT_RANGE, XOR_SWEEP_RUNS, DEMO_KIND_XOR },
    { "and", "AND", "data/and.txt", NULL, "2,1", DEFAULT_GATE_RATE,
      NETWORK_DEFAULT_MSE_TOLERANCE, NETWORK_DEFAULT_INIT_RANGE, 0, DEMO_KIND_GATE },
    { "encoder", "the 8-3-8 encoder", "data/encoder.txt", NULL, "8,3,8", DEFAULT_ENCODER_RATE,
      NETWORK_DEFAULT_MSE_TOLERANCE, NETWORK_DEFAULT_INIT_RANGE, 0, DEMO_KIND_ENCODER },
    { "digits", "the digits 0 to 9", "data/digits_train.txt", "data/digits_test.txt", "35,8,10",
      DEFAULT_DIGITS_RATE, DEFAULT_DIGITS_TOLERANCE, DEFAULT_DIGITS_INIT_RANGE, 0, DEMO_KIND_DIGITS }
};
#define DEMO_COUNT 4

typedef struct {
    const Demo *demo;            /* NULL when only --data is given */
    const char *train_path;
    const char *test_path;
    const char *save_path;
    size_t layer_sizes[NETWORK_MAX_LAYERS];
    size_t layer_count;          /* 0: not given, use the demo's */
    NetworkActivation activation;
    NetworkOutputKind output_kind;
    double learning_rate;
    int rate_was_given;
    double momentum;
    size_t max_epochs;
    double mse_tolerance;
    int tolerance_was_given;
    double min_improvement;
    double init_range;
    int init_range_was_given;
    unsigned long seed;
    size_t sweep_runs;
    int sweep_was_given;
    int trace_is_on;
} Options;

/* ------------------------------------------------------------------ */
/* Command line                                                         */
/* ------------------------------------------------------------------ */

static void print_usage(const char *program_name)
{
    printf("Usage: %s DEMO [options]\n", program_name);
    printf("       %s --data FILE [options]\n", program_name);
    printf("Demos: xor, and, encoder, digits\n");
    printf("  --layers A,B,C       units per layer: inputs, hidden..., outputs\n");
    printf("                           (default per demo: xor 2,2,1; and 2,1; encoder 8,3,8; digits 35,8,10)\n");
    printf("  --activation NAME    sigmoid (default, as in 1986) or tanh\n");
    printf("  --output NAME        squared-error (default, as in 1986) or softmax with cross-entropy\n");
    printf("  --rate R             learning rate (default %g; digits %g)\n", DEFAULT_GATE_RATE, DEFAULT_DIGITS_RATE);
    printf("  --momentum M         momentum, from 0 to below 1 (default %g)\n", NETWORK_DEFAULT_MOMENTUM);
    printf("  --epochs N           most epochs to train (default %d)\n", NETWORK_DEFAULT_MAX_EPOCHS);
    printf("  --tolerance X        stop when the MSE is at or below X (default %g; digits %g)\n",
           NETWORK_DEFAULT_MSE_TOLERANCE, DEFAULT_DIGITS_TOLERANCE);
    printf("  --min-improvement X  stop when the MSE has not improved by X (default %g)\n                           for %d epochs\n",
           NETWORK_DEFAULT_MIN_IMPROVEMENT, NETWORK_DEFAULT_PATIENCE_EPOCHS);
    printf("  --init-range X       initial weights are random in [-X, X) (default %g; digits %g)\n",
           NETWORK_DEFAULT_INIT_RANGE, DEFAULT_DIGITS_INIT_RANGE);
    printf("  --seed N             random seed (default %lu)\n", NETWORK_DEFAULT_SEED);
    printf("  --sweep N            also train from N different seeds and count how many succeed\n");
    printf("                           (the xor demo does this with %d seeds unless you say otherwise)\n", XOR_SWEEP_RUNS);
    printf("  --trace              show the forward pass, the deltas and every weight change of the\n");
    printf("                           first epoch (small networks only)\n");
    printf("  --save FILE          save the trained network to FILE\n");
    printf("  --data FILE          train on this data file instead of the demo's\n");
    printf("  --test FILE          check the trained network on the examples in FILE\n");
    printf("  -h, --help           show this text\n");
}

static const Demo *find_demo(const char *name)
{
    int demo_index;

    for (demo_index = 0; demo_index < DEMO_COUNT; demo_index++) {
        if (strcmp(DEMOS[demo_index].name, name) == 0) {
            return &DEMOS[demo_index];
        }
    }
    return NULL;
}

static int parse_positive_number(const char *text, double *number)
{
    double parsed_value;
    int is_number = file_util_parse_double(text, &parsed_value);

    if (!is_number || parsed_value <= 0.0) {
        return 0;
    }
    *number = parsed_value;
    return 1;
}

static int parse_non_negative_number(const char *text, double *number)
{
    double parsed_value;
    int is_number = file_util_parse_double(text, &parsed_value);

    if (!is_number || parsed_value < 0.0) {
        return 0;
    }
    *number = parsed_value;
    return 1;
}

/* A whole number from minimum to maximum. */
static int parse_whole_number(const char *text, size_t minimum, size_t maximum, size_t *whole_number)
{
    double parsed_value;
    int is_number = file_util_parse_double(text, &parsed_value);
    unsigned long whole_value;

    if (!is_number || parsed_value < (double)minimum || parsed_value > (double)maximum) {
        return 0;
    }
    whole_value = (unsigned long)parsed_value;
    if ((double)whole_value != parsed_value) {
        return 0;
    }
    *whole_number = (size_t)whole_value;
    return 1;
}

static int parse_seed(const char *text, unsigned long *seed)
{
    char *end_of_number;
    unsigned long parsed_value;

    if (text[0] == '\0' || text[0] == '-') {
        return 0;
    }
    parsed_value = strtoul(text, &end_of_number, 10);
    if (*end_of_number != '\0') {
        return 0;
    }
    *seed = parsed_value;
    return 1;
}

/* "2,2,1" into sizes. Returns 0 for anything but 2 to NETWORK_MAX_LAYERS
 * whole numbers from 1 to NETWORK_MAX_UNITS_PER_LAYER. */
static int parse_layer_list(const char *text, size_t *layer_sizes, size_t *layer_count)
{
    size_t found_count = 0;
    const char *scan = text;

    for (;;) {
        char number_text[LAYER_TEXT_SIZE];
        size_t number_length = 0;
        size_t size;

        while (scan[number_length] != '\0' && scan[number_length] != ',') {
            number_length = number_length + 1;
        }
        if (number_length == 0 || number_length >= LAYER_TEXT_SIZE) {
            return 0;
        }
        memcpy(number_text, scan, number_length);
        number_text[number_length] = '\0';
        if (found_count == NETWORK_MAX_LAYERS) {
            return 0;
        }
        if (!parse_whole_number(number_text, 1, NETWORK_MAX_UNITS_PER_LAYER, &size)) {
            return 0;
        }
        layer_sizes[found_count] = size;
        found_count = found_count + 1;
        scan = scan + number_length;
        if (*scan == '\0') {
            break;
        }
        scan = scan + 1;
    }
    if (found_count < 2) {
        return 0;
    }
    *layer_count = found_count;
    return 1;
}

static int option_needs_value(const char *argument)
{
    return strcmp(argument, "--layers") == 0 || strcmp(argument, "--activation") == 0
        || strcmp(argument, "--output") == 0 || strcmp(argument, "--rate") == 0
        || strcmp(argument, "--momentum") == 0 || strcmp(argument, "--epochs") == 0
        || strcmp(argument, "--seed") == 0 || strcmp(argument, "--save") == 0
        || strcmp(argument, "--data") == 0 || strcmp(argument, "--test") == 0
        || strcmp(argument, "--tolerance") == 0 || strcmp(argument, "--min-improvement") == 0
        || strcmp(argument, "--sweep") == 0 || strcmp(argument, "--init-range") == 0;
}

static void set_option_defaults(Options *options)
{
    options->demo = NULL;
    options->train_path = NULL;
    options->test_path = NULL;
    options->save_path = NULL;
    options->layer_count = 0;
    options->activation = NETWORK_ACTIVATION_SIGMOID;
    options->output_kind = NETWORK_OUTPUT_SQUARED_ERROR;
    options->learning_rate = DEFAULT_GATE_RATE;
    options->rate_was_given = 0;
    options->momentum = NETWORK_DEFAULT_MOMENTUM;
    options->max_epochs = NETWORK_DEFAULT_MAX_EPOCHS;
    options->mse_tolerance = NETWORK_DEFAULT_MSE_TOLERANCE;
    options->tolerance_was_given = 0;
    options->min_improvement = NETWORK_DEFAULT_MIN_IMPROVEMENT;
    options->init_range = NETWORK_DEFAULT_INIT_RANGE;
    options->init_range_was_given = 0;
    options->seed = NETWORK_DEFAULT_SEED;
    options->sweep_runs = 0;
    options->sweep_was_given = 0;
    options->trace_is_on = 0;
}

/* Returns 0 to continue, or an exit status plus 1 to stop. */
#define PARSE_OK 0
#define PARSE_EXIT_OFFSET 1

static int parse_text_option(const char *argument, const char *value, Options *options)
{
    if (strcmp(argument, "--layers") == 0) {
        if (!parse_layer_list(value, options->layer_sizes, &options->layer_count)) {
            fprintf(stderr, "--layers expects 2 to %d sizes from 1 to %d separated by commas, like 2,2,1; found \"%s\"\n",
                    NETWORK_MAX_LAYERS, NETWORK_MAX_UNITS_PER_LAYER, value);
            return 0;
        }
    } else if (strcmp(argument, "--activation") == 0) {
        if (strcmp(value, "sigmoid") == 0) {
            options->activation = NETWORK_ACTIVATION_SIGMOID;
        } else if (strcmp(value, "tanh") == 0) {
            options->activation = NETWORK_ACTIVATION_TANH;
        } else {
            fprintf(stderr, "--activation expects sigmoid or tanh, found \"%s\"\n", value);
            return 0;
        }
    } else if (strcmp(argument, "--output") == 0) {
        if (strcmp(value, "squared-error") == 0) {
            options->output_kind = NETWORK_OUTPUT_SQUARED_ERROR;
        } else if (strcmp(value, "softmax") == 0) {
            options->output_kind = NETWORK_OUTPUT_SOFTMAX;
        } else {
            fprintf(stderr, "--output expects squared-error or softmax, found \"%s\"\n", value);
            return 0;
        }
    } else if (strcmp(argument, "--save") == 0) {
        options->save_path = value;
    } else if (strcmp(argument, "--data") == 0) {
        options->train_path = value;
    } else if (strcmp(argument, "--test") == 0) {
        options->test_path = value;
    }
    return 1;
}

static int parse_number_option(const char *argument, const char *value, Options *options)
{
    if (strcmp(argument, "--rate") == 0) {
        if (!parse_positive_number(value, &options->learning_rate)) {
            fprintf(stderr, "--rate expects a number above 0, found \"%s\"\n", value);
            return 0;
        }
        options->rate_was_given = 1;
    } else if (strcmp(argument, "--momentum") == 0) {
        if (!parse_non_negative_number(value, &options->momentum) || options->momentum >= 1.0) {
            fprintf(stderr, "--momentum expects a number of 0 or more and below 1, found \"%s\"\n", value);
            return 0;
        }
    } else if (strcmp(argument, "--epochs") == 0) {
        if (!parse_whole_number(value, 1, MAX_EPOCHS_LIMIT, &options->max_epochs)) {
            fprintf(stderr, "--epochs expects a whole number from 1 to %d, found \"%s\"\n",
                    MAX_EPOCHS_LIMIT, value);
            return 0;
        }
    } else if (strcmp(argument, "--tolerance") == 0) {
        if (!parse_non_negative_number(value, &options->mse_tolerance)) {
            fprintf(stderr, "--tolerance expects a number of 0 or more, found \"%s\"\n", value);
            return 0;
        }
        options->tolerance_was_given = 1;
    } else if (strcmp(argument, "--min-improvement") == 0) {
        if (!parse_non_negative_number(value, &options->min_improvement)) {
            fprintf(stderr, "--min-improvement expects a number of 0 or more, found \"%s\"\n", value);
            return 0;
        }
    } else if (strcmp(argument, "--init-range") == 0) {
        if (!parse_positive_number(value, &options->init_range)) {
            fprintf(stderr, "--init-range expects a number above 0, found \"%s\"\n", value);
            return 0;
        }
        options->init_range_was_given = 1;
    } else if (strcmp(argument, "--seed") == 0) {
        if (!parse_seed(value, &options->seed)) {
            fprintf(stderr, "--seed expects a whole number of 0 or more, found \"%s\"\n", value);
            return 0;
        }
    } else if (strcmp(argument, "--sweep") == 0) {
        if (!parse_whole_number(value, 0, MAX_SWEEP_RUNS, &options->sweep_runs)) {
            fprintf(stderr, "--sweep expects a whole number from 0 to %d, found \"%s\"\n",
                    MAX_SWEEP_RUNS, value);
            return 0;
        }
        options->sweep_was_given = 1;
    }
    return 1;
}

static int parse_value_option(const char *argument, const char *value, Options *options)
{
    if (!parse_text_option(argument, value, options)) {
        return 0;
    }
    return parse_number_option(argument, value, options);
}

static int finish_options(const char *program_name, Options *options)
{
    if (options->demo == NULL && options->train_path == NULL) {
        fprintf(stderr, "expected a demo name or --data FILE\n");
        print_usage(program_name);
        return PARSE_EXIT_OFFSET + 2;
    }
    if (options->demo != NULL && !options->rate_was_given) {
        options->learning_rate = options->demo->default_rate;
    }
    if (options->demo != NULL && !options->tolerance_was_given) {
        options->mse_tolerance = options->demo->default_tolerance;
    }
    if (options->demo != NULL && !options->init_range_was_given) {
        options->init_range = options->demo->default_init_range;
    }
    if (options->demo != NULL && !options->sweep_was_given) {
        options->sweep_runs = options->demo->default_sweep_runs;
    }
    if (options->output_kind == NETWORK_OUTPUT_SOFTMAX && !options->rate_was_given) {
        options->learning_rate = SOFTMAX_RATE_ADVICE;
    }
    if (options->demo != NULL && options->train_path == NULL) {
        options->train_path = options->demo->train_path;
        if (options->test_path == NULL) {
            options->test_path = options->demo->test_path;
        }
    }
    return PARSE_OK;
}

static int parse_arguments(int argument_count, char **arguments, Options *options)
{
    int argument_index;

    set_option_defaults(options);
    for (argument_index = 1; argument_index < argument_count; argument_index++) {
        const char *argument = arguments[argument_index];
        const char *value = NULL;

        if (strcmp(argument, "-h") == 0 || strcmp(argument, "--help") == 0) {
            print_usage(arguments[0]);
            return PARSE_EXIT_OFFSET + 0;
        }
        if (option_needs_value(argument)) {
            if (argument_index + 1 >= argument_count) {
                fprintf(stderr, "%s needs a value\n", argument);
                return PARSE_EXIT_OFFSET + 2;
            }
            argument_index = argument_index + 1;
            value = arguments[argument_index];
            if (!parse_value_option(argument, value, options)) {
                return PARSE_EXIT_OFFSET + 2;
            }
        } else if (strcmp(argument, "--trace") == 0) {
            options->trace_is_on = 1;
        } else if (argument[0] != '-' && options->demo == NULL) {
            options->demo = find_demo(argument);
            if (options->demo == NULL) {
                fprintf(stderr, "unknown demo: %s\n", argument);
                print_usage(arguments[0]);
                return PARSE_EXIT_OFFSET + 2;
            }
        } else {
            fprintf(stderr, "unknown option: %s\n", argument);
            print_usage(arguments[0]);
            return PARSE_EXIT_OFFSET + 2;
        }
    }
    return finish_options(arguments[0], options);
}

/* ------------------------------------------------------------------ */
/* Setting up a run                                                     */
/* ------------------------------------------------------------------ */

static DemoKind demo_kind_of(const Options *options)
{
    if (options->demo == NULL) {
        return DEMO_KIND_GENERIC;
    }
    return options->demo->kind;
}

/* Decides the layer sizes: --layers, else the demo's, else a small
 * default for the data. Checks them against the data. */
static int resolve_layers(const Options *options, const Dataset *dataset, size_t *layer_sizes, size_t *layer_count)
{
    size_t last_layer;

    if (options->layer_count > 0) {
        memcpy(layer_sizes, options->layer_sizes, options->layer_count * sizeof(size_t));
        *layer_count = options->layer_count;
    } else if (options->demo != NULL && options->train_path == options->demo->train_path) {
        parse_layer_list(options->demo->layers_text, layer_sizes, layer_count);
    } else {
        layer_sizes[0] = dataset->input_count;
        layer_sizes[1] = DEFAULT_GENERIC_HIDDEN_UNITS;
        layer_sizes[2] = dataset->output_count;
        *layer_count = 3;
    }
    last_layer = *layer_count - 1;
    if (layer_sizes[0] != dataset->input_count || layer_sizes[last_layer] != dataset->output_count) {
        fprintf(stderr, "%s has %lu inputs and %lu outputs, so --layers must start with %lu and end with %lu\n",
                options->train_path, (unsigned long)dataset->input_count,
                (unsigned long)dataset->output_count, (unsigned long)dataset->input_count,
                (unsigned long)dataset->output_count);
        return 0;
    }
    if (options->output_kind == NETWORK_OUTPUT_SOFTMAX && dataset->output_count < 2) {
        fprintf(stderr, "--output softmax needs 2 or more outputs (classes), but %s has %lu\n",
                options->train_path, (unsigned long)dataset->output_count);
        return 0;
    }
    return 1;
}

static void print_layer_sizes(const size_t *layer_sizes, size_t layer_count)
{
    size_t layer;

    for (layer = 0; layer < layer_count; layer++) {
        if (layer > 0) {
            putchar('-');
        }
        printf("%lu", (unsigned long)layer_sizes[layer]);
    }
}

/* The targets the network learns: the data's outputs, mapped to the
 * range of the output units. The caller frees them. */
static double *make_targets(const Network *network, const Dataset *dataset)
{
    size_t value_count = dataset->example_count * dataset->output_count;
    double *targets = (double *)malloc(value_count * sizeof(double));

    if (targets == NULL) {
        return NULL;
    }
    memcpy(targets, dataset->outputs, value_count * sizeof(double));
    network_scale_targets(network, targets, value_count);
    return targets;
}

static void fill_train_settings(const Options *options, Rng *rng, NetworkTrainSettings *settings)
{
    network_default_train_settings(settings);
    settings->learning_rate = options->learning_rate;
    settings->momentum = options->momentum;
    settings->max_epochs = options->max_epochs;
    settings->mse_tolerance = options->mse_tolerance;
    settings->min_improvement = options->min_improvement;
    settings->shuffle_rng = rng;
}

/* ------------------------------------------------------------------ */
/* Printing helpers                                                     */
/* ------------------------------------------------------------------ */

static void print_trace_line(const char *trace_line, void *user_data)
{
    (void)user_data;
    fputs(TRACE_PREFIX, stdout);
    fputs(trace_line, stdout);
    fputc('\n', stdout);
}

static const char *activation_name(NetworkActivation activation)
{
    if (activation == NETWORK_ACTIVATION_TANH) {
        return "tanh";
    }
    return "sigmoid";
}

static const char *output_name(NetworkOutputKind output_kind)
{
    if (output_kind == NETWORK_OUTPUT_SOFTMAX) {
        return "softmax outputs with cross-entropy loss (a later refinement, not in 1986)";
    }
    return "squared error (as in 1986)";
}

static void print_header(const Options *options, const Dataset *dataset, const size_t *layer_sizes, size_t layer_count)
{
    const char *title = options->train_path;
    const char *output_word = "outputs";

    if (options->demo != NULL) {
        title = options->demo->title;
    }
    if (dataset->output_count == 1) {
        output_word = "output";
    }
    printf("Backpropagation demo: %s\n", title);
    printf("  data: %s (%lu examples, %lu inputs, %lu %s)\n", options->train_path,
           (unsigned long)dataset->example_count, (unsigned long)dataset->input_count,
           (unsigned long)dataset->output_count, output_word);
    printf("  network ");
    print_layer_sizes(layer_sizes, layer_count);
    printf(": %s units, %s\n", activation_name(options->activation), output_name(options->output_kind));
    printf("  initial weights random in [-%g, %g), seed %lu\n", options->init_range,
           options->init_range, options->seed);
    printf("  learning rate %g, momentum %g, at most %lu epochs\n", options->learning_rate,
           options->momentum, (unsigned long)options->max_epochs);
    printf("  stops when MSE <= %g, or when it has not improved by %g for %d epochs, or on divergence\n",
           options->mse_tolerance, options->min_improvement, NETWORK_DEFAULT_PATIENCE_EPOCHS);
}

static void print_divergence_note(const Options *options, size_t epochs_run)
{
    printf("\nTraining DIVERGED after %lu epochs: the learning rate %g is too high.\n",
           (unsigned long)epochs_run, options->learning_rate);
    printf("Each weight change is proportional to the error and to the learning rate. With a small rate\n");
    printf("each step goes downhill. With a rate this big a step overshoots the valley and lands higher\n");
    printf("on the other side, the next error is bigger, the next step bigger still, and the error (or\n");
    printf("the weights) grows without end. Momentum adds to this: it keeps pushing the way it was going.\n");
    printf("Training was stopped and the weights were put back to the best epoch seen. Try a smaller\n");
    printf("--rate, or a smaller --momentum.\n");
}

static void print_stop_note(const Options *options, const NetworkTrainResult *result)
{
    switch (result->stop_reason) {
    case NETWORK_STOPPED_BY_TOLERANCE:
        printf("\nStopped after %lu epochs: the MSE fell to %.6f, at or below the tolerance %g.\n",
               (unsigned long)result->epochs_run, result->final_mse, options->mse_tolerance);
        break;
    case NETWORK_STOPPED_BY_NO_IMPROVEMENT:
        printf("\nStopped after %lu epochs: the MSE (%.6f) did not improve by %g for %d epochs. It has\n",
               (unsigned long)result->epochs_run, result->final_mse, options->min_improvement,
               NETWORK_DEFAULT_PATIENCE_EPOCHS);
        printf("settled on a flat spot of the error surface (a minimum, or a plateau).\n");
        break;
    case NETWORK_STOPPED_BY_EPOCH_LIMIT:
        printf("\nStopped at the limit of %lu epochs; the MSE (%.6f) was still improving, if only slowly.\n",
               (unsigned long)options->max_epochs, result->final_mse);
        printf("Try more --epochs, or a different --rate.\n");
        break;
    case NETWORK_STOPPED_BY_DIVERGENCE:
        print_divergence_note(options, result->epochs_run);
        break;
    }
}

static void print_accuracy(const char *what, size_t correct_count, size_t example_count)
{
    printf("%s: %lu of %lu correct\n", what, (unsigned long)correct_count, (unsigned long)example_count);
}

/* ------------------------------------------------------------------ */
/* Notes for each demo                                                  */
/* ------------------------------------------------------------------ */

static void print_gate_note(void)
{
    printf("\nAND can be learned by a single unit with no hidden layer, as in the perceptron and ADALINE\n");
    printf("layers: one straight line separates the 1 from the three 0s. Here that unit is squashed by a\n");
    printf("sigmoid and trained by backpropagation, which for a single layer is just ADALINE's delta rule\n");
    printf("times the slope of the sigmoid. Try --layers 2,2,1: it works too, with more weights than it\n");
    printf("needs. Then run the xor demo to see the problem that does need a hidden layer.\n");
}

static void print_xor_solved_note(void)
{
    printf("\nThis is what a single neuron could not do. XOR is not linearly separable: no one straight\n");
    printf("line puts (0,1) and (1,0) on one side and (0,0) and (1,1) on the other (Minsky and Papert,\n");
    printf("1969). Here each hidden unit draws its own line, so together they cut the plane into three\n");
    printf("stripes, and the output unit says \"1\" for the stripe between them, a band. Nobody told the\n");
    printf("hidden units what to compute: backpropagation passed the output error backward through the\n");
    printf("output weights to say how much each hidden unit was to blame, and each one adjusted its own\n");
    printf("line. The delta rule could only train one layer; this trains every layer.\n");
}

static void print_xor_stuck_note(size_t correct_count, size_t example_count)
{
    printf("\nThis run did NOT solve XOR: %lu of %lu answers are right. It is stuck in a local minimum (or\n",
           (unsigned long)correct_count, (unsigned long)example_count);
    printf("on a plateau): a spot of the error surface where every small step leads uphill, although\n");
    printf("a better solution exists elsewhere. Gradient descent only ever feels the slope under its\n");
    printf("feet, so where it ends depends on the random starting weights. This is a real limit of\n");
    printf("backpropagation, not a bug: some seeds get stuck. Try another --seed, more\n");
    printf("hidden units (--layers 2,3,1), or see the sweep below for how often it happens.\n");
}

static void print_encoder_note(size_t correct_count, size_t example_count)
{
    printf("\nThe 8-3-8 encoder (Rumelhart, Hinton and Williams, 1986). Each input pattern turns on one of\n");
    printf("eight input units, and the network must turn on the same unit at the output. The path goes\n");
    printf("through only 3 hidden units, so the eight patterns have to be squeezed into a 3-number code\n");
    printf("and read back. Nobody chose the code: the network invented it. Each pattern ends up at\n");
    printf("its own corner of the 3-dimensional cube of hidden outputs, which is a 3-bit binary code\n");
    printf("(which pattern gets which code is arbitrary, and depends on the seed). This is\n");
    printf("an ancestor of the \"encoders\" of later layers: a hidden layer that learns a compact\n");
    printf("representation of its input, which the output layer can use. Here %lu of %lu patterns were\n",
           (unsigned long)correct_count, (unsigned long)example_count);
    printf("reproduced.\n");
}

static void print_digits_note(void)
{
    printf("\nThe network was trained on 40 drawings (the clean glyph and 3 one-pixel variants of each digit)\n");
    printf("and tested on 30 drawings it never saw, each the clean digit with 4 to 6 of its 35 pixels\n");
    printf("flipped. The accuracy above is on those unseen drawings, and it moves a little with the seed\n");
    printf("and the number of hidden units (try --seed 7, --layers 35,4,10, --layers 35,16,10, or\n");
    printf("--output softmax). With so few examples these are very rough numbers. The hidden units are\n");
    printf("not told what to look for: the pictures show the feature detectors that training made.\n");
}

/* ------------------------------------------------------------------ */
/* Seed sweep                                                           */
/* ------------------------------------------------------------------ */

/* Trains one network from this seed without printing anything.
 * Returns the number of right answers and fills in the result. */
static size_t train_one_seed(const Options *options,
                             const Dataset *dataset,
                             const size_t *layer_sizes,
                             size_t layer_count,
                             unsigned long seed,
                             NetworkTrainResult *result)
{
    Network *network = network_create(layer_sizes, layer_count, options->activation, options->output_kind);
    double *targets;
    Rng rng;
    NetworkTrainSettings settings;
    size_t correct_count = 0;

    result->epochs_run = 0;
    result->final_mse = 0.0;
    result->stop_reason = NETWORK_STOPPED_BY_DIVERGENCE;
    if (network == NULL) {
        return 0;
    }
    targets = make_targets(network, dataset);
    if (targets == NULL) {
        network_free(network);
        return 0;
    }
    network_seed_rng(&rng, seed);
    network_randomize(network, &rng, options->init_range);
    fill_train_settings(options, &rng, &settings);
    network_train(network, dataset->inputs, targets, dataset->example_count, &settings, result);
    correct_count = report_count_correct(network, dataset);
    free(targets);
    network_free(network);
    return correct_count;
}

static void print_stuck_seeds(const unsigned long *stuck_seeds, size_t shown_count, size_t stuck_count)
{
    size_t seed_index;

    printf("  stuck seeds:");
    for (seed_index = 0; seed_index < shown_count; seed_index++) {
        printf(" %lu", stuck_seeds[seed_index]);
    }
    if (stuck_count > shown_count) {
        printf(" ... (%lu more)", (unsigned long)(stuck_count - shown_count));
    }
    putchar('\n');
}

static void run_sweep(const Options *options, const Dataset *dataset, const size_t *layer_sizes, size_t layer_count)
{
    size_t run_index;
    size_t solved_count = 0;
    size_t stuck_count = 0;
    double solved_epoch_total = 0.0;
    double stuck_mse_lowest = 0.0;
    double stuck_mse_highest = 0.0;
    size_t shown_count = 0;
    unsigned long stuck_seeds[STUCK_SEEDS_SHOWN];

    printf("\nSeed sweep: the same network and settings trained from %lu different random starts\n",
           (unsigned long)options->sweep_runs);
    printf("(seeds %lu to %lu). A run counts as solved when all %lu training answers are right.\n",
           options->seed, options->seed + (unsigned long)options->sweep_runs - 1UL,
           (unsigned long)dataset->example_count);
    for (run_index = 0; run_index < options->sweep_runs; run_index++) {
        unsigned long seed = options->seed + (unsigned long)run_index;
        NetworkTrainResult result;
        size_t correct_count = train_one_seed(options, dataset, layer_sizes, layer_count, seed, &result);

        if (correct_count == dataset->example_count) {
            solved_count = solved_count + 1;
            solved_epoch_total = solved_epoch_total + (double)result.epochs_run;
            continue;
        }
        if (stuck_count == 0 || result.final_mse < stuck_mse_lowest) {
            stuck_mse_lowest = result.final_mse;
        }
        if (stuck_count == 0 || result.final_mse > stuck_mse_highest) {
            stuck_mse_highest = result.final_mse;
        }
        if (shown_count < STUCK_SEEDS_SHOWN) {
            stuck_seeds[shown_count] = seed;
            shown_count = shown_count + 1;
        }
        stuck_count = stuck_count + 1;
    }
    printf("  solved: %lu of %lu runs", (unsigned long)solved_count, (unsigned long)options->sweep_runs);
    if (solved_count > 0) {
        printf(" (on average %.0f epochs to get there)", solved_epoch_total / (double)solved_count);
    }
    putchar('\n');
    printf("  stuck:  %lu of %lu runs", (unsigned long)stuck_count, (unsigned long)options->sweep_runs);
    if (stuck_count > 0) {
        printf(" (final MSE between %.4f and %.4f)", stuck_mse_lowest, stuck_mse_highest);
    }
    putchar('\n');
    if (stuck_count > 0) {
        print_stuck_seeds(stuck_seeds, shown_count, stuck_count);
    }
}

/* ------------------------------------------------------------------ */
/* Results                                                              */
/* ------------------------------------------------------------------ */

static void print_table_results(Network *network, const Dataset *dataset)
{
    size_t correct_count;

    printf("\nAnswers on the training data (a single output is read as 1 when it is above the middle):\n");
    report_print_example_listing(network, dataset);
    correct_count = report_count_correct(network, dataset);
    print_accuracy("Training accuracy", correct_count, dataset->example_count);
    if (dataset->input_count == 2 && dataset->output_count == 1 && !dataset_is_image(dataset)) {
        printf("\n");
        report_print_input_space_plot(network, dataset);
        if (network_layer_count(network) >= 3) {
            printf("\n");
            report_print_hidden_unit_explanation(network);
        }
    }
}

static void print_encoder_results(Network *network, const Dataset *dataset)
{
    size_t correct_count;

    printf("\nThe hidden code the network invented for each input pattern (a code bit is 1 when the\n");
    printf("hidden unit's output is above the middle):\n");
    if (network_layer_count(network) == 3) {
        report_print_hidden_codes(network, dataset);
    } else {
        report_print_example_listing(network, dataset);
    }
    correct_count = report_count_correct(network, dataset);
    print_accuracy("Patterns reproduced", correct_count, dataset->example_count);
}

static void print_class_results(Network *network, const Dataset *dataset, const Dataset *test_dataset, const Options *options)
{
    size_t correct_count = report_count_correct(network, dataset);

    printf("\n");
    print_accuracy("Training accuracy", correct_count, dataset->example_count);
    if (test_dataset != NULL) {
        correct_count = report_count_correct(network, test_dataset);
        printf("\nAnswers on test drawings the network has never seen (%s):\n", options->test_path);
        print_accuracy("Test accuracy", correct_count, test_dataset->example_count);
        printf("\nConfusion table on the test drawings:\n");
        report_print_confusion_table(network, test_dataset);
        printf("\nThe test drawings it got wrong:\n");
        report_print_wrong_images(network, test_dataset);
    }
    printf("\n");
    report_print_hidden_pictures(network, dataset);
}

static int dataset_is_classification(const Dataset *dataset)
{
    return dataset->output_count > 1 && dataset_is_image(dataset);
}

static void print_results(const Options *options, Network *network, const Dataset *dataset, const Dataset *test_dataset, const NetworkTrainResult *result)
{
    DemoKind kind = demo_kind_of(options);
    size_t correct_count;
    int diverged = result->stop_reason == NETWORK_STOPPED_BY_DIVERGENCE;

    printf("\nFinal weights:\n");
    report_print_network_weights(network);
    if (kind == DEMO_KIND_ENCODER) {
        print_encoder_results(network, dataset);
    } else if (dataset_is_classification(dataset)) {
        print_class_results(network, dataset, test_dataset, options);
    } else {
        print_table_results(network, dataset);
    }
    correct_count = report_count_correct(network, dataset);
    if (diverged) {
        return;
    }
    if (kind == DEMO_KIND_GATE) {
        print_gate_note();
    } else if (kind == DEMO_KIND_XOR && correct_count == dataset->example_count) {
        print_xor_solved_note();
    } else if (kind == DEMO_KIND_XOR) {
        print_xor_stuck_note(correct_count, dataset->example_count);
    } else if (kind == DEMO_KIND_ENCODER) {
        print_encoder_note(correct_count, dataset->example_count);
    } else if (kind == DEMO_KIND_DIGITS) {
        print_digits_note();
    }
    if (test_dataset != NULL && !dataset_is_classification(dataset)) {
        printf("\nAnswers on test data the network has never seen (%s):\n", options->test_path);
        report_print_example_listing(network, test_dataset);
        correct_count = report_count_correct(network, test_dataset);
        print_accuracy("Test accuracy", correct_count, test_dataset->example_count);
    }
}

/* ------------------------------------------------------------------ */
/* The demo run                                                         */
/* ------------------------------------------------------------------ */

static Dataset *load_test_dataset(const Options *options, const Dataset *dataset)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *test_dataset;

    test_dataset = dataset_load(options->test_path, error_text, sizeof(error_text));
    if (test_dataset == NULL) {
        fprintf(stderr, "%s\n", error_text);
        return NULL;
    }
    if (test_dataset->input_count != dataset->input_count || test_dataset->output_count != dataset->output_count) {
        fprintf(stderr, "%s: expected %lu inputs and %lu outputs per example like the training data, found %lu and %lu\n",
                options->test_path, (unsigned long)dataset->input_count, (unsigned long)dataset->output_count,
                (unsigned long)test_dataset->input_count, (unsigned long)test_dataset->output_count);
        dataset_free(test_dataset);
        return NULL;
    }
    return test_dataset;
}

static int save_network_if_asked(const Options *options, const Network *network)
{
    char error_text[NETWORK_ERROR_TEXT_SIZE];
    int save_succeeded;

    if (options->save_path == NULL) {
        return 1;
    }
    save_succeeded = network_save(network, options->save_path, error_text, sizeof(error_text));
    if (save_succeeded) {
        printf("\nSaved the network to %s\n", options->save_path);
    } else {
        fprintf(stderr, "%s\n", error_text);
    }
    return save_succeeded;
}

/* What the epoch callback needs: the history to fill, and the network to
 * switch tracing off after the first epoch. */
typedef struct {
    MseHistory *history;
    Network *network;
} EpochContext;

static void record_epoch(size_t epoch_number, double mean_squared_error, void *user_data)
{
    EpochContext *context = (EpochContext *)user_data;

    report_history_add(context->history, mean_squared_error);
    if (epoch_number == 1) {
        network_set_trace(context->network, NULL, NULL);
    }
}

static void switch_trace_on_if_asked(const Options *options, Network *network)
{
    if (!options->trace_is_on) {
        return;
    }
    if (network_parameter_count(network) > TRACE_PARAMETER_LIMIT) {
        printf("(--trace is for small networks; this one has %lu weights and biases, so it is skipped)\n",
               (unsigned long)network_parameter_count(network));
        return;
    }
    network_set_trace(network, print_trace_line, NULL);
    printf("(--trace shows every example of the first epoch, then switches itself off)\n");
}

static int train_and_report(const Options *options, Dataset *dataset, Dataset *test_dataset)
{
    size_t layer_sizes[NETWORK_MAX_LAYERS];
    size_t layer_count = 0;
    Network *network;
    double *targets;
    MseHistory history;
    EpochContext epoch_context;
    Rng rng;
    NetworkTrainSettings settings;
    NetworkTrainResult result;
    int save_succeeded;

    if (!resolve_layers(options, dataset, layer_sizes, &layer_count)) {
        return 1;
    }
    network = network_create(layer_sizes, layer_count, options->activation, options->output_kind);
    if (network == NULL) {
        fprintf(stderr, "cannot create this network (softmax needs 2 or more outputs; at most %d weights)\n",
                NETWORK_MAX_WEIGHTS);
        return 1;
    }
    targets = make_targets(network, dataset);
    if (targets == NULL || !report_history_create(&history, options->max_epochs + 1)) {
        fprintf(stderr, "out of memory\n");
        free(targets);
        network_free(network);
        return 1;
    }
    network_seed_rng(&rng, options->seed);
    network_randomize(network, &rng, options->init_range);
    print_header(options, dataset, layer_sizes, layer_count);
    printf("\nStarting weights (random):\n");
    report_print_network_weights(network);

    fill_train_settings(options, &rng, &settings);
    epoch_context.history = &history;
    epoch_context.network = network;
    settings.epoch_function = record_epoch;
    settings.epoch_user_data = &epoch_context;
    network_mean_squared_error(network, dataset->inputs, targets, dataset->example_count, &history.values[0]);
    history.count = 1;
    printf("\nTraining (examples are shuffled every epoch; every example changes the weights):\n");
    switch_trace_on_if_asked(options, network);
    network_train(network, dataset->inputs, targets, dataset->example_count, &settings, &result);
    printf("\n");
    report_print_epoch_lines(&history);
    printf("\n");
    report_print_mse_chart(&history);
    print_stop_note(options, &result);
    print_results(options, network, dataset, test_dataset, &result);
    if (options->sweep_runs > 0 && !options->trace_is_on) {
        run_sweep(options, dataset, layer_sizes, layer_count);
    }
    save_succeeded = save_network_if_asked(options, network);
    report_history_free(&history);
    free(targets);
    network_free(network);
    if (save_succeeded) {
        return 0;
    }
    return 1;
}

static int run_data_demo(const Options *options)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset = dataset_load(options->train_path, error_text, sizeof(error_text));
    Dataset *test_dataset = NULL;
    int exit_status;

    if (dataset == NULL) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (options->test_path != NULL) {
        test_dataset = load_test_dataset(options, dataset);
        if (test_dataset == NULL) {
            dataset_free(dataset);
            return 1;
        }
    }
    exit_status = train_and_report(options, dataset, test_dataset);
    dataset_free(test_dataset);
    dataset_free(dataset);
    return exit_status;
}

int main(int argument_count, char **arguments)
{
    Options options;
    int parse_status = parse_arguments(argument_count, arguments, &options);

    if (parse_status != PARSE_OK) {
        return parse_status - PARSE_EXIT_OFFSET;
    }
    return run_data_demo(&options);
}
