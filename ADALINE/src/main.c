/* Command line demos for ADALINE. See README.md. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "adaline.h"
#include "dataset.h"
#include "file_util.h"
#include "filter_demo.h"
#include "rng.h"

#define DEFAULT_GATE_RATE 0.05
#define DEFAULT_LETTERS_RATE 0.02
#define MAX_EPOCHS_LIMIT 1000000
#define INITIAL_WEIGHT_RANGE 0.05
#define TRACE_PREFIX "  [trace] "

#define PLOT_COLUMNS 41
#define PLOT_ROWS 21
#define PLOT_MIN -0.5
#define PLOT_MAX 1.5
#define PLOT_REGION_ONE_CHARACTER '.'
#define PLOT_REGION_ZERO_CHARACTER ' '
#define PLOT_LINE_CHARACTER '*'
#define PLOT_WRONG_CHARACTER 'X'

/* The MSE chart: one column per epoch (or per group of epochs when there
 * are many), one row per slice of the MSE range. */
#define CHART_ROWS 12
#define CHART_COLUMNS 60
#define CHART_POINT_CHARACTER '*'
#define CHART_LOG_SCALE_RATIO 1000.0
#define CHART_LOG_FLOOR 0.000000000001
#define EPOCH_LINES_ALWAYS_SHOWN 10
#define EPOCH_LINE_STRIDE 50

/* The weights picture: a weight is drawn by its size relative to the
 * biggest weight. */
#define PICTURE_STRONG_RATIO 0.5
#define PICTURE_WEAK_RATIO 0.15
#define PICTURE_STRONG_POSITIVE '#'
#define PICTURE_WEAK_POSITIVE '+'
#define PICTURE_NEAR_ZERO '.'
#define PICTURE_WEAK_NEGATIVE '-'
#define PICTURE_STRONG_NEGATIVE '='
#define PIXEL_ON_THRESHOLD 0.5

typedef enum {
    DEMO_KIND_DATA,         /* trained on a data file */
    DEMO_KIND_FILTER        /* the adaptive filter, no data file */
} DemoKind;

typedef struct {
    const char *name;
    const char *title;
    const char *train_path;
    const char *test_path;       /* NULL when the demo has no test file */
    double default_rate;
    int is_impossible_demo;      /* 1: print the XOR note */
    DemoKind kind;
} Demo;

static const Demo DEMOS[] = {
    { "and", "AND", "data/and.txt", NULL, DEFAULT_GATE_RATE, 0, DEMO_KIND_DATA },
    { "or", "OR", "data/or.txt", NULL, DEFAULT_GATE_RATE, 0, DEMO_KIND_DATA },
    { "nand", "NAND", "data/nand.txt", NULL, DEFAULT_GATE_RATE, 0, DEMO_KIND_DATA },
    { "xor", "XOR", "data/xor.txt", NULL, DEFAULT_GATE_RATE, 1, DEMO_KIND_DATA },
    { "letters", "letters T and L", "data/letters_train.txt", "data/letters_test.txt",
      DEFAULT_LETTERS_RATE, 0, DEMO_KIND_DATA },
    { "filter", "adaptive noise cancellation", NULL, NULL, FILTER_DEMO_DEFAULT_RATE, 0, DEMO_KIND_FILTER }
};
#define DEMO_COUNT 6

typedef struct {
    const Demo *demo;            /* NULL when only --data is given */
    const char *train_path;
    const char *test_path;
    const char *save_path;
    double learning_rate;
    int rate_was_given;
    size_t max_epochs;
    double mse_tolerance;
    double min_improvement;
    unsigned long seed;
    int trace_is_on;
} Options;

/* ------------------------------------------------------------------ */
/* Command line                                                         */
/* ------------------------------------------------------------------ */

static void print_usage(const char *program_name)
{
    printf("Usage: %s DEMO [options]\n", program_name);
    printf("       %s --data FILE [options]\n", program_name);
    printf("Demos: and, or, nand, xor, letters, filter\n");
    printf("  --trace              show every weight update\n");
    printf("  --rate R             learning rate (default %g; letters %g; filter %g)\n",
           DEFAULT_GATE_RATE, DEFAULT_LETTERS_RATE, FILTER_DEMO_DEFAULT_RATE);
    printf("  --epochs N           most epochs to train (default %d)\n", ADALINE_DEFAULT_MAX_EPOCHS);
    printf("  --tolerance X        stop when the MSE is at or below X (default %g)\n",
           ADALINE_DEFAULT_MSE_TOLERANCE);
    printf("  --min-improvement X  stop when the MSE has not improved by X (default %g)\n                           for %d epochs\n",
           ADALINE_DEFAULT_MIN_IMPROVEMENT, ADALINE_DEFAULT_PATIENCE_EPOCHS);
    printf("  --seed N             random seed (default %lu)\n", RNG_DEFAULT_SEED);
    printf("  --save FILE          save the learned weights to FILE\n");
    printf("  --data FILE          train on this data file instead of the demo's\n");
    printf("  --test FILE          classify the images in FILE after training\n");
    printf("  -h, --help           show this text\n");
    printf("The filter demo uses only --rate, --seed, --save and --trace.\n");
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

static int parse_epochs(const char *text, size_t *epochs)
{
    double parsed_value;
    int is_number = file_util_parse_double(text, &parsed_value);
    unsigned long whole_value;

    if (!is_number || parsed_value < 1.0 || parsed_value > (double)MAX_EPOCHS_LIMIT) {
        return 0;
    }
    whole_value = (unsigned long)parsed_value;
    if ((double)whole_value != parsed_value) {
        return 0;
    }
    *epochs = (size_t)whole_value;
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

static int option_needs_value(const char *argument)
{
    return strcmp(argument, "--rate") == 0 || strcmp(argument, "--epochs") == 0
        || strcmp(argument, "--seed") == 0 || strcmp(argument, "--save") == 0
        || strcmp(argument, "--data") == 0 || strcmp(argument, "--test") == 0
        || strcmp(argument, "--tolerance") == 0 || strcmp(argument, "--min-improvement") == 0;
}

static void set_option_defaults(Options *options)
{
    options->demo = NULL;
    options->train_path = NULL;
    options->test_path = NULL;
    options->save_path = NULL;
    options->learning_rate = DEFAULT_GATE_RATE;
    options->rate_was_given = 0;
    options->max_epochs = ADALINE_DEFAULT_MAX_EPOCHS;
    options->mse_tolerance = ADALINE_DEFAULT_MSE_TOLERANCE;
    options->min_improvement = ADALINE_DEFAULT_MIN_IMPROVEMENT;
    options->seed = RNG_DEFAULT_SEED;
    options->trace_is_on = 0;
}

/* Returns 0 to continue, or an exit status plus 1 to stop. */
#define PARSE_OK 0
#define PARSE_EXIT_OFFSET 1

static int parse_value_option(const char *argument, const char *value, Options *options)
{
    if (strcmp(argument, "--rate") == 0) {
        if (!parse_positive_number(value, &options->learning_rate)) {
            fprintf(stderr, "--rate expects a number above 0, found \"%s\"\n", value);
            return 0;
        }
        options->rate_was_given = 1;
    } else if (strcmp(argument, "--epochs") == 0) {
        if (!parse_epochs(value, &options->max_epochs)) {
            fprintf(stderr, "--epochs expects a whole number from 1 to %d, found \"%s\"\n",
                    MAX_EPOCHS_LIMIT, value);
            return 0;
        }
    } else if (strcmp(argument, "--tolerance") == 0) {
        if (!parse_non_negative_number(value, &options->mse_tolerance)) {
            fprintf(stderr, "--tolerance expects a number of 0 or more, found \"%s\"\n", value);
            return 0;
        }
    } else if (strcmp(argument, "--min-improvement") == 0) {
        if (!parse_non_negative_number(value, &options->min_improvement)) {
            fprintf(stderr, "--min-improvement expects a number of 0 or more, found \"%s\"\n", value);
            return 0;
        }
    } else if (strcmp(argument, "--seed") == 0) {
        if (!parse_seed(value, &options->seed)) {
            fprintf(stderr, "--seed expects a whole number of 0 or more, found \"%s\"\n", value);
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

static int finish_options(const char *program_name, Options *options)
{
    if (options->demo == NULL && options->train_path == NULL) {
        fprintf(stderr, "expected a demo name or --data FILE\n");
        print_usage(program_name);
        return PARSE_EXIT_OFFSET + 2;
    }
    if (options->demo != NULL && options->demo->kind == DEMO_KIND_FILTER) {
        if (options->train_path != NULL || options->test_path != NULL) {
            fprintf(stderr, "the filter demo makes its own data; --data and --test do not apply\n");
            return PARSE_EXIT_OFFSET + 2;
        }
    }
    if (options->demo != NULL && !options->rate_was_given) {
        options->learning_rate = options->demo->default_rate;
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
/* Printing helpers                                                     */
/* ------------------------------------------------------------------ */

static void print_trace_line(const char *trace_line, void *user_data)
{
    (void)user_data;
    fputs(TRACE_PREFIX, stdout);
    fputs(trace_line, stdout);
    fputc('\n', stdout);
}

static void print_input_list(const double *inputs, size_t input_count)
{
    size_t input_index;

    putchar('[');
    for (input_index = 0; input_index < input_count; input_index++) {
        if (input_index > 0) {
            putchar(' ');
        }
        printf("%g", inputs[input_index]);
    }
    putchar(']');
}

static void print_weight_list(const Adaline *adaline)
{
    size_t weight_index;
    size_t input_count = adaline_input_count(adaline);

    for (weight_index = 0; weight_index < input_count; weight_index++) {
        printf("  w%lu = %g\n", (unsigned long)(weight_index + 1), adaline_weight(adaline, weight_index));
    }
    printf("  bias = %g\n", adaline_bias(adaline));
}

static double largest_absolute_weight(const Adaline *adaline)
{
    size_t weight_index;
    size_t input_count = adaline_input_count(adaline);
    double largest = 0.0;

    for (weight_index = 0; weight_index < input_count; weight_index++) {
        double weight = adaline_weight(adaline, weight_index);
        double absolute_weight = weight < 0.0 ? -weight : weight;

        if (absolute_weight > largest) {
            largest = absolute_weight;
        }
    }
    return largest;
}

static char weight_picture_character(double weight, double largest_weight)
{
    double ratio;

    if (largest_weight <= 0.0) {
        return PICTURE_NEAR_ZERO;
    }
    ratio = weight / largest_weight;
    if (ratio >= PICTURE_STRONG_RATIO) {
        return PICTURE_STRONG_POSITIVE;
    }
    if (ratio >= PICTURE_WEAK_RATIO) {
        return PICTURE_WEAK_POSITIVE;
    }
    if (ratio <= -PICTURE_STRONG_RATIO) {
        return PICTURE_STRONG_NEGATIVE;
    }
    if (ratio <= -PICTURE_WEAK_RATIO) {
        return PICTURE_WEAK_NEGATIVE;
    }
    return PICTURE_NEAR_ZERO;
}

/* Draws the weights as a picture: one character per pixel. */
static void print_weight_picture(const Adaline *adaline, const Dataset *dataset)
{
    double largest_weight = largest_absolute_weight(adaline);
    size_t row_index;

    printf("Weights as a picture (one character per photocell):\n");
    for (row_index = 0; row_index < dataset->image_height; row_index++) {
        size_t column_index;

        printf("  ");
        for (column_index = 0; column_index < dataset->image_width; column_index++) {
            size_t weight_index = row_index * dataset->image_width + column_index;
            double weight = adaline_weight(adaline, weight_index);

            putchar(weight_picture_character(weight, largest_weight));
        }
        putchar('\n');
    }
    printf("  %c strong positive   %c weak positive   %c near zero   %c weak negative   %c strong negative\n",
           PICTURE_STRONG_POSITIVE, PICTURE_WEAK_POSITIVE, PICTURE_NEAR_ZERO,
           PICTURE_WEAK_NEGATIVE, PICTURE_STRONG_NEGATIVE);
    printf("  Positive weights push net up (toward +1), negative ones down (toward -1). bias = %g\n",
           adaline_bias(adaline));
}

static void print_weights(const Adaline *adaline, const Dataset *dataset)
{
    if (dataset_is_image(dataset)) {
        print_weight_picture(adaline, dataset);
        return;
    }
    print_weight_list(adaline);
}

static void print_image_grid(const double *inputs, const Dataset *dataset)
{
    size_t row_index;

    for (row_index = 0; row_index < dataset->image_height; row_index++) {
        size_t column_index;

        printf("    ");
        for (column_index = 0; column_index < dataset->image_width; column_index++) {
            double pixel = inputs[row_index * dataset->image_width + column_index];

            if (pixel >= PIXEL_ON_THRESHOLD) {
                putchar(DATASET_INK_CHARACTER);
            } else {
                putchar(DATASET_BLANK_CHARACTER);
            }
        }
        putchar('\n');
    }
}

/* ------------------------------------------------------------------ */
/* MSE history and chart                                                */
/* ------------------------------------------------------------------ */

/* The MSE after each epoch; entry 0 is the MSE before training. */
typedef struct {
    double *values;
    size_t count;
    size_t capacity;
} MseHistory;

static void record_epoch(size_t epoch_number, double mean_squared_error, void *user_data)
{
    MseHistory *history = (MseHistory *)user_data;

    (void)epoch_number;
    if (history->count < history->capacity) {
        history->values[history->count] = mean_squared_error;
        history->count = history->count + 1;
    }
}

static int value_is_finite(double value)
{
    double difference_with_itself = value - value;

    return value == value && difference_with_itself == 0.0;
}

static double largest_finite_value(const double *values, size_t value_count)
{
    double largest = 0.0;
    size_t value_index;

    for (value_index = 0; value_index < value_count; value_index++) {
        if (value_is_finite(values[value_index]) && values[value_index] > largest) {
            largest = values[value_index];
        }
    }
    return largest;
}

static double smallest_finite_value(const double *values, size_t value_count)
{
    double smallest = -1.0;
    size_t value_index;

    for (value_index = 0; value_index < value_count; value_index++) {
        int is_first = smallest < 0.0;

        if (value_is_finite(values[value_index]) && (is_first || values[value_index] < smallest)) {
            smallest = values[value_index];
        }
    }
    if (smallest < 0.0) {
        return 0.0;
    }
    return smallest;
}

static double chart_position(double value, int use_log_scale)
{
    if (!use_log_scale) {
        return value;
    }
    if (value < CHART_LOG_FLOOR) {
        return log10(CHART_LOG_FLOOR);
    }
    return log10(value);
}

static int chart_row_for_value(double value, double low, double high, int use_log_scale)
{
    double span = high - low;
    double fraction;

    if (!value_is_finite(value)) {
        return 0;
    }
    if (span <= 0.0) {
        return CHART_ROWS - 1;
    }
    fraction = (chart_position(value, use_log_scale) - low) / span;
    if (fraction > 1.0) {
        fraction = 1.0;
    }
    if (fraction < 0.0) {
        fraction = 0.0;
    }
    return (CHART_ROWS - 1) - (int)(fraction * (double)(CHART_ROWS - 1) + 0.5);
}

static size_t chart_sample_index(size_t column_index, size_t column_count, size_t point_count)
{
    if (column_count <= 1) {
        return 0;
    }
    return column_index * (point_count - 1) / (column_count - 1);
}

static void print_chart_axis(size_t column_count, size_t last_epoch)
{
    size_t column_index;

    printf("            +");
    for (column_index = 0; column_index < column_count; column_index++) {
        putchar('-');
    }
    printf("\n             epoch 0%*s%lu\n", (int)(column_count > 8 ? column_count - 8 : 1), "",
           (unsigned long)last_epoch);
}

/* Draws the MSE against the epoch number. The curve should go down. */
static void print_mse_chart(const double *history, size_t point_count)
{
    char chart[CHART_ROWS][CHART_COLUMNS + 1];
    double largest = largest_finite_value(history, point_count);
    double smallest = smallest_finite_value(history, point_count);
    int use_log_scale = smallest > 0.0 && largest / smallest > CHART_LOG_SCALE_RATIO;
    double low = chart_position(smallest, use_log_scale);
    double high = chart_position(largest, use_log_scale);
    size_t column_count = point_count;
    size_t column_index;
    int row_index;

    if (column_count > CHART_COLUMNS) {
        column_count = CHART_COLUMNS;
    }
    if (!use_log_scale) {
        low = 0.0;
    }
    for (row_index = 0; row_index < CHART_ROWS; row_index++) {
        memset(chart[row_index], ' ', CHART_COLUMNS);
        chart[row_index][CHART_COLUMNS] = '\0';
        chart[row_index][column_count] = '\0';
    }
    for (column_index = 0; column_index < column_count; column_index++) {
        size_t sample_index = chart_sample_index(column_index, column_count, point_count);
        int value_row = chart_row_for_value(history[sample_index], low, high, use_log_scale);

        chart[value_row][column_index] = CHART_POINT_CHARACTER;
    }
    printf("Mean squared error per epoch (%s scale):\n", use_log_scale ? "log" : "linear");
    for (row_index = 0; row_index < CHART_ROWS; row_index++) {
        if (row_index == 0) {
            printf("  %9.4g |", largest);
        } else if (row_index == CHART_ROWS - 1) {
            printf("  %9.4g |", use_log_scale ? smallest : 0.0);
        } else {
            printf("            |");
        }
        printf("%s\n", chart[row_index]);
    }
    print_chart_axis(column_count, point_count - 1);
}

/* Prints the first epochs, then every EPOCH_LINE_STRIDE-th, then the last. */
static void print_epoch_lines(const double *history, size_t point_count)
{
    size_t point_index;

    printf("  epoch %4d: MSE %.6f (before any learning)\n", 0, history[0]);
    for (point_index = 1; point_index < point_count; point_index++) {
        int is_early = point_index <= EPOCH_LINES_ALWAYS_SHOWN;
        int is_on_stride = point_index % EPOCH_LINE_STRIDE == 0;
        int is_last = point_index == point_count - 1;

        if (is_early || is_on_stride || is_last) {
            printf("  epoch %4lu: MSE %.6f\n", (unsigned long)point_index, history[point_index]);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Results                                                              */
/* ------------------------------------------------------------------ */

static const char *answer_name(const Dataset *dataset, int label)
{
    const char *name = dataset_name_for_target(dataset, label);

    if (name == NULL) {
        return "?";
    }
    return name;
}

/* Prints each example, the answer and whether it is right. Returns how
 * many answers were right. */
static size_t print_classification(const Adaline *adaline, const Dataset *dataset, const Dataset *names_from)
{
    size_t example_index;
    size_t correct_count = 0;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = adaline_classify(adaline, inputs, dataset->input_count);
        int answer_label = adaline_label_from_answer(answer);
        int target_label = dataset->targets[example_index];
        int is_correct = answer_label == target_label;
        double net = 0.0;

        adaline_net(adaline, inputs, dataset->input_count, &net);
        if (is_correct) {
            correct_count = correct_count + 1;
        }
        if (dataset_is_image(dataset)) {
            printf("  image \"%s\":\n", dataset->names[example_index]);
            print_image_grid(inputs, dataset);
            printf("    net %+.3f, answer %+d (%s), expected %+d (%s): %s\n", net, answer,
                   answer_name(names_from, answer_label), target_label * 2 - 1,
                   answer_name(names_from, target_label), is_correct ? "right" : "WRONG");
        } else {
            printf("  ");
            print_input_list(inputs, dataset->input_count);
            printf("  expected %+d, net %+.3f, answer %+d: %s\n", target_label * 2 - 1, net, answer,
                   is_correct ? "right" : "WRONG");
        }
    }
    return correct_count;
}

static void print_accuracy(const char *what, size_t correct_count, size_t example_count)
{
    printf("%s: %lu of %lu correct\n", what, (unsigned long)correct_count, (unsigned long)example_count);
}

static int plot_row_for_value(double value)
{
    double row_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_ROWS - 1);
    double row_position = (PLOT_MAX - value) / row_step;

    return (int)(row_position + 0.5);
}

static int plot_column_for_value(double value)
{
    double column_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_COLUMNS - 1);
    double column_position = (value - PLOT_MIN) / column_step;

    return (int)(column_position + 0.5);
}

static int answer_at_plot_cell(const Adaline *adaline, int row_index, int column_index)
{
    double column_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_COLUMNS - 1);
    double row_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_ROWS - 1);
    double point[2];

    point[0] = PLOT_MIN + (double)column_index * column_step;
    point[1] = PLOT_MAX - (double)row_index * row_step;
    return adaline_classify(adaline, point, 2);
}

/* Shades the side where the answer is +1 and draws the decision line
 * where the answer changes. */
static void fill_plot_background(const Adaline *adaline, char plot[PLOT_ROWS][PLOT_COLUMNS + 1])
{
    int row_index;
    int column_index;

    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        for (column_index = 0; column_index < PLOT_COLUMNS; column_index++) {
            int answer_here = answer_at_plot_cell(adaline, row_index, column_index);
            int answer_right = answer_at_plot_cell(adaline, row_index, column_index + 1);
            int answer_below = answer_at_plot_cell(adaline, row_index + 1, column_index);
            char cell_character = PLOT_REGION_ZERO_CHARACTER;

            if (answer_here == 1) {
                cell_character = PLOT_REGION_ONE_CHARACTER;
            }
            if (answer_here != answer_right || answer_here != answer_below) {
                cell_character = PLOT_LINE_CHARACTER;
            }
            plot[row_index][column_index] = cell_character;
        }
        plot[row_index][PLOT_COLUMNS] = '\0';
    }
}

static void place_plot_examples(const Adaline *adaline, const Dataset *dataset, char plot[PLOT_ROWS][PLOT_COLUMNS + 1])
{
    size_t example_index;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int row_index = plot_row_for_value(inputs[1]);
        int column_index = plot_column_for_value(inputs[0]);
        int target_label = dataset->targets[example_index];
        int answer = adaline_classify(adaline, inputs, 2);
        int answer_label = adaline_label_from_answer(answer);
        char example_character = (char)('0' + target_label);

        if (row_index < 0 || row_index >= PLOT_ROWS || column_index < 0 || column_index >= PLOT_COLUMNS) {
            continue;
        }
        if (answer_label != target_label) {
            example_character = PLOT_WRONG_CHARACTER;
        }
        plot[row_index][column_index] = example_character;
    }
}

static void print_plot_row(const char *row_text, int row_index)
{
    int row_for_zero = plot_row_for_value(0.0);
    int row_for_one = plot_row_for_value(1.0);

    if (row_index == row_for_one) {
        printf("  x2=1 |");
    } else if (row_index == row_for_zero) {
        printf("  x2=0 |");
    } else {
        printf("       |");
    }
    printf("%s\n", row_text);
}

static void print_plot_axis(void)
{
    int column_for_zero = plot_column_for_value(0.0);
    int column_for_one = plot_column_for_value(1.0);
    int column_index;

    printf("       +");
    for (column_index = 0; column_index < PLOT_COLUMNS; column_index++) {
        putchar('-');
    }
    printf("\n        ");
    for (column_index = 0; column_index < PLOT_COLUMNS; column_index++) {
        if (column_index == column_for_zero) {
            putchar('0');
        } else if (column_index == column_for_one) {
            putchar('1');
        } else {
            putchar(' ');
        }
    }
    printf("  x1\n");
}

/* Draws the input space of a 2-input problem with the decision line. */
static void print_plot(const Adaline *adaline, const Dataset *dataset)
{
    char plot[PLOT_ROWS][PLOT_COLUMNS + 1];
    int row_index;

    fill_plot_background(adaline, plot);
    place_plot_examples(adaline, dataset, plot);
    printf("The input space and the line ADALINE learned (net = 0):\n");
    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        print_plot_row(plot[row_index], row_index);
    }
    print_plot_axis();
    printf("  0 and 1 mark examples whose label is 0 or 1 (answered right); %c marks a wrong answer.\n",
           PLOT_WRONG_CHARACTER);
    printf("  %c is the decision line; '%c' shades the side where the answer is +1.\n",
           PLOT_LINE_CHARACTER, PLOT_REGION_ONE_CHARACTER);
}

/* How far the closest example of one label is from the line net = 0.
 * Returns -1 when there is no such example. */
static double closest_distance_to_line(const Adaline *adaline, const Dataset *dataset, int label)
{
    double weight_length = sqrt(adaline_weight(adaline, 0) * adaline_weight(adaline, 0)
                                + adaline_weight(adaline, 1) * adaline_weight(adaline, 1));
    double closest = -1.0;
    size_t example_index;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        double net = 0.0;
        double distance;

        if (dataset->targets[example_index] != label) {
            continue;
        }
        adaline_net(adaline, inputs, 2, &net);
        distance = (net < 0.0 ? -net : net) / weight_length;
        if (closest < 0.0 || distance < closest) {
            closest = distance;
        }
    }
    return closest;
}

static void print_margin_note(const Adaline *adaline, const Dataset *dataset)
{
    double weight_length = sqrt(adaline_weight(adaline, 0) * adaline_weight(adaline, 0)
                                + adaline_weight(adaline, 1) * adaline_weight(adaline, 1));
    double closest_zero = closest_distance_to_line(adaline, dataset, 0);
    double closest_one = closest_distance_to_line(adaline, dataset, 1);

    if (weight_length <= 0.0 || closest_zero < 0.0 || closest_one < 0.0) {
        return;
    }
    printf("\nWhere did the line land? The closest label-0 example is %.3f from the line and the closest\n",
           closest_zero);
    printf("label-1 example is %.3f from it. ADALINE minimizes the squared error, so the line settles in\n",
           closest_one);
    printf("the middle of the gap (the least-squares line). A perceptron stops at the FIRST line that\n");
    printf("separates the examples, which can sit right next to one of them.\n");
}

static void print_xor_note(void)
{
    printf("\nThis is expected, and it is the point of this demo. XOR is not linearly separable: no\n");
    printf("single straight line puts (0,1) and (1,0) on one side and (0,0) and (1,1) on the other.\n");
    printf("ADALINE fails differently from the perceptron. The perceptron changes its weights only when\n");
    printf("it is wrong, and on XOR it is always wrong about something, so it never stops. ADALINE\n");
    printf("minimizes the squared error, and that error has a lowest point even when no line is right:\n");
    printf("the MSE settled there (it is 1, as bad as guessing) and the weights stayed near zero,\n");
    printf("because the best a straight line can do is say nothing useful. Minsky and Papert showed this\n");
    printf("limit in 1969. The way out is more layers of units; to train them, the delta rule has to\n");
    printf("be passed backward through the layers. That is backpropagation, the subject of the later\n");
    printf("layers of this project.\n");
}

static void print_divergence_note(const Options *options, size_t epochs_run)
{
    printf("\nTraining DIVERGED after %lu epochs: the learning rate %g is too high.\n",
           (unsigned long)epochs_run, options->learning_rate);
    printf("ADALINE corrects itself in proportion to how wrong it was. With a small rate each step moves\n");
    printf("toward the lowest error. With a rate this big each step overshoots the lowest point by more\n");
    printf("than it gained, so the next error is bigger, the next correction bigger still, and the error\n");
    printf("(or the weights) grows without end. Training was stopped and the weights were put back to\n");
    printf("the best epoch seen. Try a smaller rate, for example --rate 0.05.\n");
}

static void print_stop_note(const Options *options, const AdalineTrainResult *result)
{
    switch (result->stop_reason) {
    case ADALINE_STOPPED_BY_TOLERANCE:
        printf("\nStopped after %lu epochs: the MSE fell to %.6f, at or below the tolerance %g.\n",
               (unsigned long)result->epochs_run, result->final_mse, options->mse_tolerance);
        break;
    case ADALINE_STOPPED_BY_NO_IMPROVEMENT:
        printf("\nStopped after %lu epochs: the MSE (%.6f) did not improve by %g for %d epochs. It has\n",
               (unsigned long)result->epochs_run, result->final_mse, options->min_improvement,
               ADALINE_DEFAULT_PATIENCE_EPOCHS);
        printf("settled at the lowest point it can reach: the bottom of the error bowl.\n");
        break;
    case ADALINE_STOPPED_BY_EPOCH_LIMIT:
        printf("\nStopped at the limit of %lu epochs; the MSE (%.6f) was still improving.\n",
               (unsigned long)options->max_epochs, result->final_mse);
        printf("Try more --epochs or a larger --rate.\n");
        break;
    case ADALINE_STOPPED_BY_DIVERGENCE:
        print_divergence_note(options, result->epochs_run);
        break;
    }
}

/* ------------------------------------------------------------------ */
/* The demo run                                                         */
/* ------------------------------------------------------------------ */

static Dataset *load_test_dataset(const Options *options, size_t input_count)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *test_dataset;

    if (options->test_path == NULL) {
        return NULL;
    }
    test_dataset = dataset_load(options->test_path, error_text, sizeof(error_text));
    if (test_dataset == NULL) {
        fprintf(stderr, "%s\n", error_text);
        return NULL;
    }
    if (test_dataset->input_count != input_count) {
        fprintf(stderr, "%s: expected %lu inputs per example like the training data, found %lu\n",
                options->test_path, (unsigned long)input_count, (unsigned long)test_dataset->input_count);
        dataset_free(test_dataset);
        return NULL;
    }
    return test_dataset;
}

static void print_header(const Options *options, const Dataset *dataset)
{
    const char *title = options->train_path;

    if (options->demo != NULL) {
        title = options->demo->title;
    }
    printf("ADALINE demo: %s\n", title);
    printf("  data: %s (%lu examples, %lu inputs; labels 0 and 1 become targets -1 and +1)\n",
           options->train_path, (unsigned long)dataset->example_count, (unsigned long)dataset->input_count);
    printf("  learning rate %g, at most %lu epochs, seed %lu\n", options->learning_rate,
           (unsigned long)options->max_epochs, options->seed);
    printf("  stops when MSE <= %g, or when it has not improved by %g for %d epochs, or on divergence\n",
           options->mse_tolerance, options->min_improvement, ADALINE_DEFAULT_PATIENCE_EPOCHS);
}

static int save_weights_if_asked(const Options *options, const Adaline *adaline)
{
    char error_text[ADALINE_ERROR_TEXT_SIZE];
    int save_succeeded;

    if (options->save_path == NULL) {
        return 1;
    }
    save_succeeded = adaline_save_weights(adaline, options->save_path, error_text, sizeof(error_text));
    if (save_succeeded) {
        printf("\nSaved weights to %s\n", options->save_path);
    } else {
        fprintf(stderr, "%s\n", error_text);
    }
    return save_succeeded;
}

static void fill_train_settings(const Options *options, Rng *rng, MseHistory *history, AdalineTrainSettings *settings)
{
    adaline_default_train_settings(settings);
    settings->learning_rate = options->learning_rate;
    settings->max_epochs = options->max_epochs;
    settings->mse_tolerance = options->mse_tolerance;
    settings->min_improvement = options->min_improvement;
    settings->shuffle_rng = rng;
    settings->epoch_function = record_epoch;
    settings->epoch_user_data = history;
}

static void print_results(const Options *options, const Adaline *adaline, const Dataset *dataset, const Dataset *test_dataset, const AdalineTrainResult *result)
{
    size_t correct_count;

    printf("\nFinal weights:\n");
    print_weights(adaline, dataset);
    printf("\nAnswers on the training data (the answer is the sign of net):\n");
    correct_count = print_classification(adaline, dataset, dataset);
    print_accuracy("Training accuracy", correct_count, dataset->example_count);
    if (dataset->input_count == 2 && !dataset_is_image(dataset)) {
        printf("\n");
        print_plot(adaline, dataset);
        if (correct_count == dataset->example_count && result->stop_reason != ADALINE_STOPPED_BY_DIVERGENCE) {
            print_margin_note(adaline, dataset);
        }
    }
    if (options->demo != NULL && options->demo->is_impossible_demo
        && result->stop_reason != ADALINE_STOPPED_BY_DIVERGENCE) {
        print_xor_note();
    }
    if (test_dataset != NULL) {
        printf("\nAnswers on test data ADALINE has never seen (%s):\n", options->test_path);
        correct_count = print_classification(adaline, test_dataset, dataset);
        print_accuracy("Test accuracy", correct_count, test_dataset->example_count);
    }
}

static int train_and_report(const Options *options, Dataset *dataset, Dataset *test_dataset)
{
    Adaline *adaline = adaline_create(dataset->input_count);
    double *targets = (double *)malloc(dataset->example_count * sizeof(double));
    MseHistory history;
    Rng rng;
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    int save_succeeded;

    history.capacity = options->max_epochs + 1;
    history.count = 0;
    history.values = (double *)malloc(history.capacity * sizeof(double));
    if (adaline == NULL || targets == NULL || history.values == NULL) {
        fprintf(stderr, "cannot create an ADALINE with %lu inputs\n", (unsigned long)dataset->input_count);
        adaline_free(adaline);
        free(targets);
        free(history.values);
        return 1;
    }
    adaline_labels_to_targets(dataset->targets, targets, dataset->example_count);
    rng_seed(&rng, options->seed);
    adaline_randomize(adaline, &rng, INITIAL_WEIGHT_RANGE);
    if (options->trace_is_on) {
        adaline_set_trace(adaline, print_trace_line, NULL);
    }
    print_header(options, dataset);
    printf("\nStarting weights (random):\n");
    print_weights(adaline, dataset);

    fill_train_settings(options, &rng, &history, &settings);
    adaline_mean_squared_error(adaline, dataset->inputs, targets, dataset->example_count,
                               dataset->input_count, &history.values[0]);
    history.count = 1;
    printf("\nTraining (examples are shuffled every epoch; every example changes the weights):\n");
    adaline_train(adaline, dataset->inputs, targets, dataset->example_count,
                  dataset->input_count, &settings, &result);
    printf("\n");
    print_epoch_lines(history.values, history.count);
    printf("\n");
    print_mse_chart(history.values, history.count);
    print_stop_note(options, &result);
    print_results(options, adaline, dataset, test_dataset, &result);
    save_succeeded = save_weights_if_asked(options, adaline);
    adaline_free(adaline);
    free(targets);
    free(history.values);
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
        test_dataset = load_test_dataset(options, dataset->input_count);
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

static int run_filter_demo(const Options *options)
{
    FilterDemoSettings settings;
    FilterDemo *demo;
    int save_succeeded;

    settings.learning_rate = options->learning_rate;
    settings.seed = options->seed;
    settings.trace_function = NULL;
    settings.trace_user_data = NULL;
    if (options->trace_is_on) {
        settings.trace_function = print_trace_line;
        printf("(--trace shows the first %d samples being learned)\n\n", FILTER_DEMO_TRACE_SAMPLE_COUNT);
    }
    demo = filter_demo_run(&settings);
    if (demo == NULL) {
        fprintf(stderr, "cannot run the filter demo\n");
        return 1;
    }
    filter_demo_print_report(demo);
    save_succeeded = save_weights_if_asked(options, demo->adaline);
    filter_demo_free(demo);
    if (save_succeeded) {
        return 0;
    }
    return 1;
}

int main(int argument_count, char **arguments)
{
    Options options;
    int parse_status = parse_arguments(argument_count, arguments, &options);

    if (parse_status != PARSE_OK) {
        return parse_status - PARSE_EXIT_OFFSET;
    }
    if (options.demo != NULL && options.demo->kind == DEMO_KIND_FILTER) {
        return run_filter_demo(&options);
    }
    return run_data_demo(&options);
}
