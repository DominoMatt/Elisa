#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "report.h"

#define UNIT_NAME_SIZE 64

/* The MSE chart: one column per epoch (or per group of epochs when there
 * are many), one row per slice of the MSE range. */
#define CHART_ROWS 12
#define CHART_COLUMNS 60
#define CHART_POINT_CHARACTER '*'
#define CHART_LOG_SCALE_RATIO 1000.0
#define CHART_LOG_FLOOR 0.000000000001
#define EPOCH_LINES_ALWAYS_SHOWN 10
#define EPOCH_LINE_STRIDE 50

/* The input-space plot of a 2-input problem. */
#define PLOT_COLUMNS 41
#define PLOT_ROWS 21
#define PLOT_MIN -0.5
#define PLOT_MAX 1.5
#define PLOT_REGION_ONE_CHARACTER '.'
#define PLOT_REGION_ZERO_CHARACTER ' '
#define PLOT_OUTPUT_LINE_CHARACTER '*'
#define PLOT_WRONG_CHARACTER 'X'
#define PLOT_MAX_LINES 8
#define PLOT_FIRST_LINE_LETTER 'a'

/* A weight is drawn by its size relative to the biggest weight. */
#define PICTURE_STRONG_RATIO 0.5
#define PICTURE_WEAK_RATIO 0.15
#define PICTURE_STRONG_POSITIVE '#'
#define PICTURE_WEAK_POSITIVE '+'
#define PICTURE_NEAR_ZERO '.'
#define PICTURE_WEAK_NEGATIVE '-'
#define PICTURE_STRONG_NEGATIVE '='
#define PICTURES_PER_ROW 4
#define PICTURES_MAX 8
#define PICTURE_GAP "   "

#define PIXEL_ON_THRESHOLD 0.5
#define MAX_WEIGHTS_LISTED 100
#define CONFUSION_MAX_CLASSES 20
#define MAX_HIDDEN_UNITS_EXPLAINED 8

/* ------------------------------------------------------------------ */
/* Small helpers                                                        */
/* ------------------------------------------------------------------ */

static int value_is_finite(double value)
{
    double difference_with_itself = value - value;

    return value == value && difference_with_itself == 0.0;
}

static double absolute_value(double value)
{
    if (value < 0.0) {
        return -value;
    }
    return value;
}

void report_describe_unit(const Network *network, size_t layer, size_t unit, char *name)
{
    size_t last_layer = network_layer_count(network) - 1;

    if (layer == 0) {
        sprintf(name, "input %lu", (unsigned long)(unit + 1));
    } else if (layer == last_layer) {
        sprintf(name, "output unit %lu", (unsigned long)(unit + 1));
    } else {
        sprintf(name, "hidden %lu unit %lu", (unsigned long)layer, (unsigned long)(unit + 1));
    }
}

/* ------------------------------------------------------------------ */
/* MSE history and chart                                                */
/* ------------------------------------------------------------------ */

int report_history_create(MseHistory *history, size_t capacity)
{
    history->count = 0;
    history->capacity = capacity;
    history->values = (double *)malloc(capacity * sizeof(double));
    return history->values != NULL;
}

void report_history_free(MseHistory *history)
{
    free(history->values);
    history->values = NULL;
    history->count = 0;
    history->capacity = 0;
}

void report_history_add(MseHistory *history, double mean_squared_error)
{
    if (history->count < history->capacity) {
        history->values[history->count] = mean_squared_error;
        history->count = history->count + 1;
    }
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
    int gap_width = 1;

    if (column_count > 8) {
        gap_width = (int)(column_count - 8);
    }
    printf("            +");
    for (column_index = 0; column_index < column_count; column_index++) {
        putchar('-');
    }
    printf("\n             epoch 0%*s%lu\n", gap_width, "", (unsigned long)last_epoch);
}

void report_print_mse_chart(const MseHistory *history)
{
    char chart[CHART_ROWS][CHART_COLUMNS + 1];
    const double *values = history->values;
    size_t point_count = history->count;
    double largest = largest_finite_value(values, point_count);
    double smallest = smallest_finite_value(values, point_count);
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
        int value_row = chart_row_for_value(values[sample_index], low, high, use_log_scale);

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

void report_print_epoch_lines(const MseHistory *history)
{
    size_t point_index;
    size_t point_count = history->count;

    printf("  epoch %4d: MSE %.6f (before any learning)\n", 0, history->values[0]);
    for (point_index = 1; point_index < point_count; point_index++) {
        int is_early = point_index <= EPOCH_LINES_ALWAYS_SHOWN;
        int is_on_stride = point_index % EPOCH_LINE_STRIDE == 0;
        int is_last = point_index == point_count - 1;

        if (is_early || is_on_stride || is_last) {
            printf("  epoch %4lu: MSE %.6f\n", (unsigned long)point_index, history->values[point_index]);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Weights                                                              */
/* ------------------------------------------------------------------ */

void report_print_network_weights(const Network *network)
{
    size_t layer;
    size_t unit;
    size_t input;
    char name[UNIT_NAME_SIZE];

    if (network_weight_count(network) > MAX_WEIGHTS_LISTED) {
        printf("  (%lu weights: too many to list)\n", (unsigned long)network_weight_count(network));
        return;
    }
    for (layer = 1; layer < network_layer_count(network); layer++) {
        for (unit = 0; unit < network_layer_size(network, layer); unit++) {
            report_describe_unit(network, layer, unit, name);
            printf("  %-16s bias %+8.4f   weights", name, network_bias(network, layer, unit));
            for (input = 0; input < network_layer_size(network, layer - 1); input++) {
                printf(" %+8.4f", network_weight(network, layer, unit, input));
            }
            putchar('\n');
        }
    }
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

static double largest_absolute_weight_of_unit(const Network *network, size_t layer, size_t unit)
{
    size_t input;
    double largest = 0.0;

    for (input = 0; input < network_layer_size(network, layer - 1); input++) {
        double magnitude = absolute_value(network_weight(network, layer, unit, input));

        if (magnitude > largest) {
            largest = magnitude;
        }
    }
    return largest;
}

/* Which class the unit pushes up the most and down the most in the
 * output layer. */
static void strongest_pushes(const Network *network, size_t hidden_unit, size_t *up_class, size_t *down_class)
{
    size_t last_layer = network_layer_count(network) - 1;
    size_t output_unit;

    *up_class = 0;
    *down_class = 0;
    for (output_unit = 1; output_unit < network_layer_size(network, last_layer); output_unit++) {
        double weight = network_weight(network, last_layer, output_unit, hidden_unit);

        if (weight > network_weight(network, last_layer, *up_class, hidden_unit)) {
            *up_class = output_unit;
        }
        if (weight < network_weight(network, last_layer, *down_class, hidden_unit)) {
            *down_class = output_unit;
        }
    }
}

static void print_picture_row_text(const Network *network, const Dataset *dataset, size_t first_unit,
                                   size_t unit_count, size_t row_index)
{
    size_t unit_offset;
    size_t column_index;

    for (unit_offset = 0; unit_offset < unit_count; unit_offset++) {
        size_t unit = first_unit + unit_offset;
        double largest_weight = largest_absolute_weight_of_unit(network, 1, unit);

        for (column_index = 0; column_index < dataset->image_width; column_index++) {
            size_t input = row_index * dataset->image_width + column_index;

            putchar(weight_picture_character(network_weight(network, 1, unit, input), largest_weight));
        }
        printf(PICTURE_GAP);
    }
    putchar('\n');
}

static void print_picture_group(const Network *network, const Dataset *dataset, size_t first_unit, size_t unit_count)
{
    size_t unit_offset;
    size_t row_index;
    size_t picture_width = dataset->image_width;
    int has_output_layer_to_read = network_layer_count(network) == 3;

    for (unit_offset = 0; unit_offset < unit_count; unit_offset++) {
        char title[UNIT_NAME_SIZE];

        sprintf(title, "hidden %lu", (unsigned long)(first_unit + unit_offset + 1));
        printf("%-*s%s", (int)picture_width, title, PICTURE_GAP);
    }
    putchar('\n');
    for (row_index = 0; row_index < dataset->image_height; row_index++) {
        print_picture_row_text(network, dataset, first_unit, unit_count, row_index);
    }
    for (unit_offset = 0; unit_offset < unit_count; unit_offset++) {
        char note[UNIT_NAME_SIZE];

        sprintf(note, "bias %+.2f", network_bias(network, 1, first_unit + unit_offset));
        printf("%-*s%s", (int)picture_width, note, PICTURE_GAP);
    }
    putchar('\n');
    if (!has_output_layer_to_read) {
        return;
    }
    for (unit_offset = 0; unit_offset < unit_count; unit_offset++) {
        size_t up_class;
        size_t down_class;
        char note[UNIT_NAME_SIZE];

        strongest_pushes(network, first_unit + unit_offset, &up_class, &down_class);
        sprintf(note, "up %lu down %lu", (unsigned long)up_class, (unsigned long)down_class);
        printf("%-*s%s", (int)picture_width, note, PICTURE_GAP);
    }
    putchar('\n');
}

void report_print_hidden_pictures(const Network *network, const Dataset *dataset)
{
    size_t unit_total = network_layer_size(network, 1);
    size_t first_unit;

    if (!dataset_is_image(dataset) || network_layer_count(network) < 3) {
        return;
    }
    if (unit_total > PICTURES_MAX) {
        unit_total = PICTURES_MAX;
    }
    printf("What the hidden units look at: each one's weights drawn as a picture (one character per pixel):\n");
    for (first_unit = 0; first_unit < unit_total; first_unit = first_unit + PICTURES_PER_ROW) {
        size_t group_size = unit_total - first_unit;

        if (group_size > PICTURES_PER_ROW) {
            group_size = PICTURES_PER_ROW;
        }
        putchar('\n');
        print_picture_group(network, dataset, first_unit, group_size);
    }
    printf("\n  %c strong positive   %c weak positive   %c near zero   %c weak negative   %c strong negative\n",
           PICTURE_STRONG_POSITIVE, PICTURE_WEAK_POSITIVE, PICTURE_NEAR_ZERO,
           PICTURE_WEAK_NEGATIVE, PICTURE_STRONG_NEGATIVE);
    printf("  Each picture is scaled to its own biggest weight. Where there is ink under a '%c' the unit\n",
           PICTURE_STRONG_POSITIVE);
    printf("  turns on; ink under a '%c' turns it off. 'up D down E' names the digit whose output the\n",
           PICTURE_STRONG_NEGATIVE);
    printf("  unit pushes up the most and the one it pushes down the most.\n");
}

/* ------------------------------------------------------------------ */
/* Classification results                                               */
/* ------------------------------------------------------------------ */

size_t report_count_correct(Network *network, const Dataset *dataset)
{
    size_t example_index;
    size_t correct_count = 0;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = network_classify(network, inputs, dataset->input_count);

        if (answer == dataset->targets[example_index]) {
            correct_count = correct_count + 1;
        }
    }
    return correct_count;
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

static void print_output_list(const double *outputs, size_t output_count)
{
    size_t output_index;

    putchar('[');
    for (output_index = 0; output_index < output_count; output_index++) {
        if (output_index > 0) {
            putchar(' ');
        }
        printf("%.3f", outputs[output_index]);
    }
    putchar(']');
}

void report_print_example_listing(Network *network, const Dataset *dataset)
{
    size_t example_index;
    size_t output_count = network_output_count(network);
    double outputs[DATASET_MAX_OUTPUTS];

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = network_classify(network, inputs, dataset->input_count);
        int target = dataset->targets[example_index];
        const char *verdict = "right";

        if (answer != target) {
            verdict = "WRONG";
        }
        network_forward(network, inputs, dataset->input_count, outputs, output_count);
        if (dataset_is_image(dataset)) {
            printf("  image \"%s\": ", dataset->names[example_index]);
        } else {
            printf("  ");
            print_input_list(inputs, dataset->input_count);
            printf("  ");
        }
        printf("expected %d, output ", target);
        print_output_list(outputs, output_count);
        printf(", answer %d: %s\n", answer, verdict);
    }
}

/* ------------------------------------------------------------------ */
/* Input-space plot                                                     */
/* ------------------------------------------------------------------ */

static double plot_x_at_column(int column_index)
{
    double column_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_COLUMNS - 1);

    return PLOT_MIN + (double)column_index * column_step;
}

static double plot_y_at_row(int row_index)
{
    double row_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_ROWS - 1);

    return PLOT_MAX - (double)row_index * row_step;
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

/* Runs the network on the point of a plot cell. */
static void run_network_at_cell(Network *network, int row_index, int column_index)
{
    double point[2];
    double outputs[DATASET_MAX_OUTPUTS];

    point[0] = plot_x_at_column(column_index);
    point[1] = plot_y_at_row(row_index);
    network_forward(network, point, 2, outputs, network_output_count(network));
}

static int answer_is_one_at_cell(Network *network, int row_index, int column_index)
{
    size_t last_layer = network_layer_count(network) - 1;
    double output;

    run_network_at_cell(network, row_index, column_index);
    output = network_unit_output(network, last_layer, 0);
    return output >= network_output_threshold(network);
}

static int unit_is_on_at_cell(Network *network, size_t unit, int row_index, int column_index)
{
    run_network_at_cell(network, row_index, column_index);
    return network_unit_net(network, 1, unit) >= 0.0;
}

static char line_character_for_unit(const Network *network, size_t unit)
{
    int first_layer_is_output = network_layer_count(network) == 2;

    if (first_layer_is_output) {
        return PLOT_OUTPUT_LINE_CHARACTER;
    }
    return (char)(PLOT_FIRST_LINE_LETTER + (int)unit);
}

static void fill_plot_background(Network *network, char plot[PLOT_ROWS][PLOT_COLUMNS + 1])
{
    int row_index;
    int column_index;

    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        for (column_index = 0; column_index < PLOT_COLUMNS; column_index++) {
            char cell_character = PLOT_REGION_ZERO_CHARACTER;

            if (answer_is_one_at_cell(network, row_index, column_index)) {
                cell_character = PLOT_REGION_ONE_CHARACTER;
            }
            plot[row_index][column_index] = cell_character;
        }
        plot[row_index][PLOT_COLUMNS] = '\0';
    }
}

/* Marks the cells where a first-layer unit's net input changes sign. */
static void draw_unit_line(Network *network, size_t unit, char plot[PLOT_ROWS][PLOT_COLUMNS + 1])
{
    int row_index;
    int column_index;
    char line_character = line_character_for_unit(network, unit);

    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        for (column_index = 0; column_index < PLOT_COLUMNS; column_index++) {
            int is_on_here = unit_is_on_at_cell(network, unit, row_index, column_index);
            int is_on_right = unit_is_on_at_cell(network, unit, row_index, column_index + 1);
            int is_on_below = unit_is_on_at_cell(network, unit, row_index + 1, column_index);

            if (is_on_here != is_on_right || is_on_here != is_on_below) {
                plot[row_index][column_index] = line_character;
            }
        }
    }
}

static void place_plot_examples(Network *network, const Dataset *dataset, char plot[PLOT_ROWS][PLOT_COLUMNS + 1])
{
    size_t example_index;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int row_index = plot_row_for_value(inputs[1]);
        int column_index = plot_column_for_value(inputs[0]);
        int target = dataset->targets[example_index];
        int answer = network_classify(network, inputs, 2);
        char example_character = (char)('0' + target);

        if (row_index < 0 || row_index >= PLOT_ROWS || column_index < 0 || column_index >= PLOT_COLUMNS) {
            continue;
        }
        if (answer != target) {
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

static void print_plot_legend(const Network *network, size_t line_count)
{
    size_t unit;

    if (network_layer_count(network) == 2) {
        printf("  %c is the line where the unit's net input is 0.\n", PLOT_OUTPUT_LINE_CHARACTER);
    } else {
        for (unit = 0; unit < line_count; unit++) {
            printf("  %c is the line of hidden unit %lu (its net input is 0 there).\n",
                   line_character_for_unit(network, unit), (unsigned long)(unit + 1));
        }
    }
    printf("  '%c' shades where the network's answer is 1; it is the part of the plane the output unit accepts.\n",
           PLOT_REGION_ONE_CHARACTER);
    printf("  0 and 1 mark examples whose label is 0 or 1 (answered right); %c marks a wrong answer.\n",
           PLOT_WRONG_CHARACTER);
}

void report_print_input_space_plot(Network *network, const Dataset *dataset)
{
    char plot[PLOT_ROWS][PLOT_COLUMNS + 1];
    int row_index;
    size_t line_count = network_layer_size(network, 1);
    size_t unit;

    if (line_count > PLOT_MAX_LINES) {
        line_count = PLOT_MAX_LINES;
    }
    fill_plot_background(network, plot);
    for (unit = 0; unit < line_count; unit++) {
        draw_unit_line(network, unit, plot);
    }
    place_plot_examples(network, dataset, plot);
    printf("The input space, the lines of the first layer and the region the network answers 1:\n");
    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        print_plot_row(plot[row_index], row_index);
    }
    print_plot_axis();
    print_plot_legend(network, line_count);
}

/* ------------------------------------------------------------------ */
/* What each hidden unit learned                                        */
/* ------------------------------------------------------------------ */

/* The 16 two-input logic functions. The index has one bit per input
 * pair: bit 3 is the answer at (0,0), bit 2 at (0,1), bit 1 at (1,0),
 * bit 0 at (1,1). '@' stands for the first input, '#' for the second. */
static const char *const FUNCTION_NAMES[16] = {
    "never on (always 0)",
    "@ AND #",
    "@ AND NOT #",
    "@",
    "NOT @ AND #",
    "#",
    "@ XOR #",
    "@ OR #",
    "@ NOR #",
    "@ XNOR #",
    "NOT #",
    "@ OR NOT #",
    "NOT @",
    "NOT @ OR #",
    "@ NAND #",
    "always on (always 1)"
};

#define FUNCTION_INPUT_PAIR_COUNT 4
#define FUNCTION_NAME_SIZE 128
#define FIRST_INPUT_MARK '@'
#define SECOND_INPUT_MARK '#'

static int function_index_from_answers(const int *answers)
{
    int function_index = 0;
    int pair_index;

    for (pair_index = 0; pair_index < FUNCTION_INPUT_PAIR_COUNT; pair_index++) {
        function_index = function_index * 2;
        if (answers[pair_index]) {
            function_index = function_index + 1;
        }
    }
    return function_index;
}

/* The name of a function with its inputs called first_name and
 * second_name. */
static void write_function_name(int function_index, const char *first_name, const char *second_name,
                                char *text)
{
    const char *template_text = FUNCTION_NAMES[function_index];
    size_t write_index = 0;
    size_t read_index;

    for (read_index = 0; template_text[read_index] != '\0'; read_index++) {
        char character = template_text[read_index];

        if (character == FIRST_INPUT_MARK) {
            strcpy(text + write_index, first_name);
            write_index = write_index + strlen(first_name);
        } else if (character == SECOND_INPUT_MARK) {
            strcpy(text + write_index, second_name);
            write_index = write_index + strlen(second_name);
        } else {
            text[write_index] = character;
            write_index = write_index + 1;
        }
    }
    text[write_index] = '\0';
}

/* A name with spaces gets brackets when it is used inside a bigger
 * expression. */
static void wrap_in_brackets_if_needed(const char *name, char *wrapped)
{
    if (strchr(name, ' ') != NULL) {
        sprintf(wrapped, "(%s)", name);
    } else {
        strcpy(wrapped, name);
    }
}

/* The four corners in the order of function_index_from_answers. */
static const double CORNER_X1[FUNCTION_INPUT_PAIR_COUNT] = { 0.0, 0.0, 1.0, 1.0 };
static const double CORNER_X2[FUNCTION_INPUT_PAIR_COUNT] = { 0.0, 1.0, 0.0, 1.0 };

/* Runs the network on the four corners; fills the unit's output and
 * whether it is on (net input at or above 0). */
static void read_unit_at_corners(Network *network, size_t layer, size_t unit, double *unit_outputs, int *unit_is_on)
{
    int corner_index;
    double outputs[DATASET_MAX_OUTPUTS];

    for (corner_index = 0; corner_index < FUNCTION_INPUT_PAIR_COUNT; corner_index++) {
        double point[2];

        point[0] = CORNER_X1[corner_index];
        point[1] = CORNER_X2[corner_index];
        network_forward(network, point, 2, outputs, network_output_count(network));
        unit_outputs[corner_index] = network_unit_output(network, layer, unit);
        unit_is_on[corner_index] = network_unit_net(network, layer, unit) >= 0.0;
    }
}

/* What the output unit answers when the two hidden units are fully off
 * or fully on. */
static void read_output_on_hidden_corners(const Network *network, int *output_is_on)
{
    size_t last_layer = network_layer_count(network) - 1;
    double off_value = 0.0;
    double on_value = 1.0;
    int corner_index;

    if (network_activation(network) == NETWORK_ACTIVATION_TANH) {
        off_value = -1.0;
    }
    for (corner_index = 0; corner_index < FUNCTION_INPUT_PAIR_COUNT; corner_index++) {
        double first_hidden = off_value;
        double second_hidden = off_value;
        double net = network_bias(network, last_layer, 0);

        if (CORNER_X1[corner_index] > 0.5) {
            first_hidden = on_value;
        }
        if (CORNER_X2[corner_index] > 0.5) {
            second_hidden = on_value;
        }
        net = net + network_weight(network, last_layer, 0, 0) * first_hidden;
        net = net + network_weight(network, last_layer, 0, 1) * second_hidden;
        output_is_on[corner_index] = net >= 0.0;
    }
}

static void print_hidden_unit_line(Network *network, size_t unit, int *function_index)
{
    double unit_outputs[FUNCTION_INPUT_PAIR_COUNT];
    int unit_is_on[FUNCTION_INPUT_PAIR_COUNT];
    char function_name[FUNCTION_NAME_SIZE];

    read_unit_at_corners(network, 1, unit, unit_outputs, unit_is_on);
    *function_index = function_index_from_answers(unit_is_on);
    write_function_name(*function_index, "x1", "x2", function_name);
    printf("  hidden unit %lu (line %c): net = %+.2f*x1 %+.2f*x2 %+.2f\n", (unsigned long)(unit + 1),
           line_character_for_unit(network, unit), network_weight(network, 1, unit, 0),
           network_weight(network, 1, unit, 1), network_bias(network, 1, unit));
    printf("      outputs at (0,0) (0,1) (1,0) (1,1): %.2f %.2f %.2f %.2f\n", unit_outputs[0], unit_outputs[1],
           unit_outputs[2], unit_outputs[3]);
    printf("      acts like: %s\n", function_name);
}

static void print_output_unit_lines(const Network *network, int first_function, int second_function)
{
    size_t last_layer = network_layer_count(network) - 1;
    int output_is_on[FUNCTION_INPUT_PAIR_COUNT];
    int output_function;
    char output_name[FUNCTION_NAME_SIZE];
    char first_text[FUNCTION_NAME_SIZE];
    char second_text[FUNCTION_NAME_SIZE];
    char first_wrapped[FUNCTION_NAME_SIZE + 2];
    char second_wrapped[FUNCTION_NAME_SIZE + 2];
    char whole_name[FUNCTION_NAME_SIZE * 3];

    read_output_on_hidden_corners(network, output_is_on);
    output_function = function_index_from_answers(output_is_on);
    write_function_name(output_function, "a", "b", output_name);
    printf("  output unit: net = %+.2f*a %+.2f*b %+.2f   (a, b = the two hidden units' outputs)\n",
           network_weight(network, last_layer, 0, 0), network_weight(network, last_layer, 0, 1),
           network_bias(network, last_layer, 0));
    printf("      acts like: %s\n", output_name);
    write_function_name(first_function, "x1", "x2", first_text);
    write_function_name(second_function, "x1", "x2", second_text);
    wrap_in_brackets_if_needed(first_text, first_wrapped);
    wrap_in_brackets_if_needed(second_text, second_wrapped);
    write_function_name(output_function, first_wrapped, second_wrapped, whole_name);
    printf("  Put together, the network computes:  %s\n", whole_name);
}

void report_print_hidden_unit_explanation(Network *network)
{
    size_t unit_total = network_layer_size(network, 1);
    size_t unit;
    int function_indexes[MAX_HIDDEN_UNITS_EXPLAINED];

    if (network_input_count(network) != 2 || network_layer_count(network) < 3) {
        return;
    }
    if (unit_total > MAX_HIDDEN_UNITS_EXPLAINED) {
        unit_total = MAX_HIDDEN_UNITS_EXPLAINED;
    }
    printf("What each hidden unit learned (a unit is \"on\" when its net input is 0 or more):\n");
    for (unit = 0; unit < unit_total; unit++) {
        print_hidden_unit_line(network, unit, &function_indexes[unit]);
    }
    if (network_layer_count(network) == 3 && network_layer_size(network, 1) == 2
        && network_output_count(network) == 1) {
        print_output_unit_lines(network, function_indexes[0], function_indexes[1]);
    }
}

/* ------------------------------------------------------------------ */
/* Hidden codes (encoder)                                               */
/* ------------------------------------------------------------------ */

static int unit_output_is_high(const Network *network, size_t layer, size_t unit)
{
    double output = network_unit_output(network, layer, unit);

    return output >= network_output_threshold(network);
}

static void write_code_text(const Network *network, char *code_text)
{
    size_t hidden_count = network_layer_size(network, 1);
    size_t unit;

    for (unit = 0; unit < hidden_count; unit++) {
        code_text[unit] = '0';
        if (unit_output_is_high(network, 1, unit)) {
            code_text[unit] = '1';
        }
    }
    code_text[hidden_count] = '\0';
}

void report_print_hidden_codes(Network *network, const Dataset *dataset)
{
    size_t example_index;
    size_t other_index;
    size_t unit;
    size_t hidden_count = network_layer_size(network, 1);
    size_t example_total = dataset->example_count;
    char (*codes)[NETWORK_MAX_UNITS_PER_LAYER + 1];
    int all_codes_differ = 1;
    double outputs[DATASET_MAX_OUTPUTS];

    if (network_layer_count(network) != 3 || example_total == 0) {
        return;
    }
    codes = (char (*)[NETWORK_MAX_UNITS_PER_LAYER + 1])malloc(example_total * (NETWORK_MAX_UNITS_PER_LAYER + 1));
    if (codes == NULL) {
        return;
    }
    printf("  input pattern    hidden unit outputs      code   answer\n");
    for (example_index = 0; example_index < example_total; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = network_classify(network, inputs, dataset->input_count);
        const char *verdict = "right";

        network_forward(network, inputs, dataset->input_count, outputs, network_output_count(network));
        write_code_text(network, codes[example_index]);
        if (answer != dataset->targets[example_index]) {
            verdict = "WRONG";
        }
        printf("  input %2lu on    ", (unsigned long)(example_index + 1));
        for (unit = 0; unit < hidden_count; unit++) {
            printf(" %5.2f", network_unit_output(network, 1, unit));
        }
        printf("   %s   output %2d on, %s\n", codes[example_index], answer + 1, verdict);
    }
    for (example_index = 0; example_index < example_total; example_index++) {
        for (other_index = example_index + 1; other_index < example_total; other_index++) {
            if (strcmp(codes[example_index], codes[other_index]) == 0) {
                all_codes_differ = 0;
            }
        }
    }
    if (all_codes_differ) {
        printf("  All %lu codes are different, so the output layer can tell the patterns apart.\n",
               (unsigned long)example_total);
    } else {
        printf("  Two or more patterns share a code, so the output cannot tell them apart.\n");
    }
    free(codes);
}

/* ------------------------------------------------------------------ */
/* Digits: confusion table and wrong images                             */
/* ------------------------------------------------------------------ */

void report_print_confusion_table(Network *network, const Dataset *dataset)
{
    size_t class_count = network_output_count(network);
    size_t example_index;
    size_t true_class;
    size_t answer_class;
    unsigned long counts[CONFUSION_MAX_CLASSES][CONFUSION_MAX_CLASSES];

    if (class_count > CONFUSION_MAX_CLASSES) {
        return;
    }
    memset(counts, 0, sizeof(counts));
    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = network_classify(network, inputs, dataset->input_count);
        int target = dataset->targets[example_index];

        if (answer >= 0 && target >= 0) {
            counts[target][answer] = counts[target][answer] + 1;
        }
    }
    printf("      answer:");
    for (answer_class = 0; answer_class < class_count; answer_class++) {
        printf(" %3lu", (unsigned long)answer_class);
    }
    printf("\n  true class\n");
    for (true_class = 0; true_class < class_count; true_class++) {
        printf("        %3lu :", (unsigned long)true_class);
        for (answer_class = 0; answer_class < class_count; answer_class++) {
            unsigned long count = counts[true_class][answer_class];

            if (count == 0) {
                printf("   .");
            } else {
                printf(" %3lu", count);
            }
        }
        putchar('\n');
    }
}

static void print_image_grid(const double *inputs, const Dataset *dataset)
{
    size_t row_index;
    size_t column_index;

    for (row_index = 0; row_index < dataset->image_height; row_index++) {
        printf("      ");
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

void report_print_wrong_images(Network *network, const Dataset *dataset)
{
    size_t example_index;
    size_t wrong_count = 0;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = network_classify(network, inputs, dataset->input_count);
        int target = dataset->targets[example_index];

        if (answer == target) {
            continue;
        }
        wrong_count = wrong_count + 1;
        printf("  a drawing of %d, answered %d:\n", target, answer);
        print_image_grid(inputs, dataset);
    }
    if (wrong_count == 0) {
        printf("  (none: every image was answered right)\n");
    }
}
