/* Command line demos for the perceptron. See README.md. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "file_util.h"
#include "perceptron.h"
#include "rng.h"

#define DEFAULT_LEARNING_RATE 0.1
#define DEFAULT_MAX_EPOCHS 100
#define MAX_EPOCHS_LIMIT 1000000
#define INITIAL_WEIGHT_RANGE 0.05
#define TRACE_PREFIX "  [trace] "

#define PLOT_COLUMNS 41
#define PLOT_ROWS 21
#define PLOT_MIN -0.5
#define PLOT_MAX 1.5
#define PLOT_LABEL_WIDTH 6
#define PLOT_REGION_ONE_CHARACTER '.'
#define PLOT_REGION_ZERO_CHARACTER ' '
#define PLOT_LINE_CHARACTER '*'
#define PLOT_WRONG_CHARACTER 'X'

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

typedef struct {
    const char *name;
    const char *title;
    const char *train_path;
    const char *test_path;       /* NULL when the demo has no test file */
    int is_impossible_demo;      /* 1: print the Minsky and Papert note on failure */
} Demo;

static const Demo DEMOS[] = {
    { "and", "AND", "data/and.txt", NULL, 0 },
    { "or", "OR", "data/or.txt", NULL, 0 },
    { "nand", "NAND", "data/nand.txt", NULL, 0 },
    { "xor", "XOR", "data/xor.txt", NULL, 1 },
    { "letters", "letters T and L", "data/letters_train.txt", "data/letters_test.txt", 0 }
};
#define DEMO_COUNT 5

typedef struct {
    const Demo *demo;            /* NULL when only --data is given */
    const char *train_path;
    const char *test_path;
    const char *save_path;
    double learning_rate;
    size_t max_epochs;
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
    printf("Demos: and, or, nand, xor, letters\n");
    printf("  --trace          show every weight update\n");
    printf("  --rate R         learning rate (default %g)\n", DEFAULT_LEARNING_RATE);
    printf("  --epochs N       most epochs to train (default %d)\n", DEFAULT_MAX_EPOCHS);
    printf("  --seed N         random seed (default %lu)\n", RNG_DEFAULT_SEED);
    printf("  --save FILE      save the learned weights to FILE\n");
    printf("  --data FILE      train on this data file instead of the demo's\n");
    printf("  --test FILE      classify the images in FILE after training\n");
    printf("  -h, --help       show this text\n");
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

static int parse_rate(const char *text, double *rate)
{
    double parsed_value;
    int is_number = file_util_parse_double(text, &parsed_value);

    if (!is_number || parsed_value <= 0.0) {
        return 0;
    }
    *rate = parsed_value;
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

/* Returns 0 to continue, or an exit status plus 1 to stop. */
#define PARSE_OK 0
#define PARSE_EXIT_OFFSET 1

static int parse_arguments(int argument_count, char **arguments, Options *options)
{
    int argument_index;

    options->demo = NULL;
    options->train_path = NULL;
    options->test_path = NULL;
    options->save_path = NULL;
    options->learning_rate = DEFAULT_LEARNING_RATE;
    options->max_epochs = DEFAULT_MAX_EPOCHS;
    options->seed = RNG_DEFAULT_SEED;
    options->trace_is_on = 0;
    for (argument_index = 1; argument_index < argument_count; argument_index++) {
        const char *argument = arguments[argument_index];
        const char *value = NULL;
        int needs_value = strcmp(argument, "--rate") == 0 || strcmp(argument, "--epochs") == 0
            || strcmp(argument, "--seed") == 0 || strcmp(argument, "--save") == 0
            || strcmp(argument, "--data") == 0 || strcmp(argument, "--test") == 0;

        if (strcmp(argument, "-h") == 0 || strcmp(argument, "--help") == 0) {
            print_usage(arguments[0]);
            return PARSE_EXIT_OFFSET + 0;
        }
        if (needs_value) {
            if (argument_index + 1 >= argument_count) {
                fprintf(stderr, "%s needs a value\n", argument);
                return PARSE_EXIT_OFFSET + 2;
            }
            argument_index = argument_index + 1;
            value = arguments[argument_index];
        }
        if (strcmp(argument, "--trace") == 0) {
            options->trace_is_on = 1;
        } else if (strcmp(argument, "--rate") == 0) {
            if (!parse_rate(value, &options->learning_rate)) {
                fprintf(stderr, "--rate expects a number above 0, found \"%s\"\n", value);
                return PARSE_EXIT_OFFSET + 2;
            }
        } else if (strcmp(argument, "--epochs") == 0) {
            if (!parse_epochs(value, &options->max_epochs)) {
                fprintf(stderr, "--epochs expects a whole number from 1 to %d, found \"%s\"\n",
                        MAX_EPOCHS_LIMIT, value);
                return PARSE_EXIT_OFFSET + 2;
            }
        } else if (strcmp(argument, "--seed") == 0) {
            if (!parse_seed(value, &options->seed)) {
                fprintf(stderr, "--seed expects a whole number of 0 or more, found \"%s\"\n", value);
                return PARSE_EXIT_OFFSET + 2;
            }
        } else if (strcmp(argument, "--save") == 0) {
            options->save_path = value;
        } else if (strcmp(argument, "--data") == 0) {
            options->train_path = value;
        } else if (strcmp(argument, "--test") == 0) {
            options->test_path = value;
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
    if (options->demo == NULL && options->train_path == NULL) {
        fprintf(stderr, "expected a demo name or --data FILE\n");
        print_usage(arguments[0]);
        return PARSE_EXIT_OFFSET + 2;
    }
    if (options->train_path == NULL) {
        options->train_path = options->demo->train_path;
        if (options->test_path == NULL) {
            options->test_path = options->demo->test_path;
        }
    }
    return PARSE_OK;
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

static void print_epoch_line(size_t epoch_number, size_t error_count, void *user_data)
{
    (void)user_data;
    printf("  epoch %3lu: %lu mistake%s\n", (unsigned long)epoch_number,
           (unsigned long)error_count, error_count == 1 ? "" : "s");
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

static void print_weight_list(const Perceptron *perceptron)
{
    size_t weight_index;
    size_t input_count = perceptron_input_count(perceptron);

    for (weight_index = 0; weight_index < input_count; weight_index++) {
        printf("  w%lu = %g\n", (unsigned long)(weight_index + 1), perceptron_weight(perceptron, weight_index));
    }
    printf("  bias = %g\n", perceptron_bias(perceptron));
}

static double largest_absolute_weight(const Perceptron *perceptron)
{
    size_t weight_index;
    size_t input_count = perceptron_input_count(perceptron);
    double largest = 0.0;

    for (weight_index = 0; weight_index < input_count; weight_index++) {
        double weight = perceptron_weight(perceptron, weight_index);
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
static void print_weight_picture(const Perceptron *perceptron, const Dataset *dataset)
{
    double largest_weight = largest_absolute_weight(perceptron);
    size_t row_index;

    printf("Weights as a picture (one character per photocell):\n");
    for (row_index = 0; row_index < dataset->image_height; row_index++) {
        size_t column_index;

        printf("  ");
        for (column_index = 0; column_index < dataset->image_width; column_index++) {
            size_t weight_index = row_index * dataset->image_width + column_index;
            double weight = perceptron_weight(perceptron, weight_index);

            putchar(weight_picture_character(weight, largest_weight));
        }
        putchar('\n');
    }
    printf("  %c strong positive   %c weak positive   %c near zero   %c weak negative   %c strong negative\n",
           PICTURE_STRONG_POSITIVE, PICTURE_WEAK_POSITIVE, PICTURE_NEAR_ZERO,
           PICTURE_WEAK_NEGATIVE, PICTURE_STRONG_NEGATIVE);
    printf("  Positive weights push toward the answer 1, negative ones toward 0. bias = %g\n",
           perceptron_bias(perceptron));
}

static void print_weights(const Perceptron *perceptron, const Dataset *dataset)
{
    if (dataset_is_image(dataset)) {
        print_weight_picture(perceptron, dataset);
        return;
    }
    print_weight_list(perceptron);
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
/* Results                                                              */
/* ------------------------------------------------------------------ */

static const char *answer_name(const Dataset *dataset, int answer)
{
    const char *name = dataset_name_for_target(dataset, answer);

    if (name == NULL) {
        return "?";
    }
    return name;
}

/* Prints each example, the answer and whether it is right. Returns how
 * many answers were right. */
static size_t print_classification(const Perceptron *perceptron, const Dataset *dataset, const Dataset *names_from)
{
    size_t example_index;
    size_t correct_count = 0;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = perceptron_predict(perceptron, inputs, dataset->input_count);
        int target = dataset->targets[example_index];
        int is_correct = answer == target;

        if (is_correct) {
            correct_count = correct_count + 1;
        }
        if (dataset_is_image(dataset)) {
            printf("  image \"%s\":\n", dataset->names[example_index]);
            print_image_grid(inputs, dataset);
            printf("    answer %d (%s), expected %d (%s): %s\n", answer, answer_name(names_from, answer),
                   target, answer_name(names_from, target), is_correct ? "right" : "WRONG");
        } else {
            printf("  ");
            print_input_list(inputs, dataset->input_count);
            printf("  expected %d, answer %d: %s\n", target, answer, is_correct ? "right" : "WRONG");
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

static int answer_at_plot_cell(const Perceptron *perceptron, int row_index, int column_index)
{
    double column_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_COLUMNS - 1);
    double row_step = (PLOT_MAX - PLOT_MIN) / (double)(PLOT_ROWS - 1);
    double point[2];

    point[0] = PLOT_MIN + (double)column_index * column_step;
    point[1] = PLOT_MAX - (double)row_index * row_step;
    return perceptron_predict(perceptron, point, 2);
}

/* Shades the side where the perceptron answers 1 and draws the decision
 * line where the answer changes. */
static void fill_plot_background(const Perceptron *perceptron, char plot[PLOT_ROWS][PLOT_COLUMNS + 1])
{
    int row_index;
    int column_index;

    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        for (column_index = 0; column_index < PLOT_COLUMNS; column_index++) {
            int answer_here = answer_at_plot_cell(perceptron, row_index, column_index);
            int answer_right = answer_at_plot_cell(perceptron, row_index, column_index + 1);
            int answer_below = answer_at_plot_cell(perceptron, row_index + 1, column_index);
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

static void place_plot_examples(const Perceptron *perceptron, const Dataset *dataset, char plot[PLOT_ROWS][PLOT_COLUMNS + 1])
{
    size_t example_index;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int row_index = plot_row_for_value(inputs[1]);
        int column_index = plot_column_for_value(inputs[0]);
        int target = dataset->targets[example_index];
        int answer = perceptron_predict(perceptron, inputs, 2);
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

/* Draws the input space of a 2-input problem with the decision line. */
static void print_plot(const Perceptron *perceptron, const Dataset *dataset)
{
    char plot[PLOT_ROWS][PLOT_COLUMNS + 1];
    int row_index;

    fill_plot_background(perceptron, plot);
    place_plot_examples(perceptron, dataset, plot);
    printf("The input space and the line the perceptron learned:\n");
    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        print_plot_row(plot[row_index], row_index);
    }
    print_plot_axis();
    printf("  0 and 1 mark examples whose target is 0 or 1 (answered right); %c marks a wrong answer.\n",
           PLOT_WRONG_CHARACTER);
    printf("  %c is the decision line; '%c' shades the side where the answer is 1.\n",
           PLOT_LINE_CHARACTER, PLOT_REGION_ONE_CHARACTER);
}

static void print_failure_note(const Demo *demo, size_t max_epochs)
{
    printf("\nThe perceptron did NOT converge: it hit the limit of %lu epochs and was still making mistakes.\n",
           (unsigned long)max_epochs);
    if (demo != NULL && demo->is_impossible_demo) {
        printf("This is expected, and it is the point of this demo. XOR is not linearly separable:\n");
        printf("no single straight line puts (0,1) and (1,0) on one side and (0,0) and (1,1) on the other.\n");
        printf("A single perceptron can only draw one line, so it never settles. Minsky and Papert proved\n");
        printf("this kind of limit in their book \"Perceptrons\" (1969), and interest in neural networks\n");
        printf("cooled for years. The way out is more layers of units, which need a new learning rule\n");
        printf("(backpropagation), the subject of the later layers of this project.\n");
        return;
    }
    printf("The data may not be linearly separable, or it needs more epochs or another learning rate.\n");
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
    printf("Perceptron demo: %s\n", title);
    printf("  data: %s (%lu examples, %lu inputs)\n", options->train_path,
           (unsigned long)dataset->example_count, (unsigned long)dataset->input_count);
    printf("  learning rate %g, at most %lu epochs, seed %lu\n", options->learning_rate,
           (unsigned long)options->max_epochs, options->seed);
}

static int train_and_report(const Options *options, Dataset *dataset, Dataset *test_dataset)
{
    Perceptron *perceptron = perceptron_create(dataset->input_count);
    Rng rng;
    PerceptronTrainSettings settings;
    PerceptronTrainResult result;
    char error_text[PERCEPTRON_ERROR_TEXT_SIZE];
    size_t correct_count;
    int save_succeeded = 1;

    if (perceptron == NULL) {
        fprintf(stderr, "cannot create a perceptron with %lu inputs\n", (unsigned long)dataset->input_count);
        return 1;
    }
    rng_seed(&rng, options->seed);
    perceptron_randomize(perceptron, &rng, INITIAL_WEIGHT_RANGE);
    if (options->trace_is_on) {
        perceptron_set_trace(perceptron, print_trace_line, NULL);
    }
    print_header(options, dataset);
    printf("\nStarting weights (random):\n");
    print_weights(perceptron, dataset);

    settings.learning_rate = options->learning_rate;
    settings.max_epochs = options->max_epochs;
    settings.shuffle_rng = &rng;
    settings.epoch_function = print_epoch_line;
    settings.epoch_user_data = NULL;
    printf("\nTraining (the examples are shuffled every epoch; one line per epoch):\n");
    perceptron_train(perceptron, dataset->inputs, dataset->targets, dataset->example_count,
                     dataset->input_count, &settings, &result);
    if (result.converged) {
        printf("\nConverged after %lu epochs: the last epoch had no mistakes.\n",
               (unsigned long)result.epochs_run);
    } else {
        print_failure_note(options->demo, options->max_epochs);
    }

    printf("\nFinal weights:\n");
    print_weights(perceptron, dataset);
    printf("\nAnswers on the training data:\n");
    correct_count = print_classification(perceptron, dataset, dataset);
    print_accuracy("Training accuracy", correct_count, dataset->example_count);
    if (dataset->input_count == 2 && !dataset_is_image(dataset)) {
        printf("\n");
        print_plot(perceptron, dataset);
    }
    if (test_dataset != NULL) {
        printf("\nAnswers on test data the perceptron has never seen (%s):\n", options->test_path);
        correct_count = print_classification(perceptron, test_dataset, dataset);
        print_accuracy("Test accuracy", correct_count, test_dataset->example_count);
    }
    if (options->save_path != NULL) {
        save_succeeded = perceptron_save_weights(perceptron, options->save_path, error_text, sizeof(error_text));
        if (save_succeeded) {
            printf("\nSaved weights to %s\n", options->save_path);
        } else {
            fprintf(stderr, "%s\n", error_text);
        }
    }
    perceptron_free(perceptron);
    if (save_succeeded) {
        return 0;
    }
    return 1;
}

int main(int argument_count, char **arguments)
{
    Options options;
    int parse_status = parse_arguments(argument_count, arguments, &options);
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset;
    Dataset *test_dataset;
    int exit_status;

    if (parse_status != PARSE_OK) {
        return parse_status - PARSE_EXIT_OFFSET;
    }
    dataset = dataset_load(options.train_path, error_text, sizeof(error_text));
    if (dataset == NULL) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (options.test_path != NULL) {
        test_dataset = load_test_dataset(&options, dataset->input_count);
        if (test_dataset == NULL) {
            dataset_free(dataset);
            return 1;
        }
    } else {
        test_dataset = NULL;
    }
    exit_status = train_and_report(&options, dataset, test_dataset);
    dataset_free(test_dataset);
    dataset_free(dataset);
    return exit_status;
}
