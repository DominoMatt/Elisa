/* Self-contained tests for the backpropagation engine. No framework:
 * each check prints PASS or FAIL, and the exit status is non-zero if any
 * failed. Run from the project root so the data/ paths resolve. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "file_util.h"
#include "network.h"
#include "rng.h"

#define SAVED_NETWORK_PATH "build/test_network.txt"
#define MAX_TRACE_LINES 400
#define TRACE_LINE_SIZE 512
#define MAX_RECORDED_EPOCHS 6000

/* Gradient check: central differences with this step. The error of the
 * method is about step squared (1e-10), so a relative difference below
 * GRADIENT_TOLERANCE means the backprop gradient is right. */
#define FINITE_DIFFERENCE_STEP 1e-5
#define GRADIENT_TOLERANCE 1e-6
#define GRADIENT_CHECK_WEIGHT_RANGE 1.0

#define XOR_RATE 0.5
#define XOR_SWEEP_RUNS 100
/* The sweep solved 81 of 100 seeds when this was written; asking for 70
 * leaves room for a different but reasonable platform or tuning. */
#define XOR_SWEEP_MINIMUM_SOLVED 70
#define XOR_STUCK_SEED 1990UL
#define ENCODER_RATE 0.5
/* The digits demo reaches 29 of 30 test drawings at the default seed and
 * 25 to 30 over twenty other seeds. 24 of 30 (80 percent) is far above chance (10
 * percent) and leaves room for a platform or tuning change. */
#define DIGITS_RATE 0.1
#define DIGITS_INIT_RANGE 0.1
#define DIGITS_TOLERANCE 0.0005
#define DIGITS_MINIMUM_TEST_CORRECT 24
#define HIDDEN_UNIT_COUNT_ENCODER 3
#define HIDDEN_UNIT_COUNT_DIGITS 8
#define HIDDEN_UNIT_COUNT_XOR 2
#define HUGE_RATE 1e300
#define ABSURD_RATE 1e6
#define CLOSE_ENOUGH 1e-12

static int passed_check_count = 0;
static int failed_check_count = 0;

/* ------------------------------------------------------------------ */
/* Reporting helpers                                                    */
/* ------------------------------------------------------------------ */

static void report_check(const char *test_name, int check_passed, const char *expected, const char *actual)
{
    if (check_passed) {
        passed_check_count = passed_check_count + 1;
        printf("PASS  %s\n", test_name);
        return;
    }
    failed_check_count = failed_check_count + 1;
    printf("FAIL  %s\n", test_name);
    if (expected != NULL && actual != NULL) {
        printf("        expected: %s\n", expected);
        printf("        actual:   %s\n", actual);
    }
}

static void check_text(const char *test_name, const char *expected, const char *actual)
{
    int texts_match = strcmp(expected, actual) == 0;
    report_check(test_name, texts_match, expected, actual);
}

static void check_true(const char *test_name, int condition)
{
    report_check(test_name, condition, NULL, NULL);
}

static void check_number(const char *test_name, double expected, double actual)
{
    char expected_text[64];
    char actual_text[64];

    sprintf(expected_text, "%.17g", expected);
    sprintf(actual_text, "%.17g", actual);
    report_check(test_name, expected == actual, expected_text, actual_text);
}

static double absolute_value(double value)
{
    if (value < 0.0) {
        return -value;
    }
    return value;
}

static void check_close(const char *test_name, double expected, double actual, double tolerance)
{
    char expected_text[64];
    char actual_text[64];
    int is_close = absolute_value(expected - actual) <= tolerance;

    sprintf(expected_text, "%.17g (within %g)", expected, tolerance);
    sprintf(actual_text, "%.17g", actual);
    report_check(test_name, is_close, expected_text, actual_text);
}

static void check_whole(const char *test_name, unsigned long expected, unsigned long actual)
{
    char expected_text[64];
    char actual_text[64];

    sprintf(expected_text, "%lu", expected);
    sprintf(actual_text, "%lu", actual);
    report_check(test_name, expected == actual, expected_text, actual_text);
}

static int number_is_finite(double value)
{
    double difference_with_itself = value - value;

    return value == value && difference_with_itself == 0.0;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                              */
/* ------------------------------------------------------------------ */

static Dataset *load_dataset_or_report(const char *path)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset = dataset_load(path, error_text, sizeof(error_text));

    if (dataset == NULL) {
        printf("FAIL  could not load %s: %s\n", path, error_text);
        failed_check_count = failed_check_count + 1;
    }
    return dataset;
}

static Network *create_network(const size_t *layer_sizes, size_t layer_count,
                               NetworkActivation activation, NetworkOutputKind output_kind)
{
    Network *network = network_create(layer_sizes, layer_count, activation, output_kind);

    if (network == NULL) {
        printf("FAIL  could not create a network\n");
        failed_check_count = failed_check_count + 1;
        exit(1);
    }
    return network;
}

static void fill_settings(NetworkTrainSettings *settings, double learning_rate, Rng *shuffle_rng)
{
    network_default_train_settings(settings);
    settings->learning_rate = learning_rate;
    settings->shuffle_rng = shuffle_rng;
}

/* The same network a demo builds for a seed. */
static Network *seeded_network(const size_t *layer_sizes, size_t layer_count, NetworkActivation activation,
                               NetworkOutputKind output_kind, double init_range, unsigned long seed, Rng *rng)
{
    Network *network = create_network(layer_sizes, layer_count, activation, output_kind);

    network_seed_rng(rng, seed);
    network_randomize(network, rng, init_range);
    return network;
}

/* How many examples are answered right. */
static size_t count_correct(Network *network, const Dataset *dataset)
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

static int network_is_finite(const Network *network)
{
    size_t layer;
    size_t unit;
    size_t input;

    for (layer = 1; layer < network_layer_count(network); layer++) {
        for (unit = 0; unit < network_layer_size(network, layer); unit++) {
            if (!number_is_finite(network_bias(network, layer, unit))) {
                return 0;
            }
            for (input = 0; input < network_layer_size(network, layer - 1); input++) {
                if (!number_is_finite(network_weight(network, layer, unit, input))) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

/* The 2-2-1 network used by the hand-computed tests. */
static Network *known_network(NetworkActivation activation)
{
    size_t layer_sizes[3];
    Network *network;

    layer_sizes[0] = 2;
    layer_sizes[1] = 2;
    layer_sizes[2] = 1;
    network = create_network(layer_sizes, 3, activation, NETWORK_OUTPUT_SQUARED_ERROR);
    network_set_weight(network, 1, 0, 0, 1.0);
    network_set_weight(network, 1, 0, 1, -1.0);
    network_set_bias(network, 1, 0, 0.5);
    network_set_weight(network, 1, 1, 0, 0.5);
    network_set_weight(network, 1, 1, 1, 0.5);
    network_set_bias(network, 1, 1, -0.25);
    network_set_weight(network, 2, 0, 0, 1.0);
    network_set_weight(network, 2, 0, 1, -2.0);
    network_set_bias(network, 2, 0, 0.1);
    return network;
}

/* ------------------------------------------------------------------ */
/* RNG                                                                  */
/* ------------------------------------------------------------------ */

static void test_rng_known_values(void)
{
    Rng rng;

    rng_seed(&rng, 1);
    check_whole("rng seed 1, value 1", 270369UL, rng_next(&rng));
    check_whole("rng seed 1, value 2", 67634689UL, rng_next(&rng));
    check_whole("rng seed 1, value 3", 2647435461UL, rng_next(&rng));
    check_whole("rng seed 1, value 4", 307599695UL, rng_next(&rng));

    rng_seed(&rng, 1958);
    check_whole("rng seed 1958, value 1", 510409820UL, rng_next(&rng));
    check_whole("rng seed 1958, value 2", 2769937743UL, rng_next(&rng));
    check_whole("rng seed 1958, value 3", 2948168567UL, rng_next(&rng));

    rng_seed(&rng, 0);
    check_whole("rng seed 0 uses the non-zero fallback", 3777279546UL, rng_next(&rng));
}

static void test_seed_rng_helper(void)
{
    Rng plain_rng;
    Rng warmed_rng;
    int draw_index;

    rng_seed(&plain_rng, 1986);
    for (draw_index = 0; draw_index < NETWORK_RNG_WARMUP_DRAWS; draw_index++) {
        rng_next(&plain_rng);
    }
    network_seed_rng(&warmed_rng, 1986);
    check_whole("network_seed_rng skips the warm-up draws", rng_next(&plain_rng), rng_next(&warmed_rng));
}

/* ------------------------------------------------------------------ */
/* Forward pass and a single update                                     */
/* ------------------------------------------------------------------ */

static void test_forward_known_weights(void)
{
    Network *sigmoid_network = known_network(NETWORK_ACTIVATION_SIGMOID);
    Network *tanh_network = known_network(NETWORK_ACTIVATION_TANH);
    double inputs[2];
    double output;

    inputs[0] = 1.0;
    inputs[1] = 0.0;
    /* Worked out by hand: hidden nets 1.5 and 0.25; the output net is
     * 0.1 + 1*sigmoid(1.5) - 2*sigmoid(0.25). */
    check_true("forward accepts the right counts", network_forward(sigmoid_network, inputs, 2, &output, 1));
    check_close("sigmoid hidden net 1", 1.5, network_unit_net(sigmoid_network, 1, 0), CLOSE_ENOUGH);
    check_close("sigmoid hidden net 2", 0.25, network_unit_net(sigmoid_network, 1, 1), CLOSE_ENOUGH);
    check_close("sigmoid hidden output 1", 0.8175744761936437, network_unit_output(sigmoid_network, 1, 0), CLOSE_ENOUGH);
    check_close("sigmoid hidden output 2", 0.5621765008857981, network_unit_output(sigmoid_network, 1, 1), CLOSE_ENOUGH);
    check_close("sigmoid output net", -0.2067785255779525, network_unit_net(sigmoid_network, 2, 0), CLOSE_ENOUGH);
    check_close("sigmoid output", 0.4484887782587042, output, CLOSE_ENOUGH);

    check_true("forward (tanh)", network_forward(tanh_network, inputs, 2, &output, 1));
    check_close("tanh hidden output 1", 0.9051482536448664, network_unit_output(tanh_network, 1, 0), CLOSE_ENOUGH);
    check_close("tanh hidden output 2", 0.24491866240370913, network_unit_output(tanh_network, 1, 1), CLOSE_ENOUGH);
    check_close("tanh output", 0.4740728763029087, output, CLOSE_ENOUGH);

    check_true("forward rejects a wrong input count", !network_forward(sigmoid_network, inputs, 3, &output, 1));
    check_true("forward rejects a wrong output count", !network_forward(sigmoid_network, inputs, 2, &output, 2));
    network_free(sigmoid_network);
    network_free(tanh_network);
}

static void test_single_update_with_momentum(void)
{
    Network *network = known_network(NETWORK_ACTIVATION_SIGMOID);
    double inputs[2];
    double target = 1.0;
    double loss = 0.0;

    inputs[0] = 1.0;
    inputs[1] = 0.0;
    check_true("train_example works", network_train_example(network, inputs, 2, &target, 1, 0.5, 0.9, &loss));
    /* Hand-computed: output 0.4484887782587042, output delta
     * (1 - o) * o * (1 - o) = 0.13641442226963624, hidden deltas
     * 0.020345727092740448 and -0.06715247739503265. */
    check_close("loss before the update", 0.5 * 0.5515112217412958 * 0.5515112217412958, loss, CLOSE_ENOUGH);
    check_close("output delta", 0.13641442226963624, network_unit_delta(network, 2, 0), CLOSE_ENOUGH);
    check_close("hidden delta 1", 0.020345727092740448, network_unit_delta(network, 1, 0), CLOSE_ENOUGH);
    check_close("hidden delta 2", -0.06715247739503265, network_unit_delta(network, 1, 1), CLOSE_ENOUGH);
    check_close("step 1: w hidden1 input1", 1.0101728635463703, network_weight(network, 1, 0, 0), CLOSE_ENOUGH);
    check_number("step 1: w hidden1 input2 (input is 0, unchanged)", -1.0, network_weight(network, 1, 0, 1));
    check_close("step 1: bias hidden1", 0.5101728635463703, network_bias(network, 1, 0), CLOSE_ENOUGH);
    check_close("step 1: w hidden2 input1", 0.4664237613024837, network_weight(network, 1, 1, 0), CLOSE_ENOUGH);
    check_close("step 1: bias hidden2", -0.2835762386975163, network_bias(network, 1, 1), CLOSE_ENOUGH);
    check_close("step 1: w output hidden1", 1.055764474916178, network_weight(network, 2, 0, 0), CLOSE_ENOUGH);
    check_close("step 1: w output hidden2", -1.961655508709049, network_weight(network, 2, 0, 1), CLOSE_ENOUGH);
    check_close("step 1: bias output", 0.16820721113481812, network_bias(network, 2, 0), CLOSE_ENOUGH);

    /* The second step adds 0.9 times the first change to every change. */
    network_train_example(network, inputs, 2, &target, 1, 0.5, 0.9, NULL);
    check_close("step 2: w hidden1 input1", 1.0292131599087633, network_weight(network, 1, 0, 0), CLOSE_ENOUGH);
    check_close("step 2: w hidden2 input1", 0.4052764873388892, network_weight(network, 1, 1, 0), CLOSE_ENOUGH);
    check_close("step 2: w output hidden1", 1.1581379190809116, network_weight(network, 2, 0, 0), CLOSE_ENOUGH);
    check_close("step 2: w output hidden2", -1.8924489687003703, network_weight(network, 2, 0, 1), CLOSE_ENOUGH);
    check_close("step 2: bias output", 0.293188743564288, network_bias(network, 2, 0), CLOSE_ENOUGH);

    network_reset_momentum(network);
    check_true("rate 0 is refused", !network_train_example(network, inputs, 2, &target, 1, 0.0, 0.9, NULL));
    check_true("momentum 1 is refused", !network_train_example(network, inputs, 2, &target, 1, 0.5, 1.0, NULL));
    check_true("wrong target count is refused", !network_train_example(network, inputs, 2, &target, 2, 0.5, 0.9, NULL));
    network_free(network);
}

/* ------------------------------------------------------------------ */
/* Gradient check                                                       */
/* ------------------------------------------------------------------ */

static double loss_for(Network *network, const double *inputs, const double *targets)
{
    double loss = 0.0;

    network_example_loss(network, inputs, network_input_count(network), targets,
                         network_output_count(network), &loss);
    return loss;
}

/* d(loss)/d(parameter) by moving the parameter a little both ways. */
static double numerical_gradient(Network *network, const double *inputs, const double *targets,
                                 size_t layer, size_t unit, size_t input, int is_bias)
{
    double original_value;
    double loss_up;
    double loss_down;

    if (is_bias) {
        original_value = network_bias(network, layer, unit);
        network_set_bias(network, layer, unit, original_value + FINITE_DIFFERENCE_STEP);
        loss_up = loss_for(network, inputs, targets);
        network_set_bias(network, layer, unit, original_value - FINITE_DIFFERENCE_STEP);
        loss_down = loss_for(network, inputs, targets);
        network_set_bias(network, layer, unit, original_value);
    } else {
        original_value = network_weight(network, layer, unit, input);
        network_set_weight(network, layer, unit, input, original_value + FINITE_DIFFERENCE_STEP);
        loss_up = loss_for(network, inputs, targets);
        network_set_weight(network, layer, unit, input, original_value - FINITE_DIFFERENCE_STEP);
        loss_down = loss_for(network, inputs, targets);
        network_set_weight(network, layer, unit, input, original_value);
    }
    return (loss_up - loss_down) / (2.0 * FINITE_DIFFERENCE_STEP);
}

static double relative_difference(double first, double second)
{
    double scale = absolute_value(first) + absolute_value(second) + 1.0;

    return absolute_value(first - second) / scale;
}

/* Returns the largest relative difference between the backprop gradient
 * and the finite-difference gradient over every weight and bias. */
static double largest_gradient_difference(Network *network, const double *inputs, const double *targets)
{
    size_t layer;
    size_t unit;
    size_t input;
    double largest_difference = 0.0;

    network_compute_gradients(network, inputs, network_input_count(network), targets, network_output_count(network));
    for (layer = 1; layer < network_layer_count(network); layer++) {
        for (unit = 0; unit < network_layer_size(network, layer); unit++) {
            double backprop_gradient = network_bias_gradient(network, layer, unit);
            double numeric_gradient = numerical_gradient(network, inputs, targets, layer, unit, 0, 1);
            double difference = relative_difference(backprop_gradient, numeric_gradient);

            if (difference > largest_difference) {
                largest_difference = difference;
            }
            for (input = 0; input < network_layer_size(network, layer - 1); input++) {
                backprop_gradient = network_weight_gradient(network, layer, unit, input);
                numeric_gradient = numerical_gradient(network, inputs, targets, layer, unit, input, 0);
                difference = relative_difference(backprop_gradient, numeric_gradient);
                if (difference > largest_difference) {
                    largest_difference = difference;
                }
                /* The numerical probes ran forward passes; the deltas of
                 * the original pass are still needed for the next weight. */
                network_compute_gradients(network, inputs, network_input_count(network), targets,
                                          network_output_count(network));
            }
        }
    }
    return largest_difference;
}

static void check_gradient(const char *test_name, const size_t *layer_sizes, size_t layer_count,
                           NetworkActivation activation, NetworkOutputKind output_kind, unsigned long seed)
{
    Rng rng;
    Network *network = seeded_network(layer_sizes, layer_count, activation, output_kind,
                                      GRADIENT_CHECK_WEIGHT_RANGE, seed, &rng);
    double inputs[8];
    double targets[8];
    size_t index;
    size_t output_count = layer_sizes[layer_count - 1];
    double largest_difference;
    char expected_text[64];
    char actual_text[64];

    for (index = 0; index < layer_sizes[0]; index++) {
        inputs[index] = rng_next_range(&rng, -1.0, 1.0);
    }
    for (index = 0; index < output_count; index++) {
        targets[index] = 0.0;
    }
    if (output_kind == NETWORK_OUTPUT_SOFTMAX) {
        targets[output_count - 1] = 1.0;
    } else {
        for (index = 0; index < output_count; index++) {
            targets[index] = rng_next_range(&rng, -0.8, 0.8);
        }
    }
    largest_difference = largest_gradient_difference(network, inputs, targets);
    sprintf(expected_text, "relative difference below %g", GRADIENT_TOLERANCE);
    sprintf(actual_text, "%g", largest_difference);
    report_check(test_name, largest_difference < GRADIENT_TOLERANCE, expected_text, actual_text);
    network_free(network);
}

static void test_gradient_check(void)
{
    size_t three_layers[3];
    size_t four_layers[4];
    size_t no_hidden[2];

    three_layers[0] = 3;
    three_layers[1] = 4;
    three_layers[2] = 2;
    four_layers[0] = 3;
    four_layers[1] = 4;
    four_layers[2] = 3;
    four_layers[3] = 2;
    no_hidden[0] = 5;
    no_hidden[1] = 3;
    check_gradient("gradient check: sigmoid, one hidden layer", three_layers, 3,
                   NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR, 11);
    check_gradient("gradient check: sigmoid, two hidden layers", four_layers, 4,
                   NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR, 12);
    check_gradient("gradient check: tanh, one hidden layer", three_layers, 3,
                   NETWORK_ACTIVATION_TANH, NETWORK_OUTPUT_SQUARED_ERROR, 13);
    check_gradient("gradient check: tanh, two hidden layers", four_layers, 4,
                   NETWORK_ACTIVATION_TANH, NETWORK_OUTPUT_SQUARED_ERROR, 14);
    check_gradient("gradient check: no hidden layer (sigmoid)", no_hidden, 2,
                   NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR, 15);
    check_gradient("gradient check: softmax + cross-entropy, one hidden layer (sigmoid)", three_layers, 3,
                   NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SOFTMAX, 16);
    check_gradient("gradient check: softmax + cross-entropy, two hidden layers (tanh)", four_layers, 4,
                   NETWORK_ACTIVATION_TANH, NETWORK_OUTPUT_SOFTMAX, 17);
    check_gradient("gradient check: softmax + cross-entropy, no hidden layer", no_hidden, 2,
                   NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SOFTMAX, 18);
}

/* Without momentum an update is exactly minus rate times the gradient. */
static void test_update_follows_the_gradient(void)
{
    Network *network = known_network(NETWORK_ACTIVATION_SIGMOID);
    double inputs[2];
    double target = 1.0;
    double rate = 0.25;
    double gradient;
    double weight_before;

    inputs[0] = 1.0;
    inputs[1] = 1.0;
    network_compute_gradients(network, inputs, 2, &target, 1);
    gradient = network_weight_gradient(network, 1, 1, 1);
    weight_before = network_weight(network, 1, 1, 1);
    network_train_example(network, inputs, 2, &target, 1, rate, 0.0, NULL);
    check_close("update = - rate * gradient", weight_before - rate * gradient,
                network_weight(network, 1, 1, 1), CLOSE_ENOUGH);
    network_free(network);
}

/* ------------------------------------------------------------------ */
/* Softmax                                                              */
/* ------------------------------------------------------------------ */

static void test_softmax_outputs(void)
{
    size_t layer_sizes[2];
    Network *network;
    double inputs[2];
    double outputs[3];
    double outputs_sum;
    size_t unit;

    layer_sizes[0] = 2;
    layer_sizes[1] = 3;
    network = create_network(layer_sizes, 2, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SOFTMAX);
    inputs[0] = 1.0;
    inputs[1] = 1.0;
    network_set_bias(network, 1, 0, 1.0);
    network_set_bias(network, 1, 1, 2.0);
    network_set_bias(network, 1, 2, 3.0);
    network_forward(network, inputs, 2, outputs, 3);
    /* exp(1), exp(2), exp(3) divided by their sum. */
    check_close("softmax output 1", 0.09003057317038046, outputs[0], CLOSE_ENOUGH);
    check_close("softmax output 2", 0.24472847105479764, outputs[1], CLOSE_ENOUGH);
    check_close("softmax output 3", 0.6652409557748219, outputs[2], CLOSE_ENOUGH);

    /* Huge net inputs must not overflow exp(). */
    network_set_bias(network, 1, 0, 1000.0);
    network_set_bias(network, 1, 1, 1001.0);
    network_set_bias(network, 1, 2, -1000.0);
    network_forward(network, inputs, 2, outputs, 3);
    outputs_sum = 0.0;
    for (unit = 0; unit < 3; unit++) {
        outputs_sum = outputs_sum + outputs[unit];
    }
    check_true("softmax with net inputs near 1000 is finite", number_is_finite(outputs[0]) && number_is_finite(outputs[1])
               && number_is_finite(outputs[2]));
    check_close("softmax with huge nets still adds up to 1", 1.0, outputs_sum, CLOSE_ENOUGH);
    check_close("softmax with huge nets: the larger net wins", 0.7310585786300049, outputs[1], 1e-9);
    check_true("softmax needs 2 or more outputs",
               network_create(layer_sizes, 1, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SOFTMAX) == NULL);
    network_free(network);
}

static void test_softmax_logistic_regression_on_digits(void)
{
    Dataset *train_dataset = load_dataset_or_report("data/digits_train.txt");
    Dataset *test_dataset = load_dataset_or_report("data/digits_test.txt");
    size_t layer_sizes[2];
    Network *network;
    Rng rng;
    NetworkTrainSettings settings;
    NetworkTrainResult result;
    size_t test_correct;

    if (train_dataset == NULL || test_dataset == NULL) {
        dataset_free(train_dataset);
        dataset_free(test_dataset);
        return;
    }
    layer_sizes[0] = 35;
    layer_sizes[1] = 10;
    network = seeded_network(layer_sizes, 2, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SOFTMAX,
                             DIGITS_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
    fill_settings(&settings, 0.05, &rng);
    settings.mse_tolerance = DIGITS_TOLERANCE;
    network_train(network, train_dataset->inputs, train_dataset->outputs, train_dataset->example_count,
                  &settings, &result);
    check_true("softmax regression on digits: no hidden layer, trained", result.stop_reason == NETWORK_STOPPED_BY_TOLERANCE);
    check_whole("softmax regression: every training drawing right", train_dataset->example_count,
                count_correct(network, train_dataset));
    test_correct = count_correct(network, test_dataset);
    check_true("softmax regression: test accuracy above 80 percent", test_correct >= DIGITS_MINIMUM_TEST_CORRECT);
    network_free(network);
    dataset_free(train_dataset);
    dataset_free(test_dataset);
}

/* ------------------------------------------------------------------ */
/* Training on the demos' data                                          */
/* ------------------------------------------------------------------ */

static void train_xor_network(Network *network, const Dataset *dataset, Rng *rng, NetworkTrainResult *result)
{
    NetworkTrainSettings settings;

    fill_settings(&settings, XOR_RATE, rng);
    network_train(network, dataset->inputs, dataset->outputs, dataset->example_count, &settings, result);
}

static void test_xor_default_seed(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    size_t layer_sizes[3];
    Network *network;
    Rng rng;
    NetworkTrainResult result;

    if (dataset == NULL) {
        return;
    }
    layer_sizes[0] = 2;
    layer_sizes[1] = HIDDEN_UNIT_COUNT_XOR;
    layer_sizes[2] = 1;
    network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                             NETWORK_DEFAULT_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
    train_xor_network(network, dataset, &rng, &result);
    check_true("xor (default seed): stopped by tolerance", result.stop_reason == NETWORK_STOPPED_BY_TOLERANCE);
    check_whole("xor (default seed): all 4 answers right", 4, count_correct(network, dataset));
    check_true("xor: the MSE fell a lot", result.final_mse < result.initial_mse / 100.0);
    network_free(network);
    dataset_free(dataset);
}

static void test_xor_stuck_seed_terminates(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    size_t layer_sizes[3];
    Network *network;
    Rng rng;
    NetworkTrainResult result;
    int stopped_cleanly;

    if (dataset == NULL) {
        return;
    }
    layer_sizes[0] = 2;
    layer_sizes[1] = HIDDEN_UNIT_COUNT_XOR;
    layer_sizes[2] = 1;
    network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                             NETWORK_DEFAULT_INIT_RANGE, XOR_STUCK_SEED, &rng);
    train_xor_network(network, dataset, &rng, &result);
    stopped_cleanly = result.stop_reason == NETWORK_STOPPED_BY_EPOCH_LIMIT
                      || result.stop_reason == NETWORK_STOPPED_BY_NO_IMPROVEMENT;
    check_true("xor (stuck seed): training stops without hanging", stopped_cleanly);
    check_true("xor (stuck seed): within the epoch limit", result.epochs_run <= NETWORK_DEFAULT_MAX_EPOCHS);
    check_true("xor (stuck seed): it did not solve XOR", count_correct(network, dataset) < 4);
    check_true("xor (stuck seed): MSE stayed above the tolerance", result.final_mse > NETWORK_DEFAULT_MSE_TOLERANCE);
    check_true("xor (stuck seed): weights are finite", network_is_finite(network));
    network_free(network);
    dataset_free(dataset);
}

static void test_xor_sweep(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    size_t layer_sizes[3];
    size_t run_index;
    size_t solved_count = 0;

    if (dataset == NULL) {
        return;
    }
    layer_sizes[0] = 2;
    layer_sizes[1] = HIDDEN_UNIT_COUNT_XOR;
    layer_sizes[2] = 1;
    for (run_index = 0; run_index < XOR_SWEEP_RUNS; run_index++) {
        Rng rng;
        NetworkTrainResult result;
        Network *network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID,
                                          NETWORK_OUTPUT_SQUARED_ERROR, NETWORK_DEFAULT_INIT_RANGE,
                                          NETWORK_DEFAULT_SEED + (unsigned long)run_index, &rng);

        train_xor_network(network, dataset, &rng, &result);
        if (count_correct(network, dataset) == dataset->example_count) {
            solved_count = solved_count + 1;
        }
        network_free(network);
    }
    printf("      (xor sweep: %lu of %d seeds solved it)\n", (unsigned long)solved_count, XOR_SWEEP_RUNS);
    check_true("xor sweep: most seeds solve it", solved_count >= XOR_SWEEP_MINIMUM_SOLVED);
    check_true("xor sweep: some seeds get stuck (a local minimum is real)", solved_count < XOR_SWEEP_RUNS);
    dataset_free(dataset);
}

static void test_and_with_no_hidden_layer(void)
{
    Dataset *dataset = load_dataset_or_report("data/and.txt");
    size_t layer_sizes[2];
    Network *sigmoid_network;
    Network *tanh_network;
    Rng rng;
    NetworkTrainSettings settings;
    NetworkTrainResult result;
    double *tanh_targets;
    size_t value_count;

    if (dataset == NULL) {
        return;
    }
    layer_sizes[0] = 2;
    layer_sizes[1] = 1;
    sigmoid_network = seeded_network(layer_sizes, 2, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                                     NETWORK_DEFAULT_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
    fill_settings(&settings, XOR_RATE, &rng);
    network_train(sigmoid_network, dataset->inputs, dataset->outputs, dataset->example_count, &settings, &result);
    check_true("and (2-1 sigmoid): stopped by tolerance", result.stop_reason == NETWORK_STOPPED_BY_TOLERANCE);
    check_whole("and (2-1 sigmoid): all 4 right", 4, count_correct(sigmoid_network, dataset));

    tanh_network = seeded_network(layer_sizes, 2, NETWORK_ACTIVATION_TANH, NETWORK_OUTPUT_SQUARED_ERROR,
                                  NETWORK_DEFAULT_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
    value_count = dataset->example_count * dataset->output_count;
    tanh_targets = (double *)malloc(value_count * sizeof(double));
    memcpy(tanh_targets, dataset->outputs, value_count * sizeof(double));
    network_scale_targets(tanh_network, tanh_targets, value_count);
    check_number("tanh targets: 0 becomes -1", -1.0, tanh_targets[0]);
    check_number("tanh targets: 1 becomes +1", 1.0, tanh_targets[3]);
    fill_settings(&settings, 0.1, &rng);
    network_train(tanh_network, dataset->inputs, tanh_targets, dataset->example_count, &settings, &result);
    check_whole("and (2-1 tanh): all 4 right", 4, count_correct(tanh_network, dataset));
    free(tanh_targets);
    network_free(sigmoid_network);
    network_free(tanh_network);
    dataset_free(dataset);
}

static void test_encoder(void)
{
    Dataset *dataset = load_dataset_or_report("data/encoder.txt");
    size_t layer_sizes[3];
    Network *network;
    Rng rng;
    NetworkTrainSettings settings;
    NetworkTrainResult result;
    size_t example_index;
    size_t other_index;
    unsigned int codes[8];
    int all_codes_differ = 1;

    if (dataset == NULL) {
        return;
    }
    check_whole("encoder file: 8 inputs", 8, dataset->input_count);
    check_whole("encoder file: 8 outputs", 8, dataset->output_count);
    layer_sizes[0] = 8;
    layer_sizes[1] = HIDDEN_UNIT_COUNT_ENCODER;
    layer_sizes[2] = 8;
    network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                             NETWORK_DEFAULT_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
    fill_settings(&settings, ENCODER_RATE, &rng);
    network_train(network, dataset->inputs, dataset->outputs, dataset->example_count, &settings, &result);
    check_true("encoder 8-3-8: stopped by tolerance", result.stop_reason == NETWORK_STOPPED_BY_TOLERANCE);
    check_whole("encoder 8-3-8: all 8 patterns reproduced", 8, count_correct(network, dataset));
    for (example_index = 0; example_index < 8; example_index++) {
        double outputs[8];
        size_t unit;

        network_forward(network, dataset_example_inputs(dataset, example_index), 8, outputs, 8);
        codes[example_index] = 0;
        for (unit = 0; unit < HIDDEN_UNIT_COUNT_ENCODER; unit++) {
            codes[example_index] = codes[example_index] * 2;
            if (network_unit_output(network, 1, unit) >= 0.5) {
                codes[example_index] = codes[example_index] + 1;
            }
        }
    }
    for (example_index = 0; example_index < 8; example_index++) {
        for (other_index = example_index + 1; other_index < 8; other_index++) {
            if (codes[example_index] == codes[other_index]) {
                all_codes_differ = 0;
            }
        }
    }
    check_true("encoder 8-3-8: the 8 hidden codes are all different", all_codes_differ);
    network_free(network);
    dataset_free(dataset);
}

static void test_digits(void)
{
    Dataset *train_dataset = load_dataset_or_report("data/digits_train.txt");
    Dataset *test_dataset = load_dataset_or_report("data/digits_test.txt");
    size_t layer_sizes[3];
    Network *network;
    Rng rng;
    NetworkTrainSettings settings;
    NetworkTrainResult result;
    size_t test_correct;

    if (train_dataset == NULL || test_dataset == NULL) {
        dataset_free(train_dataset);
        dataset_free(test_dataset);
        return;
    }
    check_whole("digits train file: 40 drawings", 40, train_dataset->example_count);
    check_whole("digits test file: 30 drawings", 30, test_dataset->example_count);
    check_whole("digits: 35 inputs", 35, train_dataset->input_count);
    check_whole("digits: 10 outputs", 10, train_dataset->output_count);
    layer_sizes[0] = 35;
    layer_sizes[1] = HIDDEN_UNIT_COUNT_DIGITS;
    layer_sizes[2] = 10;
    network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                             DIGITS_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
    fill_settings(&settings, DIGITS_RATE, &rng);
    settings.mse_tolerance = DIGITS_TOLERANCE;
    network_train(network, train_dataset->inputs, train_dataset->outputs, train_dataset->example_count,
                  &settings, &result);
    check_true("digits: stopped by tolerance", result.stop_reason == NETWORK_STOPPED_BY_TOLERANCE);
    check_whole("digits: every training drawing right", train_dataset->example_count,
                count_correct(network, train_dataset));
    test_correct = count_correct(network, test_dataset);
    printf("      (digits: %lu of %lu unseen test drawings right)\n", (unsigned long)test_correct,
           (unsigned long)test_dataset->example_count);
    check_true("digits: test accuracy at least 80 percent", test_correct >= DIGITS_MINIMUM_TEST_CORRECT);
    network_free(network);
    dataset_free(train_dataset);
    dataset_free(test_dataset);
}

static void test_same_seed_same_result(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    size_t layer_sizes[3];
    Network *first_network;
    Network *second_network;
    Rng first_rng;
    Rng second_rng;
    NetworkTrainResult first_result;
    NetworkTrainResult second_result;

    if (dataset == NULL) {
        return;
    }
    layer_sizes[0] = 2;
    layer_sizes[1] = 2;
    layer_sizes[2] = 1;
    first_network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                                   NETWORK_DEFAULT_INIT_RANGE, 77, &first_rng);
    second_network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                                    NETWORK_DEFAULT_INIT_RANGE, 77, &second_rng);
    train_xor_network(first_network, dataset, &first_rng, &first_result);
    train_xor_network(second_network, dataset, &second_rng, &second_result);
    check_whole("same seed: same number of epochs", first_result.epochs_run, second_result.epochs_run);
    check_number("same seed: same final MSE", first_result.final_mse, second_result.final_mse);
    check_number("same seed: same weight", network_weight(first_network, 2, 0, 1), network_weight(second_network, 2, 0, 1));
    network_free(first_network);
    network_free(second_network);
    dataset_free(dataset);
}

/* ------------------------------------------------------------------ */
/* Stopping rules                                                       */
/* ------------------------------------------------------------------ */

typedef struct {
    double mse_values[MAX_RECORDED_EPOCHS];
    size_t epoch_count;
    size_t first_epoch_number;
} EpochRecord;

static void record_epoch(size_t epoch_number, double mean_squared_error, void *user_data)
{
    EpochRecord *record = (EpochRecord *)user_data;

    if (record->epoch_count == 0) {
        record->first_epoch_number = epoch_number;
    }
    if (record->epoch_count < MAX_RECORDED_EPOCHS) {
        record->mse_values[record->epoch_count] = mean_squared_error;
        record->epoch_count = record->epoch_count + 1;
    }
}

static void test_stopping_rules_and_epoch_callback(void)
{
    Dataset *dataset = load_dataset_or_report("data/and.txt");
    size_t layer_sizes[2];
    Network *network;
    Rng rng;
    NetworkTrainSettings settings;
    NetworkTrainResult result;
    static EpochRecord record;
    int train_accepted;

    if (dataset == NULL) {
        return;
    }
    layer_sizes[0] = 2;
    layer_sizes[1] = 1;
    network = seeded_network(layer_sizes, 2, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                             NETWORK_DEFAULT_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
    fill_settings(&settings, 0.5, &rng);
    settings.max_epochs = 5;
    settings.mse_tolerance = 0.0;
    settings.epoch_function = record_epoch;
    settings.epoch_user_data = &record;
    network_train(network, dataset->inputs, dataset->outputs, dataset->example_count, &settings, &result);
    check_true("epoch limit: stop reason", result.stop_reason == NETWORK_STOPPED_BY_EPOCH_LIMIT);
    check_whole("epoch limit: 5 epochs run", 5, result.epochs_run);
    check_whole("epoch callback called 5 times", 5, record.epoch_count);
    check_whole("epoch numbers start at 1", 1, record.first_epoch_number);
    check_number("last callback MSE is the final MSE", result.final_mse, record.mse_values[4]);
    check_true("MSE after 5 epochs beats the start", result.final_mse < result.initial_mse);

    settings.epoch_function = NULL;
    settings.max_epochs = 100000;
    settings.mse_tolerance = 0.0;
    settings.min_improvement = 1.0;
    settings.patience_epochs = 3;
    network_train(network, dataset->inputs, dataset->outputs, dataset->example_count, &settings, &result);
    check_true("no improvement rule fires", result.stop_reason == NETWORK_STOPPED_BY_NO_IMPROVEMENT);
    check_whole("no improvement rule fires after patience epochs", 3, result.epochs_run);

    settings.momentum = 1.0;
    train_accepted = network_train(network, dataset->inputs, dataset->outputs, dataset->example_count,
                                   &settings, &result);
    check_true("momentum 1 is refused by train", !train_accepted);
    network_free(network);
    dataset_free(dataset);
}

static void test_divergence_gives_no_nan(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    size_t layer_sizes[3];
    double rates[3];
    size_t rate_index;

    if (dataset == NULL) {
        return;
    }
    layer_sizes[0] = 2;
    layer_sizes[1] = 2;
    layer_sizes[2] = 1;
    rates[0] = HUGE_RATE;
    rates[1] = ABSURD_RATE;
    rates[2] = 1e30;
    for (rate_index = 0; rate_index < 3; rate_index++) {
        Rng rng;
        Network *network = seeded_network(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR,
                                          NETWORK_DEFAULT_INIT_RANGE, NETWORK_DEFAULT_SEED, &rng);
        NetworkTrainSettings settings;
        NetworkTrainResult result;
        double outputs[1];
        double mse = 0.0;
        char test_name[96];

        fill_settings(&settings, rates[rate_index], &rng);
        network_train(network, dataset->inputs, dataset->outputs, dataset->example_count, &settings, &result);
        network_forward(network, dataset->inputs, 2, outputs, 1);
        network_mean_squared_error(network, dataset->inputs, dataset->outputs, dataset->example_count, &mse);
        sprintf(test_name, "rate %g: divergence detected", rates[rate_index]);
        check_true(test_name, result.stop_reason == NETWORK_STOPPED_BY_DIVERGENCE
                              || result.stop_reason == NETWORK_STOPPED_BY_NO_IMPROVEMENT);
        sprintf(test_name, "rate %g: weights finite afterwards", rates[rate_index]);
        check_true(test_name, network_is_finite(network));
        sprintf(test_name, "rate %g: output is not NaN or inf", rates[rate_index]);
        check_true(test_name, number_is_finite(outputs[0]));
        sprintf(test_name, "rate %g: MSE is finite afterwards", rates[rate_index]);
        check_true(test_name, number_is_finite(mse));
        network_free(network);
    }
    dataset_free(dataset);
}

/* ------------------------------------------------------------------ */
/* Tracing                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    char lines[MAX_TRACE_LINES][TRACE_LINE_SIZE];
    size_t line_count;
} TraceRecord;

static void record_trace_line(const char *trace_line, void *user_data)
{
    TraceRecord *record = (TraceRecord *)user_data;

    if (record->line_count < MAX_TRACE_LINES) {
        strncpy(record->lines[record->line_count], trace_line, TRACE_LINE_SIZE - 1);
        record->lines[record->line_count][TRACE_LINE_SIZE - 1] = '\0';
        record->line_count = record->line_count + 1;
    }
}

static size_t count_lines_containing(const TraceRecord *record, const char *part)
{
    size_t line_index;
    size_t match_count = 0;

    for (line_index = 0; line_index < record->line_count; line_index++) {
        if (strstr(record->lines[line_index], part) != NULL) {
            match_count = match_count + 1;
        }
    }
    return match_count;
}

static void test_trace(void)
{
    Network *network = known_network(NETWORK_ACTIVATION_SIGMOID);
    static TraceRecord record;
    double inputs[2];
    double target = 1.0;

    inputs[0] = 1.0;
    inputs[1] = 0.0;
    network_set_trace(network, record_trace_line, &record);
    network_train_example(network, inputs, 2, &target, 1, 0.5, 0.9, NULL);
    check_true("trace: has lines", record.line_count > 0);
    check_whole("trace: one forward line per unit (3 units)", 3, count_lines_containing(&record, ": net "));
    check_whole("trace: one delta line per unit (3 units)", 3, count_lines_containing(&record, ": delta "));
    check_whole("trace: one change line per weight and bias (6 + 3)", 6 + 3, count_lines_containing(&record, ": change "));
    check_true("trace: starts with the example", strstr(record.lines[0], "example: inputs") != NULL);
    check_true("trace: the forward pass comes next", strstr(record.lines[2], "forward pass") != NULL);
    network_set_trace(network, NULL, NULL);
    record.line_count = 0;
    network_train_example(network, inputs, 2, &target, 1, 0.5, 0.9, NULL);
    check_whole("trace off: no lines", 0, record.line_count);
    network_free(network);
}

/* ------------------------------------------------------------------ */
/* Data files                                                           */
/* ------------------------------------------------------------------ */

static void test_old_data_files_still_load(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *letters;

    if (dataset == NULL) {
        return;
    }
    check_whole("xor.txt: 4 examples", 4, dataset->example_count);
    check_whole("xor.txt: 2 inputs", 2, dataset->input_count);
    check_whole("xor.txt: 1 output", 1, dataset->output_count);
    check_whole("xor.txt: example 2 has class 1", 1, (unsigned long)dataset->targets[1]);
    check_number("xor.txt: example 2 output", 1.0, dataset_example_outputs(dataset, 1)[0]);
    check_true("xor.txt is not an image", !dataset_is_image(dataset));
    dataset_free(dataset);

    /* An image file in the older single-target format, as the perceptron
     * and ADALINE read it. */
    letters = dataset_load_from_string("image 3 2\nexample T 1\n###\n.#.\nexample L 0\n#..\n###\n",
                                       "letters.txt", error_text, sizeof(error_text));
    check_true("old single-target image file loads", letters != NULL);
    if (letters != NULL) {
        check_whole("old image file: 6 inputs", 6, letters->input_count);
        check_whole("old image file: 1 output", 1, letters->output_count);
        check_whole("old image file: 2 examples", 2, letters->example_count);
        check_whole("old image file: first class", 1, (unsigned long)letters->targets[0]);
        check_text("old image file: name", "L", letters->names[1]);
        check_true("old image file is an image", dataset_is_image(letters));
        dataset_free(letters);
    }
}

static void test_multi_output_numeric_format(void)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset = dataset_load_from_string(
        "; two outputs\noutputs 2\n0 0  1 0\n1 1  0.25 0.75 ; a comment\n", "m.txt", error_text, sizeof(error_text));

    check_true("outputs 2 file loads", dataset != NULL);
    if (dataset != NULL) {
        check_whole("outputs 2: 2 inputs", 2, dataset->input_count);
        check_whole("outputs 2: 2 outputs", 2, dataset->output_count);
        check_whole("outputs 2: 2 examples", 2, dataset->example_count);
        check_number("outputs 2: value", 0.75, dataset_example_outputs(dataset, 1)[1]);
        check_whole("outputs 2: class of example 1 is the largest output", 0, (unsigned long)dataset->targets[0]);
        check_whole("outputs 2: class of example 2", 1, (unsigned long)dataset->targets[1]);
        dataset_free(dataset);
    }
    dataset = dataset_load("data/encoder.txt", error_text, sizeof(error_text));
    check_true("encoder.txt loads", dataset != NULL);
    if (dataset != NULL) {
        check_whole("encoder.txt: 8 examples", 8, dataset->example_count);
        check_whole("encoder.txt: example 3 is class 2", 2, (unsigned long)dataset->targets[2]);
        check_number("encoder.txt: the output is the input", 1.0, dataset_example_outputs(dataset, 2)[2]);
        dataset_free(dataset);
    }
}

static void test_multi_output_image_format(void)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset = dataset_load_from_string(
        "image 2 2\noutputs 3\nexample a 2\n#.\n.#\nexample b 0\n##\n..\n", "i.txt", error_text, sizeof(error_text));

    check_true("image file with outputs 3 loads", dataset != NULL);
    if (dataset != NULL) {
        check_whole("image outputs: 4 inputs", 4, dataset->input_count);
        check_whole("image outputs: 3 outputs", 3, dataset->output_count);
        check_whole("image outputs: class of a", 2, (unsigned long)dataset->targets[0]);
        check_number("image outputs: one-hot 1", 1.0, dataset_example_outputs(dataset, 0)[2]);
        check_number("image outputs: one-hot 0", 0.0, dataset_example_outputs(dataset, 0)[0]);
        check_number("image outputs: one-hot of b", 1.0, dataset_example_outputs(dataset, 1)[0]);
        dataset_free(dataset);
    }
}

static void check_dataset_error(const char *test_name, const char *text, const char *expected_error)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset = dataset_load_from_string(text, "d.txt", error_text, sizeof(error_text));

    if (dataset != NULL) {
        dataset_free(dataset);
        report_check(test_name, 0, expected_error, "(loaded without error)");
        return;
    }
    check_text(test_name, expected_error, error_text);
}

static void test_malformed_datasets(void)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset;

    check_dataset_error("empty file", "; nothing\n", "d.txt:2: expected at least one example, found an empty file");
    check_dataset_error("bad target", "0 0 2\n", "d.txt:1: expected target 0 or 1, found '2'");
    check_dataset_error("wrong row length", "0 0 0\n1 1\n", "d.txt:2: expected 2 inputs and a target (3 numbers), found 2");
    check_dataset_error("outputs without a number", "outputs\n0 0 1 0\n", "d.txt:1: expected 'outputs N' with N from 1 to 64");
    check_dataset_error("outputs of 0", "outputs 0\n0 0 1 0\n", "d.txt:1: expected 'outputs N' with N from 1 to 64");
    check_dataset_error("outputs too big", "outputs 65\n0 0 1 0\n", "d.txt:1: expected 'outputs N' with N from 1 to 64");
    check_dataset_error("outputs without rows", "outputs 2\n", "d.txt:2: expected at least one example");
    check_dataset_error("row too short for outputs", "outputs 3\n0 1\n", "d.txt:2: expected inputs followed by 3 outputs, found 2 numbers");
    check_dataset_error("row length differs with outputs", "outputs 2\n0 0 1 0\n1 1 1\n",
                        "d.txt:3: expected 2 inputs and 2 outputs (4 numbers), found 3");
    check_dataset_error("output above 1", "outputs 2\n0 0 1 2\n", "d.txt:2: expected an output from 0 to 1, found '2'");
    check_dataset_error("output not a number", "outputs 2\n0 0 1 x\n", "d.txt:2: expected an output from 0 to 1, found 'x'");
    check_dataset_error("image class out of range", "image 2 1\noutputs 3\nexample a 3\n##\n",
                        "d.txt:3: expected a class number from 0 to 2, found '3'");
    check_dataset_error("image class not a number", "image 2 1\noutputs 3\nexample a x\n##\n",
                        "d.txt:3: expected a class number from 0 to 2, found 'x'");
    check_dataset_error("image outputs line malformed", "image 2 1\noutputs a\nexample a 0\n##\n",
                        "d.txt:2: expected 'outputs N' with N from 1 to 64");
    check_dataset_error("bad image header", "image 2\n", "d.txt:1: expected 'image WIDTH HEIGHT' with both from 1 to 64");
    check_dataset_error("bad single image target", "image 2 1\nexample A 7\n##\n", "d.txt:2: expected target 0 or 1, found '7'");
    check_dataset_error("short image row", "image 3 1\nexample A 1\n##\n",
                        "d.txt:3: expected a row of 3 characters '#' or '.', found 2");
    check_dataset_error("image with no examples", "image 2 1\noutputs 2\n", "d.txt:3: expected at least one example");
    dataset = dataset_load("no/such/data.txt", error_text, sizeof(error_text));
    check_true("missing data file gives NULL", dataset == NULL);
    check_text("missing data file message", "cannot open no/such/data.txt", error_text);
}

/* ------------------------------------------------------------------ */
/* Save and load                                                        */
/* ------------------------------------------------------------------ */

static int networks_are_identical(const Network *first, const Network *second)
{
    size_t layer;
    size_t unit;
    size_t input;

    if (network_layer_count(first) != network_layer_count(second)
        || network_activation(first) != network_activation(second)
        || network_output_kind(first) != network_output_kind(second)) {
        return 0;
    }
    for (layer = 0; layer < network_layer_count(first); layer++) {
        if (network_layer_size(first, layer) != network_layer_size(second, layer)) {
            return 0;
        }
    }
    for (layer = 1; layer < network_layer_count(first); layer++) {
        for (unit = 0; unit < network_layer_size(first, layer); unit++) {
            if (network_bias(first, layer, unit) != network_bias(second, layer, unit)) {
                return 0;
            }
            for (input = 0; input < network_layer_size(first, layer - 1); input++) {
                if (network_weight(first, layer, unit, input) != network_weight(second, layer, unit, input)) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

static void check_round_trip(const char *test_name, NetworkActivation activation, NetworkOutputKind output_kind)
{
    size_t layer_sizes[4];
    Rng rng;
    Network *original;
    Network *loaded;
    char error_text[NETWORK_ERROR_TEXT_SIZE];
    int save_succeeded;

    layer_sizes[0] = 3;
    layer_sizes[1] = 5;
    layer_sizes[2] = 4;
    layer_sizes[3] = 2;
    original = seeded_network(layer_sizes, 4, activation, output_kind, 3.0, 99, &rng);
    network_set_weight(original, 1, 0, 0, 0.1);
    network_set_bias(original, 3, 1, -1e-300);
    save_succeeded = network_save(original, SAVED_NETWORK_PATH, error_text, sizeof(error_text));
    check_true(test_name, save_succeeded);
    loaded = network_load(SAVED_NETWORK_PATH, error_text, sizeof(error_text));
    check_true("load after save works", loaded != NULL);
    if (loaded != NULL) {
        check_true("saved and loaded networks are identical, bit for bit", networks_are_identical(original, loaded));
        network_free(loaded);
    }
    network_free(original);
}

static void test_save_load_round_trip(void)
{
    char error_text[NETWORK_ERROR_TEXT_SIZE];
    Network *network;
    int save_succeeded;

    check_round_trip("save: sigmoid, squared error", NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR);
    check_round_trip("save: tanh, squared error", NETWORK_ACTIVATION_TANH, NETWORK_OUTPUT_SQUARED_ERROR);
    check_round_trip("save: sigmoid, softmax (the output type is recorded)", NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SOFTMAX);
    network = known_network(NETWORK_ACTIVATION_SIGMOID);
    save_succeeded = network_save(network, "no/such/dir/net.txt", error_text, sizeof(error_text));

    check_true("save to a bad path fails", !save_succeeded);
    check_text("save error message", "cannot write no/such/dir/net.txt", error_text);
    network_free(network);
}

static void test_loaded_network_gives_same_answers(void)
{
    Network *original = known_network(NETWORK_ACTIVATION_TANH);
    Network *loaded;
    char error_text[NETWORK_ERROR_TEXT_SIZE];
    double inputs[2];
    double original_output;
    double loaded_output;

    inputs[0] = 0.3;
    inputs[1] = -0.7;
    network_save(original, SAVED_NETWORK_PATH, error_text, sizeof(error_text));
    loaded = network_load(SAVED_NETWORK_PATH, error_text, sizeof(error_text));
    check_true("loaded network exists", loaded != NULL);
    if (loaded != NULL) {
        network_forward(original, inputs, 2, &original_output, 1);
        network_forward(loaded, inputs, 2, &loaded_output, 1);
        check_number("loaded network gives the same output", original_output, loaded_output);
        network_free(loaded);
    }
    network_free(original);
}

static void check_load_error(const char *test_name, const char *text, const char *expected_error)
{
    char error_text[NETWORK_ERROR_TEXT_SIZE];
    Network *network = network_load_from_string(text, "n.txt", error_text, sizeof(error_text));

    if (network != NULL) {
        network_free(network);
        report_check(test_name, 0, expected_error, "(loaded without error)");
        return;
    }
    check_text(test_name, expected_error, error_text);
}

static void test_malformed_network_files(void)
{
    const char *good_header = "backprop-network 1\nactivation sigmoid\noutput squared-error\n";
    char text[1024];
    char error_text[NETWORK_ERROR_TEXT_SIZE];
    Network *network;

    check_load_error("empty network file", "", "n.txt:1: expected 'backprop-network 1' but the file has no content");
    check_load_error("wrong magic", "adaline-weights 1\n", "n.txt:1: expected 'backprop-network 1'");
    check_load_error("wrong version", "backprop-network 2\n", "n.txt:1: expected version 1, found '2'");
    check_load_error("missing activation", "backprop-network 1\nlayers 2 1\n",
                     "n.txt:2: expected 'activation sigmoid' or 'activation tanh'");
    check_load_error("bad activation", "backprop-network 1\nactivation relu\n",
                     "n.txt:2: expected 'sigmoid' or 'tanh' after 'activation'");
    check_load_error("missing output kind", "backprop-network 1\nactivation tanh\nlayers 2 1\n",
                     "n.txt:3: expected 'output squared-error' or 'output softmax'");
    check_load_error("bad output kind", "backprop-network 1\nactivation tanh\noutput hinge\n",
                     "n.txt:3: expected 'squared-error' or 'softmax' after 'output'");
    sprintf(text, "%slayers 2\n", good_header);
    check_load_error("one layer only", text, "n.txt:4: expected 'layers' followed by 2 to 16 unit counts");
    sprintf(text, "%slayers 2 0 1\n", good_header);
    check_load_error("layer size 0", text, "n.txt:4: expected a whole number from 1 to 4096 as a layer size, found '0'");
    sprintf(text, "%slayers 2 x\n", good_header);
    check_load_error("layer size not a number", text, "n.txt:4: expected a whole number from 1 to 4096 as a layer size, found 'x'");
    sprintf(text, "%slayers 2 1\nunit 1 1\nbias 0.5\nweight 1\n", good_header);
    check_load_error("missing weight", text, "n.txt:8: expected 'weight NUMBER'");
    sprintf(text, "%slayers 2 1\nunit 1 2\n", good_header);
    check_load_error("wrong unit number", text, "n.txt:5: expected 'unit 1 1'");
    sprintf(text, "%slayers 2 1\nunit 1 1\nbias abc\n", good_header);
    check_load_error("bias not a number", text, "n.txt:6: expected a number after 'bias', found 'abc'");
    sprintf(text, "%slayers 2 1\nunit 1 1\nbias 0\nweight nan\n", good_header);
    check_load_error("weight nan", text, "n.txt:7: expected a number after 'weight', found 'nan'");
    sprintf(text, "%slayers 1 1\nunit 1 1\nbias 0\nweight 1\nweight 2\n", good_header);
    check_load_error("extra content", text, "n.txt:8: expected the end of the file after the last weight");
    sprintf(text, "%slayers 1 1\nunit 1 1\nbias 0\nweight 1\n", "backprop-network 1\nactivation sigmoid\noutput softmax\n");
    check_load_error("softmax with one output", text,
                     "n.txt:4: expected a network of at most 2000000 weights (and 2 or more outputs for softmax)");
    sprintf(text, "%slayers 1 1\nunit 1 1\nbias 0\nweight 1\n", good_header);
    network = network_load_from_string(text, "n.txt", error_text, sizeof(error_text));
    check_true("a correct small file loads", network != NULL);
    if (network != NULL) {
        check_number("loaded weight", 1.0, network_weight(network, 1, 0, 0));
        network_free(network);
    }
    network = network_load("no/such/net.txt", error_text, sizeof(error_text));
    check_true("missing network file gives NULL", network == NULL);
    check_text("missing network file message", "cannot open no/such/net.txt", error_text);
}

static void test_create_shapes(void)
{
    size_t layer_sizes[NETWORK_MAX_LAYERS + 1];
    size_t layer;
    Network *network;

    layer_sizes[0] = 2;
    layer_sizes[1] = 0;
    layer_sizes[2] = 1;
    check_true("a layer of 0 units is refused",
               network_create(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR) == NULL);
    check_true("one layer is refused",
               network_create(layer_sizes, 1, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR) == NULL);
    for (layer = 0; layer < NETWORK_MAX_LAYERS + 1; layer++) {
        layer_sizes[layer] = 2;
    }
    check_true("too many layers are refused",
               network_create(layer_sizes, NETWORK_MAX_LAYERS + 1, NETWORK_ACTIVATION_SIGMOID,
                              NETWORK_OUTPUT_SQUARED_ERROR) == NULL);
    network = network_create(layer_sizes, NETWORK_MAX_LAYERS, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR);
    check_true("the largest number of layers works", network != NULL);
    network_free(network);
    layer_sizes[0] = NETWORK_MAX_UNITS_PER_LAYER;
    layer_sizes[1] = NETWORK_MAX_UNITS_PER_LAYER;
    layer_sizes[2] = NETWORK_MAX_UNITS_PER_LAYER;
    check_true("too many weights are refused",
               network_create(layer_sizes, 3, NETWORK_ACTIVATION_SIGMOID, NETWORK_OUTPUT_SQUARED_ERROR) == NULL);
    network_free(NULL);
}

static void test_classify_and_accessors(void)
{
    Network *network = known_network(NETWORK_ACTIVATION_SIGMOID);
    double inputs[2];

    inputs[0] = 1.0;
    inputs[1] = 0.0;
    check_whole("layer count", 3, network_layer_count(network));
    check_whole("input count", 2, network_input_count(network));
    check_whole("output count", 1, network_output_count(network));
    check_whole("weight count of 2-2-1", 6, network_weight_count(network));
    check_whole("parameter count of 2-2-1", 9, network_parameter_count(network));
    check_number("out-of-range weight reads 0", 0.0, network_weight(network, 5, 0, 0));
    check_true("out-of-range weight write is refused", !network_set_weight(network, 1, 9, 0, 1.0));
    check_whole("classify: output 0.448 is below the middle", 0, (unsigned long)network_classify(network, inputs, 2));
    check_true("classify rejects a wrong input count", network_classify(network, inputs, 3) == -1);
    check_number("sigmoid threshold", 0.5, network_output_threshold(network));
    network_free(network);
}

/* ------------------------------------------------------------------ */

int main(void)
{
    test_rng_known_values();
    test_seed_rng_helper();
    test_forward_known_weights();
    test_single_update_with_momentum();
    test_gradient_check();
    test_update_follows_the_gradient();
    test_softmax_outputs();
    test_softmax_logistic_regression_on_digits();
    test_create_shapes();
    test_classify_and_accessors();
    test_xor_default_seed();
    test_xor_stuck_seed_terminates();
    test_xor_sweep();
    test_and_with_no_hidden_layer();
    test_encoder();
    test_digits();
    test_same_seed_same_result();
    test_stopping_rules_and_epoch_callback();
    test_divergence_gives_no_nan();
    test_trace();
    test_old_data_files_still_load();
    test_multi_output_numeric_format();
    test_multi_output_image_format();
    test_malformed_datasets();
    test_save_load_round_trip();
    test_loaded_network_gives_same_answers();
    test_malformed_network_files();

    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    if (failed_check_count > 0) {
        return 1;
    }
    return 0;
}
