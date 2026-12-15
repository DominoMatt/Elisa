/* Self-contained tests for the ADALINE engine and the filter demo. No
 * framework: each check prints PASS or FAIL, and the exit status is
 * non-zero if any failed. Run from the project root so the data/ paths
 * resolve. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "adaline.h"
#include "dataset.h"
#include "file_util.h"
#include "filter_demo.h"
#include "rng.h"

#define INITIAL_WEIGHT_RANGE 0.05
#define SEED_COUNT_FOR_GATES 10
#define SMALL_RATE 0.02
#define SAVED_WEIGHTS_PATH "build/test_weights.txt"
#define MAX_RECORDED_EPOCHS 1000
#define MAX_TRACE_LINES 64
#define TRACE_LINE_SIZE 2100
#define HEAVY_TEST_MINIMUM_CORRECT 10
#define FILTER_MINIMUM_IMPROVEMENT_FACTOR 5.0
#define FILTER_SUMMARY_SAMPLES 500
#define FILTER_TAP_TOLERANCE 0.1
#define LEAST_SQUARES_TOLERANCE 0.2
#define XOR_WEIGHT_LIMIT 0.2
#define HUGE_RATE 1e300
#define DIVERGENT_RATE 1.5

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

static void check_whole(const char *test_name, unsigned long expected, unsigned long actual)
{
    char expected_text[64];
    char actual_text[64];

    sprintf(expected_text, "%lu", expected);
    sprintf(actual_text, "%lu", actual);
    report_check(test_name, expected == actual, expected_text, actual_text);
}

static int text_contains(const char *text, const char *part)
{
    return strstr(text, part) != NULL;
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

static int number_is_finite(double value)
{
    double difference_with_itself = value - value;

    return value == value && difference_with_itself == 0.0;
}

static int adaline_is_finite(const Adaline *adaline)
{
    size_t weight_index;

    if (!number_is_finite(adaline_bias(adaline))) {
        return 0;
    }
    for (weight_index = 0; weight_index < adaline_input_count(adaline); weight_index++) {
        if (!number_is_finite(adaline_weight(adaline, weight_index))) {
            return 0;
        }
    }
    return 1;
}

static double *targets_for(const Dataset *dataset)
{
    double *targets = (double *)malloc(dataset->example_count * sizeof(double));

    adaline_labels_to_targets(dataset->targets, targets, dataset->example_count);
    return targets;
}

/* What the epoch callback saw. */
typedef struct {
    double mse_values[MAX_RECORDED_EPOCHS];
    size_t epoch_count;
} EpochRecord;

static void record_epoch(size_t epoch_number, double mean_squared_error, void *user_data)
{
    EpochRecord *record = (EpochRecord *)user_data;

    (void)epoch_number;
    if (record->epoch_count < MAX_RECORDED_EPOCHS) {
        record->mse_values[record->epoch_count] = mean_squared_error;
    }
    record->epoch_count = record->epoch_count + 1;
}

/* Trains a fresh ADALINE on a dataset the way main.c does, with the
 * given settings (the shuffle generator is added when shuffle is 1). */
static Adaline *train_on(const Dataset *dataset,
                         unsigned long seed,
                         AdalineTrainSettings *settings,
                         int shuffle,
                         AdalineTrainResult *result)
{
    Adaline *adaline = adaline_create(dataset->input_count);
    double *targets = targets_for(dataset);
    Rng rng;

    rng_seed(&rng, seed);
    adaline_randomize(adaline, &rng, INITIAL_WEIGHT_RANGE);
    if (shuffle) {
        settings->shuffle_rng = &rng;
    }
    adaline_train(adaline, dataset->inputs, targets, dataset->example_count,
                  dataset->input_count, settings, result);
    settings->shuffle_rng = NULL;
    free(targets);
    return adaline;
}

static size_t count_correct(const Adaline *adaline, const Dataset *dataset)
{
    size_t example_index;
    size_t correct_count = 0;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = adaline_classify(adaline, inputs, dataset->input_count);
        int answer_label = adaline_label_from_answer(answer);

        if (answer_label == dataset->targets[example_index]) {
            correct_count = correct_count + 1;
        }
    }
    return correct_count;
}

/* ------------------------------------------------------------------ */
/* Net output, classes, labels                                          */
/* ------------------------------------------------------------------ */

static Adaline *make_example_adaline(void)
{
    Adaline *adaline = adaline_create(2);

    adaline_set_weight(adaline, 0, 0.5);
    adaline_set_weight(adaline, 1, -0.25);
    adaline_set_bias(adaline, 0.25);
    return adaline;
}

static void test_net_and_classify(void)
{
    Adaline *adaline = make_example_adaline();
    double positive_inputs[2];
    double negative_inputs[2];
    double zero_inputs[2];
    double net = 0.0;
    int net_is_valid;

    positive_inputs[0] = 1.0;
    positive_inputs[1] = 0.5;
    negative_inputs[0] = -1.0;
    negative_inputs[1] = 1.0;
    zero_inputs[0] = 0.0;
    zero_inputs[1] = 1.0;
    net_is_valid = adaline_net(adaline, positive_inputs, 2, &net);
    check_true("net is accepted", net_is_valid);
    check_number("net = bias + w.x", 0.625, net);
    adaline_net(adaline, negative_inputs, 2, &net);
    check_number("net can be negative", -0.5, net);
    check_whole("classify gives +1 for a positive net", 1, (unsigned long)adaline_classify(adaline, positive_inputs, 2));
    check_true("classify gives -1 for a negative net", adaline_classify(adaline, negative_inputs, 2) == -1);
    adaline_net(adaline, zero_inputs, 2, &net);
    check_number("net of exactly zero", 0.0, net);
    check_whole("classify gives +1 for a net of exactly 0", 1, (unsigned long)adaline_classify(adaline, zero_inputs, 2));
    check_true("net rejects a wrong input count", !adaline_net(adaline, positive_inputs, 3, &net));
    check_whole("classify gives 0 for a wrong input count", 0, (unsigned long)adaline_classify(adaline, positive_inputs, 1));
    check_whole("input count", 2, (unsigned long)adaline_input_count(adaline));
    check_number("weight out of range reads as 0", 0.0, adaline_weight(adaline, 2));
    check_true("set_weight out of range fails", !adaline_set_weight(adaline, 2, 1.0));
    adaline_free(adaline);
    check_true("zero inputs gives NULL", adaline_create(0) == NULL);
    check_true("too many inputs gives NULL", adaline_create(ADALINE_MAX_INPUTS + 1) == NULL);
}

static void test_label_mapping(void)
{
    int labels[4];
    double targets[4];
    int all_valid;

    labels[0] = 0;
    labels[1] = 1;
    labels[2] = 1;
    labels[3] = 0;
    all_valid = adaline_labels_to_targets(labels, targets, 4);
    check_true("valid labels are accepted", all_valid);
    check_number("label 0 becomes -1", -1.0, targets[0]);
    check_number("label 1 becomes +1", 1.0, targets[1]);
    check_number("label 1 becomes +1 (again)", 1.0, targets[2]);
    check_number("label 0 becomes -1 (again)", -1.0, targets[3]);
    labels[2] = 2;
    check_true("an invalid label is rejected", !adaline_labels_to_targets(labels, targets, 4));
    check_whole("answer +1 maps back to label 1", 1, (unsigned long)adaline_label_from_answer(1));
    check_whole("answer -1 maps back to label 0", 0, (unsigned long)adaline_label_from_answer(-1));
}

/* ------------------------------------------------------------------ */
/* The delta rule and the MSE                                           */
/* ------------------------------------------------------------------ */

static void test_single_training_step(void)
{
    Adaline *adaline = make_example_adaline();
    double inputs[2];
    double error_value = 0.0;
    double expected_error;
    double expected_step;
    double expected_weight_one;
    double expected_weight_two;
    double expected_bias;
    int update_result;

    inputs[0] = 1.0;
    inputs[1] = 0.5;

    /* net = 0.625, target -1: error -1.625, rate 0.5, step -0.8125. */
    update_result = adaline_train_example(adaline, inputs, 2, -1.0, 0.5, &error_value);
    check_whole("an update reports success", 1, (unsigned long)update_result);
    check_number("the error is target - net", -1.625, error_value);
    check_number("w1 += rate * error * x1", -0.3125, adaline_weight(adaline, 0));
    check_number("w2 += rate * error * x2", -0.65625, adaline_weight(adaline, 1));
    check_number("bias += rate * error", -0.5625, adaline_bias(adaline));

    /* A second example, computed with the same formula. The answer is
     * already right (target +1 would need net >= 0, here net is below
     * 0) and the rule still moves the weights: it learns from how wrong
     * it was, not just whether it was wrong. */
    expected_error = 1.0 - (adaline_bias(adaline) + adaline_weight(adaline, 0) * 1.0
                            + adaline_weight(adaline, 1) * 0.5);
    expected_step = 0.25 * expected_error;
    expected_weight_one = adaline_weight(adaline, 0) + expected_step * 1.0;
    expected_weight_two = adaline_weight(adaline, 1) + expected_step * 0.5;
    expected_bias = adaline_bias(adaline) + expected_step;
    adaline_train_example(adaline, inputs, 2, 1.0, 0.25, &error_value);
    check_number("second error is target - net", expected_error, error_value);
    check_number("w1 after the second update", expected_weight_one, adaline_weight(adaline, 0));
    check_number("w2 after the second update", expected_weight_two, adaline_weight(adaline, 1));
    check_number("bias after the second update", expected_bias, adaline_bias(adaline));
    adaline_free(adaline);

    adaline = make_example_adaline();
    adaline_train_example(adaline, inputs, 2, 0.625, 0.5, &error_value);
    check_number("a perfect answer has error 0", 0.0, error_value);
    check_number("a perfect answer changes nothing (w1)", 0.5, adaline_weight(adaline, 0));
    check_number("a perfect answer changes nothing (bias)", 0.25, adaline_bias(adaline));
    adaline_free(adaline);
}

static void test_bad_training_arguments(void)
{
    Adaline *adaline = make_example_adaline();
    double inputs[3];
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    double targets[1];

    inputs[0] = 1.0;
    inputs[1] = 1.0;
    inputs[2] = 1.0;
    targets[0] = 1.0;
    check_whole("train_example rejects a wrong input count", 0,
                (unsigned long)adaline_train_example(adaline, inputs, 3, 1.0, 0.1, NULL));
    check_whole("train_example rejects a rate of 0", 0,
                (unsigned long)adaline_train_example(adaline, inputs, 2, 1.0, 0.0, NULL));
    check_whole("train_example rejects a negative rate", 0,
                (unsigned long)adaline_train_example(adaline, inputs, 2, 1.0, -0.1, NULL));
    check_number("a rejected update changes nothing", 0.5, adaline_weight(adaline, 0));

    adaline_default_train_settings(&settings);
    check_true("train rejects a wrong input count",
               !adaline_train(adaline, inputs, targets, 1, 3, &settings, &result));
    check_true("train rejects zero examples",
               !adaline_train(adaline, inputs, targets, 0, 2, &settings, &result));
    settings.learning_rate = 0.0;
    check_true("train rejects a rate of 0",
               !adaline_train(adaline, inputs, targets, 1, 2, &settings, &result));
    adaline_default_train_settings(&settings);
    settings.max_epochs = 0;
    check_true("train rejects 0 epochs",
               !adaline_train(adaline, inputs, targets, 1, 2, &settings, &result));
    adaline_default_train_settings(&settings);
    settings.patience_epochs = 0;
    check_true("train rejects a patience of 0",
               !adaline_train(adaline, inputs, targets, 1, 2, &settings, &result));
    check_number("rejected training changes nothing", 0.5, adaline_weight(adaline, 0));
    adaline_free(adaline);
}

static void test_mean_squared_error(void)
{
    Adaline *adaline = adaline_create(2);
    double inputs[8];
    double targets[4];
    double mse = -1.0;
    int mse_is_valid;

    inputs[0] = 0.0; inputs[1] = 0.0;
    inputs[2] = 0.0; inputs[3] = 1.0;
    inputs[4] = 1.0; inputs[5] = 0.0;
    inputs[6] = 1.0; inputs[7] = 1.0;
    targets[0] = -1.0;
    targets[1] = -1.0;
    targets[2] = -1.0;
    targets[3] = 1.0;

    /* net is -1.5, -0.5, -0.5, +0.5: every error is +-0.5. */
    adaline_set_weight(adaline, 0, 1.0);
    adaline_set_weight(adaline, 1, 1.0);
    adaline_set_bias(adaline, -1.5);
    mse_is_valid = adaline_mean_squared_error(adaline, inputs, targets, 4, 2, &mse);
    check_true("mse is accepted", mse_is_valid);
    check_number("mse of the AND least-squares line", 0.25, mse);

    /* All weights 0: every net is 0, so the errors are the targets. */
    adaline_set_weight(adaline, 0, 0.0);
    adaline_set_weight(adaline, 1, 0.0);
    adaline_set_bias(adaline, 0.0);
    adaline_mean_squared_error(adaline, inputs, targets, 4, 2, &mse);
    check_number("mse with all weights 0 is 1", 1.0, mse);

    /* A line that fits every target exactly: net -1, -1, -1, +1 is not
     * linear, so use a single example per check instead. */
    adaline_set_bias(adaline, -1.0);
    adaline_mean_squared_error(adaline, inputs, targets, 1, 2, &mse);
    check_number("mse of a perfect fit is 0", 0.0, mse);
    adaline_mean_squared_error(adaline, inputs + 6, targets + 3, 1, 2, &mse);
    check_number("mse of one example, error 2, is 4", 4.0, mse);
    check_true("mse rejects zero examples", !adaline_mean_squared_error(adaline, inputs, targets, 0, 2, &mse));
    check_true("mse rejects a wrong input count", !adaline_mean_squared_error(adaline, inputs, targets, 4, 3, &mse));
    adaline_free(adaline);
}

/* ------------------------------------------------------------------ */
/* Learning gates                                                       */
/* ------------------------------------------------------------------ */

static void check_gate_is_learned(const char *gate_name, const char *path)
{
    Dataset *dataset = load_dataset_or_report(path);
    unsigned long seed;
    int all_seeds_learned = 1;
    int all_seeds_stopped_cleanly = 1;
    char test_name[128];

    if (dataset == NULL) {
        return;
    }
    for (seed = 1; seed <= SEED_COUNT_FOR_GATES; seed++) {
        AdalineTrainSettings settings;
        AdalineTrainResult result;
        Adaline *adaline;
        size_t correct_count;

        adaline_default_train_settings(&settings);
        adaline = train_on(dataset, seed, &settings, 1, &result);
        correct_count = count_correct(adaline, dataset);
        if (correct_count != dataset->example_count) {
            all_seeds_learned = 0;
        }
        if (result.stop_reason == ADALINE_STOPPED_BY_DIVERGENCE) {
            all_seeds_stopped_cleanly = 0;
        }
        adaline_free(adaline);
    }
    sprintf(test_name, "%s is learned with every seed", gate_name);
    check_true(test_name, all_seeds_learned);
    sprintf(test_name, "%s training never diverges", gate_name);
    check_true(test_name, all_seeds_stopped_cleanly);
    dataset_free(dataset);
}

static void test_linearly_separable_gates(void)
{
    check_gate_is_learned("AND", "data/and.txt");
    check_gate_is_learned("OR", "data/or.txt");
    check_gate_is_learned("NAND", "data/nand.txt");
}

static void check_mse_never_rises(const char *gate_name, const char *path)
{
    Dataset *dataset = load_dataset_or_report(path);
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    EpochRecord record;
    Adaline *adaline;
    size_t epoch_index;
    int never_rises = 1;
    char test_name[128];

    if (dataset == NULL) {
        return;
    }
    record.epoch_count = 0;
    adaline_default_train_settings(&settings);
    settings.learning_rate = SMALL_RATE;
    settings.epoch_function = record_epoch;
    settings.epoch_user_data = &record;
    adaline = train_on(dataset, 1, &settings, 0, &result);
    for (epoch_index = 1; epoch_index < record.epoch_count && epoch_index < MAX_RECORDED_EPOCHS; epoch_index++) {
        if (record.mse_values[epoch_index] > record.mse_values[epoch_index - 1]) {
            never_rises = 0;
        }
    }
    sprintf(test_name, "%s: the MSE never rises at a small rate", gate_name);
    check_true(test_name, never_rises);
    sprintf(test_name, "%s: the MSE ends below where it started", gate_name);
    check_true(test_name, result.final_mse < result.initial_mse);
    adaline_free(adaline);
    dataset_free(dataset);
}

static void test_mse_is_non_increasing(void)
{
    check_mse_never_rises("AND", "data/and.txt");
    check_mse_never_rises("OR", "data/or.txt");
    check_mse_never_rises("NAND", "data/nand.txt");
}

static void test_and_lands_on_the_least_squares_line(void)
{
    Dataset *dataset = load_dataset_or_report("data/and.txt");
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    Adaline *adaline;

    if (dataset == NULL) {
        return;
    }
    adaline_default_train_settings(&settings);
    settings.learning_rate = SMALL_RATE;
    adaline = train_on(dataset, 1, &settings, 1, &result);

    /* The least-squares fit to the targets -1 -1 -1 +1 is net = x1 + x2 - 1.5. */
    check_true("AND: w1 is near 1", adaline_weight(adaline, 0) > 1.0 - LEAST_SQUARES_TOLERANCE
               && adaline_weight(adaline, 0) < 1.0 + LEAST_SQUARES_TOLERANCE);
    check_true("AND: w2 is near 1", adaline_weight(adaline, 1) > 1.0 - LEAST_SQUARES_TOLERANCE
               && adaline_weight(adaline, 1) < 1.0 + LEAST_SQUARES_TOLERANCE);
    check_true("AND: the bias is near -1.5", adaline_bias(adaline) > -1.5 - LEAST_SQUARES_TOLERANCE
               && adaline_bias(adaline) < -1.5 + LEAST_SQUARES_TOLERANCE);
    check_true("AND: the MSE is near its minimum 0.25", result.final_mse < 0.26);
    adaline_free(adaline);
    dataset_free(dataset);
}

/* ------------------------------------------------------------------ */
/* XOR, divergence and the stopping rules                               */
/* ------------------------------------------------------------------ */

static void test_xor_settles(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    Adaline *adaline;
    int weights_are_near_zero;

    if (dataset == NULL) {
        return;
    }
    adaline_default_train_settings(&settings);
    adaline = train_on(dataset, 1958, &settings, 1, &result);
    check_true("XOR is stopped by the no-improvement rule",
               result.stop_reason == ADALINE_STOPPED_BY_NO_IMPROVEMENT);
    check_true("XOR stops well before the epoch limit", result.epochs_run < settings.max_epochs);
    check_true("XOR accuracy stays below 100 percent", count_correct(adaline, dataset) < dataset->example_count);
    check_true("XOR MSE settles near 1", result.final_mse > 0.99 && result.final_mse < 1.01);
    weights_are_near_zero = adaline_weight(adaline, 0) > -XOR_WEIGHT_LIMIT
        && adaline_weight(adaline, 0) < XOR_WEIGHT_LIMIT
        && adaline_weight(adaline, 1) > -XOR_WEIGHT_LIMIT
        && adaline_weight(adaline, 1) < XOR_WEIGHT_LIMIT
        && adaline_bias(adaline) > -XOR_WEIGHT_LIMIT
        && adaline_bias(adaline) < XOR_WEIGHT_LIMIT;
    check_true("XOR weights stay near zero", weights_are_near_zero);
    adaline_free(adaline);
    dataset_free(dataset);
}

static void test_divergence_is_detected(void)
{
    Dataset *dataset = load_dataset_or_report("data/and.txt");
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    Adaline *adaline;

    if (dataset == NULL) {
        return;
    }
    adaline_default_train_settings(&settings);
    settings.learning_rate = DIVERGENT_RATE;
    adaline = train_on(dataset, 1958, &settings, 1, &result);
    check_true("rate 1.5 is detected as divergence", result.stop_reason == ADALINE_STOPPED_BY_DIVERGENCE);
    check_true("divergence stops early", result.epochs_run < settings.max_epochs);
    check_true("the MSE had grown", result.final_mse > result.initial_mse);
    check_true("the weights are finite after divergence", adaline_is_finite(adaline));
    adaline_free(adaline);

    settings.learning_rate = HUGE_RATE;
    adaline = train_on(dataset, 1958, &settings, 1, &result);
    check_true("a huge rate is detected as divergence", result.stop_reason == ADALINE_STOPPED_BY_DIVERGENCE);
    check_true("a huge rate stops at once", result.epochs_run <= 2);
    check_true("the weights are finite after a huge rate", adaline_is_finite(adaline));
    adaline_free(adaline);
    dataset_free(dataset);
}

static void test_other_stopping_rules(void)
{
    Dataset *dataset = load_dataset_or_report("data/letters_train.txt");
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    Adaline *adaline;

    if (dataset == NULL) {
        return;
    }
    adaline_default_train_settings(&settings);
    adaline = train_on(dataset, 1958, &settings, 1, &result);
    check_true("letters stop at the MSE tolerance", result.stop_reason == ADALINE_STOPPED_BY_TOLERANCE);
    check_true("the final MSE is within the tolerance", result.final_mse <= settings.mse_tolerance);
    adaline_free(adaline);

    adaline_default_train_settings(&settings);
    settings.max_epochs = 3;
    adaline = train_on(dataset, 1958, &settings, 1, &result);
    check_true("a low epoch limit is reported", result.stop_reason == ADALINE_STOPPED_BY_EPOCH_LIMIT);
    check_whole("the epoch limit is respected", 3, (unsigned long)result.epochs_run);
    adaline_free(adaline);
    dataset_free(dataset);
}

/* ------------------------------------------------------------------ */
/* Letters                                                              */
/* ------------------------------------------------------------------ */

static void test_letters_demo(void)
{
    Dataset *train_dataset = load_dataset_or_report("data/letters_train.txt");
    Dataset *test_dataset = load_dataset_or_report("data/letters_test.txt");
    Dataset *heavy_dataset = load_dataset_or_report("data/letters_test_heavy.txt");
    AdalineTrainSettings settings;
    AdalineTrainResult result;
    Adaline *adaline;

    if (train_dataset == NULL || test_dataset == NULL || heavy_dataset == NULL) {
        dataset_free(train_dataset);
        dataset_free(test_dataset);
        dataset_free(heavy_dataset);
        return;
    }
    check_whole("letters have 35 inputs", 35, (unsigned long)train_dataset->input_count);
    check_whole("the heavy test set has 35 inputs", 35, (unsigned long)heavy_dataset->input_count);
    adaline_default_train_settings(&settings);
    settings.learning_rate = 0.02;
    adaline = train_on(train_dataset, 1958, &settings, 1, &result);
    check_whole("training letters are all right", train_dataset->example_count,
                (unsigned long)count_correct(adaline, train_dataset));
    check_whole("noisy test letters are all right", test_dataset->example_count,
                (unsigned long)count_correct(adaline, test_dataset));
    check_true("most heavily noisy letters are right",
               count_correct(adaline, heavy_dataset) >= HEAVY_TEST_MINIMUM_CORRECT);
    adaline_free(adaline);
    dataset_free(train_dataset);
    dataset_free(test_dataset);
    dataset_free(heavy_dataset);
}

static void test_same_seed_same_result(void)
{
    Dataset *dataset = load_dataset_or_report("data/letters_train.txt");
    AdalineTrainSettings settings;
    AdalineTrainResult first_result;
    AdalineTrainResult second_result;
    Adaline *first;
    Adaline *second;
    size_t weight_index;
    int all_equal = 1;

    if (dataset == NULL) {
        return;
    }
    adaline_default_train_settings(&settings);
    first = train_on(dataset, 5, &settings, 1, &first_result);
    second = train_on(dataset, 5, &settings, 1, &second_result);
    for (weight_index = 0; weight_index < dataset->input_count; weight_index++) {
        if (adaline_weight(first, weight_index) != adaline_weight(second, weight_index)) {
            all_equal = 0;
        }
    }
    check_true("the same seed gives the same weights", all_equal);
    check_number("the same seed gives the same final MSE", first_result.final_mse, second_result.final_mse);
    check_whole("the same seed gives the same epoch count", first_result.epochs_run, second_result.epochs_run);
    adaline_free(first);
    adaline_free(second);
    dataset_free(dataset);
}

/* ------------------------------------------------------------------ */
/* Callbacks                                                            */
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
    }
    record->line_count = record->line_count + 1;
}

static void test_trace_and_epoch_callbacks(void)
{
    Adaline *adaline = make_example_adaline();
    TraceRecord trace_record;
    EpochRecord epoch_record;
    double inputs[2];
    double targets[1];
    AdalineTrainSettings settings;
    AdalineTrainResult result;

    inputs[0] = 1.0;
    inputs[1] = 0.5;
    targets[0] = 1.0;
    trace_record.line_count = 0;
    adaline_set_trace(adaline, record_trace_line, &trace_record);
    adaline_train_example(adaline, inputs, 2, 1.0, 0.5, NULL);
    check_whole("one update writes 3 trace lines", 3, (unsigned long)trace_record.line_count);
    if (trace_record.line_count >= 3) {
        check_true("trace line 1 shows the example and the error", text_contains(trace_record.lines[0], "inputs [1 0.5] target 1, net 0.625"));
        check_true("trace line 2 names the rule", text_contains(trace_record.lines[1], "weight += rate * error * input"));
        check_true("trace line 3 shows the new weights", text_contains(trace_record.lines[2], "weights now"));
    }
    adaline_set_trace(adaline, NULL, NULL);
    adaline_train_example(adaline, inputs, 2, 1.0, 0.5, NULL);
    check_whole("tracing can be switched off", 3, (unsigned long)trace_record.line_count);

    epoch_record.epoch_count = 0;
    adaline_default_train_settings(&settings);
    settings.max_epochs = 7;
    settings.mse_tolerance = 0.0;
    settings.min_improvement = 0.0;
    settings.epoch_function = record_epoch;
    settings.epoch_user_data = &epoch_record;
    adaline_train(adaline, inputs, targets, 1, 2, &settings, &result);
    check_whole("the epoch function is called once per epoch", result.epochs_run, (unsigned long)epoch_record.epoch_count);
    check_whole("training ran all 7 epochs", 7, (unsigned long)result.epochs_run);
    adaline_free(adaline);
}

/* ------------------------------------------------------------------ */
/* Adaptive filter                                                      */
/* ------------------------------------------------------------------ */

static void test_filter_demo(void)
{
    FilterDemoSettings settings;
    FilterDemo *demo;
    FilterDemo *same_demo;
    FilterDemo *other_demo;
    double corrupted_error;
    double cleaned_error;
    double improvement_factor;
    size_t summary_start = FILTER_DEMO_SAMPLE_COUNT - FILTER_SUMMARY_SAMPLES;
    size_t tap_index;
    int taps_are_close = 1;
    int signals_match = 1;
    size_t sample_index;

    settings.learning_rate = FILTER_DEMO_DEFAULT_RATE;
    settings.seed = RNG_DEFAULT_SEED;
    settings.trace_function = NULL;
    settings.trace_user_data = NULL;
    demo = filter_demo_run(&settings);
    check_true("the filter demo runs", demo != NULL);
    if (demo == NULL) {
        return;
    }
    check_true("the filter demo does not diverge", !demo->diverged);
    corrupted_error = filter_demo_rms_difference(demo, demo->corrupted, summary_start, FILTER_SUMMARY_SAMPLES);
    cleaned_error = filter_demo_rms_difference(demo, demo->cleaned, summary_start, FILTER_SUMMARY_SAMPLES);
    improvement_factor = corrupted_error / cleaned_error;
    check_true("the corrupted signal is far from the wanted one", corrupted_error > 0.5);
    check_true("the cleaned error is a lot smaller than the corrupted error",
               improvement_factor > FILTER_MINIMUM_IMPROVEMENT_FACTOR);
    for (tap_index = 0; tap_index < FILTER_DEMO_TAP_COUNT; tap_index++) {
        double difference = adaline_weight(demo->adaline, tap_index) - filter_demo_true_tap(tap_index);

        if (difference > FILTER_TAP_TOLERANCE || difference < -FILTER_TAP_TOLERANCE) {
            taps_are_close = 0;
        }
    }
    check_true("the learned taps are close to the true path", taps_are_close);

    same_demo = filter_demo_run(&settings);
    for (sample_index = 0; sample_index < FILTER_DEMO_SAMPLE_COUNT; sample_index++) {
        if (same_demo->cleaned[sample_index] != demo->cleaned[sample_index]) {
            signals_match = 0;
        }
    }
    check_true("the same seed gives the same signals", signals_match);
    settings.seed = 2;
    other_demo = filter_demo_run(&settings);
    check_true("another seed gives other signals", other_demo->corrupted[10] != demo->corrupted[10]);
    filter_demo_free(other_demo);
    filter_demo_free(same_demo);
    filter_demo_free(demo);

    settings.learning_rate = 3.0;
    demo = filter_demo_run(&settings);
    check_true("a too-high filter rate is detected", demo != NULL && demo->diverged);
    check_true("the filter weights stay finite after divergence", demo != NULL && adaline_is_finite(demo->adaline));
    filter_demo_free(demo);
    settings.learning_rate = 0.0;
    check_true("a filter rate of 0 is rejected", filter_demo_run(&settings) == NULL);
}

/* ------------------------------------------------------------------ */
/* Saving and loading weights                                           */
/* ------------------------------------------------------------------ */

static void test_save_load_round_trip(void)
{
    char error_text[ADALINE_ERROR_TEXT_SIZE];
    Adaline *original = adaline_create(7);
    Adaline *loaded;
    Rng rng;
    size_t weight_index;
    int all_weights_equal = 1;
    int saved;

    rng_seed(&rng, 99);
    adaline_randomize(original, &rng, 3.0);
    adaline_set_weight(original, 3, 0.1);
    adaline_set_weight(original, 4, -1.0 / 3.0);
    saved = adaline_save_weights(original, SAVED_WEIGHTS_PATH, error_text, sizeof(error_text));
    check_true("weights are saved", saved);
    loaded = adaline_load_weights(SAVED_WEIGHTS_PATH, error_text, sizeof(error_text));
    if (loaded == NULL) {
        check_text("weights are loaded", "", error_text);
        adaline_free(original);
        return;
    }
    check_whole("loaded input count", 7, (unsigned long)adaline_input_count(loaded));
    check_number("loaded bias is exactly the saved bias", adaline_bias(original), adaline_bias(loaded));
    for (weight_index = 0; weight_index < 7; weight_index++) {
        if (adaline_weight(original, weight_index) != adaline_weight(loaded, weight_index)) {
            all_weights_equal = 0;
        }
    }
    check_true("loaded weights are exactly the saved weights", all_weights_equal);
    adaline_free(loaded);
    adaline_free(original);
}

static void check_weights_error(const char *test_name, const char *text, const char *expected_error)
{
    char error_text[ADALINE_ERROR_TEXT_SIZE];
    Adaline *adaline = adaline_load_weights_from_string(text, "w.txt", error_text, sizeof(error_text));

    if (adaline != NULL) {
        adaline_free(adaline);
        check_text(test_name, expected_error, "(loaded without error)");
        return;
    }
    check_text(test_name, expected_error, error_text);
}

static void test_malformed_weights(void)
{
    char error_text[ADALINE_ERROR_TEXT_SIZE];
    Adaline *adaline;

    adaline = adaline_load_weights_from_string(
        "; fine\nadaline-weights 1\ninputs 2\nbias 0.5\nweight 1\nweight -2\n", "w.txt",
        error_text, sizeof(error_text));
    check_true("a well-formed weights file loads", adaline != NULL);
    if (adaline != NULL) {
        check_number("hand-written weight 2", -2.0, adaline_weight(adaline, 1));
        adaline_free(adaline);
    }
    check_weights_error("empty weights file", "",
                        "w.txt:1: expected 'adaline-weights 1' but the file has no content");
    check_weights_error("wrong header", "hello 1\n", "w.txt:1: expected 'adaline-weights 1'");
    check_weights_error("a perceptron weights file is not accepted", "perceptron-weights 1\n",
                        "w.txt:1: expected 'adaline-weights 1'");
    check_weights_error("wrong version", "adaline-weights 2\n",
                        "w.txt:1: expected version 1, found '2'");
    check_weights_error("missing inputs line", "adaline-weights 1\nbias 0\n",
                        "w.txt:2: expected 'inputs N'");
    check_weights_error("bad input count", "adaline-weights 1\ninputs two\n",
                        "w.txt:2: expected a whole number from 1 to 4096 after 'inputs', found 'two'");
    check_weights_error("zero inputs", "adaline-weights 1\ninputs 0\n",
                        "w.txt:2: expected a whole number from 1 to 4096 after 'inputs', found '0'");
    check_weights_error("bad bias", "adaline-weights 1\ninputs 1\nbias abc\nweight 1\n",
                        "w.txt:3: expected a number after 'bias', found 'abc'");
    check_weights_error("nan weight", "adaline-weights 1\ninputs 1\nbias 0\nweight nan\n",
                        "w.txt:4: expected a number after 'weight', found 'nan'");
    check_weights_error("too few weights", "adaline-weights 1\ninputs 2\nbias 0\nweight 1\n",
                        "w.txt:5: expected 'weight NUMBER'");
    check_weights_error("too many weights", "adaline-weights 1\ninputs 1\nbias 0\nweight 1\nweight 2\n",
                        "w.txt:5: expected the end of the file after the last weight");
    adaline = adaline_load_weights("no/such/weights.txt", error_text, sizeof(error_text));
    check_true("missing weights file gives NULL", adaline == NULL);
    check_text("missing weights file message", "cannot open no/such/weights.txt", error_text);
    adaline = adaline_create(1);
    check_true("saving to an impossible path fails",
               !adaline_save_weights(adaline, "no/such/dir/w.txt", error_text, sizeof(error_text)));
    check_text("save failure message", "cannot write no/such/dir/w.txt", error_text);
    adaline_free(adaline);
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
}

static void test_rng_zero_seed_and_ranges(void)
{
    Rng rng;
    Rng zero_rng;
    Rng fallback_rng;
    int all_units_in_range = 1;
    int all_ranges_in_range = 1;
    int all_below_in_range = 1;
    int index;

    rng_seed(&zero_rng, 0);
    check_whole("rng seed 0 uses the non-zero fallback", 3777279546UL, rng_next(&zero_rng));
    rng_seed(&fallback_rng, 0x2545F491UL);
    rng_seed(&zero_rng, 0);
    check_whole("rng seed 0 equals the fallback seed", rng_next(&fallback_rng), rng_next(&zero_rng));

    rng_seed(&rng, RNG_DEFAULT_SEED);
    for (index = 0; index < 1000; index++) {
        double unit_value = rng_next_unit(&rng);
        double ranged_value = rng_next_range(&rng, -0.5, 0.5);
        size_t below_value = rng_next_below(&rng, 7);

        if (unit_value < 0.0 || unit_value >= 1.0) {
            all_units_in_range = 0;
        }
        if (ranged_value < -0.5 || ranged_value >= 0.5) {
            all_ranges_in_range = 0;
        }
        if (below_value >= 7) {
            all_below_in_range = 0;
        }
    }
    check_true("rng_next_unit stays in [0, 1)", all_units_in_range);
    check_true("rng_next_range stays in [low, high)", all_ranges_in_range);
    check_true("rng_next_below stays below the bound", all_below_in_range);
    check_whole("rng_next_below(0) is 0", 0, (unsigned long)rng_next_below(&rng, 0));
}

/* ------------------------------------------------------------------ */
/* Datasets                                                             */
/* ------------------------------------------------------------------ */

static void test_dataset_parsing(void)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *numeric_dataset;
    Dataset *image_dataset;

    numeric_dataset = dataset_load_from_string("; comment\n\n0 0.5 1 ; trailing\n1 -2 0\n", "n.txt",
                                               error_text, sizeof(error_text));
    check_true("numeric rows load", numeric_dataset != NULL);
    if (numeric_dataset != NULL) {
        check_whole("numeric example count", 2, (unsigned long)numeric_dataset->example_count);
        check_whole("numeric input count", 2, (unsigned long)numeric_dataset->input_count);
        check_number("numeric value", 0.5, dataset_example_inputs(numeric_dataset, 0)[1]);
        check_whole("numeric target", 0, (unsigned long)numeric_dataset->targets[1]);
        check_true("numeric data is not an image", !dataset_is_image(numeric_dataset));
        check_true("example index out of range gives NULL", dataset_example_inputs(numeric_dataset, 2) == NULL);
        dataset_free(numeric_dataset);
    }

    image_dataset = dataset_load_from_string("image 3 2\nexample A 1\n#.#\n.#.\nexample B 0\n...\n###\n", "i.txt",
                                             error_text, sizeof(error_text));
    check_true("image examples load", image_dataset != NULL);
    if (image_dataset != NULL) {
        check_whole("image example count", 2, (unsigned long)image_dataset->example_count);
        check_whole("image input count is width * height", 6, (unsigned long)image_dataset->input_count);
        check_true("image data is an image", dataset_is_image(image_dataset));
        check_number("ink is 1", 1.0, dataset_example_inputs(image_dataset, 0)[2]);
        check_number("blank is 0", 0.0, dataset_example_inputs(image_dataset, 0)[1]);
        check_number("second row is read after the first", 1.0, dataset_example_inputs(image_dataset, 0)[4]);
        check_text("image example name", "B", image_dataset->names[1]);
        check_text("name for target 1", "A", dataset_name_for_target(image_dataset, 1));
        dataset_free(image_dataset);
    }
}

static void check_dataset_error(const char *test_name, const char *text, const char *expected_error)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset = dataset_load_from_string(text, "d.txt", error_text, sizeof(error_text));

    if (dataset != NULL) {
        dataset_free(dataset);
        check_text(test_name, expected_error, "(loaded without error)");
        return;
    }
    check_text(test_name, expected_error, error_text);
}

static void test_malformed_datasets(void)
{
    char error_text[DATASET_ERROR_TEXT_SIZE];
    Dataset *dataset;

    check_dataset_error("empty data file", "; nothing\n",
                        "d.txt:2: expected at least one example, found an empty file");
    check_dataset_error("a single number per row", "5\n",
                        "d.txt:1: expected inputs followed by a target, or 'image WIDTH HEIGHT', found '5'");
    check_dataset_error("row length changes", "0 0 0\n1 1\n",
                        "d.txt:2: expected 2 inputs and a target (3 numbers), found 2");
    check_dataset_error("not a number", "0 x 1\n", "d.txt:1: expected a number, found 'x'");
    check_dataset_error("target not 0 or 1", "0 0 2\n", "d.txt:1: expected target 0 or 1, found '2'");
    check_dataset_error("bad image header", "image 5\n",
                        "d.txt:1: expected 'image WIDTH HEIGHT' with both from 1 to 64");
    check_dataset_error("image without examples", "image 2 2\n", "d.txt:2: expected at least one example");
    check_dataset_error("missing example line", "image 2 2\n##\n##\n",
                        "d.txt:2: expected 'example NAME TARGET', found '##'");
    check_dataset_error("bad image target", "image 2 1\nexample A 7\n##\n",
                        "d.txt:2: expected target 0 or 1, found '7'");
    check_dataset_error("short image row", "image 3 1\nexample A 1\n##\n",
                        "d.txt:3: expected a row of 3 characters '#' or '.', found 2");
    check_dataset_error("bad pixel", "image 3 1\nexample A 1\n#x#\n",
                        "d.txt:3: expected '#' or '.', found 'x'");
    check_dataset_error("image cut short", "image 2 2\nexample A 1\n##\n",
                        "d.txt:4: expected image row 2 of 2, found the end of the file");
    dataset = dataset_load("no/such/data.txt", error_text, sizeof(error_text));
    check_true("missing data file gives NULL", dataset == NULL);
    check_text("missing data file message", "cannot open no/such/data.txt", error_text);
}

static void test_file_util_numbers(void)
{
    double value = 0.0;

    check_true("parse 1.5", file_util_parse_double("1.5", &value));
    check_number("parsed value", 1.5, value);
    check_true("parse rejects text", !file_util_parse_double("abc", &value));
    check_true("parse rejects trailing text", !file_util_parse_double("1.5x", &value));
    check_true("parse rejects nan", !file_util_parse_double("nan", &value));
    check_true("parse rejects inf", !file_util_parse_double("inf", &value));
    check_true("parse rejects empty text", !file_util_parse_double("", &value));
}


/* ------------------------------------------------------------------ */

int main(void)
{
    test_rng_known_values();
    test_rng_zero_seed_and_ranges();
    test_net_and_classify();
    test_label_mapping();
    test_single_training_step();
    test_bad_training_arguments();
    test_mean_squared_error();
    test_linearly_separable_gates();
    test_mse_is_non_increasing();
    test_and_lands_on_the_least_squares_line();
    test_xor_settles();
    test_divergence_is_detected();
    test_other_stopping_rules();
    test_letters_demo();
    test_same_seed_same_result();
    test_trace_and_epoch_callbacks();
    test_filter_demo();
    test_save_load_round_trip();
    test_malformed_weights();
    test_dataset_parsing();
    test_malformed_datasets();
    test_file_util_numbers();

    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    if (failed_check_count > 0) {
        return 1;
    }
    return 0;
}
