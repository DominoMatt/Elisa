/* Self-contained tests for the perceptron engine. No framework: each check
 * prints PASS or FAIL, and the exit status is non-zero if any failed.
 * Run from the project root so the data/ paths resolve. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "file_util.h"
#include "perceptron.h"
#include "rng.h"

#define TRAIN_RATE 0.1
#define MAX_EPOCHS_FOR_GATES 100
#define INITIAL_WEIGHT_RANGE 0.05
#define SEED_COUNT_FOR_GATES 20
#define XOR_EPOCH_LIMIT 250
#define SAVED_WEIGHTS_PATH "build/test_weights.txt"
#define MAX_TRACE_LINES 64
#define TRACE_LINE_SIZE 2100
#define WRONG_SIZE_TOO_SMALL 1
#define WRONG_SIZE_TOO_BIG 3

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

/* Trains a fresh perceptron on a dataset the way main.c does. */
static Perceptron *train_on(const Dataset *dataset,
                            unsigned long seed,
                            size_t max_epochs,
                            PerceptronTrainResult *result)
{
    Perceptron *perceptron = perceptron_create(dataset->input_count);
    Rng rng;
    PerceptronTrainSettings settings;

    rng_seed(&rng, seed);
    perceptron_randomize(perceptron, &rng, INITIAL_WEIGHT_RANGE);
    settings.learning_rate = TRAIN_RATE;
    settings.max_epochs = max_epochs;
    settings.shuffle_rng = &rng;
    settings.epoch_function = NULL;
    settings.epoch_user_data = NULL;
    perceptron_train(perceptron, dataset->inputs, dataset->targets, dataset->example_count,
                     dataset->input_count, &settings, result);
    return perceptron;
}

static size_t count_correct(const Perceptron *perceptron, const Dataset *dataset)
{
    size_t example_index;
    size_t correct_count = 0;

    for (example_index = 0; example_index < dataset->example_count; example_index++) {
        const double *inputs = dataset_example_inputs(dataset, example_index);
        int answer = perceptron_predict(perceptron, inputs, dataset->input_count);

        if (answer == dataset->targets[example_index]) {
            correct_count = correct_count + 1;
        }
    }
    return correct_count;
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
/* Predict, step, single update                                         */
/* ------------------------------------------------------------------ */

static Perceptron *make_example_perceptron(void)
{
    Perceptron *perceptron = perceptron_create(2);

    perceptron_set_weight(perceptron, 0, 0.5);
    perceptron_set_weight(perceptron, 1, -0.25);
    perceptron_set_bias(perceptron, 0.25);
    return perceptron;
}

static void test_step_and_predict(void)
{
    Perceptron *perceptron = make_example_perceptron();
    double positive_inputs[2];
    double negative_inputs[2];
    double sum = 0.0;
    int sum_is_valid;

    positive_inputs[0] = 1.0;
    positive_inputs[1] = 0.5;
    negative_inputs[0] = -1.0;
    negative_inputs[1] = 1.0;
    check_whole("step of a positive sum", 1, (unsigned long)perceptron_step(0.001));
    check_whole("step of exactly zero", 1, (unsigned long)perceptron_step(0.0));
    check_whole("step of a negative sum", 0, (unsigned long)perceptron_step(-0.001));

    sum_is_valid = perceptron_weighted_sum(perceptron, positive_inputs, 2, &sum);
    check_true("weighted sum is accepted", sum_is_valid);
    check_number("weighted sum = bias + w.x", 0.625, sum);
    check_whole("predict gives 1 for a positive sum", 1, (unsigned long)perceptron_predict(perceptron, positive_inputs, 2));
    check_whole("predict gives 0 for a negative sum", 0, (unsigned long)perceptron_predict(perceptron, negative_inputs, 2));
    perceptron_free(perceptron);
}

static void test_single_training_step(void)
{
    Perceptron *perceptron = make_example_perceptron();
    double inputs[2];
    int update_result;

    inputs[0] = 1.0;
    inputs[1] = 0.5;

    /* Output is 1 (sum 0.625) but the target is 0: error -1, rate 0.5. */
    update_result = perceptron_train_example(perceptron, inputs, 2, 0, 0.5);
    check_whole("a mistake reports an update", 1, (unsigned long)update_result);
    check_number("w1 += rate * error * x1", 0.0, perceptron_weight(perceptron, 0));
    check_number("w2 += rate * error * x2", -0.5, perceptron_weight(perceptron, 1));
    check_number("bias += rate * error", -0.25, perceptron_bias(perceptron));

    /* Now the sum is -0.25 + 0 - 0.25 = -0.5 and the answer 0 is right. */
    update_result = perceptron_train_example(perceptron, inputs, 2, 0, 0.5);
    check_whole("a right answer reports no update", 0, (unsigned long)update_result);
    check_number("w1 unchanged after a right answer", 0.0, perceptron_weight(perceptron, 0));
    check_number("bias unchanged after a right answer", -0.25, perceptron_bias(perceptron));

    /* Output 0 but target 1: error +1, rate 0.25. */
    update_result = perceptron_train_example(perceptron, inputs, 2, 1, 0.25);
    check_whole("a missed 1 reports an update", 1, (unsigned long)update_result);
    check_number("w1 after error +1", 0.25, perceptron_weight(perceptron, 0));
    check_number("w2 after error +1", -0.375, perceptron_weight(perceptron, 1));
    check_number("bias after error +1", 0.0, perceptron_bias(perceptron));
    perceptron_free(perceptron);
}

static void test_wrong_sizes_and_bad_arguments(void)
{
    Perceptron *perceptron = make_example_perceptron();
    double inputs[4] = { 1.0, 1.0, 1.0, 1.0 };
    double sum = 0.0;
    PerceptronTrainSettings settings;
    PerceptronTrainResult result;
    int targets[1] = { 1 };

    check_whole("predict rejects too few inputs", (unsigned long)-1,
                (unsigned long)perceptron_predict(perceptron, inputs, WRONG_SIZE_TOO_SMALL));
    check_whole("predict rejects too many inputs", (unsigned long)-1,
                (unsigned long)perceptron_predict(perceptron, inputs, WRONG_SIZE_TOO_BIG));
    check_true("weighted sum rejects a wrong size", !perceptron_weighted_sum(perceptron, inputs, WRONG_SIZE_TOO_BIG, &sum));
    check_whole("train_example rejects a wrong size", (unsigned long)-1,
                (unsigned long)perceptron_train_example(perceptron, inputs, WRONG_SIZE_TOO_BIG, 1, 0.1));
    check_whole("train_example rejects target 2", (unsigned long)-1,
                (unsigned long)perceptron_train_example(perceptron, inputs, 2, 2, 0.1));
    check_whole("train_example rejects a zero rate", (unsigned long)-1,
                (unsigned long)perceptron_train_example(perceptron, inputs, 2, 1, 0.0));
    check_number("a rejected update changes nothing", 0.5, perceptron_weight(perceptron, 0));

    settings.learning_rate = TRAIN_RATE;
    settings.max_epochs = 10;
    settings.shuffle_rng = NULL;
    settings.epoch_function = NULL;
    settings.epoch_user_data = NULL;
    check_true("train rejects a wrong input count",
               !perceptron_train(perceptron, inputs, targets, 1, WRONG_SIZE_TOO_BIG, &settings, &result));
    check_true("train rejects zero examples", !perceptron_train(perceptron, inputs, targets, 0, 2, &settings, &result));
    settings.max_epochs = 0;
    check_true("train rejects zero epochs", !perceptron_train(perceptron, inputs, targets, 1, 2, &settings, &result));

    check_true("create rejects 0 inputs", perceptron_create(0) == NULL);
    check_true("create rejects too many inputs", perceptron_create(PERCEPTRON_MAX_INPUTS + 1) == NULL);
    check_number("weight out of range reads as 0", 0.0, perceptron_weight(perceptron, 5));
    check_true("set_weight out of range fails", !perceptron_set_weight(perceptron, 5, 1.0));
    perceptron_free(perceptron);
}

/* ------------------------------------------------------------------ */
/* Learning                                                             */
/* ------------------------------------------------------------------ */

static void check_gate_learns(const char *gate_name, const char *path)
{
    Dataset *dataset = load_dataset_or_report(path);
    unsigned long seed;
    int all_seeds_converged = 1;
    int all_seeds_perfect = 1;
    char test_name[128];

    if (dataset == NULL) {
        return;
    }
    for (seed = 1; seed <= SEED_COUNT_FOR_GATES; seed++) {
        PerceptronTrainResult result;
        Perceptron *perceptron = train_on(dataset, seed, MAX_EPOCHS_FOR_GATES, &result);
        size_t correct_count = count_correct(perceptron, dataset);

        if (!result.converged || result.epochs_run > MAX_EPOCHS_FOR_GATES) {
            all_seeds_converged = 0;
        }
        if (correct_count != dataset->example_count) {
            all_seeds_perfect = 0;
        }
        perceptron_free(perceptron);
    }
    sprintf(test_name, "%s converges within %d epochs for %d seeds", gate_name, MAX_EPOCHS_FOR_GATES, SEED_COUNT_FOR_GATES);
    check_true(test_name, all_seeds_converged);
    sprintf(test_name, "%s is classified perfectly after training", gate_name);
    check_true(test_name, all_seeds_perfect);
    dataset_free(dataset);
}

static void test_linearly_separable_gates(void)
{
    check_gate_learns("AND", "data/and.txt");
    check_gate_learns("OR", "data/or.txt");
    check_gate_learns("NAND", "data/nand.txt");
}

static void test_xor_does_not_converge(void)
{
    Dataset *dataset = load_dataset_or_report("data/xor.txt");
    unsigned long seed;
    int never_converged = 1;
    int always_stopped_at_limit = 1;
    int never_perfect = 1;

    if (dataset == NULL) {
        return;
    }
    for (seed = 1; seed <= SEED_COUNT_FOR_GATES; seed++) {
        PerceptronTrainResult result;
        Perceptron *perceptron = train_on(dataset, seed, XOR_EPOCH_LIMIT, &result);
        size_t correct_count = count_correct(perceptron, dataset);

        if (result.converged) {
            never_converged = 0;
        }
        if (result.epochs_run != XOR_EPOCH_LIMIT) {
            always_stopped_at_limit = 0;
        }
        if (result.errors_in_last_epoch == 0) {
            never_converged = 0;
        }
        if (correct_count == dataset->example_count) {
            never_perfect = 0;
        }
        perceptron_free(perceptron);
    }
    check_true("XOR never converges (20 seeds)", never_converged);
    check_true("XOR training stops exactly at the epoch limit", always_stopped_at_limit);
    check_true("XOR is never classified perfectly", never_perfect);
    dataset_free(dataset);
}

static void test_letters_demo(void)
{
    Dataset *train_dataset = load_dataset_or_report("data/letters_train.txt");
    Dataset *test_dataset = load_dataset_or_report("data/letters_test.txt");
    PerceptronTrainResult result;
    Perceptron *perceptron;
    size_t correct_count;

    if (train_dataset == NULL || test_dataset == NULL) {
        dataset_free(train_dataset);
        dataset_free(test_dataset);
        return;
    }
    check_whole("letters are 5 wide", 5, (unsigned long)train_dataset->image_width);
    check_whole("letters are 7 high", 7, (unsigned long)train_dataset->image_height);
    check_whole("letters have 35 inputs", 35, (unsigned long)train_dataset->input_count);
    check_true("test images match the training size", test_dataset->input_count == train_dataset->input_count);
    perceptron = train_on(train_dataset, RNG_DEFAULT_SEED, MAX_EPOCHS_FOR_GATES, &result);
    check_true("letters training converges", result.converged);
    correct_count = count_correct(perceptron, train_dataset);
    check_whole("letters: all training images right", (unsigned long)train_dataset->example_count, (unsigned long)correct_count);
    correct_count = count_correct(perceptron, test_dataset);
    check_whole("letters: all test images right (including noisy ones)",
                (unsigned long)test_dataset->example_count, (unsigned long)correct_count);
    perceptron_free(perceptron);
    dataset_free(train_dataset);
    dataset_free(test_dataset);
}

static void test_same_seed_same_result(void)
{
    Dataset *dataset = load_dataset_or_report("data/and.txt");
    PerceptronTrainResult first_result;
    PerceptronTrainResult second_result;
    Perceptron *first_perceptron;
    Perceptron *second_perceptron;

    if (dataset == NULL) {
        return;
    }
    first_perceptron = train_on(dataset, 42, MAX_EPOCHS_FOR_GATES, &first_result);
    second_perceptron = train_on(dataset, 42, MAX_EPOCHS_FOR_GATES, &second_result);
    check_true("same seed gives the same epoch count", first_result.epochs_run == second_result.epochs_run);
    check_number("same seed gives the same weight", perceptron_weight(first_perceptron, 0),
                 perceptron_weight(second_perceptron, 0));
    check_number("same seed gives the same bias", perceptron_bias(first_perceptron),
                 perceptron_bias(second_perceptron));
    perceptron_free(first_perceptron);
    perceptron_free(second_perceptron);
    dataset_free(dataset);
}

/* ------------------------------------------------------------------ */
/* Trace and epoch callbacks                                            */
/* ------------------------------------------------------------------ */

typedef struct {
    int line_count;
    char lines[MAX_TRACE_LINES][TRACE_LINE_SIZE];
} TraceRecorder;

static void record_trace_line(const char *trace_line, void *user_data)
{
    TraceRecorder *recorder = (TraceRecorder *)user_data;

    if (recorder->line_count < MAX_TRACE_LINES) {
        strncpy(recorder->lines[recorder->line_count], trace_line, TRACE_LINE_SIZE - 1);
        recorder->lines[recorder->line_count][TRACE_LINE_SIZE - 1] = '\0';
        recorder->line_count = recorder->line_count + 1;
    }
}

static void count_epoch(size_t epoch_number, size_t error_count, void *user_data)
{
    size_t *epoch_total = (size_t *)user_data;

    (void)error_count;
    *epoch_total = epoch_number;
}

static void test_trace_and_epoch_callbacks(void)
{
    static TraceRecorder recorder;
    Perceptron *perceptron = make_example_perceptron();
    double inputs[2];
    PerceptronTrainSettings settings;
    PerceptronTrainResult result;
    int targets[1] = { 1 };
    size_t last_epoch_seen = 0;

    inputs[0] = 1.0;
    inputs[1] = 0.5;
    recorder.line_count = 0;
    perceptron_set_trace(perceptron, record_trace_line, &recorder);

    perceptron_train_example(perceptron, inputs, 2, 1, 0.5);
    check_whole("no trace for a right answer", 0, (unsigned long)recorder.line_count);

    perceptron_train_example(perceptron, inputs, 2, 0, 0.5);
    check_true("a mistake produces trace lines", recorder.line_count > 0);
    check_true("trace names the mistake", text_contains(recorder.lines[0], "mistake: inputs [1 0.5] target 0, answered 1, error -1"));
    check_true("trace shows the new weights", text_contains(recorder.lines[recorder.line_count - 1], "weights now [0 -0.5], bias now -0.25"));

    perceptron_set_trace(perceptron, NULL, NULL);
    recorder.line_count = 0;
    perceptron_train_example(perceptron, inputs, 2, 1, 0.5);
    check_whole("tracing can be switched off", 0, (unsigned long)recorder.line_count);

    settings.learning_rate = 0.5;
    settings.max_epochs = 50;
    settings.shuffle_rng = NULL;
    settings.epoch_function = count_epoch;
    settings.epoch_user_data = &last_epoch_seen;
    perceptron_train(perceptron, inputs, targets, 1, 2, &settings, &result);
    check_true("epoch callback saw every epoch", last_epoch_seen == result.epochs_run);
    check_true("one separable example converges", result.converged);
    perceptron_free(perceptron);
}

/* ------------------------------------------------------------------ */
/* Save and load                                                        */
/* ------------------------------------------------------------------ */

static void test_save_load_round_trip(void)
{
    char error_text[PERCEPTRON_ERROR_TEXT_SIZE];
    Perceptron *original = perceptron_create(7);
    Perceptron *loaded;
    Rng rng;
    size_t weight_index;
    int all_weights_equal = 1;
    int saved;

    rng_seed(&rng, 99);
    perceptron_randomize(original, &rng, 3.0);
    perceptron_set_weight(original, 3, 0.1);
    perceptron_set_weight(original, 4, -1.0 / 3.0);
    saved = perceptron_save_weights(original, SAVED_WEIGHTS_PATH, error_text, sizeof(error_text));
    check_true("weights are saved", saved);
    loaded = perceptron_load_weights(SAVED_WEIGHTS_PATH, error_text, sizeof(error_text));
    if (loaded == NULL) {
        check_text("weights are loaded", "", error_text);
        perceptron_free(original);
        return;
    }
    check_whole("loaded input count", 7, (unsigned long)perceptron_input_count(loaded));
    check_number("loaded bias is exactly the saved bias", perceptron_bias(original), perceptron_bias(loaded));
    for (weight_index = 0; weight_index < 7; weight_index++) {
        if (perceptron_weight(original, weight_index) != perceptron_weight(loaded, weight_index)) {
            all_weights_equal = 0;
        }
    }
    check_true("loaded weights are exactly the saved weights", all_weights_equal);
    perceptron_free(loaded);
    perceptron_free(original);
}

static void check_weights_error(const char *test_name, const char *text, const char *expected_error)
{
    char error_text[PERCEPTRON_ERROR_TEXT_SIZE];
    Perceptron *perceptron = perceptron_load_weights_from_string(text, "w.txt", error_text, sizeof(error_text));

    if (perceptron != NULL) {
        perceptron_free(perceptron);
        check_text(test_name, expected_error, "(loaded without error)");
        return;
    }
    check_text(test_name, expected_error, error_text);
}

static void test_malformed_weights(void)
{
    char error_text[PERCEPTRON_ERROR_TEXT_SIZE];
    Perceptron *perceptron;

    perceptron = perceptron_load_weights_from_string(
        "; fine\nperceptron-weights 1\ninputs 2\nbias 0.5\nweight 1\nweight -2\n", "w.txt",
        error_text, sizeof(error_text));
    check_true("a well-formed weights file loads", perceptron != NULL);
    if (perceptron != NULL) {
        check_number("hand-written weight 2", -2.0, perceptron_weight(perceptron, 1));
        perceptron_free(perceptron);
    }
    check_weights_error("empty weights file", "",
                        "w.txt:1: expected 'perceptron-weights 1' but the file has no content");
    check_weights_error("wrong header", "hello 1\n", "w.txt:1: expected 'perceptron-weights 1'");
    check_weights_error("wrong version", "perceptron-weights 2\n",
                        "w.txt:1: expected version 1, found '2'");
    check_weights_error("missing inputs line", "perceptron-weights 1\nbias 0\n",
                        "w.txt:2: expected 'inputs N'");
    check_weights_error("bad input count", "perceptron-weights 1\ninputs two\n",
                        "w.txt:2: expected a whole number from 1 to 4096 after 'inputs', found 'two'");
    check_weights_error("zero inputs", "perceptron-weights 1\ninputs 0\n",
                        "w.txt:2: expected a whole number from 1 to 4096 after 'inputs', found '0'");
    check_weights_error("bad bias", "perceptron-weights 1\ninputs 1\nbias abc\nweight 1\n",
                        "w.txt:3: expected a number after 'bias', found 'abc'");
    check_weights_error("nan weight", "perceptron-weights 1\ninputs 1\nbias 0\nweight nan\n",
                        "w.txt:4: expected a number after 'weight', found 'nan'");
    check_weights_error("too few weights", "perceptron-weights 1\ninputs 2\nbias 0\nweight 1\n",
                        "w.txt:5: expected 'weight NUMBER'");
    check_weights_error("too many weights", "perceptron-weights 1\ninputs 1\nbias 0\nweight 1\nweight 2\n",
                        "w.txt:5: expected the end of the file after the last weight");
    perceptron = perceptron_load_weights("no/such/weights.txt", error_text, sizeof(error_text));
    check_true("missing weights file gives NULL", perceptron == NULL);
    check_text("missing weights file message", "cannot open no/such/weights.txt", error_text);
    perceptron = perceptron_create(1);
    check_true("saving to an impossible path fails",
               !perceptron_save_weights(perceptron, "no/such/dir/w.txt", error_text, sizeof(error_text)));
    check_text("save failure message", "cannot write no/such/dir/w.txt", error_text);
    perceptron_free(perceptron);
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
    test_step_and_predict();
    test_single_training_step();
    test_wrong_sizes_and_bad_arguments();
    test_linearly_separable_gates();
    test_xor_does_not_converge();
    test_letters_demo();
    test_same_seed_same_result();
    test_trace_and_epoch_callbacks();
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
