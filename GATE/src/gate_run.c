#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "gate_headroom.h"
#include "gate_report.h"
#include "gate_run.h"
#include "model_profile.h"
#include "router_api.h"
#include "router_cache.h"
#include "router_cascade.h"
#include "router_cascade_sim.h"
#include "router_crisis.h"
#include "router_data.h"
#include "router_head.h"
#include "router_tune.h"

#define DEFAULT_EPOCHS HEAD_DEFAULT_EPOCHS
#define SHOWN_MISSING_COUNT 5
#define PERCENT 100.0
#define RESULTS_OOF_FILE "oof_train.txt"
#define RESULTS_TEST_FILE "test_probs.txt"

const char *const GATE_MODEL_NAMES[GATE_MODEL_COUNT] = {"minilm", "e5", "distilbert"};

void gate_default_options(GateOptions *options)
{
    options->data_directory = "data";
    options->cache_directory = "cache";
    options->heads_directory = "heads";
    options->results_directory = "results";
    options->profile_path = "models.txt";
    options->cascade_path = "data/cascade.doctor.txt";
    options->epochs = DEFAULT_EPOCHS;
}

/* ---- loading ---- */

typedef struct {
    ProfileTable profiles;
    IntentTable table;
    ExampleSet train_set;
    ExampleSet test_set;
    CrisisTerms terms;
    int has_terms;
    int crisis_index;
    int train_loaded;
    int test_loaded;
} GateData;

static int join_three(const char *first, const char *second, const char *third, char *path, size_t path_size)
{
    char folder[GATE_PATH_SIZE];

    return router_join_path(folder, sizeof(folder), first, second) && router_join_path(path, path_size, folder, third);
}

static void gate_data_free(GateData *data)
{
    if (data->train_loaded) {
        example_set_free(&data->train_set);
    }
    if (data->test_loaded) {
        example_set_free(&data->test_set);
    }
}

static int load_set(const GateOptions *options, const GateData *data, const char *file_name, int two_labels_allowed,
                    ExampleSet *set)
{
    char guard_path[GATE_PATH_SIZE];
    char script_path[GATE_PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];

    if (!join_three(options->data_directory, GATE_GUARD_NAME, file_name, guard_path, sizeof(guard_path))
        || !join_three(options->data_directory, GATE_SCRIPT_NAME, file_name, script_path, sizeof(script_path))) {
        fprintf(stderr, "a data path is too long\n");
        return 0;
    }
    if (!example_set_load_tiers(guard_path, script_path, &data->table, two_labels_allowed, set, error_text,
                                sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    return 1;
}

static int load_crisis_terms(const GateOptions *options, GateData *data)
{
    char path[GATE_PATH_SIZE];
    char error_text[CRISIS_ERROR_TEXT_SIZE];

    data->has_terms = 0;
    if (!join_three(options->data_directory, GATE_GUARD_NAME, "crisis_terms.txt", path, sizeof(path))) {
        fprintf(stderr, "the crisis terms path is too long\n");
        return 0;
    }
    if (!crisis_terms_load(path, &data->terms, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    data->has_terms = 1;
    return 1;
}

static int gate_data_load(const GateOptions *options, GateData *data, int need_train, int need_test)
{
    char guard_path[GATE_PATH_SIZE];
    char script_path[GATE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];

    memset(data, 0, sizeof(*data));
    if (!profile_table_load(options->profile_path, &data->profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 0;
    }
    if (!join_three(options->data_directory, GATE_GUARD_NAME, "intents.txt", guard_path, sizeof(guard_path))
        || !join_three(options->data_directory, GATE_SCRIPT_NAME, "intents.txt", script_path, sizeof(script_path))) {
        fprintf(stderr, "a data path is too long\n");
        return 0;
    }
    if (!intent_table_load_tiers(guard_path, script_path, &data->table, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    data->crisis_index = intent_table_find(&data->table, CRISIS_INTENT_NAME);
    if (!load_crisis_terms(options, data)) {
        return 0;
    }
    if (need_train) {
        data->train_loaded = load_set(options, data, "train.txt", 0, &data->train_set);
        if (!data->train_loaded) {
            return 0;
        }
    }
    if (need_test) {
        data->test_loaded = load_set(options, data, "test.txt", 1, &data->test_set);
        if (!data->test_loaded) {
            gate_data_free(data);
            return 0;
        }
    }
    return 1;
}

/* The cached vectors of every text of set, for one model. */
static int load_vectors(const GateOptions *options, const GateData *data, const char *model_name,
                        const ExampleSet *set, VectorMatrix *matrix)
{
    const ModelProfile *profile = profile_table_find(&data->profiles, model_name);
    EmbeddingStore store;
    StoreIdentity identity;
    char path[GATE_PATH_SIZE];
    char file_name[GATE_PATH_SIZE];
    char warning_text[STORE_WARNING_TEXT_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    const char *first_missing[SHOWN_MISSING_COUNT];
    size_t missing_count = 0;
    size_t missing_index;
    int gathered;

    if (profile == NULL) {
        fprintf(stderr, "unknown model \"%s\" (not in %s)\n", model_name, options->profile_path);
        return 0;
    }
    sprintf(file_name, "%.100s.store", model_name);
    if (!router_join_path(path, sizeof(path), options->cache_directory, file_name)) {
        fprintf(stderr, "the store path is too long\n");
        return 0;
    }
    if (!store_identity_from_profile(profile, &identity, error_text, sizeof(error_text))
        || !store_open(&store, path, &identity, warning_text, sizeof(warning_text), error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    error_text[0] = '\0';
    gathered = store_gather(&store, set, matrix, first_missing, SHOWN_MISSING_COUNT, &missing_count, error_text,
                            sizeof(error_text));
    store_close(&store);
    if (gathered) {
        return 1;
    }
    if (missing_count == 0) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    fprintf(stderr, "%lu texts have no stored vector for %s (not loading any model; report this):\n",
            (unsigned long)missing_count, model_name);
    for (missing_index = 0; missing_index < missing_count && missing_index < SHOWN_MISSING_COUNT; missing_index++) {
        fprintf(stderr, "  \"%s\"\n", first_missing[missing_index]);
    }
    return 0;
}

static int head_file_path(const GateOptions *options, const char *model_name, char *path, size_t path_size)
{
    char file_name[GATE_PATH_SIZE];

    sprintf(file_name, "%.100s.%s.head", model_name, GATE_SCRIPT_NAME);
    return router_join_path(path, path_size, options->heads_directory, file_name);
}

/* ---- heads ---- */

static void print_training_progress(size_t epoch, double mean_squared_error, double accuracy, void *user_data)
{
    (void)user_data;
    printf("  epoch %4lu  mse %.5f  train accuracy %5.1f%%\n", (unsigned long)epoch, mean_squared_error,
           PERCENT * accuracy);
}

static int train_one_head(const GateOptions *options, const GateData *data, const char *model_name)
{
    VectorMatrix matrix;
    Head head;
    HeadTrainSettings settings;
    HeadTrainOutcome outcome;
    char path[GATE_PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];

    if (!load_vectors(options, data, model_name, &data->train_set, &matrix)) {
        return 0;
    }
    printf("training the %s head: %lu examples, %lu dimensions, %lu intents\n", model_name,
           (unsigned long)matrix.count, (unsigned long)matrix.dimension, (unsigned long)data->table.count);
    head_default_train_settings(&settings);
    settings.epochs = (size_t)options->epochs;
    if (!head_train(&head, model_name, &data->table, &data->train_set, matrix.vectors, matrix.dimension, &settings,
                    print_training_progress, NULL, &outcome, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        vector_matrix_free(&matrix);
        return 0;
    }
    vector_matrix_free(&matrix);
    head.crisis_floor = GATE_CRISIS_FLOOR;
    if (!head_file_path(options, model_name, path, sizeof(path))
        || !head_save(&head, path, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text[0] != '\0' ? error_text : "the head path is too long");
        head_free(&head);
        return 0;
    }
    printf("  stopped after %lu epochs: %s; wrote %s (crisis floor %.2f)\n", (unsigned long)outcome.epochs_run,
           outcome.stop_reason, path, head.crisis_floor);
    head_free(&head);
    return 1;
}

int gate_command_heads(const GateOptions *options)
{
    GateData data;
    size_t model_index;
    int succeeded = 1;

    if (!gate_data_load(options, &data, 1, 0)) {
        return 1;
    }
    for (model_index = 0; model_index < GATE_MODEL_COUNT && succeeded; model_index++) {
        succeeded = train_one_head(options, &data, GATE_MODEL_NAMES[model_index]);
    }
    gate_data_free(&data);
    return succeeded ? 0 : 1;
}

/* ---- headroom ---- */

typedef struct {
    double *probabilities[GATE_MODEL_COUNT];
    CrisisVerdict *verdicts[GATE_MODEL_COUNT];
    const char *class_names[ROUTER_MAX_INTENTS];
    CascadeSimTable sim_table;
    GateModelOutputs outputs;
} ModelOutputs;

static void model_outputs_free(ModelOutputs *model_outputs)
{
    size_t model_index;

    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        free(model_outputs->probabilities[model_index]);
        free(model_outputs->verdicts[model_index]);
    }
}

static int model_outputs_allocate(ModelOutputs *model_outputs, const GateData *data, size_t text_count)
{
    size_t model_index;
    size_t class_index;
    size_t class_count = data->table.count;

    memset(model_outputs, 0, sizeof(*model_outputs));
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        model_outputs->probabilities[model_index] = (double *)malloc((text_count + 1) * class_count * sizeof(double));
        model_outputs->verdicts[model_index] = (CrisisVerdict *)malloc((text_count + 1) * sizeof(CrisisVerdict));
        if (model_outputs->probabilities[model_index] == NULL || model_outputs->verdicts[model_index] == NULL) {
            model_outputs_free(model_outputs);
            fprintf(stderr, "out of memory\n");
            return 0;
        }
        model_outputs->sim_table.models[model_index].probabilities = model_outputs->probabilities[model_index];
        model_outputs->sim_table.models[model_index].verdicts = model_outputs->verdicts[model_index];
        model_outputs->outputs.probabilities[model_index] = model_outputs->probabilities[model_index];
        model_outputs->outputs.verdicts[model_index] = model_outputs->verdicts[model_index];
    }
    for (class_index = 0; class_index < class_count; class_index++) {
        model_outputs->class_names[class_index] = data->table.intents[class_index].name;
    }
    model_outputs->sim_table.model_count = GATE_MODEL_COUNT;
    model_outputs->sim_table.class_count = class_count;
    model_outputs->sim_table.class_names = model_outputs->class_names;
    model_outputs->outputs.text_count = text_count;
    model_outputs->outputs.class_count = class_count;
    model_outputs->outputs.crisis_index = data->crisis_index;
    return 1;
}

static void fill_verdicts(const ModelOutputs *model_outputs, const GateData *data, const ExampleSet *set,
                          size_t model_index, double crisis_floor)
{
    size_t class_count = data->table.count;
    size_t text_index;

    for (text_index = 0; text_index < set->count; text_index++) {
        const double *row = model_outputs->probabilities[model_index] + text_index * class_count;
        CrisisVerdict *verdict = &model_outputs->verdicts[model_index][text_index];

        crisis_decide_from_probabilities(row, class_count, data->crisis_index, crisis_floor, verdict);
        crisis_apply_terms(verdict, data->has_terms ? &data->terms : NULL, set->items[text_index].text);
    }
}

/* The saved head of a model on the cached vectors of set, with the verdicts at the head's own crisis floor. */
static int fill_from_saved_head(const GateOptions *options, const GateData *data, const ExampleSet *set,
                                size_t model_index, ModelOutputs *model_outputs)
{
    const char *model_name = GATE_MODEL_NAMES[model_index];
    char path[GATE_PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    VectorMatrix matrix;
    Head head;
    size_t class_index;
    size_t text_index;

    if (!head_file_path(options, model_name, path, sizeof(path))
        || !head_load(path, &head, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s (run gate heads first)\n", error_text[0] != '\0' ? error_text : "the head path is too long");
        return 0;
    }
    if (head.class_count != data->table.count) {
        fprintf(stderr, "%s: trained for another intent list; run gate heads\n", path);
        head_free(&head);
        return 0;
    }
    for (class_index = 0; class_index < data->table.count; class_index++) {
        if (strcmp(head.class_names[class_index], data->table.intents[class_index].name) != 0) {
            fprintf(stderr, "%s: trained for another intent list; run gate heads\n", path);
            head_free(&head);
            return 0;
        }
    }
    if (!load_vectors(options, data, model_name, set, &matrix)) {
        head_free(&head);
        return 0;
    }
    if (matrix.dimension != head.dimension) {
        fprintf(stderr, "%s: the stored vectors have %lu dimensions, the head %lu; run gate heads\n", model_name,
                (unsigned long)matrix.dimension, (unsigned long)head.dimension);
        vector_matrix_free(&matrix);
        head_free(&head);
        return 0;
    }
    for (text_index = 0; text_index < set->count; text_index++) {
        head_probabilities(&head, matrix.vectors + text_index * matrix.dimension,
                           model_outputs->probabilities[model_index] + text_index * data->table.count);
    }
    fill_verdicts(model_outputs, data, set, model_index, head.crisis_floor);
    vector_matrix_free(&matrix);
    head_free(&head);
    return 1;
}

/* Held-out probabilities of one model on the training set: 5 heads, each
 * trained on the other four folds. The crisis floor is the saved head's. */
static int fill_out_of_fold(const GateOptions *options, const GateData *data, size_t model_index,
                            ModelOutputs *model_outputs)
{
    const char *model_name = GATE_MODEL_NAMES[model_index];
    char path[GATE_PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    VectorMatrix matrix;
    Head saved_head;
    double crisis_floor = GATE_CRISIS_FLOOR;
    int tuned;

    if (!load_vectors(options, data, model_name, &data->train_set, &matrix)) {
        return 0;
    }
    tuned = tune_out_of_fold_probabilities(&data->table, &data->train_set, matrix.vectors, matrix.dimension,
                                           (size_t)options->epochs, model_outputs->probabilities[model_index],
                                           error_text, sizeof(error_text));
    vector_matrix_free(&matrix);
    if (!tuned) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    if (head_file_path(options, model_name, path, sizeof(path))
        && head_load(path, &saved_head, error_text, sizeof(error_text))) {
        crisis_floor = saved_head.crisis_floor;
        head_free(&saved_head);
    }
    fill_verdicts(model_outputs, data, &data->train_set, model_index, crisis_floor);
    printf("  %s: held-out probabilities ready\n", model_name);
    return 1;
}

/* Runs the cascade on the probabilities and gives the final class of each turn. */
static int run_cascade(const GateOptions *options, const ModelOutputs *model_outputs, const ExampleSet *set,
                       size_t *answered_class, unsigned char *stopped_as_crisis)
{
    CascadeConfig config;
    CascadeResult *results;
    const char **texts;
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t text_index;
    int succeeded = 0;

    results = (CascadeResult *)malloc((set->count + 1) * sizeof(CascadeResult));
    texts = (const char **)malloc((set->count + 1) * sizeof(const char *));
    if (results == NULL || texts == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }
    if (!cascade_config_load(options->cascade_path, &config, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        goto cleanup;
    }
    config.stage_count = GATE_MODEL_COUNT;
    for (text_index = 0; text_index < set->count; text_index++) {
        texts[text_index] = set->items[text_index].text;
    }
    if (!cascade_simulate(&config, &model_outputs->sim_table, texts, set->count, results, error_text,
                          sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        goto cleanup;
    }
    for (text_index = 0; text_index < set->count; text_index++) {
        const CascadeResult *result = &results[text_index];
        RouterChoice reading[1];
        size_t reading_count = router_readings(result->choices, result->choice_count, &result->verdict, reading, 1);

        answered_class[text_index] = reading_count > 0 ? reading[0].class_index : result->choices[0].class_index;
        stopped_as_crisis[text_index] = result->stop == CASCADE_STOP_CRISIS ? 1 : 0;
    }
    succeeded = 1;

cleanup:
    free(results);
    free(texts);
    return succeeded;
}

/* Scores one set: the cascade, the headroom report, the printout, the probability file. */
static int analyze_set(const GateOptions *options, const GateData *data, const ExampleSet *set,
                       const ModelOutputs *model_outputs, const char *title, const char *kind,
                       const char *file_name, const size_t *fold_of)
{
    size_t *answered_class = (size_t *)malloc((set->count + 1) * sizeof(size_t));
    unsigned char *stopped_as_crisis = (unsigned char *)malloc(set->count + 1);
    GateCascadeAnswers cascade;
    GateHeadroom report;
    char path[GATE_PATH_SIZE];
    FILE *file;
    int succeeded = 0;

    if (answered_class == NULL || stopped_as_crisis == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }
    if (!run_cascade(options, model_outputs, set, answered_class, stopped_as_crisis)) {
        goto cleanup;
    }
    cascade.answered_class = answered_class;
    cascade.stopped_as_crisis = stopped_as_crisis;
    if (!gate_headroom_compute(&model_outputs->outputs, &data->table, set, &cascade, &report)) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }
    gate_report_print(stdout, title, GATE_MODEL_NAMES, &data->table, &report);
    gate_headroom_free(&report);

    if (!router_join_path(path, sizeof(path), options->results_directory, file_name)) {
        fprintf(stderr, "the results path is too long\n");
        goto cleanup;
    }
    file = fopen(path, "w");
    if (file == NULL) {
        fprintf(stderr, "cannot write %s (make the folder first)\n", path);
        goto cleanup;
    }
    gate_report_write_probabilities(file, kind, GATE_MODEL_NAMES, &data->table, set, &model_outputs->outputs,
                                    fold_of);
    fclose(file);
    printf("\nwrote %s\n", path);
    succeeded = 1;

cleanup:
    free(answered_class);
    free(stopped_as_crisis);
    return succeeded;
}

static int headroom_on_test_set(const GateOptions *options, const GateData *data)
{
    ModelOutputs model_outputs;
    size_t model_index;
    int succeeded = 0;

    if (!model_outputs_allocate(&model_outputs, data, data->test_set.count)) {
        return 0;
    }
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        if (!fill_from_saved_head(options, data, &data->test_set, model_index, &model_outputs)) {
            model_outputs_free(&model_outputs);
            return 0;
        }
    }
    succeeded = analyze_set(options, data, &data->test_set, &model_outputs, "TEST SET (saved heads)",
                            GATE_PROBS_KIND_TEST, RESULTS_TEST_FILE, NULL);
    model_outputs_free(&model_outputs);
    return succeeded;
}

static int headroom_on_train_set(const GateOptions *options, const GateData *data)
{
    ModelOutputs model_outputs;
    size_t *fold_of = (size_t *)malloc((data->train_set.count + 1) * sizeof(size_t));
    size_t model_index;
    int succeeded = 0;

    if (fold_of == NULL || !model_outputs_allocate(&model_outputs, data, data->train_set.count)) {
        free(fold_of);
        return 0;
    }
    gate_assign_folds(&data->train_set, TUNE_FOLD_COUNT, TUNE_FOLD_SEED, fold_of);
    printf("\nout-of-fold probabilities on the training set (%d folds, %lu epochs):\n", TUNE_FOLD_COUNT,
           options->epochs);
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        if (!fill_out_of_fold(options, data, model_index, &model_outputs)) {
            model_outputs_free(&model_outputs);
            free(fold_of);
            return 0;
        }
    }
    succeeded = analyze_set(options, data, &data->train_set, &model_outputs, "TRAINING SET (5-fold out-of-fold)",
                            GATE_PROBS_KIND_OOF, RESULTS_OOF_FILE, fold_of);
    model_outputs_free(&model_outputs);
    free(fold_of);
    return succeeded;
}

int gate_command_headroom(const GateOptions *options)
{
    GateData data;
    int succeeded;

    if (!gate_data_load(options, &data, 1, 1)) {
        return 1;
    }
    printf("headroom: what a perfect choice between the three models could gain over the cascade\n");
    printf("(no model loaded; thresholds from %s)\n", options->cascade_path);
    succeeded = headroom_on_test_set(options, &data) && headroom_on_train_set(options, &data);
    gate_data_free(&data);
    return succeeded ? 0 : 1;
}
