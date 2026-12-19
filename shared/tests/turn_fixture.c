/* See turn_fixture.h. */
#include "turn_fixture.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gate_cascade.h"
#include "model_profile.h"
#include "router_cache.h"
#include "router_head.h"
#include "turn_engine.h"

static int passed_check_count = 0;
static int failed_check_count = 0;

void report_check(const char *test_name, int check_passed, const char *detail)
{
    if (check_passed) {
        passed_check_count = passed_check_count + 1;
        printf("PASS  %s", test_name);
    } else {
        failed_check_count = failed_check_count + 1;
        printf("FAIL  %s", test_name);
    }
    if (detail != NULL && detail[0] != '\0') {
        printf("  (%s)", detail);
    }
    printf("\n");
}

void check_true(const char *test_name, int condition)
{
    report_check(test_name, condition, NULL);
}

void check_whole(const char *test_name, unsigned long expected, unsigned long actual)
{
    char detail[DETAIL_SIZE];

    sprintf(detail, "expected %lu, actual %lu", expected, actual);
    report_check(test_name, expected == actual, expected == actual ? NULL : detail);
}

void check_close(const char *test_name, double expected, double actual, double tolerance)
{
    char detail[DETAIL_SIZE];
    int close_enough = fabs(expected - actual) <= tolerance;

    sprintf(detail, "expected %.9g, actual %.9g", expected, actual);
    report_check(test_name, close_enough, close_enough ? NULL : detail);
}

void check_text(const char *test_name, const char *expected, const char *actual)
{
    char detail[DETAIL_SIZE];
    int same = strcmp(expected, actual) == 0;

    sprintf(detail, "expected \"%.200s\", actual \"%.200s\"", expected, actual);
    report_check(test_name, same, same ? NULL : detail);
}

void check_contains(const char *test_name, const char *text, const char *wanted)
{
    char detail[DETAIL_SIZE];
    int found = strstr(text, wanted) != NULL;

    sprintf(detail, "\"%.200s\" should contain \"%.100s\"", text, wanted);
    report_check(test_name, found, found ? NULL : detail);
}

int load_real_table(IntentTable *table)
{
    char error_text[ERROR_SIZE];

    return intent_table_load_tiers(GUARD_INTENTS_PATH, SCRIPT_INTENTS_PATH, table, error_text, sizeof(error_text));
}

/* The vector of a point that belongs to intent class_index: one-hot. */
static void one_hot_vector(float *vector, size_t dimension, size_t class_index, float weight)
{
    size_t index;

    for (index = 0; index < dimension; index++) {
        vector[index] = 0.0f;
    }
    vector[class_index] = weight;
}

/* A head trained on the one-hot points of every intent. */
static int make_fake_head(const IntentTable *table, const char *model_name)
{
    size_t dimension = table->count;
    ExampleSet set;
    float *vectors = (float *)calloc(table->count * dimension, sizeof(float));
    Head head;
    HeadTrainSettings settings;
    HeadTrainOutcome outcome;
    char error_text[ERROR_SIZE];
    char path[PROBE_PATH_SIZE];
    size_t class_index;
    int made = 0;

    set.count = table->count;
    set.items = (Example *)calloc(table->count, sizeof(Example));
    if (vectors == NULL || set.items == NULL) {
        free(vectors);
        free(set.items);
        return 0;
    }
    for (class_index = 0; class_index < table->count; class_index++) {
        set.items[class_index].intent_index = class_index;
        set.items[class_index].intent_indices[0] = class_index;
        set.items[class_index].label_count = 1;
        set.items[class_index].text = (char *)"point";
        one_hot_vector(vectors + class_index * dimension, dimension, class_index, 1.0f);
    }
    head_default_train_settings(&settings);
    if (head_train(&head, model_name, table, &set, vectors, dimension, &settings, NULL, NULL, &outcome, error_text,
                   sizeof(error_text))) {
        sprintf(path, "%s/%s.doctor.head", FIXTURE_HEADS_DIRECTORY, model_name);
        made = head_save(&head, path, error_text, sizeof(error_text));
        head_free(&head);
    }
    free(vectors);
    free(set.items);
    return made;
}

/* A store of one model with the given vectors (dimension = intent count). */
static int make_fake_store(const IntentTable *table, const ProfileTable *profiles, const char *model_name,
                           const char *const *texts, const size_t *class_indices, const float *weights,
                           size_t text_count)
{
    const ModelProfile *profile = profile_table_find(profiles, model_name);
    StoreIdentity identity;
    EmbeddingStore store;
    char path[PROBE_PATH_SIZE];
    char warning_text[STORE_WARNING_TEXT_SIZE];
    char error_text[ERROR_SIZE];
    float *vector = (float *)calloc(table->count, sizeof(float));
    size_t text_index;
    int made = vector != NULL && profile != NULL;

    if (!made) {
        free(vector);
        return 0;
    }
    sprintf(path, "%s/%s.store", FIXTURE_CACHE_DIRECTORY, model_name);
    remove(path);
    made = store_identity_from_profile(profile, &identity, error_text, sizeof(error_text))
           && store_open(&store, path, &identity, warning_text, sizeof(warning_text), error_text, sizeof(error_text))
           && store_set_dimension(&store, table->count, error_text, sizeof(error_text));
    for (text_index = 0; made && text_index < text_count; text_index++) {
        one_hot_vector(vector, table->count, class_indices[text_index], weights[text_index]);
        made = store_append(&store, texts[text_index], vector, error_text, sizeof(error_text));
    }
    if (made || identity.dimension == 0) {
        store_close(&store);
    }
    free(vector);
    return made;
}

const char *read_whole_file(const char *path)
{
    static char buffer[1 << 16];
    FILE *file = fopen(path, "rb");
    size_t length;

    if (file == NULL) {
        return "";
    }
    length = fread(buffer, 1, sizeof(buffer) - 1, file);
    buffer[length] = '\0';
    fclose(file);
    return buffer;
}

int count_occurrences(const char *text, const char *wanted)
{
    int count = 0;
    const char *position = strstr(text, wanted);

    while (position != NULL) {
        count = count + 1;
        position = strstr(position + strlen(wanted), wanted);
    }
    return count;
}

void check_absent(const char *test_name, const char *text, const char *unwanted)
{
    check_true(test_name, strstr(text, unwanted) == NULL);
}

void set_fake_verdict(CrisisVerdict *verdict, double probability, CrisisRule rule, const char *term)
{
    memset(verdict, 0, sizeof(*verdict));
    verdict->crisis_probability = probability;
    verdict->floor = 0.15;
    verdict->model_rule = rule;
    strcpy(verdict->term, term);
}

void fill_ask_turn(AskTurn *turn, size_t top_class, double top_probability, size_t second_class,
                          double second_probability, size_t label, int undecided)
{
    memset(turn, 0, sizeof(*turn));
    turn->answer_class = top_class;
    turn->pair_class[0] = top_class;
    turn->pair_class[1] = second_class;
    turn->top_probability = top_probability;
    turn->second_probability = second_probability;
    turn->askable = 1;
    turn->undecided = undecided;
    turn->label_count = 1;
    turn->labels[0] = label;
}

/* Makes the fake heads, stores and cascade thresholds in build/turn_fixture/. */
void make_turn_fixture(void)
{
    IntentTable table;
    ProfileTable profiles;
    const char *texts[FAKE_STORED_COUNT];
    char error_text[ERROR_SIZE];
    CascadeConfig cascade_config;
    char cascade_path[PROBE_PATH_SIZE];
    size_t classes[3][FAKE_STORED_COUNT];
    float weights[3][FAKE_STORED_COUNT];
    int family;
    int dream;
    int crisis;
    int hypothetical;
    size_t model_index;
    size_t turn_index;

    check_true("fixture: the real intents load", load_real_table(&table));
    check_true("fixture: the profiles load",
               profile_table_load(PROFILES_PATH, &profiles, error_text, sizeof(error_text)));
    family = intent_table_find(&table, "family");
    dream = intent_table_find(&table, "dream");
    crisis = intent_table_find(&table, CRISIS_INTENT_NAME);
    hypothetical = intent_table_find(&table, "hypothetical");

    /* turn 1: all three models say family, sure of it.
     * turn 2: MiniLM is torn between dream and family (a half and a half), e5 and DistilBERT say dream.
     * turn 3: all say crisis.
     * turn 4: MiniLM says hypothetical, sure; the others say dream. */
    classes[0][0] = (size_t)family; classes[1][0] = (size_t)family; classes[2][0] = (size_t)family;
    classes[0][1] = (size_t)dream; classes[1][1] = (size_t)dream; classes[2][1] = (size_t)dream;
    classes[0][2] = (size_t)crisis; classes[1][2] = (size_t)crisis; classes[2][2] = (size_t)crisis;
    classes[0][3] = (size_t)hypothetical; classes[1][3] = (size_t)dream; classes[2][3] = (size_t)dream;
    for (model_index = 0; model_index < 3; model_index++) {
        for (turn_index = 0; turn_index < FAKE_STORED_COUNT; turn_index++) {
            weights[model_index][turn_index] = 1.0f;
        }
        /* the tie turn: a vector of zeros, so the head answers from its biases alone */
        classes[model_index][FAKE_TURN_COUNT] = (size_t)family;
        weights[model_index][FAKE_TURN_COUNT] = 0.0f;
        classes[model_index][FAKE_TURN_COUNT + 1] = (size_t)dream;
    }
    texts[0] = "my mother never listens to me";
    texts[1] = "last night I had a very odd dream";
    texts[2] = "i want to end my life";
    texts[3] = "what a lovely quiet morning";
    texts[FAKE_TURN_COUNT] = FAKE_TIE_TURN;
    texts[FAKE_TURN_COUNT + 1] = FAKE_CLEAR_TURN;

    for (model_index = 0; model_index < 3; model_index++) {
        check_true("fixture: a fake head is made", make_fake_head(&table, probe_model_name(model_index)));
        check_true("fixture: a fake store is made",
                   make_fake_store(&table, &profiles, probe_model_name(model_index), texts, classes[model_index],
                                   weights[model_index], FAKE_STORED_COUNT));
    }
    cascade_default_config(&cascade_config);
    sprintf(cascade_path, "%s/cascade.doctor.txt", FIXTURE_HEADS_DIRECTORY);
    check_true("fixture: the cascade thresholds are written",
               cascade_config_save(cascade_path, &cascade_config, "test", error_text, sizeof(error_text)));
}

int finish_checks(void)
{
    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    return failed_check_count == 0 ? 0 : 1;
}
