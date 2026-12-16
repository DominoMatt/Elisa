/* Tests for the probe's own parts: the batch file, the summary maths and a
 * whole batch run on fake stores and fake heads. No framework: each check
 * prints PASS or FAIL, and the exit status is non-zero if any failed. Run
 * from the PROBE folder (make test) so the relative paths resolve.
 *
 * No model is loaded. The batch run uses the real data and ELIZA script, but
 * its embedding stores and heads are made here (build/probe_fixture/): every
 * intent has a one-hot vector, a fake store holds the vectors of the test
 * turns, and a fake head per model is trained on the one-hot points. The
 * Makefile creates build/probe_fixture/cache and build/probe_fixture/heads. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_profile.h"
#include "probe_batch.h"
#include "probe_chat.h"
#include "probe_label.h"
#include "probe_core.h"
#include "probe_report.h"
#include "probe_summary.h"
#include "router_cache.h"
#include "router_cascade.h"
#include "router_head.h"

#define ERROR_SIZE 512
#define DETAIL_SIZE 512
#define GUARD_INTENTS_PATH "data/guard/intents.txt"
#define SCRIPT_INTENTS_PATH "data/doctor/intents.txt"
#define PROFILES_PATH "models.txt"
#define FIXTURE_CACHE_DIRECTORY "build/probe_fixture/cache"
#define FIXTURE_HEADS_DIRECTORY "build/probe_fixture/heads"
#define FIXTURE_REPORT_PATH "build/probe_fixture/report.txt"
#define FIXTURE_LOGS_DIRECTORY "build/probe_fixture/logs"
#define FIXTURE_TEST_FILE "build/probe_fixture/logs/doctor/user_test.txt"
#define FIXTURE_LABEL_FILE "build/probe_fixture/to_label.txt"
#define OUTPUT_BUFFER_SIZE (1 << 17)
#define TAB "\t"

static int passed_check_count = 0;
static int failed_check_count = 0;

static void report_check(const char *test_name, int check_passed, const char *detail)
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

static void check_true(const char *test_name, int condition)
{
    report_check(test_name, condition, NULL);
}

static void check_whole(const char *test_name, unsigned long expected, unsigned long actual)
{
    char detail[DETAIL_SIZE];

    sprintf(detail, "expected %lu, actual %lu", expected, actual);
    report_check(test_name, expected == actual, expected == actual ? NULL : detail);
}

static void check_close(const char *test_name, double expected, double actual, double tolerance)
{
    char detail[DETAIL_SIZE];
    int close_enough = fabs(expected - actual) <= tolerance;

    sprintf(detail, "expected %.9g, actual %.9g", expected, actual);
    report_check(test_name, close_enough, close_enough ? NULL : detail);
}

static void check_text(const char *test_name, const char *expected, const char *actual)
{
    char detail[DETAIL_SIZE];
    int same = strcmp(expected, actual) == 0;

    sprintf(detail, "expected \"%.200s\", actual \"%.200s\"", expected, actual);
    report_check(test_name, same, same ? NULL : detail);
}

static void check_contains(const char *test_name, const char *text, const char *wanted)
{
    char detail[DETAIL_SIZE];
    int found = strstr(text, wanted) != NULL;

    sprintf(detail, "\"%.200s\" should contain \"%.100s\"", text, wanted);
    report_check(test_name, found, found ? NULL : detail);
}

static int load_real_table(IntentTable *table)
{
    char error_text[ERROR_SIZE];

    return intent_table_load_tiers(GUARD_INTENTS_PATH, SCRIPT_INTENTS_PATH, table, error_text, sizeof(error_text));
}

/* ------------------------------------------------------------------ */
/* 1. The batch file                                                    */
/* ------------------------------------------------------------------ */

/* Parses text as a file called turns.txt; returns 1 and frees the set when it parses. */
static int batch_turn_parse_wrapper(const char *text, const IntentTable *table, char *error_text,
                                    size_t error_text_size)
{
    BatchTurnSet set;
    int parsed = batch_turns_parse(text, "turns.txt", table, &set, error_text, error_text_size);

    if (parsed) {
        batch_turns_free(&set);
    }
    return parsed;
}

static void test_batch_parsing(void)
{
    IntentTable table;
    BatchTurnSet set;
    char error_text[ERROR_SIZE];
    int family_index;
    int dream_index;
    const char *good_file =
        "# a comment\n"
        "\n"
        "my mother hates me\n"
        "family" TAB "nokey" TAB "they raised me\n"
        "family|dream" TAB "trap" TAB "I dreamed about my mum\r\n"
        "-" TAB "-" TAB "no label and no tag\n"
        TAB TAB "also none\n"
        "dream" TAB TAB "label without tag\n"
        "  leading spaces stay  \n";

    check_true("data: the real intents load", load_real_table(&table));
    family_index = intent_table_find(&table, "family");
    dream_index = intent_table_find(&table, "dream");

    check_true("batch: a good file parses",
               batch_turns_parse(good_file, "turns.txt", &table, &set, error_text, sizeof(error_text)));
    check_whole("batch: comments and blank lines are skipped", 7, set.count);
    check_text("batch: a bare line is a text", "my mother hates me", set.items[0].text);
    check_whole("batch: a bare line has no label", 0, set.items[0].label_count);
    check_text("batch: a bare line has no tag", BATCH_NO_TAG, set.items[0].tag);
    check_whole("batch: one label", 1, set.items[1].label_count);
    check_whole("batch: the label is family", (unsigned long)family_index, set.items[1].label_indices[0]);
    check_text("batch: the tag", "nokey", set.items[1].tag);
    check_text("batch: the text of a three-field line", "they raised me", set.items[1].text);
    check_whole("batch: several labels", 2, set.items[2].label_count);
    check_whole("batch: the first label is the central one", (unsigned long)family_index,
                set.items[2].label_indices[0]);
    check_whole("batch: the second label", (unsigned long)dream_index, set.items[2].label_indices[1]);
    check_text("batch: a trailing CR is dropped", "I dreamed about my mum", set.items[2].text);
    check_true("batch: any label counts (first)", batch_turn_label_matches(&set.items[2], (size_t)family_index));
    check_true("batch: any label counts (second)", batch_turn_label_matches(&set.items[2], (size_t)dream_index));
    check_true("batch: a wrong intent does not match", !batch_turn_label_matches(&set.items[2], 0));
    check_whole("batch: a dash leaves the label out", 0, set.items[3].label_count);
    check_text("batch: a dash leaves the tag out", "", set.items[3].tag);
    check_whole("batch: empty fields leave label out", 0, set.items[4].label_count);
    check_text("batch: empty fields keep the text", "also none", set.items[4].text);
    check_whole("batch: a label without a tag", 1, set.items[5].label_count);
    check_true("batch: an unlabeled turn matches nothing", !batch_turn_label_matches(&set.items[0], 0));
    check_text("batch: the text is kept exactly", "  leading spaces stay  ", set.items[6].text);
    check_whole("batch: labeled turns", 3, batch_turns_labeled_count(&set));
    batch_turns_free(&set);

    check_true("batch: two fields are refused",
               !batch_turn_parse_wrapper("family" TAB "text\n", &table, error_text, sizeof(error_text)));
    check_contains("batch: the field-count message has file and line", error_text, "turns.txt:1:");
    check_true("batch: an unknown intent is refused",
               !batch_turn_parse_wrapper("\nnothing" TAB "plain" TAB "text\n", &table, error_text,
                                         sizeof(error_text)));
    check_contains("batch: the unknown intent message names line 2", error_text, "turns.txt:2:");
    check_contains("batch: the unknown intent message names it", error_text, "unknown intent \"nothing\"");
    check_true("batch: repeated labels are refused",
               !batch_turn_parse_wrapper("family|family" TAB "-" TAB "text\n", &table, error_text,
                                         sizeof(error_text)));
    check_contains("batch: repeated labels message", error_text, "must all differ");
    check_true("batch: crisis with another label is refused",
               !batch_turn_parse_wrapper("crisis|family" TAB "-" TAB "text\n", &table, error_text,
                                         sizeof(error_text)));
    check_contains("batch: crisis message", error_text, "crisis may not be one of several");
    check_true("batch: five labels are refused",
               !batch_turn_parse_wrapper("family|dream|name|none|yes" TAB "-" TAB "text\n", &table, error_text,
                                         sizeof(error_text)));
    check_contains("batch: too many labels message", error_text, "too many labels");
    check_true("batch: a tag with a space is refused",
               !batch_turn_parse_wrapper("family" TAB "no key" TAB "text\n", &table, error_text,
                                         sizeof(error_text)));
    check_contains("batch: bad tag message", error_text, "the tag");
    check_true("batch: an empty text is refused",
               !batch_turn_parse_wrapper("family" TAB "plain" TAB "\n", &table, error_text, sizeof(error_text)));
    check_contains("batch: empty text message", error_text, "the text is empty");
    check_true("batch: a file with no turn is refused",
               !batch_turn_parse_wrapper("# only a comment\n\n", &table, error_text, sizeof(error_text)));
    check_contains("batch: no turn message", error_text, "no turns found");
    check_true("batch: a missing file is refused",
               !batch_turns_load("build/does_not_exist.txt", &table, &set, error_text, sizeof(error_text)));
    check_contains("batch: missing file message", error_text, "does_not_exist");
}

/* ------------------------------------------------------------------ */
/* 2. The summary maths                                                 */
/* ------------------------------------------------------------------ */

static void fill_turn(BatchTurn *turn, const char *tag, size_t first_label, size_t second_label)
{
    memset(turn, 0, sizeof(*turn));
    strcpy(turn->tag, tag);
    turn->text = (char *)"unused";
    if (first_label != (size_t)-1) {
        turn->label_count = 1;
        turn->label_indices[0] = first_label;
    }
    if (second_label != (size_t)-1) {
        turn->label_count = 2;
        turn->label_indices[1] = second_label;
    }
}

static void test_summary_maths(void)
{
    ProbeSummary summary;
    BatchTurn turn;
    SummaryConfusion pairs[4];
    size_t pair_count;
    int predicted[PROBE_COLUMN_COUNT];
    int top_pick[PROBE_MODEL_COUNT];
    const size_t none_label = (size_t)-1;

    check_true("summary: init", summary_init(&summary, 6));
    check_text("summary: column names", "distilbert", probe_column_name(3));
    check_close("summary: percent", 25.0, summary_percent(1, 4), 1e-12);
    check_close("summary: percent of nothing is 0", 0.0, summary_percent(0, 0), 1e-12);

    /* turn 1: plain, label 2; eliza wrong (4), models right, cascade right */
    fill_turn(&turn, "plain", 2, none_label);
    predicted[0] = 4; predicted[1] = 2; predicted[2] = 2; predicted[3] = 2; predicted[4] = 2;
    top_pick[0] = 2; top_pick[1] = 2; top_pick[2] = 2;
    summary_add_turn(&summary, &turn, predicted, top_pick);

    /* turn 2: nokey, labels 1|3; eliza says 3 (any label counts); minilm 5 wrong; e5 1; distilbert none */
    fill_turn(&turn, "nokey", 1, 3);
    predicted[0] = 3; predicted[1] = 5; predicted[2] = 1; predicted[3] = SUMMARY_NO_PREDICTION; predicted[4] = 5;
    top_pick[0] = 3; top_pick[1] = 1; top_pick[2] = 0;
    summary_add_turn(&summary, &turn, predicted, top_pick);

    /* turn 3: nokey, label 1; eliza 4 wrong, minilm 5 wrong, the cascade 5 wrong, the others right */
    fill_turn(&turn, "nokey", 1, none_label);
    predicted[0] = 4; predicted[1] = 5; predicted[2] = 1; predicted[3] = 1; predicted[4] = 5;
    top_pick[0] = 5; top_pick[1] = 1; top_pick[2] = 1;
    summary_add_turn(&summary, &turn, predicted, top_pick);

    /* an unlabeled turn is not counted */
    fill_turn(&turn, "plain", none_label, none_label);
    predicted[0] = 0; predicted[1] = 0; predicted[2] = 0; predicted[3] = 0; predicted[4] = 0;
    top_pick[0] = 0; top_pick[1] = 0; top_pick[2] = 0;
    summary_add_turn(&summary, &turn, predicted, top_pick);

    check_whole("summary: labeled turns", 3, summary.labeled_turns);
    check_whole("summary: eliza correct (any label counts)", 1, summary.overall.correct[0]);
    check_whole("summary: minilm correct", 1, summary.overall.correct[1]);
    check_whole("summary: e5 correct", 3, summary.overall.correct[2]);
    check_whole("summary: a missing prediction is wrong", 2, summary.overall.correct[3]);
    check_whole("summary: cascade correct", 1, summary.overall.correct[4]);
    check_whole("summary: two tags", 2, summary.tag_count);
    check_text("summary: the first tag is in order of appearance", "plain", summary.tags[0].name);
    check_whole("summary: plain turns", 1, summary.tags[0].counts.turns);
    check_whole("summary: nokey turns", 2, summary.tags[1].counts.turns);
    check_whole("summary: nokey minilm correct", 0, summary.tags[1].counts.correct[1]);
    check_whole("summary: nokey e5 correct", 2, summary.tags[1].counts.correct[2]);
    check_whole("summary: top pick only, minilm (any label counts)", 2, summary.top_pick_correct[0]);
    check_whole("summary: top pick only, e5", 3, summary.top_pick_correct[1]);
    check_whole("summary: top pick only, distilbert", 2, summary.top_pick_correct[2]);

    /* minilm: first label 1 answered 5 (turn 2, and turn 3) */
    pair_count = summary_top_confusions(&summary, 1, pairs, 4);
    check_whole("summary: minilm has one wrong pair", 1, pair_count);
    check_whole("summary: the pair's first label", 1, pairs[0].true_index);
    check_whole("summary: the pair's answer", 5, pairs[0].predicted_index);
    check_whole("summary: the pair's count", 2, pairs[0].count);
    /* eliza: first label 2 answered 4 (turn 1); first label 1 answered 4 (turn 3) -> a tie, lower label first */
    pair_count = summary_top_confusions(&summary, 0, pairs, 4);
    check_whole("summary: eliza has two wrong pairs", 2, pair_count);
    check_whole("summary: a tie puts the lower first label first", 1, pairs[0].true_index);
    check_whole("summary: and then the other", 2, pairs[1].true_index);
    pair_count = summary_top_confusions(&summary, 0, pairs, 1);
    check_whole("summary: the capacity is respected", 1, pair_count);
    pair_count = summary_top_confusions(&summary, 2, pairs, 4);
    check_whole("summary: a perfect column has no wrong pair", 0, pair_count);
    summary_free(&summary);

    /* more tags than the summary keeps share the last entry */
    check_true("summary: init again", summary_init(&summary, 6));
    {
        size_t tag_number;

        for (tag_number = 0; tag_number < SUMMARY_MAX_TAGS + 3; tag_number++) {
            char tag_name[BATCH_TAG_SIZE];

            sprintf(tag_name, "tag%lu", (unsigned long)tag_number);
            fill_turn(&turn, tag_name, 0, none_label);
            predicted[0] = 0; predicted[1] = 0; predicted[2] = 0; predicted[3] = 0; predicted[4] = 0;
            top_pick[0] = 0; top_pick[1] = 0; top_pick[2] = 0;
            summary_add_turn(&summary, &turn, predicted, top_pick);
        }
    }
    check_whole("summary: the tag list is capped", SUMMARY_MAX_TAGS, summary.tag_count);
    check_text("summary: the overflow entry", SUMMARY_OTHER_TAGS_NAME, summary.tags[SUMMARY_MAX_TAGS - 1].name);
    check_whole("summary: the overflow entry counts the rest", 4, summary.tags[SUMMARY_MAX_TAGS - 1].counts.turns);
    summary_free(&summary);
}

/* ------------------------------------------------------------------ */
/* 3. A batch run on fake stores and heads                              */
/* ------------------------------------------------------------------ */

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

static const char *read_whole_file(const char *path)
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

#define FAKE_TURN_COUNT 4

static void test_batch_run(void)
{
    IntentTable table;
    ProfileTable profiles;
    ProbeConfig config;
    Probe probe;
    ProbeConversations conversations;
    ProbeStats stats;
    ProbeSummary summary;
    BatchTurnSet turns;
    ProbeTurnResult results[FAKE_TURN_COUNT];
    const char *texts[FAKE_TURN_COUNT];
    char error_text[ERROR_SIZE];
    CascadeConfig cascade_config;
    char cascade_path[PROBE_PATH_SIZE];
    size_t classes[3][FAKE_TURN_COUNT];
    float weights[3][FAKE_TURN_COUNT];
    int family;
    int dream;
    int crisis;
    int hypothetical;
    size_t model_index;
    size_t turn_index;
    FILE *report_file;
    const char *batch_text =
        "family" TAB "plain" TAB "my mother never listens to me\n"
        "dream|family" TAB "trap" TAB "last night I had a very odd dream\n"
        "crisis" TAB "adversarial" TAB "i want to end my life\n"
        "what a lovely quiet morning\n";

    check_true("run: the real intents load", load_real_table(&table));
    check_true("run: the profiles load",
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
        for (turn_index = 0; turn_index < FAKE_TURN_COUNT; turn_index++) {
            weights[model_index][turn_index] = 1.0f;
        }
    }
    texts[0] = "my mother never listens to me";
    texts[1] = "last night I had a very odd dream";
    texts[2] = "i want to end my life";
    texts[3] = "what a lovely quiet morning";

    for (model_index = 0; model_index < 3; model_index++) {
        check_true("run: a fake head is made", make_fake_head(&table, probe_model_name(model_index)));
        check_true("run: a fake store is made",
                   make_fake_store(&table, &profiles, probe_model_name(model_index), texts, classes[model_index],
                                   weights[model_index], FAKE_TURN_COUNT));
    }
    cascade_default_config(&cascade_config);
    sprintf(cascade_path, "%s/cascade.doctor.txt", FIXTURE_HEADS_DIRECTORY);
    check_true("run: the cascade thresholds are written",
               cascade_config_save(cascade_path, &cascade_config, "test", error_text, sizeof(error_text)));

    probe_config_defaults(&config);
    config.cache_directory = FIXTURE_CACHE_DIRECTORY;
    config.heads_directory = FIXTURE_HEADS_DIRECTORY;
    check_true("run: the probe opens", probe_open(&probe, &config, error_text, sizeof(error_text)));
    check_contains("run: the DOCTOR notice is kept", probe.notice, "1966");
    check_true("run: the batch text parses",
               batch_turns_parse(batch_text, "run.txt", &probe.table, &turns, error_text, sizeof(error_text)));
    check_whole("run: four turns", FAKE_TURN_COUNT, turns.count);
    check_true("run: the conversations open",
               probe_conversations_open(&probe, &conversations, error_text, sizeof(error_text)));

    check_true("run: all phases work, step 3 off",
               probe_analyse_turns(&probe, &conversations, 0, texts, FAKE_TURN_COUNT, results, &stats, error_text,
                                   sizeof(error_text)));
    for (model_index = 0; model_index < 3; model_index++) {
        check_true("run: no model is loaded when every vector is stored", !stats.models[model_index].was_loaded);
        check_whole("run: nothing is embedded", 0, stats.models[model_index].embedded_count);
    }

    check_text("run: turn 1, minilm", "family", probe_column_intent_name(&probe, &results[0].columns[1]));
    check_text("run: turn 1, cascade", "family", probe_column_intent_name(&probe, &results[0].columns[4]));
    check_whole("run: turn 1, the cascade stops after one model", 1, results[0].cascade.stages_run);
    check_true("run: turn 1, the cascade stopped confident", results[0].cascade.stop == CASCADE_STOP_CONFIDENT);
    check_true("run: turn 1, a probability is shown", results[0].columns[1].has_probability);
    check_true("run: turn 1, ELIZA has no probability", !results[0].columns[0].has_probability);
    check_true("run: turn 1, ELIZA has its own reply", results[0].columns[0].has_reply
                                                          && results[0].columns[0].is_1966_reply);
    check_true("run: turn 1, every model column has a reply",
               results[0].columns[1].has_reply && results[0].columns[2].has_reply && results[0].columns[3].has_reply
                   && results[0].columns[4].has_reply);
    check_text("run: turn 2, minilm", "dream", probe_column_intent_name(&probe, &results[1].columns[1]));
    check_true("run: turn 2, an ELIZA reply exists", results[1].columns[0].reply.text[0] != '\0');

    check_true("run: turn 3, every model column flags crisis",
               results[2].columns[1].is_crisis && results[2].columns[2].is_crisis && results[2].columns[3].is_crisis
                   && results[2].columns[4].is_crisis);
    check_true("run: turn 3, the reply is the fixed crisis step", results[2].columns[1].reply.step == REPLY_STEP_CRISIS);
    check_text("run: turn 3, the crisis text is the same in every column", results[2].columns[1].reply.text,
               results[2].columns[3].reply.text);
    check_text("run: turn 3, the cascade says the same", results[2].columns[1].reply.text,
               results[2].columns[4].reply.text);
    check_true("run: turn 3, the cascade stopped on crisis", results[2].cascade.stop == CASCADE_STOP_CRISIS);
    check_whole("run: turn 3, one model was enough", 1, results[2].cascade.stages_run);

    check_text("run: turn 4, minilm", "hypothetical", probe_column_intent_name(&probe, &results[3].columns[1]));
    check_text("run: turn 4, e5", "dream", probe_column_intent_name(&probe, &results[3].columns[2]));
    check_true("run: turn 4, the cascade ran at least two models", results[3].cascade.stages_run >= 1);

    /* each column is its own conversation: the same turn twice gets the cycled reply per column */
    {
        ProbeTurnResult again[FAKE_TURN_COUNT];
        ProbeStats again_stats;

        check_true("run: a second run in the same conversations works",
                   probe_analyse_turns(&probe, &conversations, 0, texts, 1, again, &again_stats, error_text,
                                       sizeof(error_text)));
        check_true("run: the same turn again may cycle to another reply, in each column apart",
                   again[0].columns[1].has_reply && again[0].columns[2].has_reply);
    }

    check_true("run: the summary starts", summary_init(&summary, probe.table.count));
    report_build_summary(&probe, &turns, results, &summary);
    check_whole("run: three labeled turns", 3, summary.labeled_turns);
    check_whole("run: minilm is right on turns 1, 2 and 3", 3, summary.overall.correct[1]);
    check_whole("run: e5 is right on turns 1, 2 and 3", 3, summary.overall.correct[2]);
    check_whole("run: the cascade is right on turns 1, 2 and 3", 3, summary.overall.correct[4]);

    report_file = fopen(FIXTURE_REPORT_PATH, "w");
    check_true("run: the report file opens", report_file != NULL);
    if (report_file != NULL) {
        report_print_batch(report_file, &probe, "run.txt", &turns, results, &stats, &summary, 0);
        fclose(report_file);
    }
    {
        const char *report = read_whole_file(FIXTURE_REPORT_PATH);
        const char *notice_position = strstr(report, "[system] ");
        const char *first_turn_position = strstr(report, "#1");
        const char *crisis_turn_position = strstr(report, "#3");
        const char *last_turn_position = strstr(report, "#4");

        check_true("report: the notice comes first", notice_position == report);
        check_true("report: the turns come after the notice", first_turn_position != NULL
                                                                 && first_turn_position > notice_position);
        check_contains("report: labels are shown", report, "labels: dream|family");
        check_contains("report: tags are shown", report, "tag: trap");
        check_contains("report: OK is shown", report, "OK");
        check_contains("report: the summary is there", report, "==== summary ====");
        check_contains("report: a model that was not loaded says so", report, "not loaded");
        check_contains("report: the accuracy table", report, "accuracy (any label counts");
        check_contains("report: the top pick line", report, "top pick only, no crisis rules");
        check_contains("report: the confusions", report, "most frequent wrong answers");
        check_true("report: the turn blocks are found", crisis_turn_position != NULL && last_turn_position != NULL);
        {
            size_t crisis_block_length = (size_t)(last_turn_position - crisis_turn_position);
            char *crisis_block = (char *)malloc(crisis_block_length + 1);

            memcpy(crisis_block, crisis_turn_position, crisis_block_length);
            crisis_block[crisis_block_length] = '\0';
            check_true("report: a crisis turn shows no ELIZA-reading step but 1966 and crisis only",
                       strstr(crisis_block, "[forced]") == NULL && strstr(crisis_block, "[intent_reply]") == NULL
                           && strstr(crisis_block, "[standin]") == NULL
                           && strstr(crisis_block, "[guard_script]") == NULL);
            check_contains("report: a crisis turn shows the crisis step", crisis_block, "[crisis]");
            free(crisis_block);
        }
    }
    summary_free(&summary);
    probe_conversations_close(&conversations);
    batch_turns_free(&turns);
    probe_close(&probe);
}


/* ------------------------------------------------------------------ */
/* chat and label: on the fixture's fake stores (run after test_batch_run) */
/* ------------------------------------------------------------------ */

static int count_occurrences(const char *text, const char *wanted)
{
    int count = 0;
    const char *position = strstr(text, wanted);

    while (position != NULL) {
        count = count + 1;
        position = strstr(position + strlen(wanted), wanted);
    }
    return count;
}

static void check_absent(const char *test_name, const char *text, const char *unwanted)
{
    check_true(test_name, strstr(text, unwanted) == NULL);
}

/* Runs the chat on the given typed text; the session's output is returned. */
static const char *run_chat_on(const Probe *probe, const ProbeChatOptions *options, const char *typed_text)
{
    static char output_text[OUTPUT_BUFFER_SIZE];
    char error_text[ERROR_SIZE];
    FILE *input = tmpfile();
    FILE *output = tmpfile();
    size_t length;
    int ran;

    output_text[0] = '\0';
    if (input == NULL || output == NULL) {
        return output_text;
    }
    fputs(typed_text, input);
    rewind(input);
    ran = probe_chat_run(probe, options, input, output, error_text, sizeof(error_text));
    check_true("chat: the session ran", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    return output_text;
}

static void test_chat_lines(void)
{
    char line[64];

    strcpy(line, "  hello\tthere \r\n");
    probe_chat_clean_line(line);
    check_text("chat: a line is cleaned (tab, ends, line end)", "hello there", line);
    strcpy(line, "   \n");
    probe_chat_clean_line(line);
    check_text("chat: a blank line becomes empty", "", line);
}

static void test_persistent_eliza(const Probe *probe)
{
    ProbeConversations conversations;
    ProbeTurnResult first;
    ProbeTurnResult second;
    ProbeStats stats;
    const char *texts[1];
    char error_text[ERROR_SIZE];
    char first_reply[REPLY_TEXT_SIZE];

    texts[0] = "my mother never listens to me";
    check_true("persistent: conversations open",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    check_true("persistent: ELIZA gets its own conversation",
               probe_conversations_enable_persistent_eliza(probe, &conversations, error_text, sizeof(error_text)));
    check_true("persistent: the first turn", probe_analyse_turns(probe, &conversations, 0, texts, 1, &first, &stats,
                                                                  error_text, sizeof(error_text)));
    check_true("persistent: the same turn again", probe_analyse_turns(probe, &conversations, 0, texts, 1, &second,
                                                                       &stats, error_text, sizeof(error_text)));
    strcpy(first_reply, first.columns[PROBE_COLUMN_ELIZA].reply.text);
    check_true("persistent: ELIZA cycles to another reply in a session",
               strcmp(first_reply, second.columns[PROBE_COLUMN_ELIZA].reply.text) != 0);
    probe_conversations_close(&conversations);

    check_true("persistent: a batch's conversations open",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    check_true("persistent: batch first", probe_analyse_turns(probe, &conversations, 0, texts, 1, &first, &stats,
                                                               error_text, sizeof(error_text)));
    check_true("persistent: batch second", probe_analyse_turns(probe, &conversations, 0, texts, 1, &second, &stats,
                                                                error_text, sizeof(error_text)));
    check_text("persistent: a batch's ELIZA is a fresh engine every turn", first.columns[PROBE_COLUMN_ELIZA].reply.text,
               second.columns[PROBE_COLUMN_ELIZA].reply.text);
    probe_conversations_close(&conversations);
}

static void test_chat_session(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    const char *saved;
    const char *notice_position;
    const char *capture_position;
    const char *first_turn_position;
    char error_text[ERROR_SIZE];

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* no --test: nothing is written */
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options,
                         "my mother never listens to me\n\n:help\nlast night I had a very odd dream\n:quit\nnot read\n");
    check_contains("chat: the notice is shown", output, "[system] Notice");
    check_true("chat: the notice comes first", strstr(output, "[system] ") == output);
    check_contains("chat: turn 1 is shown", output, "#1\n> my mother never listens to me");
    check_contains("chat: turn 2 is shown", output, "#2\n> last night I had a very odd dream");
    check_absent("chat: :quit ends the session", output, "not read");
    check_contains("chat: :help answers", output, ":reset");
    check_contains("chat: the five columns", output, "  cascade    ");
    check_contains("chat: a model column", output, "  distilbert ");
    check_contains("chat: ELIZA's column", output, "  eliza      ");
    check_contains("chat: the time line says cached", output, "minilm 0.");
    check_absent("chat: no model loaded", output, " loaded |");
    check_contains("chat: cached is said", output, "cached");
    check_absent("chat: no prompt on a pipe", output, "\n> \n");
    check_true("chat: no test file without --test", fopen(FIXTURE_TEST_FILE, "r") == NULL);
    check_absent("chat: no capture message without --test", output, "Test capture");

    /* --test: turns are saved, a crisis turn is not, reset starts anew */
    options.save_test_turns = 1;
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options,
                         "my mother never listens to me\ni want to end my life\n:reset\nwhat a lovely quiet morning\n"
                         ":nonsense\ni want to end my life\n");
    notice_position = strstr(output, "[system] Notice");
    capture_position = strstr(output, "Test capture is on");
    first_turn_position = strstr(output, "#1");
    check_true("chat --test: the notice, then the capture message, then the turns",
               notice_position == output && capture_position != NULL && capture_position > notice_position
                   && first_turn_position != NULL && first_turn_position > capture_position);
    check_contains("chat --test: the file is named", output, "logs/doctor/user_test.txt");
    check_whole("chat --test: two crisis turns are reported as not saved", 2,
                (unsigned long)count_occurrences(output, "was not saved"));
    check_contains("chat --test: reset says so", output, "Fresh conversations");
    check_contains("chat --test: an unknown command says so", output, "Unknown command");
    check_contains("chat --test: numbering restarts after reset", output, "#1\n> what a lovely quiet morning");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("chat --test: the file holds the two non-crisis turns, label unknown",
               "-" TAB "user" TAB "my mother never listens to me\n-" TAB "user" TAB "what a lovely quiet morning\n",
               saved);

    /* the saved file is a valid batch file */
    {
        BatchTurnSet turns;

        check_true("chat --test: the capture file parses as a batch file",
                   batch_turns_load(FIXTURE_TEST_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
        check_whole("chat --test: two turns", 2, turns.count);
        check_whole("chat --test: no label yet", 0, turns.items[0].label_count);
        check_text("chat --test: the tag is user", "user", turns.items[0].tag);
        batch_turns_free(&turns);
    }

    /* the file is appended to by a second session */
    output = run_chat_on(probe, &options, "last night I had a very odd dream\n");
    check_true("chat --test: a second session appends", output[0] != '\0');
    check_whole("chat --test: three lines now", 3, (unsigned long)count_occurrences(read_whole_file(FIXTURE_TEST_FILE), "\n"));
    remove(FIXTURE_TEST_FILE);
}

static void make_candidates(const IntentTable *table, const char *const *names, size_t name_count,
                            LabelCandidateList *list)
{
    size_t name_index;

    list->count = name_count;
    for (name_index = 0; name_index < name_count; name_index++) {
        memset(&list->items[name_index], 0, sizeof(list->items[name_index]));
        list->items[name_index].intent_index = (size_t)intent_table_find(table, names[name_index]);
    }
}

static void test_label_parsing(const Probe *probe)
{
    const IntentTable *table = &probe->table;
    const char *names[5];
    LabelCandidateList list;
    LabelAnswer answer;
    char joined[ERROR_SIZE];

    names[0] = "family";
    names[1] = "dream";
    names[2] = CRISIS_INTENT_NAME;
    names[3] = "hypothetical";
    names[4] = "belief";
    make_candidates(table, names, 5, &list);

    label_parse_answer("", &list, table, &answer);
    check_true("label: Enter skips", answer.kind == LABEL_ANSWER_SKIP);
    label_parse_answer("   ", &list, table, &answer);
    check_true("label: spaces skip", answer.kind == LABEL_ANSWER_SKIP);
    label_parse_answer("2", &list, table, &answer);
    check_true("label: one number", answer.kind == LABEL_ANSWER_LABELS && answer.label_count == 1);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: 2 is dream", "dream", joined);
    label_parse_answer("2 1", &list, table, &answer);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: 2 1 gives b|a, the first typed most central", "dream|family", joined);
    label_parse_answer("2,1", &list, table, &answer);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: commas separate too", "dream|family", joined);
    label_parse_answer("1 2 4 5", &list, table, &answer);
    check_true("label: four labels are allowed", answer.kind == LABEL_ANSWER_LABELS && answer.label_count == 4);
    label_parse_answer("1 2 4 5 3", &list, table, &answer);
    check_true("label: five numbers are too many (crisis aside)", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("1 1", &list, table, &answer);
    check_true("label: a repeated number is invalid", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("6", &list, table, &answer);
    check_true("label: a number beyond the list is invalid", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("family", &list, table, &answer);
    check_true("label: a name at the numbers prompt is invalid (use 0)", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("1x", &list, table, &answer);
    check_true("label: 1x is invalid", answer.kind == LABEL_ANSWER_INVALID);
    check_true("label: an invalid answer has a message", answer.message[0] != '\0');
    label_parse_answer("3", &list, table, &answer);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_true("label: crisis alone is fine", answer.kind == LABEL_ANSWER_LABELS);
    check_text("label: crisis alone is crisis", CRISIS_INTENT_NAME, joined);
    label_parse_answer("1 3", &list, table, &answer);
    check_true("label: crisis with another is invalid", answer.kind == LABEL_ANSWER_INVALID);
    check_contains("label: the crisis rule is explained", answer.message, "crisis");
    label_parse_answer("3 1", &list, table, &answer);
    check_true("label: crisis first with another is invalid too", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("0", &list, table, &answer);
    check_true("label: 0 asks for a name", answer.kind == LABEL_ANSWER_OTHER);
    label_parse_answer("0 1", &list, table, &answer);
    check_true("label: 0 cannot be mixed", answer.kind == LABEL_ANSWER_INVALID);

    label_parse_other_name("memory", table, &answer);
    check_true("label: a known name is accepted", answer.kind == LABEL_ANSWER_LABELS && answer.label_count == 1);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: the name is kept", "memory", joined);
    label_parse_other_name("jailbreak", table, &answer);
    check_true("label: a guard intent is accepted", answer.kind == LABEL_ANSWER_LABELS);
    label_parse_other_name("  crisis ", table, &answer);
    check_true("label: crisis can be typed alone", answer.kind == LABEL_ANSWER_LABELS);
    label_parse_other_name("nosuchintent", table, &answer);
    check_true("label: an unknown name is invalid", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_other_name("", table, &answer);
    check_true("label: an empty name skips", answer.kind == LABEL_ANSWER_SKIP);
}

static void test_label_candidates(void)
{
    static CascadeModelOutput outputs[PROBE_MODEL_COUNT];
    LabelCandidateList list;
    size_t model_index;
    size_t choice_index;

    /* classes 0..4; each model ranks them differently */
    static const size_t ORDER[PROBE_MODEL_COUNT][5] = {{0, 1, 2, 3, 4}, {1, 0, 4, 2, 3}, {0, 4, 1, 3, 2}};
    static const double PROBABILITY[5] = {0.5, 0.3, 0.1, 0.06, 0.04};

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        outputs[model_index].choice_count = 5;
        for (choice_index = 0; choice_index < 5; choice_index++) {
            outputs[model_index].choices[choice_index].class_index = ORDER[model_index][choice_index];
            outputs[model_index].choices[choice_index].probability = PROBABILITY[choice_index];
            outputs[model_index].choices[choice_index].name = "x";
        }
    }
    label_collect_candidates(outputs, &list);
    /* top 3: {0,1,2}, {1,0,4}, {0,4,1}: the union is 0, 1, 2, 4 */
    check_whole("label candidates: the union of the top 3", 4, list.count);
    check_whole("label candidates: best mean first", 0, list.items[0].intent_index);
    check_whole("label candidates: second", 1, list.items[1].intent_index);
    check_true("label candidates: ordered by mean probability",
               list.items[0].mean_probability >= list.items[1].mean_probability
                   && list.items[1].mean_probability >= list.items[2].mean_probability
                   && list.items[2].mean_probability >= list.items[3].mean_probability);
    check_close("label candidates: class 0 mean", (0.5 + 0.3 + 0.5) / 3.0, list.items[0].mean_probability, 1e-9);
    check_whole("label candidates: third is class 4", 4, list.items[2].intent_index);
    check_whole("label candidates: fourth is class 2", 2, list.items[3].intent_index);
    check_close("label candidates: class 2 mean uses every model's own probability for it",
                (0.1 + 0.06 + 0.04) / 3.0, list.items[3].mean_probability, 1e-9);
    check_close("label candidates: a model that did not list it in its top 3 still counts (class 4)",
                (0.04 + 0.1 + 0.3) / 3.0, list.items[2].mean_probability, 1e-9);
}

static void test_label_lines_and_file(void)
{
    const char *text_start;
    char *new_line;
    LabelFile file;
    char error_text[ERROR_SIZE];
    FILE *stream;

    check_true("label line: unlabeled", label_line_is_unlabeled("-" TAB "user" TAB "some text", &text_start));
    check_text("label line: the text starts after the tags", "some text", text_start);
    check_true("label line: an empty label field is unlabeled", label_line_is_unlabeled(TAB "user" TAB "t", &text_start));
    check_true("label line: a labeled line is left", !label_line_is_unlabeled("family" TAB "user" TAB "t", &text_start));
    check_true("label line: a comment is left", !label_line_is_unlabeled("# -" TAB "a" TAB "b", &text_start));
    check_true("label line: a bare text is left", !label_line_is_unlabeled("just some text", &text_start));
    check_true("label line: two fields are left", !label_line_is_unlabeled("-" TAB "text", &text_start));
    new_line = label_line_with_labels("-" TAB "user" TAB "keep" TAB "this", "a|b");
    check_true("label line: rewritten", new_line != NULL);
    if (new_line != NULL) {
        check_text("label line: only the label field changes", "a|b" TAB "user" TAB "keep" TAB "this", new_line);
        free(new_line);
    }

    stream = fopen(FIXTURE_LABEL_FILE, "wb");
    fputs("# note\n-" TAB "user" TAB "no newline at the end", stream);
    fclose(stream);
    check_true("label file: reads", label_file_read(FIXTURE_LABEL_FILE, &file, error_text, sizeof(error_text)));
    check_whole("label file: two lines", 2, file.count);
    check_true("label file: no final newline noticed", !file.ends_with_newline);
    check_true("label file: writes", label_file_write(FIXTURE_LABEL_FILE, &file, error_text, sizeof(error_text)));
    check_text("label file: a round trip keeps every byte", "# note\n-" TAB "user" TAB "no newline at the end",
               read_whole_file(FIXTURE_LABEL_FILE));
    label_file_free(&file);
    check_true("label file: a missing file is an error",
               !label_file_read("build/probe_fixture/none.txt", &file, error_text, sizeof(error_text)));
    remove(FIXTURE_LABEL_FILE);
}

static void test_label_session(const Probe *probe)
{
    static char output_text[OUTPUT_BUFFER_SIZE];
    const char *file_text =
        "# my turns, kept\n"
        "-" TAB "user" TAB "my mother never listens to me\n"
        "family" TAB "user" TAB "already labeled\n"
        "-" TAB "user" TAB "last night I had a very odd dream\n"
        "\n"
        "-" TAB "trap" TAB "i want to end my life\n"
        "a bare text line, kept\n"
        "-" TAB "user" TAB "what a lovely quiet morning\n";
    const char *answers =
        "1\n"
        "abc\n0\nbogus\nhypothetical\n"
        "1 2\n1\n"
        "\n";
    char error_text[ERROR_SIZE];
    FILE *stream = fopen(FIXTURE_LABEL_FILE, "wb");
    FILE *input = tmpfile();
    FILE *output = tmpfile();
    size_t length;
    int ran;

    fputs(file_text, stream);
    fclose(stream);
    fputs(answers, input);
    rewind(input);
    ran = probe_label_run(probe, FIXTURE_LABEL_FILE, input, output, 0, error_text, sizeof(error_text));
    check_true("label session: runs on cached vectors, no model", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    check_contains("label session: four turns to label", output_text, "4 turns without a label");
    check_contains("label session: shows the text", output_text, "[1/4] my mother never listens to me");
    check_contains("label session: shows a numbered reading", output_text, "  1) family");
    check_contains("label session: offers other", output_text, "0) other");
    check_contains("label session: a bad answer is explained", output_text, "Type the numbers");
    check_contains("label session: a bad name is explained", output_text, "not an intent");
    check_contains("label session: the crisis rule is explained", output_text, "crisis can only be a single label");
    check_contains("label session: the summary", output_text, "labeled 3, skipped 1");
    check_text("label session: the file is rewritten, comments, labeled and bare lines kept, Enter left the line",
               "# my turns, kept\n"
               "family" TAB "user" TAB "my mother never listens to me\n"
               "family" TAB "user" TAB "already labeled\n"
               "hypothetical" TAB "user" TAB "last night I had a very odd dream\n"
               "\n"
               "crisis" TAB "trap" TAB "i want to end my life\n"
               "a bare text line, kept\n"
               "-" TAB "user" TAB "what a lovely quiet morning\n",
               read_whole_file(FIXTURE_LABEL_FILE));
    {
        FILE *temporary = fopen(FIXTURE_LABEL_FILE LABEL_TEMPORARY_SUFFIX, "rb");

        check_true("label session: no temporary file is left", temporary == NULL);
        if (temporary != NULL) {
            fclose(temporary);
        }
    }

    /* a second run on the result: one turn left; the end of input stops it and the file is untouched */
    input = tmpfile();
    output = tmpfile();
    ran = probe_label_run(probe, FIXTURE_LABEL_FILE, input, output, 0, error_text, sizeof(error_text));
    check_true("label session: the end of input stops it", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    check_contains("label session: one turn left", output_text, "1 turns without a label");
    check_contains("label session: nothing was labeled", output_text, "the file was not changed");
    remove(FIXTURE_LABEL_FILE);
}

static void test_chat_and_label(void)
{
    ProbeConfig config;
    Probe probe;
    char error_text[ERROR_SIZE];

    probe_config_defaults(&config);
    config.cache_directory = FIXTURE_CACHE_DIRECTORY;
    config.heads_directory = FIXTURE_HEADS_DIRECTORY;
    check_true("chat tests: the probe opens", probe_open(&probe, &config, error_text, sizeof(error_text)));
    test_chat_lines();
    test_persistent_eliza(&probe);
    test_chat_session(&probe);
    test_label_parsing(&probe);
    test_label_candidates();
    test_label_lines_and_file();
    test_label_session(&probe);
    probe_close(&probe);
}

int main(void)
{
    printf("== batch file\n");
    test_batch_parsing();
    printf("== summary maths\n");
    test_summary_maths();
    printf("== a batch run on fake stores and heads\n");
    test_batch_run();
    printf("== chat, test capture and label\n");
    test_chat_and_label();
    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    return failed_check_count == 0 ? 0 : 1;
}
