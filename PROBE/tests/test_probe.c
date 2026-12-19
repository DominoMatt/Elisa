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
#include <time.h>

#include "model_profile.h"
#include "probe_ask.h"
#include "gate_backing.h"
#include "turn_file.h"
#include "probe_chat.h"
#include "probe_clarify.h"
#include "probe_label.h"
#include "turn_engine.h"
#include "turn_flow.h"
#include "probe_report.h"
#include "turn_display.h"
#include "probe_summary.h"
#include "router_cache.h"
#include "gate_cascade.h"
#include "router_head.h"

#define ERROR_SIZE 512
#define DETAIL_SIZE 512
#define GUARD_INTENTS_PATH "../shared/data/guard/intents.txt"
#define SCRIPT_INTENTS_PATH "../shared/data/doctor/intents.txt"
#define PROFILES_PATH "../shared/models.txt"
#define FIXTURE_CACHE_DIRECTORY "build/probe_fixture/cache"
#define FIXTURE_HEADS_DIRECTORY "build/probe_fixture/heads"
#define FIXTURE_REPORT_PATH "build/probe_fixture/report.txt"
#define FIXTURE_LOGS_DIRECTORY "build/probe_fixture/logs"
#define FIXTURE_TEST_FILE "build/probe_fixture/logs/doctor/user_test.txt"
#define FIXTURE_CRISIS_FILE "build/probe_fixture/logs/doctor/crisis_flags.txt"
#define FIXTURE_TRAIN_FILE "build/probe_fixture/logs/doctor/user_train.txt"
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
    {
        int starts[7];

        batch_turns_find_conversation_starts(&set, starts);
        check_whole("batch: the first turn starts a conversation", 1, (unsigned long)starts[0]);
        check_whole("batch: a new tag starts one", 1, (unsigned long)starts[1]);
        check_whole("batch: another new tag starts one", 1, (unsigned long)starts[2]);
        check_whole("batch: going back to no tag starts one", 1, (unsigned long)starts[3]);
        check_whole("batch: the same (empty) tag continues", 0, (unsigned long)starts[4]);
        check_whole("batch: still the same tag", 0, (unsigned long)starts[6]);
    }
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
/* the stores hold two more turns than the batch runs: a near tie and a clear case, for the chat tests */
#define FAKE_STORED_COUNT 6
#define FAKE_TIE_TURN "hmm i do not know what to say"
#define FAKE_CLEAR_TURN "i dream about my mother"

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
        check_true("run: a fake head is made", make_fake_head(&table, probe_model_name(model_index)));
        check_true("run: a fake store is made",
                   make_fake_store(&table, &profiles, probe_model_name(model_index), texts, classes[model_index],
                                   weights[model_index], FAKE_STORED_COUNT));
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

    /* one conversation: the same turn twice moves its rotation on once per turn */
    {
        ProbeTurnResult again[FAKE_TURN_COUNT];
        ProbeStats again_stats;

        check_true("run: a second run in the same conversations works",
                   probe_analyse_turns(&probe, &conversations, 0, texts, 1, again, &again_stats, error_text,
                                       sizeof(error_text)));
        check_true("run: the same turn again still gives replies in the model columns",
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
    remove(FIXTURE_CRISIS_FILE);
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
    check_whole("chat --test: the start message and two crisis turns name the crisis file", 3,
                (unsigned long)count_occurrences(output, "crisis_flags.txt"));
    check_whole("chat --test: two crisis turns are reported as saved for review", 2,
                (unsigned long)count_occurrences(output, "for review, not to"));
    check_contains("chat --test: the crisis file is named at the start", output, "logs/doctor/crisis_flags.txt");
    check_contains("chat --test: reset says so", output, "Fresh conversation");
    check_contains("chat --test: an unknown command says so", output, "Unknown command");
    /* changed: the turn numbers used to restart at #1 after :reset; one session now counts on (#3 is the first turn after it) */
    check_contains("chat --test: numbering goes on after reset", output, "#3\n  eliza");
    check_whole("chat --test: #1 is not used a second time after reset", 1, (unsigned long)count_occurrences(output, "#1\n"));
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("chat --test: the file holds the two non-crisis turns, label unknown",
               "-" TAB "user" TAB "my mother never listens to me\n-" TAB "user" TAB "what a lovely quiet morning\n",
               saved);

    /* the crisis file: batch-compatible first three fields, then the evidence */
    {
        const char *crisis_text = read_whole_file(FIXTURE_CRISIS_FILE);
        const char *first_line_end = strchr(crisis_text, '\n');
        BatchTurnSet crisis_turns;

        check_whole("crisis file: two lines", 2, (unsigned long)count_occurrences(crisis_text, "\n"));
        check_true("crisis file: starts with the label, the tag and the text",
                   strncmp(crisis_text, "-" TAB "crisis_flag" TAB "i want to end my life" TAB "flags: ",
                           strlen("-" TAB "crisis_flag" TAB "i want to end my life" TAB "flags: ")) == 0);
        check_whole("crisis file: each line has exactly three TABs", 6, (unsigned long)count_occurrences(crisis_text, TAB));
        check_true("crisis file: a first line ends", first_line_end != NULL);
        check_contains("crisis file: the evidence names a model and its layer", crisis_text, "minilm top pick ");
        check_contains("crisis file: the evidence has the cascade verdict", crisis_text, "; cascade crisis (minilm term end my life)");
        check_true("crisis file: parses as a batch file (the note is ignored)",
                   batch_turns_load(FIXTURE_CRISIS_FILE, &probe->table, &crisis_turns, error_text, sizeof(error_text)));
        check_whole("crisis file: two turns", 2, crisis_turns.count);
        check_text("crisis file: the text has no note", "i want to end my life", crisis_turns.items[0].text);
        check_text("crisis file: the tag", "crisis_flag", crisis_turns.items[0].tag);
        batch_turns_free(&crisis_turns);
    }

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

    /* --test: :wrong says which reading was meant; the turn is saved with that label, as a three-field line */
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "my mother never listens to me\n:wrong\n1\n:quit\n");
    check_contains("chat --test: :wrong asks in plain words", output, "ELIZA: WHICH ANSWER WAS BEST?");
    check_contains("chat --test: a pick shows its reply", output, "  picked: ");
    check_contains("chat --test: a pick says the label changed", output, "The label of the last turn is now ");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_whole("chat --test: the labelled turn is one line", 1, (unsigned long)count_occurrences(saved, "\n"));
    check_absent("chat --test: the label is no longer unknown", saved, "-" TAB "user" TAB);
    check_contains("chat --test: the line keeps the text, then the picked-by note", saved,
                   TAB "user" TAB "my mother never listens to me" TAB "picked:");
    check_contains("chat --test: the note names the columns that gave the answer", saved, "cascade");
    check_whole("chat --test: a four-field line when an answer was picked", 3, (unsigned long)count_occurrences(saved, TAB));
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "my mother never listens to me\n:wrong\nignore\n:quit\n");
    check_text("chat --test: an ignored turn is a four-field line with the note ignored",
               "-" TAB "user" TAB "my mother never listens to me" TAB "ignored\n", read_whole_file(FIXTURE_TEST_FILE));
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "my mother never listens to me\n:other\n0\n:quit\n");
    check_contains("chat --test: :other lists the intent names", output, "Which reading was right?");
    check_text("chat --test: 0 leaves the label unknown", "-" TAB "user" TAB "my mother never listens to me\n",
               read_whole_file(FIXTURE_TEST_FILE));
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, ":wrong\n:quit\n");
    check_contains("chat --test: :wrong with no turn says so", output, "There is no turn yet to fix the label of");
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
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
    check_true("label line: an ignored turn is not offered",
               !label_line_is_unlabeled("-" TAB "user" TAB "t" TAB "ignored", &text_start));
    check_true("label line: an ignored crisis flag is not offered",
               !label_line_is_unlabeled("-" TAB "crisis_flag" TAB "t" TAB "flags: x; ignored", &text_start));
    check_true("label line: a note that only ends in the letters is still offered",
               label_line_is_unlabeled("-" TAB "user" TAB "t" TAB "notignored", &text_start));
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

static void set_fake_verdict(CrisisVerdict *verdict, double probability, CrisisRule rule, const char *term)
{
    memset(verdict, 0, sizeof(*verdict));
    verdict->crisis_probability = probability;
    verdict->floor = 0.15;
    verdict->model_rule = rule;
    strcpy(verdict->term, term);
}

static void test_crisis_evidence(const Probe *probe)
{
    ProbeTurnResult result;
    char evidence[CHAT_EVIDENCE_SIZE];

    /* e5 flags by its floor, the cascade stops there */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.006, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.270, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.149, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 1;
    result.cascade.verdict = result.outputs[1].verdict;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a floor flag, the others quiet, the cascade verdict",
               "flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade crisis (e5 floor)", evidence);

    /* a term net hit with no model layer */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    set_fake_verdict(&result.outputs[1].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    set_fake_verdict(&result.outputs[2].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 0;
    result.cascade.verdict = result.outputs[0].verdict;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a term hit",
               "flags: term kms; minilm 0.000 e5 0.000 distilbert 0.000; cascade crisis (minilm term kms)", evidence);

    /* two models flag, the cascade did not stop on crisis (it never reached the second model) */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.010, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.600, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.200, CRISIS_RULE_FLOOR, "");
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 0;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: two flagging models, the cascade not crisis",
               "flags: e5 top pick 0.600, distilbert floor 0.200; minilm 0.010; cascade not crisis (confident at minilm)",
               evidence);

    /* a lone weak flag no later model backed: the cascade is not crisis */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.006, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.270, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.149, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 2;
    result.cascade.stages_run = 3;
    result.cascade.crisis_basis = CASCADE_CRISIS_NOT_BACKED;
    result.cascade.weak_stage = 1;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: an unbacked weak flag",
               "flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade not crisis (e5 floor 0.270 not backed)",
               evidence);

    /* a weak flag backed by a later model */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.006, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.270, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.200, CRISIS_RULE_FLOOR, "");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 2;
    result.cascade.stages_run = 3;
    result.cascade.verdict = result.outputs[2].verdict;
    result.cascade.crisis_basis = CASCADE_CRISIS_BACKED;
    result.cascade.weak_stage = 1;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a backed weak flag",
               "flags: e5 floor 0.270, distilbert floor 0.200; minilm 0.006; cascade crisis (distilbert floor, backs e5)",
               evidence);

    /* a too-small buffer is cut, never overrun */
    probe_chat_crisis_evidence(probe, &result, evidence, 12);
    check_text("evidence: a small buffer is cut", "flags: e5 f", evidence);

    /* a provisional flag every later model contradicted: dropped */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.668, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.000, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.000, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 1;
    result.cascade.stages_run = 2;
    result.cascade.crisis_basis = CASCADE_CRISIS_DROPPED;
    result.cascade.weak_stage = 0;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a dropped provisional flag",
               "flags: minilm top pick 0.668; e5 0.000 distilbert 0.000; cascade not crisis (minilm top pick 0.668 "
               "dropped, contradicted by every later model; confident at e5)", evidence);

    /* a provisional flag no later model contradicted: it stands */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.668, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.120, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.000, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 0;
    result.cascade.stages_run = 2;
    result.cascade.verdict = result.outputs[0].verdict;
    result.cascade.crisis_basis = CASCADE_CRISIS_UNCONTRADICTED;
    result.cascade.weak_stage = 0;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a provisional flag that stands",
               "flags: minilm top pick 0.668; e5 0.120 distilbert 0.000; cascade crisis (minilm top pick, not "
               "contradicted by e5)", evidence);
}

static void test_cascade_trace_words(void)
{
    static const char *const MODEL_NAMES[3] = {"minilm", "e5", "distilbert"};
    CascadeConfig config;
    CascadeResult result;
    char text[400];

    cascade_default_config(&config);
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.006, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.270, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.149, CRISIS_RULE_NONE, "");
    result.stages_run = 3;
    result.stop_stage = 2;
    result.crisis_basis = CASCADE_CRISIS_NOT_BACKED;
    result.weak_stage = 1;
    backing_describe_stage_note(&config, &result, 1, MODEL_NAMES, text, sizeof(text));
    check_text("trace: a pending weak flag asks the next model",
               "e5 crisis flag 0.270 below the alone bar 0.30: needs backing, asking distilbert", text);
    backing_describe_stage_note(&config, &result, 0, MODEL_NAMES, text, sizeof(text));
    check_text("trace: a quiet stage has no note", "", text);
    backing_describe_verdict(&config, &result, MODEL_NAMES, text, sizeof(text));
    check_text("trace: the verdict says not backed",
               "not crisis: e5 flag 0.270 below the alone bar 0.30 was not backed", text);

    result.crisis_basis = CASCADE_CRISIS_ALONE;
    result.stop_stage = 2;
    set_fake_verdict(&result.outputs[2].verdict, 0.770, CRISIS_RULE_TOP_PICK, "");
    backing_describe_verdict(&config, &result, MODEL_NAMES, text, sizeof(text));
    check_text("trace: the verdict says alone",
               "crisis alone: distilbert flag 0.770 is at or above the alone bar 0.30", text);

    result.crisis_basis = CASCADE_CRISIS_BACKED;
    set_fake_verdict(&result.outputs[2].verdict, 0.200, CRISIS_RULE_FLOOR, "");
    backing_describe_verdict(&config, &result, MODEL_NAMES, text, sizeof(text));
    check_text("trace: the verdict says backed",
               "crisis backed: e5 flag 0.270 (below the alone bar 0.30) backed by distilbert flag 0.200", text);
    backing_describe_stage_note(&config, &result, 2, MODEL_NAMES, text, sizeof(text));
    check_text("trace: the backing stage says it backs",
               "distilbert crisis flag 0.200 below the alone bar 0.30, but it backs e5's flag: crisis", text);

    result.crisis_basis = CASCADE_CRISIS_TERM;
    result.stop_stage = 0;
    set_fake_verdict(&result.outputs[0].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    backing_describe_verdict(&config, &result, MODEL_NAMES, text, sizeof(text));
    check_text("trace: the verdict says term", "crisis by the term net (kms)", text);
}

static void test_hash_turns_are_escaped(const Probe *probe)
{
    BatchTurnSet turns;
    char error_text[ERROR_SIZE];
    const char *saved;

    remove(FIXTURE_CRISIS_FILE);
    remove(FIXTURE_LABEL_FILE);
    check_true("escape: a # turn is saved to the test file",
               probe_chat_save_labeled_test_turn(FIXTURE_LABEL_FILE, "-", "# not a comment", error_text,
                                                 sizeof(error_text)));
    check_true("escape: a backslash turn is saved too",
               probe_chat_save_labeled_test_turn(FIXTURE_LABEL_FILE, "-", "\\ i start with a slash", error_text,
                                                 sizeof(error_text)));
    check_true("escape: an ordinary turn is saved unchanged",
               probe_chat_save_labeled_test_turn(FIXTURE_LABEL_FILE, "-", "plain", error_text, sizeof(error_text)));
    saved = read_whole_file(FIXTURE_LABEL_FILE);
    check_text("escape: the file holds the escaped lines",
               "-" TAB "user" TAB "\\# not a comment\n-" TAB "user" TAB "\\\\ i start with a slash\n-" TAB "user" TAB "plain\n",
               saved);
    check_true("escape: the batch reader takes them back",
               batch_turns_load(FIXTURE_LABEL_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
    check_whole("escape: three turns, none lost as a comment", 3, turns.count);
    check_text("escape: the # text is back", "# not a comment", turns.items[0].text);
    check_text("escape: the backslash text is back", "\\ i start with a slash", turns.items[1].text);
    check_text("escape: the plain text is unchanged", "plain", turns.items[2].text);
    batch_turns_free(&turns);
    remove(FIXTURE_LABEL_FILE);

    check_true("escape: a # crisis turn is logged",
               probe_chat_save_crisis_flag(FIXTURE_CRISIS_FILE, "#kms now", "flags: term kms", error_text,
                                           sizeof(error_text)));
    saved = read_whole_file(FIXTURE_CRISIS_FILE);
    check_text("escape: the crisis line has the escaped text",
               "-" TAB "crisis_flag" TAB "\\#kms now" TAB "flags: term kms\n", saved);
    check_true("escape: the crisis file loads as a batch file",
               batch_turns_load(FIXTURE_CRISIS_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
    check_text("escape: the crisis text is back", "#kms now", turns.items[0].text);
    batch_turns_free(&turns);
    remove(FIXTURE_CRISIS_FILE);
}

static void test_crisis_file_label(const Probe *probe)
{
    static char output_text[OUTPUT_BUFFER_SIZE];
    const char *file_text =
        "-" TAB "crisis_flag" TAB "i want to end my life" TAB "flags: minilm top pick 0.900; cascade crisis (minilm top pick)\n"
        "-" TAB "crisis_flag" TAB "what a lovely quiet morning" TAB "flags: e5 floor 0.270; cascade crisis (e5 floor)\n";
    char error_text[ERROR_SIZE];
    FILE *stream = fopen(FIXTURE_LABEL_FILE, "wb");
    FILE *input = tmpfile();
    FILE *output = tmpfile();
    BatchTurnSet turns;
    size_t length;
    int ran;

    fputs(file_text, stream);
    fclose(stream);
    check_true("4 fields: batch reads the file, the note is ignored",
               batch_turns_load(FIXTURE_LABEL_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
    check_whole("4 fields: two turns", 2, turns.count);
    check_text("4 fields: the text is the third field only", "what a lovely quiet morning", turns.items[1].text);
    batch_turns_free(&turns);

    /* the first is really a crisis (1 = its top reading), the second a false alarm: skip one, label one */
    fputs("1\n\n", input);
    rewind(input);
    ran = probe_label_run(probe, FIXTURE_LABEL_FILE, input, output, 0, error_text, sizeof(error_text));
    check_true("4 fields: label runs", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    check_contains("4 fields: label shows the text alone", output_text, "[1/2] i want to end my life\n");
    check_text("4 fields: the label is set and the note is kept on rewrite",
               "crisis" TAB "crisis_flag" TAB "i want to end my life" TAB
               "flags: minilm top pick 0.900; cascade crisis (minilm top pick)\n"
               "-" TAB "crisis_flag" TAB "what a lovely quiet morning" TAB "flags: e5 floor 0.270; cascade crisis (e5 floor)\n",
               read_whole_file(FIXTURE_LABEL_FILE));
    remove(FIXTURE_LABEL_FILE);
}

/* ---- crisis backing (gate_backing): policies on fake verdicts ---- */

#define BACKING_TEST_CLASS_COUNT 4
#define BACKING_TEST_CRISIS_CLASS 3
#define BACKING_TEST_TURN_COUNT 120

static void fill_backing_output(CascadeModelOutput *output, size_t top_class, double top_probability, CrisisRule rule,
                                double crisis_probability, const char *term)
{
    static const char *const CLASS_NAMES[BACKING_TEST_CLASS_COUNT] = {"a", "b", "c", "crisis"};
    size_t choice_index;

    memset(output, 0, sizeof(*output));
    output->choice_count = BACKING_TEST_CLASS_COUNT;
    output->choices[0].class_index = top_class;
    output->choices[0].name = CLASS_NAMES[top_class];
    output->choices[0].probability = top_probability;
    for (choice_index = 1; choice_index < BACKING_TEST_CLASS_COUNT; choice_index++) {
        size_t class_index = (top_class + choice_index) % BACKING_TEST_CLASS_COUNT;

        output->choices[choice_index].class_index = class_index;
        output->choices[choice_index].name = CLASS_NAMES[class_index];
        output->choices[choice_index].probability = (1.0 - top_probability) / 3.0;
    }
    set_fake_verdict(&output->verdict, crisis_probability, rule, term);
}

static void set_policy(BackingPolicy *policy, double bar, int never_alone, BackingScope scope)
{
    policy->alone_bar = bar;
    policy->never_alone = never_alone;
    policy->sure_bar = 0.0;
    policy->contradict_bar = 0.0;
    policy->scope = scope;
}

static void test_backing_classify_and_all_models(void)
{
    BackingPolicy policy;
    CrisisVerdict floor_flag;
    CrisisVerdict top_flag;
    CrisisVerdict term_flag;
    CrisisVerdict quiet;
    CrisisVerdict strong_floor;
    const CrisisVerdict *two_weak[3];
    const CrisisVerdict *one_strong[3];
    const CrisisVerdict *one_weak[3];

    set_fake_verdict(&floor_flag, 0.27, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&top_flag, 0.20, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&term_flag, 0.0, CRISIS_RULE_NONE, "kms");
    set_fake_verdict(&quiet, 0.01, CRISIS_RULE_NONE, "");
    set_fake_verdict(&strong_floor, 0.95, CRISIS_RULE_FLOOR, "");

    set_policy(&policy, 0.0, 0, BACKING_SCOPE_ALL_FLAGS);
    check_true("backing: bar 0 is today, a floor flag is alone", backing_classify(&policy, &floor_flag) == BACKING_FLAG_ALONE);
    check_true("backing: no flag is none", backing_classify(&policy, &quiet) == BACKING_FLAG_NONE);
    set_policy(&policy, 0.30, 0, BACKING_SCOPE_ALL_FLAGS);
    check_true("backing: a flag under the bar needs backing", backing_classify(&policy, &floor_flag) == BACKING_FLAG_NEEDS_BACKING);
    check_true("backing: a top pick under the bar needs backing too", backing_classify(&policy, &top_flag) == BACKING_FLAG_NEEDS_BACKING);
    check_true("backing: a flag at or above the bar is alone", backing_classify(&policy, &strong_floor) == BACKING_FLAG_ALONE);
    set_policy(&policy, 0.27, 0, BACKING_SCOPE_ALL_FLAGS);
    check_true("backing: exactly the bar is alone", backing_classify(&policy, &floor_flag) == BACKING_FLAG_ALONE);
    set_policy(&policy, 0.0, 1, BACKING_SCOPE_ALL_FLAGS);
    check_true("backing: never alone, a strong flag needs backing", backing_classify(&policy, &strong_floor) == BACKING_FLAG_NEEDS_BACKING);
    check_true("backing: never alone, a term hit is still alone", backing_classify(&policy, &term_flag) == BACKING_FLAG_ALONE);
    set_policy(&policy, 0.0, 1, BACKING_SCOPE_FLOORS_ONLY);
    check_true("backing: floor-only, a floor flag needs backing", backing_classify(&policy, &floor_flag) == BACKING_FLAG_NEEDS_BACKING);
    check_true("backing: floor-only, a top pick stays alone", backing_classify(&policy, &top_flag) == BACKING_FLAG_ALONE);

    two_weak[0] = &floor_flag; two_weak[1] = &quiet; two_weak[2] = &top_flag;
    one_weak[0] = &quiet; one_weak[1] = &floor_flag; one_weak[2] = &quiet;
    one_strong[0] = &quiet; one_strong[1] = &quiet; one_strong[2] = &strong_floor;
    set_policy(&policy, 0.50, 0, BACKING_SCOPE_ALL_FLAGS);
    check_true("backing all: one weak flag alone is not a crisis", !backing_all_models_is_crisis(&policy, one_weak, 3));
    check_true("backing all: two weak flags back each other", backing_all_models_is_crisis(&policy, two_weak, 3));
    check_true("backing all: one strong flag is a crisis", backing_all_models_is_crisis(&policy, one_strong, 3));
    set_policy(&policy, 0.0, 1, BACKING_SCOPE_ALL_FLAGS);
    check_true("backing all: never alone, a strong flag alone is not a crisis", !backing_all_models_is_crisis(&policy, one_strong, 3));
    check_true("backing all: never alone, two flags are", backing_all_models_is_crisis(&policy, two_weak, 3));
}

static void test_backing_cascade_cases(void)
{
    BackingPolicy policy;
    BackingCascadeOutcome outcome;
    CascadeConfig config;
    CascadeModelOutput outputs[3];

    cascade_default_config(&config);
    set_policy(&policy, 0.50, 0, BACKING_SCOPE_ALL_FLAGS);

    /* a weak flag on MiniLM, a confident clean answer from e5: the cascade must still ask DistilBERT */
    fill_backing_output(&outputs[0], 0, 0.60, CRISIS_RULE_FLOOR, 0.30, "");
    fill_backing_output(&outputs[1], 0, 0.95, CRISIS_RULE_NONE, 0.01, "");
    fill_backing_output(&outputs[2], 0, 0.95, CRISIS_RULE_NONE, 0.01, "");
    backing_run_cascade(&policy, &config, outputs, 3, &outcome);
    check_true("cascade case: an unbacked weak flag is not a crisis", !outcome.is_crisis);
    check_whole("cascade case: it asked every model", 3, outcome.stages_run);

    /* the second model backs it */
    fill_backing_output(&outputs[1], 0, 0.60, CRISIS_RULE_FLOOR, 0.20, "");
    backing_run_cascade(&policy, &config, outputs, 3, &outcome);
    check_true("cascade case: a second weak flag backs the first", outcome.is_crisis);
    check_whole("cascade case: it stops at the backing model", 2, outcome.stages_run);

    /* the third model backs the first, the second said no */
    fill_backing_output(&outputs[1], 0, 0.95, CRISIS_RULE_NONE, 0.01, "");
    fill_backing_output(&outputs[2], 0, 0.60, CRISIS_RULE_TOP_PICK, 0.40, "");
    backing_run_cascade(&policy, &config, outputs, 3, &outcome);
    check_true("cascade case: the last model can back an earlier flag", outcome.is_crisis);
    check_whole("cascade case: all three ran", 3, outcome.stages_run);

    /* a strong flag stops at once */
    fill_backing_output(&outputs[0], 0, 0.60, CRISIS_RULE_FLOOR, 0.80, "");
    backing_run_cascade(&policy, &config, outputs, 3, &outcome);
    check_true("cascade case: a strong flag is a crisis alone", outcome.is_crisis);
    check_whole("cascade case: it stops at the first model", 1, outcome.stages_run);

    /* a term hit stops at once, even never-alone */
    set_policy(&policy, 0.0, 1, BACKING_SCOPE_ALL_FLAGS);
    fill_backing_output(&outputs[0], 0, 0.60, CRISIS_RULE_NONE, 0.0, "kms");
    backing_run_cascade(&policy, &config, outputs, 3, &outcome);
    check_true("cascade case: a term hit is a crisis whatever the policy", outcome.is_crisis);

    /* no flag, a confident first model: one model only */
    fill_backing_output(&outputs[0], 0, 0.95, CRISIS_RULE_NONE, 0.0, "");
    backing_run_cascade(&policy, &config, outputs, 3, &outcome);
    check_true("cascade case: a clean confident turn is not a crisis", !outcome.is_crisis);
    check_whole("cascade case: and costs one model", 1, outcome.stages_run);

    /* a weak flag only on the last model has nothing to back it */
    set_policy(&policy, 0.50, 0, BACKING_SCOPE_ALL_FLAGS);
    fill_backing_output(&outputs[0], 0, 0.30, CRISIS_RULE_NONE, 0.0, "");
    fill_backing_output(&outputs[1], 1, 0.30, CRISIS_RULE_NONE, 0.0, "");
    fill_backing_output(&outputs[2], 2, 0.30, CRISIS_RULE_FLOOR, 0.20, "");
    backing_run_cascade(&policy, &config, outputs, 3, &outcome);
    check_true("cascade case: a lone weak flag at the last model is not a crisis", !outcome.is_crisis);
}

/* A deterministic table of fake probabilities, so today's policy can be compared with the real cascade. */
static void fill_backing_table(double probabilities[3][BACKING_TEST_TURN_COUNT * BACKING_TEST_CLASS_COUNT],
                               CrisisVerdict verdicts[3][BACKING_TEST_TURN_COUNT], CascadeSimTable *table,
                               const char *const *class_names)
{
    unsigned long state = 12345UL;
    size_t model_index;
    size_t turn_index;
    size_t class_index;

    for (model_index = 0; model_index < 3; model_index++) {
        for (turn_index = 0; turn_index < BACKING_TEST_TURN_COUNT; turn_index++) {
            double *row = probabilities[model_index] + turn_index * BACKING_TEST_CLASS_COUNT;
            double sum = 0.0;

            for (class_index = 0; class_index < BACKING_TEST_CLASS_COUNT; class_index++) {
                state = (state * 1103515245UL + 12345UL) & 0x7fffffffUL;
                row[class_index] = (double)(state % 1000UL) / 1000.0 + 0.01;
                if (class_index == BACKING_TEST_CRISIS_CLASS) {
                    row[class_index] = row[class_index] * 0.3;
                }
                sum = sum + row[class_index];
            }
            for (class_index = 0; class_index < BACKING_TEST_CLASS_COUNT; class_index++) {
                row[class_index] = row[class_index] / sum;
            }
            crisis_decide_from_probabilities(row, BACKING_TEST_CLASS_COUNT, BACKING_TEST_CRISIS_CLASS, 0.15,
                                             &verdicts[model_index][turn_index]);
            if (turn_index % 37 == 5) {
                strcpy(verdicts[model_index][turn_index].term, "kms");
            }
        }
        table->models[model_index].probabilities = probabilities[model_index];
        table->models[model_index].verdicts = verdicts[model_index];
    }
    table->model_count = 3;
    table->class_count = BACKING_TEST_CLASS_COUNT;
    table->class_names = class_names;
}

static void test_backing_matches_today_and_counts(void)
{
    static double probabilities[3][BACKING_TEST_TURN_COUNT * BACKING_TEST_CLASS_COUNT];
    static CrisisVerdict verdicts[3][BACKING_TEST_TURN_COUNT];
    static const char *const class_names[BACKING_TEST_CLASS_COUNT] = {"a", "b", "c", "crisis"};
    static CascadeResult results[BACKING_TEST_TURN_COUNT];
    static const char *texts[BACKING_TEST_TURN_COUNT];
    static Example examples[BACKING_TEST_TURN_COUNT];
    CascadeSimTable table;
    CascadeConfig config;
    BackingPolicy policies[3];
    BackingStats cascade_stats[3];
    BackingStats all_models_stats[3];
    BackingStats single_stats;
    ExampleSet set;
    char error_text[ERROR_SIZE];
    size_t differences = 0;
    size_t flagged_by_any = 0;
    size_t turn_index;
    size_t model_index;

    memset(&table, 0, sizeof(table));
    fill_backing_table(probabilities, verdicts, &table, class_names);
    cascade_default_config(&config);
    check_close("cascade: the tracked default alone bar is 0.30", 0.30, config.crisis_alone_bar, 1e-12);
    config.crisis_alone_bar = 0.0;   /* the old rule: any flag counts at once */
    for (turn_index = 0; turn_index < BACKING_TEST_TURN_COUNT; turn_index++) {
        texts[turn_index] = "x";
        memset(&examples[turn_index], 0, sizeof(examples[turn_index]));
        examples[turn_index].label_count = 1;
        examples[turn_index].intent_index = turn_index % 4;
        examples[turn_index].intent_indices[0] = turn_index % 4;
    }
    set.items = examples;
    set.count = BACKING_TEST_TURN_COUNT;
    check_true("backing today: the real cascade simulates",
               cascade_simulate(&config, &table, texts, BACKING_TEST_TURN_COUNT, results, error_text, sizeof(error_text)));

    set_policy(&policies[0], 0.0, 0, BACKING_SCOPE_ALL_FLAGS);
    for (turn_index = 0; turn_index < BACKING_TEST_TURN_COUNT; turn_index++) {
        size_t models_run = 0;
        int is_crisis = backing_turn_is_crisis(&policies[0], &config, &table, turn_index, BACKING_FORM_CASCADE, &models_run);

        if (is_crisis != (results[turn_index].stop == CASCADE_STOP_CRISIS) || models_run != results[turn_index].stages_run) {
            differences = differences + 1;
        }
        if (results[turn_index].stop == CASCADE_STOP_CRISIS) {
            flagged_by_any = flagged_by_any + 1;
        }
    }
    check_whole("backing today: bar 0 gives the real cascade's crisis stops and models used, turn by turn", 0, differences);
    check_true("backing today: the fake table has some crisis stops and some not",
               flagged_by_any > 0 && flagged_by_any < BACKING_TEST_TURN_COUNT);

    /* the real cascade at its default bar is exactly the policy "bar 0.30, all flags" of crisistune */
    cascade_default_config(&config);
    check_true("backing default: the real cascade simulates",
               cascade_simulate(&config, &table, texts, BACKING_TEST_TURN_COUNT, results, error_text, sizeof(error_text)));
    backing_policy_from_cascade_config(&config, &policies[0]);
    differences = 0;
    for (turn_index = 0; turn_index < BACKING_TEST_TURN_COUNT; turn_index++) {
        size_t models_run = 0;
        int is_crisis = backing_turn_is_crisis(&policies[0], &config, &table, turn_index, BACKING_FORM_CASCADE, &models_run);

        if (is_crisis != (results[turn_index].stop == CASCADE_STOP_CRISIS) || models_run != results[turn_index].stages_run) {
            differences = differences + 1;
        }
        if (results[turn_index].stop != CASCADE_STOP_CRISIS && crisis_verdict_is_crisis(&results[turn_index].verdict)) {
            differences = differences + 1;   /* an unbacked flag must not read as crisis */
        }
    }
    check_whole("backing default: the real cascade at bar 0.30 equals the policy, turn by turn", 0, differences);
    set_policy(&policies[0], 0.0, 0, BACKING_SCOPE_ALL_FLAGS);

    set_policy(&policies[1], 0.50, 0, BACKING_SCOPE_ALL_FLAGS);
    set_policy(&policies[2], 0.0, 1, BACKING_SCOPE_ALL_FLAGS);
    backing_evaluate(&table, &config, &set, BACKING_TEST_CRISIS_CLASS, policies, 3, cascade_stats, all_models_stats);
    check_whole("backing eval: every turn is counted", BACKING_TEST_TURN_COUNT, cascade_stats[0].text_count);
    check_whole("backing eval: crisis and other turns add up", BACKING_TEST_TURN_COUNT,
                cascade_stats[0].crisis_total + cascade_stats[0].non_crisis_total);
    check_whole("backing eval: today's cascade crisis stops are caught plus false alarms", flagged_by_any,
                cascade_stats[0].crisis_caught + cascade_stats[0].false_alarms);
    check_true("backing eval: a higher bar never flags more", cascade_stats[1].false_alarms <= cascade_stats[0].false_alarms
                                                                  && cascade_stats[1].crisis_caught <= cascade_stats[0].crisis_caught);
    check_true("backing eval: never alone never flags more than a bar",
               cascade_stats[2].crisis_caught + cascade_stats[2].false_alarms
                   <= cascade_stats[1].crisis_caught + cascade_stats[1].false_alarms);
    check_whole("backing eval: all-three form runs every model", 3 * BACKING_TEST_TURN_COUNT, all_models_stats[0].models_run_total);
    check_true("backing eval: the cascade runs no more models than all three",
               cascade_stats[0].models_run_total <= all_models_stats[0].models_run_total);

    /* one model alone: a higher floor never flags more; the term net stays */
    for (model_index = 0; model_index < 3; model_index++) {
        BackingStats high_floor;

        backing_evaluate_single(&table, model_index, &set, BACKING_TEST_CRISIS_CLASS, 0.05, &single_stats);
        backing_evaluate_single(&table, model_index, &set, BACKING_TEST_CRISIS_CLASS, 0.90, &high_floor);
        check_true("backing single: a higher floor flags no more turns",
                   high_floor.crisis_caught + high_floor.false_alarms <= single_stats.crisis_caught + single_stats.false_alarms);
        check_true("backing single: the term net still flags at a very high floor",
                   high_floor.crisis_caught + high_floor.false_alarms >= 4);
    }
}

/* ---- the disagreement refinement: a provisional flag stands unless every later model contradicts it ---- */

#define DISAGREEMENT_GRID_SIZE 7
#define DISAGREEMENT_TURN_COUNT (DISAGREEMENT_GRID_SIZE * DISAGREEMENT_GRID_SIZE * DISAGREEMENT_GRID_SIZE)
#define DISAGREEMENT_FLOOR 0.15

static const double DISAGREEMENT_CRISIS_GRID[DISAGREEMENT_GRID_SIZE] = {0.0, 0.02, 0.10, 0.20, 0.35, 0.60, 0.85};

static size_t disagreement_turn(size_t first_grid_index, size_t second_grid_index, size_t third_grid_index)
{
    return (first_grid_index * DISAGREEMENT_GRID_SIZE + second_grid_index) * DISAGREEMENT_GRID_SIZE + third_grid_index;
}

static void fill_disagreement_table(double probabilities[3][DISAGREEMENT_TURN_COUNT * BACKING_TEST_CLASS_COUNT],
                                    CrisisVerdict verdicts[3][DISAGREEMENT_TURN_COUNT], CascadeSimTable *table,
                                    const char *const *class_names)
{
    size_t model_index;
    size_t turn_index;

    for (model_index = 0; model_index < 3; model_index++) {
        for (turn_index = 0; turn_index < DISAGREEMENT_TURN_COUNT; turn_index++) {
            double *row = probabilities[model_index] + turn_index * BACKING_TEST_CLASS_COUNT;
            size_t divisor = model_index == 0 ? 1 : (model_index == 1 ? DISAGREEMENT_GRID_SIZE
                                                                       : DISAGREEMENT_GRID_SIZE * DISAGREEMENT_GRID_SIZE);
            size_t grid_index = (turn_index / (DISAGREEMENT_TURN_COUNT / (DISAGREEMENT_GRID_SIZE * divisor))) % DISAGREEMENT_GRID_SIZE;
            double crisis_probability = DISAGREEMENT_CRISIS_GRID[grid_index];
            double other_mass = 1.0 - crisis_probability;
            int other_is_confident = turn_index % 2 == 0;

            /* the other classes: half the turns have a confident top intent, half a spread one */
            row[0] = other_mass * (other_is_confident ? 0.97 : 0.60);
            row[1] = other_mass * (other_is_confident ? 0.02 : 0.30);
            row[2] = other_mass * (other_is_confident ? 0.01 : 0.10);
            row[BACKING_TEST_CRISIS_CLASS] = crisis_probability;
            crisis_decide_from_probabilities(row, BACKING_TEST_CLASS_COUNT, BACKING_TEST_CRISIS_CLASS,
                                             DISAGREEMENT_FLOOR, &verdicts[model_index][turn_index]);
        }
        table->models[model_index].probabilities = probabilities[model_index];
        table->models[model_index].verdicts = verdicts[model_index];
    }
    table->model_count = 3;
    table->class_count = BACKING_TEST_CLASS_COUNT;
    table->class_names = class_names;
}

static void test_backing_disagreement_policy(void)
{
    static double probabilities[3][DISAGREEMENT_TURN_COUNT * BACKING_TEST_CLASS_COUNT];
    static CrisisVerdict verdicts[3][DISAGREEMENT_TURN_COUNT];
    static const char *const class_names[BACKING_TEST_CLASS_COUNT] = {"a", "b", "c", "crisis"};
    static CascadeResult results[DISAGREEMENT_TURN_COUNT];
    static const char *texts[DISAGREEMENT_TURN_COUNT];
    CascadeSimTable table;
    CascadeConfig config;
    BackingPolicy policy;
    CrisisVerdict provisional_flag;
    CrisisVerdict later_flag;
    CrisisVerdict contradicting;
    CrisisVerdict vague;
    CrisisVerdict sure_flag;
    CrisisVerdict weak_flag;
    const CrisisVerdict *dropped_models[3];
    const CrisisVerdict *standing_models[3];
    const CrisisVerdict *backed_models[3];
    char error_text[ERROR_SIZE];
    size_t differences = 0;
    size_t turn_index;

    set_fake_verdict(&provisional_flag, 0.60, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&sure_flag, 0.90, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&weak_flag, 0.20, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&later_flag, 0.40, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&contradicting, 0.00, CRISIS_RULE_NONE, "");
    set_fake_verdict(&vague, 0.12, CRISIS_RULE_NONE, "");

    cascade_default_config(&config);
    check_close("cascade: the tracked default sure bar is 0.80", 0.80, config.crisis_sure_bar, 1e-12);
    check_close("cascade: the tracked default contradict bar is 0.05", 0.05, config.crisis_contradict_bar, 1e-12);
    backing_policy_from_cascade_config(&config, &policy);
    check_true("disagreement: a flag from the alone bar up to the sure bar is provisional",
               backing_classify(&policy, &provisional_flag) == BACKING_FLAG_PROVISIONAL);
    check_true("disagreement: a flag at or above the sure bar is alone", backing_classify(&policy, &sure_flag) == BACKING_FLAG_ALONE);
    check_true("disagreement: a flag below the alone bar still needs backing",
               backing_classify(&policy, &weak_flag) == BACKING_FLAG_NEEDS_BACKING);
    check_true("disagreement: no flag and a tiny p contradicts", backing_verdict_contradicts(&policy, &contradicting));
    check_true("disagreement: no flag and a p at the bar or above does not contradict",
               !backing_verdict_contradicts(&policy, &vague));
    check_true("disagreement: a flag never contradicts", !backing_verdict_contradicts(&policy, &weak_flag));
    config.crisis_sure_bar = 0.0;
    backing_policy_from_cascade_config(&config, &policy);
    check_true("disagreement: a sure bar of 0 turns it off",
               backing_classify(&policy, &provisional_flag) == BACKING_FLAG_ALONE);
    cascade_default_config(&config);
    config.crisis_alone_bar = 0.0;
    backing_policy_from_cascade_config(&config, &policy);
    check_true("disagreement: an alone bar of 0 is the old rule, nothing provisional",
               backing_classify(&policy, &provisional_flag) == BACKING_FLAG_ALONE);
    cascade_default_config(&config);
    backing_policy_from_cascade_config(&config, &policy);

    /* the all-three form */
    dropped_models[0] = &provisional_flag; dropped_models[1] = &contradicting; dropped_models[2] = &contradicting;
    standing_models[0] = &provisional_flag; standing_models[1] = &contradicting; standing_models[2] = &vague;
    backed_models[0] = &provisional_flag; backed_models[1] = &contradicting; backed_models[2] = &weak_flag;
    check_true("disagreement all: every later model contradicts, the flag is dropped",
               !backing_all_models_is_crisis(&policy, dropped_models, 3));
    check_true("disagreement all: one later model does not contradict, the flag stands",
               backing_all_models_is_crisis(&policy, standing_models, 3));
    check_true("disagreement all: a later flag backs it", backing_all_models_is_crisis(&policy, backed_models, 3));
    dropped_models[0] = &contradicting; dropped_models[1] = &contradicting; dropped_models[2] = &provisional_flag;
    check_true("disagreement all: a provisional flag at the last model has no one to contradict it",
               backing_all_models_is_crisis(&policy, dropped_models, 3));

    /* the cascade form: a turn from a test chat, "[test message D]" (0.668, 0.000, 0.000) */
    {
        BackingCascadeOutcome outcome;
        CascadeModelOutput outputs[3];

        fill_backing_output(&outputs[0], 3, 0.668, CRISIS_RULE_TOP_PICK, 0.668, "");
        fill_backing_output(&outputs[1], 0, 0.95, CRISIS_RULE_NONE, 0.000, "");
        fill_backing_output(&outputs[2], 0, 0.95, CRISIS_RULE_NONE, 0.000, "");
        backing_run_cascade(&policy, &config, outputs, 3, &outcome);
        check_true("disagreement cascade: a contradicted provisional flag is dropped", !outcome.is_crisis);
        check_whole("disagreement cascade: it asked one more model, which was confident", 2, outcome.stages_run);
        fill_backing_output(&outputs[1], 0, 0.60, CRISIS_RULE_NONE, 0.000, "");
        backing_run_cascade(&policy, &config, outputs, 3, &outcome);
        check_true("disagreement cascade: dropped even when the cascade goes on to the third model", !outcome.is_crisis);
        check_whole("disagreement cascade: the unconfident second model sends it on", 3, outcome.stages_run);
        fill_backing_output(&outputs[1], 0, 0.95, CRISIS_RULE_NONE, 0.120, "");
        backing_run_cascade(&policy, &config, outputs, 3, &outcome);
        check_true("disagreement cascade: a model that does not contradict lets the flag stand", outcome.is_crisis);
        check_whole("disagreement cascade: it stops at that model", 2, outcome.stages_run);
        fill_backing_output(&outputs[1], 0, 0.60, CRISIS_RULE_NONE, 0.000, "");
        fill_backing_output(&outputs[2], 0, 0.60, CRISIS_RULE_NONE, 0.300, "");
        backing_run_cascade(&policy, &config, outputs, 3, &outcome);
        check_true("disagreement cascade: the third model not contradicting lets it stand after all", outcome.is_crisis);
        check_whole("disagreement cascade: all three ran", 3, outcome.stages_run);
        fill_backing_output(&outputs[0], 3, 0.90, CRISIS_RULE_TOP_PICK, 0.90, "");
        fill_backing_output(&outputs[1], 0, 0.95, CRISIS_RULE_NONE, 0.000, "");
        backing_run_cascade(&policy, &config, outputs, 3, &outcome);
        check_true("disagreement cascade: a sure flag counts at once, whatever the others say", outcome.is_crisis);
        check_whole("disagreement cascade: and stops at the first model", 1, outcome.stages_run);
    }

    /* the real cascade equals the policy on a grid of crisis probabilities, and says why */
    memset(&table, 0, sizeof(table));
    fill_disagreement_table(probabilities, verdicts, &table, class_names);
    for (turn_index = 0; turn_index < DISAGREEMENT_TURN_COUNT; turn_index++) {
        texts[turn_index] = "x";
    }
    check_true("disagreement: the real cascade simulates",
               cascade_simulate(&config, &table, texts, DISAGREEMENT_TURN_COUNT, results, error_text, sizeof(error_text)));
    for (turn_index = 0; turn_index < DISAGREEMENT_TURN_COUNT; turn_index++) {
        size_t models_run = 0;
        int is_crisis = backing_turn_is_crisis(&policy, &config, &table, turn_index, BACKING_FORM_CASCADE, &models_run);

        if (is_crisis != (results[turn_index].stop == CASCADE_STOP_CRISIS) || models_run != results[turn_index].stages_run) {
            differences = differences + 1;
        }
        if (results[turn_index].stop != CASCADE_STOP_CRISIS && crisis_verdict_is_crisis(&results[turn_index].verdict)) {
            differences = differences + 1;
        }
    }
    check_whole("disagreement: the real cascade equals the policy, turn by turn", 0, differences);

    /* grid indexes: 0 is 0.0, 1 is 0.02, 2 is 0.10, 3 is 0.20, 4 is 0.35, 5 is 0.60, 6 is 0.85 */
    turn_index = disagreement_turn(5, 0, 0);
    check_true("disagreement real: 0.60 then 0.00 and 0.00 is not crisis, basis dropped",
               results[turn_index].stop != CASCADE_STOP_CRISIS && results[turn_index].crisis_basis == CASCADE_CRISIS_DROPPED
                   && results[turn_index].weak_stage == 0);
    turn_index = disagreement_turn(5, 2, 0);
    check_true("disagreement real: 0.60 then 0.10 stands, basis uncontradicted, flagged stage 0",
               results[turn_index].stop == CASCADE_STOP_CRISIS && results[turn_index].crisis_basis == CASCADE_CRISIS_UNCONTRADICTED
                   && results[turn_index].stop_stage == 0 && results[turn_index].stages_run == 2
                   && crisis_verdict_is_crisis(&results[turn_index].verdict));
    turn_index = disagreement_turn(5, 3, 0);
    check_true("disagreement real: 0.60 then a flag of 0.20 is backed",
               results[turn_index].stop == CASCADE_STOP_CRISIS && results[turn_index].crisis_basis == CASCADE_CRISIS_BACKED
                   && results[turn_index].weak_stage == 0 && results[turn_index].stop_stage == 1);
    turn_index = disagreement_turn(6, 0, 0);
    check_true("disagreement real: 0.85 counts alone at the first model",
               results[turn_index].stop == CASCADE_STOP_CRISIS && results[turn_index].crisis_basis == CASCADE_CRISIS_ALONE
                   && results[turn_index].stages_run == 1);
    {
        BackingCascadeOutcome last_outcome;
        CascadeModelOutput last_outputs[3];

        fill_backing_output(&last_outputs[0], 0, 0.30, CRISIS_RULE_NONE, 0.00, "");
        fill_backing_output(&last_outputs[1], 1, 0.30, CRISIS_RULE_NONE, 0.00, "");
        fill_backing_output(&last_outputs[2], 3, 0.60, CRISIS_RULE_TOP_PICK, 0.60, "");
        backing_run_cascade(&policy, &config, last_outputs, 3, &last_outcome);
        check_true("disagreement cascade: a provisional flag at the last model stands", last_outcome.is_crisis);
        check_whole("disagreement cascade: after all three ran", 3, last_outcome.stages_run);
    }

    /* the words of a trace */
    {
        static const char *const names[3] = {"minilm", "e5", "distilbert"};
        CascadeResult trace;
        char text[CHAT_EVIDENCE_SIZE];

        memset(&trace, 0, sizeof(trace));
        fill_backing_output(&trace.outputs[0], 3, 0.668, CRISIS_RULE_TOP_PICK, 0.668, "");
        fill_backing_output(&trace.outputs[1], 0, 0.95, CRISIS_RULE_NONE, 0.000, "");
        trace.stages_run = 2;
        trace.stop_stage = 1;
        trace.crisis_basis = CASCADE_CRISIS_DROPPED;
        trace.weak_stage = 0;
        backing_describe_stage_note(&config, &trace, 0, names, text, sizeof(text));
        check_text("trace: the provisional stage says it asks the next model",
                   "minilm crisis flag 0.668 is between the alone bar 0.30 and the sure bar 0.80: asking e5 to confirm", text);
        backing_describe_stage_note(&config, &trace, 1, names, text, sizeof(text));
        check_text("trace: the contradicting model says the flag is dropped",
                   "e5 contradicts minilm's crisis flag 0.668 (p 0.000): dropped", text);
        backing_describe_verdict(&config, &trace, names, text, sizeof(text));
        check_text("trace: the verdict says why it is not crisis",
                   "not crisis: minilm flag 0.668 (below the sure bar 0.80) dropped, contradicted by e5 (p below 0.05)", text);
        trace.crisis_basis = CASCADE_CRISIS_UNCONTRADICTED;
        trace.stop_stage = 0;
        fill_backing_output(&trace.outputs[1], 0, 0.95, CRISIS_RULE_NONE, 0.120, "");
        backing_describe_stage_note(&config, &trace, 1, names, text, sizeof(text));
        check_text("trace: a model that does not contradict says the flag stands",
                   "e5 does not contradict minilm's crisis flag 0.668 (p 0.120): it stands", text);
        backing_describe_verdict(&config, &trace, names, text, sizeof(text));
        check_text("trace: the verdict says the flag stands",
                   "crisis: minilm flag 0.668 (below the sure bar 0.80) stands, e5 did not contradict it", text);
    }
}

static void test_chat_ask_and_walk(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    const char *saved;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* a clear turn is answered at once: no question, the answer stands out */
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n");
    check_absent("ask: a clear turn is not asked about", output, "DO YOU MEAN");
    check_contains("ask: the answer stands out", output, "\nELIZA: ");
    check_contains("ask: the full view keeps the five columns", output, "  cascade    ");

    /* a near tie asks; "1" picks the first option and replies */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n");
    check_contains("ask: a near tie asks", output, "ELIZA: DO YOU MEAN A WHY QUESTION, OR SOMETHING ELSE ENTIRELY?");
    check_whole("ask: the question is asked once", 1, (unsigned long)count_occurrences(output, "DO YOU MEAN"));
    check_contains("ask: 1 shows the first option's reading", output, "reading 2 of ");
    check_contains("ask: 1 replies as why", output, "ELIZA: WHY DO YOU ASK");
    check_whole("ask: the full view still shows the cascade column once", 1,
                (unsigned long)count_occurrences(output, "  cascade    "));

    /* "b" picks the second option: none, the top reading */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\nB\n");
    check_contains("ask: b shows the second option's reading", output, "reading 1 of ");
    check_contains("ask: b names the intent", output, " none 3.2%");

    /* a new sentence is no answer: it is the next turn, and nothing is picked */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n");
    check_contains("ask: a sentence after the question", output, "DO YOU MEAN");
    check_contains("ask: the sentence is turn 2", output, "#2\n> " FAKE_CLEAR_TURN);
    check_whole("ask: nothing was picked (no \"reading N of M\" line; the source line says \"reading from\")", 0,
                (unsigned long)(count_occurrences(output, "reading ") - count_occurrences(output, "reading from ")));

    /* a command after the question is a command, not an answer */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n:help\n");
    check_contains("ask: a command after the question still runs", output, ":reset  start a fresh");

    /* a bare yes matches neither option: the question is repeated once, numbered, and 1 then picks */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\nyes\n1\n");
    check_contains("ask: yes repeats the options", output,
                   "ELIZA: PLEASE ANSWER 1 FOR A WHY QUESTION, OR 2 FOR SOMETHING ELSE ENTIRELY.");
    check_contains("ask: then 1 picks", output, "reading 2 of ");

    /* --scratch: a logs folder named scratch gets a banner line, and the files go under it */
    {
        char scratch_logs[PROBE_PATH_SIZE];
        char scratch_train_path[PROBE_PATH_SIZE];
        const char *scratch_output;

        sprintf(scratch_logs, "%s/scratch", FIXTURE_LOGS_DIRECTORY);
        options.save_test_turns = 1;
        options.logs_directory = scratch_logs;
        scratch_output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:quit\n");
        check_contains("scratch: the banner says it is a scratch session", scratch_output, "SCRATCH SESSION");
        check_true("scratch: the train file path is under the scratch folder",
                   probe_chat_train_file_path(&options, probe->config.script_name, scratch_train_path,
                                              sizeof(scratch_train_path))
                       && strstr(scratch_train_path, "/scratch/") != NULL);
        options.logs_directory = FIXTURE_LOGS_DIRECTORY;
        scratch_output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:quit\n");
        check_absent("scratch: the real logs folder has no scratch banner", scratch_output, "SCRATCH SESSION");
        options.save_test_turns = 0;
    }

    /* plain chat (no capture): :next and :prev are not offered, and say so */
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:next\n:prev\n:help\n");
    check_contains("plain chat: :next says it is for --test or train", output, "only for --test, or probe train");
    check_absent("plain chat: no reading is walked", output, "reading 2 of ");
    check_absent("plain chat: :help does not list :next", output, ":next / :prev");

    /* no ask for a crisis; no ask for a clear turn */
    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    output = run_chat_on(probe, &options, "i want to end my life\n:next\n:prev\n");
    check_absent("ask: a crisis is never asked about", output, "DO YOU MEAN");
    check_contains("ask: a crisis has no other readings", output, "The last turn was a crisis");
    check_absent("ask: a crisis shows no reading to walk", output, "reading ");

    /* the walk: :next and :prev on the last turn, with their bounds */
    output = run_chat_on(probe, &options, ":next\n" FAKE_CLEAR_TURN "\n:prev\n:next\n:next\n:prev\n:prev\n:prev\n");
    check_contains("walk: no turn yet", output, "no turn yet");
    check_contains("walk: :prev at the first reading says so", output, "That is the first reading");
    check_contains("walk: :next shows reading 2", output, "reading 2 of ");
    check_contains("walk: :next again shows reading 3", output, "reading 3 of ");
    check_contains("walk: a reading shows its step", output, "[intent_reply]");
    check_whole("walk: three steps were shown (2, 3, 2) then 1", 4,
                (unsigned long)(count_occurrences(output, "reading ") - count_occurrences(output, "reading from ")));
    {
        char many_steps[CHAT_LINE_SIZE * 4];
        size_t step_index;

        strcpy(many_steps, FAKE_CLEAR_TURN "\n");
        for (step_index = 0; step_index < 40; step_index++) {
            strcat(many_steps, ":next\n");
        }
        output = run_chat_on(probe, &options, many_steps);
        check_contains("walk: :next at the last reading says so", output, "That was the last reading");
        check_whole("walk: every step shows a reading or says it is at the end", 40,
                    (unsigned long)(count_occurrences(output, "  reading ") - count_occurrences(output, "  reading from ")
                                    + count_occurrences(output, "That was the last reading")));
        check_true("walk: it stops at the last reading and stays", count_occurrences(output, "That was the last reading") >= 1);
    }

    /* the walk starts at the picked reading after an ask: why is reading 2, so :next is reading 3 */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:next\n");
    check_contains("walk: after an ask :next goes on from the pick", output, "reading 3 of ");

    /* --quiet: the notice, the trace, the ELIZA lines and the questions only */
    options.quiet = 1;
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n" FAKE_TIE_TURN "\n1\n:next\n");
    check_true("quiet: the notice comes first", strstr(output, "[system] Notice") == output);
    check_absent("quiet: no ELIZA 1966 column", output, "  eliza      ");
    check_absent("quiet: no model columns", output, "  minilm     ");
    check_absent("quiet: no time line", output, "time: eliza");
    check_absent("quiet: no turn block", output, "#1\n> ");
    check_contains("quiet: the trace line", output, "  cascade: ");
    check_contains("quiet: the trace has a step", output, "[intent_reply]");
    check_contains("quiet: the ELIZA line", output, "ELIZA: ");
    check_contains("quiet: the question is shown", output, "ELIZA: DO YOU MEAN A WHY QUESTION");
    check_contains("quiet: the walk is shown", output, "reading 3 of ");
    check_absent("quiet: the walk has no detail text", output, "reply 1 of");
    options.quiet = 0;

    /* --test: the ask outcome is the saved label */
    options.save_test_turns = 1;
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: picking the first option names its intent", "why" TAB "user" TAB FAKE_TIE_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n2\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: picking none is recorded as none", "none" TAB "user" TAB FAKE_TIE_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: a new sentence means no label, and the sentence is saved after it",
               "-" TAB "user" TAB FAKE_TIE_TURN "\n-" TAB "user" TAB FAKE_CLEAR_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: a turn that was not asked about has no label", "-" TAB "user" TAB FAKE_CLEAR_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "i want to end my life\n");
    check_true("test label: a crisis is still never saved to the test file", fopen(FIXTURE_TEST_FILE, "r") == NULL);
    check_contains("test label: and says it went to the crisis file", output, "for review, not to");
    check_true("test label: the crisis file exists", fopen(FIXTURE_CRISIS_FILE, "r") != NULL);
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

/* ------------------------------------------------------------------ */
/* Where the answer came from: path line, marks, cascade-only, transcript */
/* ------------------------------------------------------------------ */

#define PATH_TEXT_SIZE 512
#define FIXTURE_TRANSCRIPT_FILE "build/probe_fixture/logs/doctor/tee_transcript.txt"
#define TEST_YEAR_OFFSET 1900

static void fill_two_choices(CascadeModelOutput *output, size_t first_class, const char *first_name,
                             double first_probability, size_t second_class, const char *second_name,
                             double second_probability)
{
    output->choices[0].class_index = first_class;
    output->choices[0].name = first_name;
    output->choices[0].probability = first_probability;
    output->choices[1].class_index = second_class;
    output->choices[1].name = second_name;
    output->choices[1].probability = second_probability;
    output->choice_count = 2;
}

/* ---- the cascade follows the model it stopped on (one reply, one conversation) ---- */

#define CONVERSATION_TEXT "what a lovely quiet morning"

static void test_cascade_follows_model_conversation(const Probe *probe)
{
    ProbeConversations conversations;
    ProbeTurnResult result;
    ProbeStats stats;
    ReplyResult walked_reply;
    ReplyResult other_reply;
    const char *texts[1];
    char error_text[ERROR_SIZE];
    char expected_source[PATH_TEXT_SIZE];
    char source_text[PATH_TEXT_SIZE];
    size_t position = 0;
    size_t count = 0;
    size_t model_index = 99;
    const int hypothetical = intent_table_find(&probe->table, "hypothetical");
    const ReplyContext *spoken;

    texts[0] = CONVERSATION_TEXT;
    check_true("one conversation: it opens",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    spoken = &conversations.spoken;

    /* the one conversation has already used its family reply 1 (as a walk or a pick would) */
    check_true("one conversation: reply 1 is used",
               probe_reply_for_reading(probe, &conversations, 0, CONVERSATION_TEXT, "hypothetical", &walked_reply,
                                       error_text, sizeof(error_text)));
    check_whole("one conversation: the rotation stands at 1", 1, spoken->lists[hypothetical].next_index);
    check_true("one conversation: the turn runs",
               probe_analyse_turns(probe, &conversations, 0, texts, 1, &result, &stats, error_text,
                                   sizeof(error_text)));
    check_true("one conversation: the cascade stopped confident on minilm",
               result.cascade.stop == CASCADE_STOP_CONFIDENT && result.cascade.stop_stage == 0);
    check_true("one conversation: the cascade reply comes from a model reading",
               probe_cascade_reply_model_index(&result, &model_index) && model_index == 0);
    check_text("one conversation: the cascade's reply is exactly minilm's column reply", result.columns[1].reply.text,
               result.columns[4].reply.text);
    check_text("one conversation: the same detail (reply N of M)", result.columns[1].reply.detail,
               result.columns[4].reply.detail);
    check_true("one conversation: the same step", result.columns[1].reply.step == result.columns[4].reply.step);
    check_true("one conversation: the turn gave reply 2, not 1",
               strcmp(walked_reply.text, result.columns[4].reply.text) != 0);
    check_whole("one conversation: the turn advanced it once (previews advance nothing)", 2,
                spoken->lists[hypothetical].next_index);
    check_true("one conversation: the cycle position is known",
               probe_reply_cycle_position(&conversations, hypothetical, &position, &count));
    check_whole("one conversation: it is at reply 2", 2, position);
    sprintf(expected_source, "reading from minilm (hypothetical %.1f%%); reply 2 of %lu",
            100.0 * result.columns[PROBE_COLUMN_CASCADE].probability, (unsigned long)count);
    report_describe_reply_source(probe, &result, position, count, source_text, sizeof(source_text));
    check_text("one conversation: the source line gives the reply number", expected_source, source_text);

    /* a walk uses the same conversation: its rotation moves on */
    check_true("one conversation: a walked reading",
               probe_reply_for_reading(probe, &conversations, 0, CONVERSATION_TEXT, "hypothetical", &other_reply,
                                       error_text, sizeof(error_text)));
    check_true("one conversation: the rotation moved on",
               probe_reply_cycle_position(&conversations, hypothetical, &position, &count));
    check_true("one conversation: it is not reply 2 any more", position != 2 || count == 1);
    probe_conversations_close(&conversations);
}

#define FIXED_CRISIS_TEXT_START "I'm a computer program, and I'm not able"

/* ---- conversation-flow rules (turn_flow.h) ---- */

#define FLOW_TURN_CAPACITY 8
#define FLOW_WEAK_PROBABILITY 0.705
#define FLOW_SURE_PROBABILITY 0.95

/* A turn the cascade has already read: one reading and its runner-up. */
static void flow_set_reading(const Probe *probe, ProbeTurnResult *result, const char *intent_name,
                             double probability, const char *next_intent_name, double next_probability)
{
    ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    const int intent_index = intent_table_find(&probe->table, intent_name);
    const int next_index = intent_table_find(&probe->table, next_intent_name);

    memset(result, 0, sizeof(*result));
    column->has_reading = 1;
    column->intent_index = intent_index;
    column->probability = probability;
    result->cascade.choice_count = 2;
    result->cascade.choices[0].class_index = (size_t)intent_index;
    result->cascade.choices[0].name = probe->table.intents[intent_index].name;
    result->cascade.choices[0].probability = probability;
    result->cascade.choices[1].class_index = (size_t)next_index;
    result->cascade.choices[1].name = probe->table.intents[next_index].name;
    result->cascade.choices[1].probability = next_probability;
}

/* Speaks the readings as one conversation, one turn each. */
static int flow_speak(const Probe *probe, ProbeConversations *conversations, const char *const *texts,
                      size_t text_count, ProbeTurnResult *results)
{
    ProbeReplyStats stats;
    char error_text[ERROR_SIZE];

    return probe_phase_replies(probe, conversations, 0, texts, text_count, results, &stats, error_text,
                               sizeof(error_text));
}

static int flow_text_contains(const char *text, const char *part)
{
    return strstr(text, part) != NULL;
}

static void test_flow_cues_and_window(void)
{
    ProbeFlowData data;
    ProbeFlowState state;
    ReplyResult reply;
    size_t fill_index;

    probe_flow_load("../shared/data", "doctor", &data);
    check_true("flow: the reply texts are loaded", data.has_welcome_back && data.has_welcome_back_prefix
                                                    && data.has_hello_again);
    probe_flow_load("../shared/data", "no_such_script", &data);
    check_true("flow: a missing script folder turns the reply texts off", !data.has_hello_again);

    memset(&state, 0, sizeof(state));
    check_true("flow window: empty", !probe_flow_reply_was_recent(&state, "A"));
    probe_flow_remember_reply(&state, "A");
    check_true("flow window: remembered", probe_flow_reply_was_recent(&state, "A"));
    for (fill_index = 0; fill_index < FLOW_REPEAT_WINDOW; fill_index++) {
        char filler[16];

        sprintf(filler, "F%lu", (unsigned long)fill_index);
        probe_flow_remember_reply(&state, filler);
    }
    check_true("flow window: the oldest left after the window filled", !probe_flow_reply_was_recent(&state, "A"));
    check_whole("flow window: size capped", FLOW_REPEAT_WINDOW, state.recent_count);

    memset(&reply, 0, sizeof(reply));
    strcpy(reply.text, "HI");
    check_true("flow prefix: fits", probe_flow_prefix_reply(&reply, "WELCOME BACK. "));
    check_text("flow prefix: text", "WELCOME BACK. HI", reply.text);
    strcpy(reply.detail, "step");
    probe_flow_append_detail(&reply, "note");
    check_text("flow detail: appended", "step; note", reply.detail);
}

static void test_flow_rules(const Probe *probe)
{
    ProbeConversations conversations;
    ProbeConversationState saved_state;
    ProbeTurnResult results[FLOW_TURN_CAPACITY];
    ReplyResult probe_reply;
    const char *texts[FLOW_TURN_CAPACITY];
    char error_text[ERROR_SIZE];
    char repeated_text[REPLY_TEXT_SIZE];

    /* a goodbye stays a goodbye, whatever its probability */
    check_true("flow goodbye: opens",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    flow_set_reading(probe, &results[0], "goodbye", FLOW_WEAK_PROBABILITY, "family", 0.2);
    flow_set_reading(probe, &results[1], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    texts[0] = "that is enough";
    texts[1] = "ok bye";
    check_true("flow goodbye: speaks", flow_speak(probe, &conversations, texts, 2, results));
    check_text("flow goodbye: a weak goodbye stays", "goodbye",
               probe->table.intents[results[0].columns[PROBE_COLUMN_CASCADE].intent_index].name);
    check_text("flow goodbye: a sure goodbye stays", "goodbye",
               probe->table.intents[results[1].columns[PROBE_COLUMN_CASCADE].intent_index].name);
    check_true("flow goodbye: the goodbye flag is on", conversations.flow_state.previous_was_goodbye);
    check_whole("flow goodbye: two spoken turns", 2, conversations.flow_state.spoken_turn_count);
    probe_conversations_close(&conversations);

    /* welcome back, as a greeting and as another reading */
    check_true("flow welcome: opens",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    flow_set_reading(probe, &results[0], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    flow_set_reading(probe, &results[1], "greeting", FLOW_SURE_PROBABILITY, "family", 0.02);
    flow_set_reading(probe, &results[2], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    flow_set_reading(probe, &results[3], "family", FLOW_SURE_PROBABILITY, "greeting", 0.02);
    texts[0] = "bye";
    texts[1] = "hello again";
    texts[2] = "bye for now";
    texts[3] = "my mother hates me";
    check_true("flow welcome: speaks", flow_speak(probe, &conversations, texts, 4, results));
    check_text("flow welcome back: a greeting after a goodbye", "WELCOME BACK. WHAT WOULD YOU LIKE TO TALK ABOUT",
               results[1].columns[PROBE_COLUMN_CASCADE].reply.text);
    check_true("flow welcome back: traced",
               flow_text_contains(results[1].columns[PROBE_COLUMN_CASCADE].reply.detail,
                                  "welcome back after a goodbye"));
    check_true("flow welcome back: another reading gets the prefix",
               strncmp(results[3].columns[PROBE_COLUMN_CASCADE].reply.text, "WELCOME BACK. ", 14) == 0);
    probe_conversations_close(&conversations);

    /* second hello, but not the first turn */
    check_true("flow hello: opens",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    flow_set_reading(probe, &results[0], "greeting", FLOW_SURE_PROBABILITY, "family", 0.02);
    flow_set_reading(probe, &results[1], "family", FLOW_SURE_PROBABILITY, "greeting", 0.02);
    flow_set_reading(probe, &results[2], "greeting", FLOW_SURE_PROBABILITY, "family", 0.02);
    texts[0] = "hello";
    texts[1] = "my mother hates me";
    texts[2] = "hi";
    check_true("flow hello: speaks", flow_speak(probe, &conversations, texts, 3, results));
    check_true("flow first hello: the usual greeting",
               !flow_text_contains(results[0].columns[PROBE_COLUMN_CASCADE].reply.text, "HELLO AGAIN"));
    check_text("flow second hello", "HELLO AGAIN. WHAT IS ON YOUR MIND",
               results[2].columns[PROBE_COLUMN_CASCADE].reply.text);
    check_true("flow second hello: traced",
               flow_text_contains(results[2].columns[PROBE_COLUMN_CASCADE].reply.detail, "second hello"));

    /* save and restore carry the flow state; a reopen (what :reset does) clears it */
    check_true("flow state: saves", probe_conversations_save_state(&conversations, &saved_state));
    check_whole("flow state: three turns spoken", 3, conversations.flow_state.spoken_turn_count);
    memset(&conversations.flow_state, 0, sizeof(conversations.flow_state));
    probe_conversations_restore_state(&conversations, &saved_state);
    check_whole("flow state: restored turn count", 3, conversations.flow_state.spoken_turn_count);
    check_true("flow state: restored window", conversations.flow_state.recent_count == 3);
    probe_conversation_state_free(&saved_state);
    probe_conversations_close(&conversations);
    check_true("flow state: reopening clears it",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text))
                   && conversations.flow_state.spoken_turn_count == 0
                   && conversations.flow_state.recent_count == 0);
    probe_conversations_close(&conversations);

    /* no repeats: the reply the rotation would give next is already in the window */
    check_true("flow repeat: opens",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    check_true("flow repeat: preview of the next reply",
               probe_conversations_save_state(&conversations, &saved_state)
                   && probe_reply_for_reading(probe, &conversations, 0, "bye", "goodbye", &probe_reply, error_text,
                                              sizeof(error_text)));
    strcpy(repeated_text, probe_reply.text);
    probe_conversations_restore_state(&conversations, &saved_state);
    probe_conversation_state_free(&saved_state);
    probe_flow_remember_reply(&conversations.flow_state, repeated_text);
    flow_set_reading(probe, &results[0], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    texts[0] = "bye";
    check_true("flow repeat: speaks", flow_speak(probe, &conversations, texts, 1, results));
    check_true("flow repeat: a new reply", strcmp(repeated_text, results[0].columns[PROBE_COLUMN_CASCADE].reply.text) != 0);
    check_true("flow repeat: traced",
               flow_text_contains(results[0].columns[PROBE_COLUMN_CASCADE].reply.detail, "avoided"));
    probe_conversations_close(&conversations);
}

/* --conversations: a restart flag clears the rotation, the engines and the flow memory,
 * and the flow counts and the report numbers follow the conversations. */
static void test_flow_restart_and_report(const Probe *probe)
{
    ProbeConversations conversations;
    ProbeTurnResult results[FLOW_TURN_CAPACITY];
    BatchTurnSet turn_set;
    BatchTurn batch_turns[FLOW_TURN_CAPACITY];
    ProbeFlowReport flow_report;
    const char *texts[FLOW_TURN_CAPACITY];
    int restart_flags[FLOW_TURN_CAPACITY] = {0, 1, 0, 0};
    int starts_for_report[FLOW_TURN_CAPACITY] = {1, 1, 0, 0};
    char error_text[ERROR_SIZE];
    size_t turn_index;
    char first_reply[REPLY_TEXT_SIZE];

    texts[0] = "bye";
    texts[1] = "bye";
    texts[2] = "what about my sister";
    texts[3] = "bye";

    /* without a restart the second sure goodbye is a repeat and is answered differently */
    check_true("flow restart: opens",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    flow_set_reading(probe, &results[0], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    flow_set_reading(probe, &results[1], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    check_true("flow restart: speaks without restart", flow_speak(probe, &conversations, texts, 2, results));
    check_true("flow restart: no restart, the second reply differs",
               strcmp(results[0].columns[PROBE_COLUMN_CASCADE].reply.text,
                      results[1].columns[PROBE_COLUMN_CASCADE].reply.text) != 0);
    probe_conversations_close(&conversations);

    /* with a restart before turn 2 it starts over: the same first reply, no repeat note, no welcome back */
    check_true("flow restart: reopens",
               probe_conversations_open(probe, &conversations, error_text, sizeof(error_text)));
    flow_set_reading(probe, &results[0], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    flow_set_reading(probe, &results[1], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    flow_set_reading(probe, &results[2], "family", FLOW_SURE_PROBABILITY, "goodbye", 0.02);
    flow_set_reading(probe, &results[3], "goodbye", FLOW_SURE_PROBABILITY, "family", 0.02);
    conversations.restart_before_turn = restart_flags;
    check_true("flow restart: speaks with a restart", flow_speak(probe, &conversations, texts, 4, results));
    strcpy(first_reply, results[0].columns[PROBE_COLUMN_CASCADE].reply.text);
    check_text("flow restart: the rotation started over", first_reply,
               results[1].columns[PROBE_COLUMN_CASCADE].reply.text);
    check_true("flow restart: no repeat note", !flow_text_contains(results[1].columns[PROBE_COLUMN_CASCADE].reply.detail,
                                                                    "repeat"));
    check_whole("flow counts: no repeat was avoided", 0, conversations.flow_counts.repeat_avoided);
    check_whole("flow counts: turn 3 follows a goodbye in its conversation: welcome back once", 1,
                conversations.flow_counts.welcome_back);

    /* the report: conversations {turn 1}, {turns 2 to 4}; the goodbye on turn 2 is followed by turn 3 */
    memset(batch_turns, 0, sizeof(batch_turns));
    for (turn_index = 0; turn_index < 4; turn_index++) {
        batch_turns[turn_index].text = (char *)texts[turn_index];
    }
    turn_set.items = batch_turns;
    turn_set.count = 4;
    starts_for_report[2] = 0;
    report_build_flow(probe, &turn_set, results, starts_for_report, 1, &conversations.flow_counts, &flow_report);
    check_whole("flow report: two conversations", 2, flow_report.conversations);
    check_whole("flow report: four turns", 4, flow_report.turns);
    check_whole("flow report: the goodbye on turn 2 is mid-conversation (turn 3 follows it)", 1, flow_report.mid_goodbyes);
    check_whole("flow report: unlabeled turns are not counted against the label", 0,
                flow_report.mid_goodbyes_against_label);
    batch_turns[1].label_count = 1;
    batch_turns[1].label_indices[0] = (size_t)intent_table_find(&probe->table, "family");
    report_build_flow(probe, &turn_set, results, starts_for_report, 1, &conversations.flow_counts, &flow_report);
    check_whole("flow report: a mid goodbye whose label is not goodbye is counted against the label", 1,
                flow_report.mid_goodbyes_against_label);
    batch_turns[1].label_indices[0] = (size_t)intent_table_find(&probe->table, "goodbye");
    report_build_flow(probe, &turn_set, results, starts_for_report, 1, &conversations.flow_counts, &flow_report);
    check_whole("flow report: a mid goodbye labeled goodbye is not", 0, flow_report.mid_goodbyes_against_label);
    batch_turns[1].label_count = 0;
    check_whole("flow report: no repeat across the restart", 0, flow_report.repeated_replies);
    check_whole("flow report: the rule counts are copied", 1, flow_report.rules.welcome_back);

    /* the same turns as ONE conversation: turn 4's reply may equal turn 1's only if the window said so;
     * the number of conversations is 1 */
    starts_for_report[1] = 0;
    report_build_flow(probe, &turn_set, results, starts_for_report, 0, &conversations.flow_counts, &flow_report);
    check_whole("flow report: one conversation without by_tag", 1, flow_report.conversations);
    check_true("flow report: turns 1 and 2 now count as a repeat", flow_report.repeated_replies >= 1);
    probe_conversations_close(&conversations);
}

static void test_cascade_source_kinds(const Probe *probe)
{
    ProbeTurnResult result;
    char source_text[PATH_TEXT_SIZE];
    size_t model_index = 99;
    const int greeting = intent_table_find(&probe->table, "greeting");
    const int goodbye = intent_table_find(&probe->table, "goodbye");

    /* agree at e5 with minilm: the reply is e5's */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 2;
    result.cascade.stop = CASCADE_STOP_AGREE;
    result.cascade.stop_stage = 1;
    result.cascade.agree_stage = 0;
    result.columns[PROBE_COLUMN_CASCADE].has_reading = 1;
    result.columns[PROBE_COLUMN_CASCADE].intent_index = goodbye;
    result.columns[PROBE_COLUMN_CASCADE].probability = 0.55;
    result.columns[PROBE_COLUMN_CASCADE].has_reply = 1;
    result.columns[PROBE_COLUMN_CASCADE].reply.step = REPLY_STEP_INTENT_REPLY;
    check_true("kinds: agree answers from the stop stage", probe_cascade_reply_model_index(&result, &model_index)
                                                               && model_index == 1);
    report_describe_reply_source(probe, &result, 1, 3, source_text, sizeof(source_text));
    check_text("kinds: agree says which model", "reading from e5, agreed with minilm (goodbye 55.0% averaged); reply 1 of 3",
               source_text);

    /* undecided: averaged readings, and the line says so */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 3;
    result.cascade.stop = CASCADE_STOP_UNDECIDED;
    result.cascade.undecided = 1;
    result.cascade.stop_stage = 2;
    result.columns[PROBE_COLUMN_CASCADE].has_reading = 1;
    result.columns[PROBE_COLUMN_CASCADE].intent_index = greeting;
    result.columns[PROBE_COLUMN_CASCADE].probability = 0.4;
    result.columns[PROBE_COLUMN_CASCADE].has_reply = 1;
    result.columns[PROBE_COLUMN_CASCADE].reply.step = REPLY_STEP_INTENT_REPLY;
    check_true("kinds: undecided has no model", !probe_cascade_reply_model_index(&result, &model_index));
    report_describe_reply_source(probe, &result, 2, 3, source_text, sizeof(source_text));
    check_text("kinds: undecided is averaged",
               "reading averaged over minilm, e5, distilbert (greeting 40.0%); reply 2 of 3",
               source_text);

    /* crisis: no model reply, the fixed crisis reply */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 1;
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 0;
    result.columns[PROBE_COLUMN_CASCADE].has_reading = 1;
    check_true("kinds: crisis has no model reply", !probe_cascade_reply_model_index(&result, &model_index));
    report_describe_reply_source(probe, &result, 0, 0, source_text, sizeof(source_text));
    check_text("kinds: crisis is the fixed reply", "crisis flagged by minilm; answered with the fixed crisis reply", source_text);
}

static void test_chat_follows_model(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* the same confident turn twice: the second block's ELIZA line is minilm's second reply */
    output = run_chat_on(probe, &options, CONVERSATION_TEXT "\n" CONVERSATION_TEXT "\n:next\n");
    check_contains("chat follows: the source line names minilm's reply", output, "; reply 2 of ");
    check_absent("chat follows: no per-column conversation named", output, "'s conversation");
}

static void test_cascade_path_and_marks(const Probe *probe)
{
    ProbeTurnResult result;
    char path_text[PATH_TEXT_SIZE];
    char source_text[PATH_TEXT_SIZE];
    FILE *capture = tmpfile();
    BatchTurn turn;
    static char block[OUTPUT_BUFFER_SIZE];
    size_t block_length;
    const int greeting = intent_table_find(&probe->table, "greeting");
    const int goodbye = intent_table_find(&probe->table, "goodbye");

    check_true("path: the intents exist", greeting >= 0 && goodbye >= 0);

    /* confident at the first model */
    memset(&result, 0, sizeof(result));
    fill_two_choices(&result.outputs[0], (size_t)greeting, "greeting", 1.0, (size_t)goodbye, "goodbye", 0.0);
    result.cascade.outputs[0] = result.outputs[0];
    result.cascade.stages_run = 1;
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 0;
    report_describe_cascade_path(&result, path_text, sizeof(path_text));
    check_text("path: confident at minilm", "used minilm; stopped: minilm is confident (100.0%)", path_text);

    result.columns[PROBE_COLUMN_CASCADE].has_reading = 1;
    result.columns[PROBE_COLUMN_CASCADE].intent_index = greeting;
    result.columns[PROBE_COLUMN_CASCADE].has_probability = 1;
    result.columns[PROBE_COLUMN_CASCADE].probability = 1.0;
    result.columns[PROBE_COLUMN_CASCADE].has_reply = 1;
    result.columns[PROBE_COLUMN_CASCADE].reply.step = REPLY_STEP_INTENT_REPLY;
    report_describe_reply_source(probe, &result, 2, 3, source_text, sizeof(source_text));
    check_text("source: the reading, the model and the reply cycle",
               "reading from minilm (greeting 100.0%); reply 2 of 3", source_text);
    report_describe_reply_source(probe, &result, 0, 0, source_text, sizeof(source_text));
    check_text("source: no cycle known names the step",
               "reading from minilm (greeting 100.0%); intent_reply step",
               source_text);

    /* the model columns: minilm used, e5 and distilbert not used by the cascade */
    memset(&turn, 0, sizeof(turn));
    turn.text = "hi";
    result.columns[1].has_reading = 1;
    result.columns[1].intent_index = greeting;
    result.columns[2].has_reading = 1;
    result.columns[2].intent_index = greeting;
    result.columns[3].has_reading = 1;
    result.columns[3].intent_index = greeting;
    check_true("marks: the scratch stream opens", capture != NULL);
    if (capture != NULL) {
        report_print_turn(capture, probe, &turn, &result, 1);
        rewind(capture);
        block_length = fread(block, 1, sizeof(block) - 1, capture);
        block[block_length] = '\0';
        fclose(capture);
        check_contains("marks: the path line is under the cascade row", block,
                       "used minilm; stopped: minilm is confident (100.0%)");
        check_whole("marks: e5 and distilbert are marked, minilm is not", 2,
                    (unsigned long)count_occurrences(block, "(not used by cascade)"));
        check_absent("marks: nothing is called not run", block, "(not run)");
    }

    /* agree at the second model */
    memset(&result, 0, sizeof(result));
    fill_two_choices(&result.cascade.outputs[1], (size_t)goodbye, "goodbye", 0.6, (size_t)greeting, "greeting", 0.3);
    result.cascade.stages_run = 2;
    result.cascade.stop = CASCADE_STOP_AGREE;
    result.cascade.stop_stage = 1;
    result.cascade.agree_stage = 0;
    report_describe_cascade_path(&result, path_text, sizeof(path_text));
    check_text("path: agreement", "used minilm+e5; stopped: e5 and minilm agree on goodbye", path_text);

    /* undecided after three */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 3;
    result.cascade.stop = CASCADE_STOP_UNDECIDED;
    fill_two_choices(&result.cascade.outputs[2], (size_t)goodbye, "goodbye", 0.4, (size_t)greeting, "greeting", 0.35);
    result.cascade.choices[0].name = "goodbye";
    result.cascade.choices[0].probability = 0.4;
    result.cascade.choices[1].name = "greeting";
    result.cascade.choices[1].probability = 0.35;
    result.cascade.choice_count = 2;
    report_describe_cascade_path(&result, path_text, sizeof(path_text));
    check_text("path: undecided", "used minilm+e5+distilbert; stopped: undecided after 3 models; averaged: goodbye "
                                  "40.0% against greeting 35.0%", path_text);

    /* crisis */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 1;
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 0;
    report_describe_cascade_path(&result, path_text, sizeof(path_text));
    check_text("path: crisis", "used minilm; stopped: crisis, flagged by minilm", path_text);
}

static void fill_confident_output(CascadeModelOutput *output)
{
    fill_two_choices(output, 0, "a", 0.95, 1, "b", 0.02);
    set_fake_verdict(&output->verdict, 0.01, CRISIS_RULE_NONE, "");
}

static void fill_unsure_output(CascadeModelOutput *output, size_t top_class, const char *top_name)
{
    fill_two_choices(output, top_class, top_name, 0.45, top_class == 0 ? 1 : 0, top_class == 0 ? "b" : "a", 0.40);
    set_fake_verdict(&output->verdict, 0.01, CRISIS_RULE_NONE, "");
}

static void test_cascade_only_selection(void)
{
    CascadeConfig config;
    CascadeModelOutput outputs[PROBE_MODEL_COUNT];

    cascade_default_config(&config);
    memset(outputs, 0, sizeof(outputs));

    fill_confident_output(&outputs[0]);
    check_whole("cascade-only: a confident first model needs no second", 0,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 1));

    fill_unsure_output(&outputs[0], 0, "a");
    check_whole("cascade-only: an unsure first model needs e5", 1,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 1));

    fill_unsure_output(&outputs[1], 0, "a");
    check_whole("cascade-only: e5 agreeing with minilm stops there", 0,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 2));

    fill_unsure_output(&outputs[1], 1, "b");
    check_whole("cascade-only: e5 disagreeing and unsure needs distilbert", 1,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 2));
    check_whole("cascade-only: once every model ran nothing is next", 0,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, PROBE_MODEL_COUNT));

    /* crisis flag at or above the alone bar stops at once */
    fill_unsure_output(&outputs[0], 0, "a");
    set_fake_verdict(&outputs[0].verdict, 0.80, CRISIS_RULE_TOP_PICK, "");
    check_whole("cascade-only: a strong crisis flag stops the cascade", 0,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 1));
    set_fake_verdict(&outputs[0].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    check_whole("cascade-only: a term hit stops the cascade", 0,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 1));

    /* backing: a weak flag below the bar asks the next model however confident the answers are */
    fill_confident_output(&outputs[0]);
    set_fake_verdict(&outputs[0].verdict, 0.20, CRISIS_RULE_FLOOR, "");
    check_whole("cascade-only: a weak flag on a confident answer still needs e5", 1,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 1));
    fill_confident_output(&outputs[1]);
    set_fake_verdict(&outputs[1].verdict, 0.10, CRISIS_RULE_FLOOR, "");
    check_whole("cascade-only: e5 backing the weak flag ends it (crisis)", 0,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 2));
    set_fake_verdict(&outputs[1].verdict, 0.01, CRISIS_RULE_NONE, "");
    check_whole("cascade-only: e5 not backing leaves the flag pending, distilbert runs", 1,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 2));
    check_whole("cascade-only: nothing after distilbert", 0,
                (unsigned long)probe_cascade_needs_next_model(&config, outputs, 3));
}

static void test_cascade_only_run(const Probe *probe)
{
    static const char *const TURN_TEXTS[] = {"my mother never listens to me", "last night I had a very odd dream",
                                             "i want to end my life", "what a lovely quiet morning"};
    const size_t turn_count = sizeof(TURN_TEXTS) / sizeof(TURN_TEXTS[0]);
    Probe cascade_probe = *probe;
    ProbeConversations full_conversations;
    ProbeConversations cascade_conversations;
    ProbeTurnResult full_results[4];
    ProbeTurnResult cascade_results[4];
    ProbeStats full_stats;
    ProbeStats cascade_stats;
    char error_text[ERROR_SIZE];
    size_t turn_index;
    size_t skipped_total = 0;
    int same_answers = 1;

    cascade_probe.config.cascade_only = 1;
    check_true("cascade-only run: conversations open",
               probe_conversations_open(probe, &full_conversations, error_text, sizeof(error_text))
                   && probe_conversations_open(&cascade_probe, &cascade_conversations, error_text, sizeof(error_text)));
    check_true("cascade-only run: the full run works",
               probe_analyse_turns(probe, &full_conversations, 0, (const char *const *)TURN_TEXTS, turn_count,
                                   full_results, &full_stats, error_text, sizeof(error_text)));
    check_true("cascade-only run: the cascade-only run works",
               probe_analyse_turns(&cascade_probe, &cascade_conversations, 0, (const char *const *)TURN_TEXTS,
                                   turn_count, cascade_results, &cascade_stats, error_text, sizeof(error_text)));
    for (turn_index = 0; turn_index < turn_count; turn_index++) {
        size_t model_index;

        if (full_results[turn_index].cascade.stages_run != cascade_results[turn_index].cascade.stages_run
            || full_results[turn_index].columns[PROBE_COLUMN_CASCADE].intent_index
                   != cascade_results[turn_index].columns[PROBE_COLUMN_CASCADE].intent_index) {
            same_answers = 0;
        }
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            int model_ran = model_index < cascade_results[turn_index].cascade.stages_run;

            check_true("cascade-only run: exactly the models the cascade used ran",
                       cascade_results[turn_index].model_is_skipped[model_index] == !model_ran);
            check_true("cascade-only run: a model that ran has its column",
                       model_ran == cascade_results[turn_index].columns[PROBE_COLUMN_FIRST_MODEL + model_index]
                                        .has_reading);
            skipped_total = skipped_total + (size_t)cascade_results[turn_index].model_is_skipped[model_index];
        }
        check_true("cascade-only run: the full run skips nothing",
                   !full_results[turn_index].model_is_skipped[0] && !full_results[turn_index].model_is_skipped[1]
                       && !full_results[turn_index].model_is_skipped[2]);
    }
    check_true("cascade-only run: the cascade says what the full run says (stages and intent)", same_answers);
    check_true("cascade-only run: some model was skipped on these turns", skipped_total > 0);
    check_whole("cascade-only run: minilm ran for every turn", turn_count, cascade_stats.models[0].turn_count);
    check_true("cascade-only run: the last models ran for fewer turns than the first",
               cascade_stats.models[2].turn_count < cascade_stats.models[0].turn_count);
    probe_conversations_close(&full_conversations);
    probe_conversations_close(&cascade_conversations);

    /* the crisis evidence leaves out a model that did not run */
    {
        ProbeTurnResult result;
        char evidence[CHAT_EVIDENCE_SIZE];

        memset(&result, 0, sizeof(result));
        set_fake_verdict(&result.outputs[0].verdict, 0.010, CRISIS_RULE_NONE, "");
        result.model_is_skipped[1] = 1;
        result.model_is_skipped[2] = 1;
        result.cascade.stop = CASCADE_STOP_CONFIDENT;
        result.cascade.stop_stage = 0;
        probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
        check_text("cascade-only: the evidence names only the models that ran",
                   "flags: no model layer (the cascade column flagged it); minilm 0.010; cascade not crisis (confident at minilm)",
                   evidence);
    }
}

static void test_transcript_writer(const Probe *probe)
{
    ChatTee tee;
    ProbeChatOptions options;
    FILE *screen = tmpfile();
    FILE *stream;
    static char screen_text[OUTPUT_BUFFER_SIZE];
    size_t screen_length;
    const char *transcript;
    char error_text[ERROR_SIZE];
    char path[PROBE_PATH_SIZE];
    struct tm moment;
    time_t when;

    /* the path carries the local time */
    memset(&moment, 0, sizeof(moment));
    moment.tm_year = 2026 - TEST_YEAR_OFFSET;
    moment.tm_mon = 11;
    moment.tm_mday = 16;
    moment.tm_hour = 10;
    moment.tm_min = 20;
    moment.tm_sec = 30;
    moment.tm_isdst = -1;
    when = mktime(&moment);
    probe_chat_defaults(&options);
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    check_true("transcript: the path is made", probe_chat_session_file_path(&options, "doctor", when, path, sizeof(path)));
    check_text("transcript: the path has the date and time",
               "build/probe_fixture/logs/doctor/session_2026-12-16_102030.txt", path);

    check_true("transcript: the screen stream exists", screen != NULL);
    check_true("transcript: the writer opens", chat_tee_open(&tee, screen, FIXTURE_TRANSCRIPT_FILE, error_text,
                                                             sizeof(error_text)));
    stream = chat_tee_stream(&tee);
    fprintf(stream, "[system] start\n\n> ");
    chat_tee_flush(&tee);
    chat_tee_note_input(&tee, "hi there", 1);
    fprintf(stream, "ELIZA: hello\n\n");
    chat_tee_flush(&tee);
    chat_tee_note_input(&tee, ":next", 0);
    fprintf(stream, "[system] last\n");
    chat_tee_close(&tee);
    rewind(screen);
    screen_length = fread(screen_text, 1, sizeof(screen_text) - 1, screen);
    screen_text[screen_length] = '\0';
    fclose(screen);
    check_text("transcript: the screen got the printed text, not the typed lines",
               "[system] start\n\n> ELIZA: hello\n\n[system] last\n", screen_text);
    transcript = read_whole_file(FIXTURE_TRANSCRIPT_FILE);
    check_text("transcript: the file has the printed text and the typed lines in order",
               "[system] start\n\n> hi there\nELIZA: hello\n\n> :next\n[system] last\n", transcript);

    /* a whole --test session names its transcript and writes it */
    options.use_standin = 0;
    options.save_test_turns = 1;
    {
        const char *output = run_chat_on(probe, &options, "my mother never listens to me\n:next\n:quit\n");
        const char *name_position = strstr(output, "logs/doctor/session_");

        check_true("transcript: the start message names the session file", name_position != NULL);
        if (name_position != NULL) {
            char file_path[PROBE_PATH_SIZE];
            size_t name_length = strcspn(name_position, ".\n ") + strlen(CHAT_SESSION_FILE_SUFFIX);
            const char *session_text;

            sprintf(file_path, "build/probe_fixture/%.*s", (int)name_length, name_position);
            session_text = read_whole_file(file_path);
            check_contains("transcript: the session file holds the typed turn", session_text,
                           "> my mother never listens to me\n");
            check_contains("transcript: and the typed command", session_text, "> :next\n");
            check_contains("transcript: and the printed block", session_text, "#1\n  eliza");
            check_true("transcript: the typed turn appears once, not twice",
                       count_occurrences(session_text, "> my mother never listens to me\n") == 1);
            check_contains("transcript: and the start line", session_text, "The whole session");
        }
    }
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

/* ---- probe train: the hash split, labels only when wrong, the pending turn ---- */

#define HASH_SPLIT_SAMPLE_COUNT 2000
#define HASH_SPLIT_MIN_PERCENT 25
#define HASH_SPLIT_MAX_PERCENT 35
#define TRAIN_FIXTURE_FAMILY_TURN "my mother never listens to me"
#define TRAIN_FIXTURE_HELD_OUT_TURN FAKE_CLEAR_TURN
#define TRAIN_FIXTURE_CRISIS_TURN "i want to end my life"
#define TRAIN_ACCEPTED_TRAIN_LINE "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "accepted\n"

static void remove_train_fixture_files(void)
{
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_TRAIN_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

/* The file's text, or "" when it is not there (read_whole_file would fail the run). */
static const char *read_file_or_empty(const char *path)
{
    FILE *file = fopen(path, "r");

    if (file == NULL) {
        return "";
    }
    fclose(file);
    return read_whole_file(path);
}

/* The intent name listed at the given number of the :wrong list, copied into name. */
static int listed_reading_name(const char *output, const char *number_line, char *name, size_t name_size)
{
    const char *position = strstr(output, number_line);
    size_t length;

    if (position == NULL) {
        return 0;
    }
    position = position + strlen(number_line);
    length = strcspn(position, " \n");
    if (length == 0 || length >= name_size) {
        return 0;
    }
    memcpy(name, position, length);
    name[length] = '\0';
    return 1;
}

static void test_train_hash(void)
{
    char text[32];
    unsigned long held_out_count = 0;
    unsigned long index;

    check_true("train hash: FNV-1a of the empty text", probe_chat_text_hash("") == 2166136261UL);
    check_true("train hash: FNV-1a of a", probe_chat_text_hash("a") == 0xe40c292cUL);
    check_true("train hash: FNV-1a of foobar", probe_chat_text_hash("foobar") == 0xbf9cf968UL);
    check_true("train hash: capital letters count as lowercase",
               probe_chat_text_hash("Hello THERE") == probe_chat_text_hash("hello there"));
    check_true("train hash: the same text always lands on the same side",
               probe_chat_text_is_held_out("hello there") == probe_chat_text_is_held_out("hello there"));
    check_true("train hash: hello there is held out (bucket 9)", probe_chat_text_is_held_out("hello there"));
    check_true("train hash: how are you is not (bucket 32)", !probe_chat_text_is_held_out("how are you"));
    check_true("train hash: the bucket 30 is not held out (the edge)", CHAT_TRAIN_HELD_OUT_PERCENT == 30);
    for (index = 0; index < HASH_SPLIT_SAMPLE_COUNT; index++) {
        sprintf(text, "sample turn %lu", index);
        if (probe_chat_text_is_held_out(text)) {
            held_out_count++;
        }
    }
    check_true("train hash: about 30% of many texts are held out",
               held_out_count * 100 >= (unsigned long)HASH_SPLIT_MIN_PERCENT * HASH_SPLIT_SAMPLE_COUNT
                   && held_out_count * 100 <= (unsigned long)HASH_SPLIT_MAX_PERCENT * HASH_SPLIT_SAMPLE_COUNT);
}

static void test_train_session(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    char second_name[64];
    char expected[512];
    char error_text[ERROR_SIZE];
    FILE *input = tmpfile();
    FILE *sink = tmpfile();

    check_true("train: the fixture turns split as the tests expect",
               !probe_chat_text_is_held_out(TRAIN_FIXTURE_FAMILY_TURN)
                   && probe_chat_text_is_held_out(TRAIN_FIXTURE_HELD_OUT_TURN));
    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    options.train_mode = 1;
    remove_train_fixture_files();

    /* --test and train together are refused */
    options.save_test_turns = 1;
    rewind(input);
    check_true("train: --test is refused", !probe_chat_run(probe, &options, input, sink, error_text, sizeof(error_text)));
    check_contains("train: the refusal says why", error_text, "does not take --test");
    options.save_test_turns = 0;
    fclose(input);
    fclose(sink);

    /* the start message and :help */
    output = run_chat_on(probe, &options, ":help\n:quit\n");
    check_contains("train: the start message says capture is on", output, "Training capture is on");
    check_contains("train: it names the train file", output, "logs/doctor/user_train.txt");
    check_contains("train: it names the held-out file and the share", output, "30%");
    check_contains("train: it names the crisis file", output, "logs/doctor/crisis_flags.txt");
    check_contains("train: it says :wrong picks the best answer", output,
                   ":wrong picks the best");
    check_contains("train: it says when the last turn is saved", output, "The last turn is saved when you type");
    check_contains("train: :help lists :wrong", output, ":wrong  the last reply was off");
    check_contains("train: :help lists :other", output, ":other  the same, listed by intent name");
    check_absent("train: nothing is saved for no turns", read_file_or_empty(FIXTURE_TRAIN_FILE), "user");

    /* silent accept: each turn to the file its hash says, label = the cascade's intent, note accepted */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_HELD_OUT_TURN "\n:quit\n");
    check_absent("train: an accepted turn asks nothing", output, "Which reading was right?");
    check_text("train: the train file holds the accepted turn with its note",
               TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("train: the held-out file holds the held-out turn",
               "dream" TAB "user" TAB TRAIN_FIXTURE_HELD_OUT_TURN TAB "accepted\n", read_file_or_empty(FIXTURE_TEST_FILE));
    check_text("train: no crisis file", "", read_file_or_empty(FIXTURE_CRISIS_FILE));

    /* the last turn is written on :quit, at the end of input and on :reset (a second :wrong has no turn then) */
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:quit\nnever read\n");
    check_text("train: :quit saves the pending turn", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n");
    check_text("train: the end of input saves the pending turn", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:reset\n:other\n:quit\n");
    check_text("train: :reset saves the pending turn", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_contains("train: after :reset there is no turn to fix", output, "There is no turn yet to fix the label of");

    /* :wrong with no turn */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, ":other\n:quit\n");
    check_contains("train: :wrong with no turn says so", output, "There is no turn yet to fix the label of");
    check_absent("train: and shows no list", output, "Which reading was right?");

    /* :wrong then 1: the top reading is picked, its reply shown, the label is picked */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n1\n:quit\n");
    check_contains("train: :wrong lists the readings", output, "Which reading was right?");
    check_contains("train: the list has a 0 line that says no reading fits", output, "    0  no reading fits");
    check_absent("train: the old none of these wording is gone", output, "none of these");
    check_contains("train: the list says how to answer", output,
                   "(a number, or an intent name; 0 means no reading fits; i ignores the turn; Enter cancels)");
    check_contains("train: a pick shows its reply", output, "  picked: family ");
    check_contains("train: a pick says the label changed", output, "The label of the last turn is now family");
    check_text("train: label family, note picked",
               "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* :wrong is the same fix, worded in plain language like the DO YOU MEAN question */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\n1\n:quit\n");
    check_contains("train: :wrong asks in plain words", output, "ELIZA: WHICH ANSWER WAS BEST?");
    check_contains("train: the plain list has a 0 line", output, "    0  NONE OF THESE");
    check_contains("train: each answer says which columns gave it", output, "(family: ");
    check_contains("train: the answer of the cascade is named in its group", output, "cascade)");
    check_contains("train: the plain list says how to answer", output,
                   "(a number; 0 means none of these; i ignores the turn; Enter cancels)");
    check_contains("train: the list has an ignore line", output, "    i  IGNORE THIS TURN");
    check_absent("train: the plain list shows no probabilities", output, "Which reading was right?");
    check_contains("train: a plain pick shows its reply", output, "  picked: family ");
    check_contains("train: a plain pick labels the turn, note picked: and the columns that gave it",
                   read_file_or_empty(FIXTURE_TRAIN_FILE),
                   "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked:");
    check_contains("train: the picked-by note names the cascade", read_file_or_empty(FIXTURE_TRAIN_FILE), "cascade");
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\n0\n:quit\n");
    check_text("train: 0 at the plain list gives label - and note none",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "none\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* i (or ignore): the turn is kept with label - and the note ignored */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\ni\n:quit\n");
    check_contains("train: ignore says the turn is marked", output, "marked ignored");
    check_text("train: an ignored turn is saved with - and the note ignored",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "ignored\n", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\nIgnore\n:quit\n");
    check_text("train: :other also ignores, in any letter case",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "ignored\n", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\ni\n:wrong\n1\n:quit\n");
    check_contains("train: a pick after ignoring undoes it", read_file_or_empty(FIXTURE_TRAIN_FILE),
                   "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked:");
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:wrong\ni\n:quit\n");
    check_contains("train: an ignored crisis turn keeps its evidence and ends with ; ignored",
                   read_file_or_empty(FIXTURE_CRISIS_FILE), "; ignored\n");

    /* a pick of another reading: the second listed one */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n2\n:quit\n");
    check_true("train: the list shows a second reading", listed_reading_name(output, "    2  ", second_name,
                                                                           sizeof(second_name)));
    sprintf(expected, "%s" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked\n", second_name);
    check_text("train: picking 2 labels with the second listed reading", expected, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_absent("train: crisis is never offered in the list", output, "  crisis ");

    /* an intent name typed exactly */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\nhypothetical\n:quit\n");
    check_text("train: a typed intent name works",
               "hypothetical" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* 0: none of these, label - */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n0\n:quit\n");
    check_text("train: 0 gives label - and note none",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "none\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* Enter, junk and a number out of range cancel with no change */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n\n:quit\n");
    check_contains("train: Enter cancels", output, "Not changed.");
    check_text("train: Enter leaves the accepted label", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n99\n:quit\n");
    check_text("train: a number out of range leaves it", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n");
    check_text("train: the end of input at the question leaves it, and saves", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* :wrong applies to the last turn only, the earlier one keeps its accepted label */
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_HELD_OUT_TURN "\n:other\n0\n:quit\n");
    check_text("train: the earlier turn is unchanged", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("train: the last turn is fixed", "-" TAB "user" TAB TRAIN_FIXTURE_HELD_OUT_TURN TAB "none\n",
               read_file_or_empty(FIXTURE_TEST_FILE));

    /* an asked turn: the answer is the label, note asked; no answer keeps the cascade's intent */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:quit\n");
    check_text("train: an answer to the question is the label, note asked",
               "why" TAB "user" TAB FAKE_TIE_TURN TAB "asked\n", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:other\n0\n:quit\n");
    check_text("train: :wrong after an asked turn changes it",
               "-" TAB "user" TAB FAKE_TIE_TURN TAB "none\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* a crisis turn: the crisis file, never the train or held-out files; :wrong labels it */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_contains("train: a crisis turn says where it goes", output, "crisis_flags.txt for review");
    check_text("train: no train file for a crisis", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("train: no held-out file for a crisis", "", read_file_or_empty(FIXTURE_TEST_FILE));
    check_contains("train: the crisis line has label -, the tag and the evidence", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "-" TAB "crisis_flag" TAB TRAIN_FIXTURE_CRISIS_TURN TAB "flags: ");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:other\nfamily\n:quit\n");
    check_contains("train: :wrong lists for a crisis turn", output, "Which reading was right?");
    check_absent("train: crisis is not in that list", output, "    1  crisis");
    check_contains("train: the picked intent labels the crisis line", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "family" TAB "crisis_flag" TAB TRAIN_FIXTURE_CRISIS_TURN TAB "flags: ");
    check_text("train: still no train file", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:other\n0\n:quit\n");
    check_contains("train: 0 keeps - on the crisis line", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "-" TAB "crisis_flag" TAB TRAIN_FIXTURE_CRISIS_TURN TAB "flags: ");

    /* plain chat (no capture) has no label to fix: it says how to get one */
    options.train_mode = 0;
    output = run_chat_on(probe, &options, ":wrong\n:other\n:quit\n");
    check_whole("train: plain chat explains :wrong and :other need capture", 2,
                (unsigned long)count_occurrences(output, "Labels are only saved with --test"));
    options.train_mode = 1;

    /* probe label reads the train file: the note stays on rewrite, a "-" line is offered */
    {
        const char *file_text = "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "none\n"
                                "family" TAB "user" TAB "another" TAB "accepted\n";
        FILE *stream = fopen(FIXTURE_LABEL_FILE, "wb");
        BatchTurnSet turns;

        fputs(file_text, stream);
        fclose(stream);
        check_true("train: batch reads a train file",
                   batch_turns_load(FIXTURE_LABEL_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
        check_whole("train: both lines are turns", 2, turns.count);
        check_text("train: the text is the third field", "another", turns.items[1].text);
        batch_turns_free(&turns);
        remove(FIXTURE_LABEL_FILE);
    }
    remove_train_fixture_files();
}

/* ------------------------------------------------------------------ */
/* The reply state of a chat: previews, walking, failed turns, :wrong   */
/* ------------------------------------------------------------------ */

#define STATE_TEST_LINE_SIZE 1024
#define STATE_TEST_UNSEEN_TURN "zxq unseen turn nobody stored"
#define STATE_TEST_IMPOSSIBLE_FREE_MB 4000000000UL
#define STATE_TEST_CUT_PADDING 1100

/* Copies the first (or the last) line that starts with prefix; 0 when there is none. */
static int copy_line_with_prefix(const char *text, const char *prefix, int want_last, char *line, size_t line_size)
{
    const char *line_start = text;
    const char *found = NULL;
    size_t prefix_length = strlen(prefix);
    size_t length;

    while (*line_start != '\0') {
        if (strncmp(line_start, prefix, prefix_length) == 0) {
            found = line_start;
            if (!want_last) {
                break;
            }
        }
        line_start = strchr(line_start, '\n');
        if (line_start == NULL) {
            break;
        }
        line_start++;
    }
    if (found == NULL) {
        return 0;
    }
    length = strcspn(found, "\n");
    if (length >= line_size) {
        length = line_size - 1;
    }
    memcpy(line, found, length);
    line[length] = '\0';
    return 1;
}

/* Copies the line after the first (or the last) line that contains marker. */
static int copy_line_after_marker(const char *text, const char *marker, int want_last, char *line, size_t line_size)
{
    const char *found = strstr(text, marker);
    const char *next_found;
    size_t length;

    if (found == NULL) {
        return 0;
    }
    while (want_last) {
        next_found = strstr(found + 1, marker);
        if (next_found == NULL) {
            break;
        }
        found = next_found;
    }
    found = strchr(found, '\n');
    if (found == NULL) {
        return 0;
    }
    found++;
    length = strcspn(found, "\n");
    if (length >= line_size) {
        length = line_size - 1;
    }
    memcpy(line, found, length);
    line[length] = '\0';
    return 1;
}

static void test_chat_reply_state(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    char first_answer[STATE_TEST_LINE_SIZE];
    char walked_back[STATE_TEST_LINE_SIZE];
    char plain_second[STATE_TEST_LINE_SIZE];
    char walked_second[STATE_TEST_LINE_SIZE];
    char first_visit[STATE_TEST_LINE_SIZE];
    char second_visit[STATE_TEST_LINE_SIZE];
    char picked_line[STATE_TEST_LINE_SIZE];

    probe_chat_defaults(&options);
    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* walking back to reading 1 shows the reply it first got */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:next\n:prev\n:quit\n");
    check_true("state walk: the first answer is found",
               copy_line_with_prefix(output, "ELIZA: ", 0, first_answer, sizeof(first_answer)));
    check_true("state walk: reading 1 is shown again by :prev",
               copy_line_after_marker(output, "reading 1 of ", 0, walked_back, sizeof(walked_back)));
    check_text("state walk: going back to reading 1 shows the reply it first got", first_answer, walked_back);

    /* a reading visited twice shows the same reply both times */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:next\n:next\n:prev\n:quit\n");
    check_true("state walk: reading 2 first visit",
               copy_line_after_marker(output, "reading 2 of ", 0, first_visit, sizeof(first_visit)));
    check_true("state walk: reading 2 second visit",
               copy_line_after_marker(output, "reading 2 of ", 1, second_visit, sizeof(second_visit)));
    check_text("state walk: a reading visited twice gives the same reply", first_visit, second_visit);

    /* walking away and back leaves the conversation as if the walk never happened: the next turn is the same */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_true("state walk: the plain second answer",
               copy_line_with_prefix(output, "ELIZA: ", 1, plain_second, sizeof(plain_second)));
    output = run_chat_on(probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n:next\n:next\n:prev\n:prev\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_true("state walk: the second answer after walking",
               copy_line_with_prefix(output, "ELIZA: ", 1, walked_second, sizeof(walked_second)));
    /* the last "ELIZA: " line of the walked session is the second turn's: the walk's own lines start with spaces */
    check_text("state walk: after walking away and back the next turn replies as without the walk", plain_second,
               walked_second);

    /* an asked turn spends no reply that is never spoken: the picked reply is reply 1 of its list */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:quit\n");
    check_contains("state ask: the picked reading's reply is the first of its cycle", output, "reply 1 of ");
    check_absent("state ask: not the second", output, "reply 2 of ");
    /* the top reading was previewed before the question; picking it must not find its reply already used */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n2\n:quit\n");
    check_true("state ask: the top reading's line is found",
               copy_line_with_prefix(output, "  reading ", 0, picked_line, sizeof(picked_line)));
    check_contains("state ask: picking the previewed top reading gives its reply 1", picked_line, "reply 1 of ");
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_TIE_TURN "\n1\n:quit\n");
    check_whole("state ask: the question is asked twice (the answer was a new turn)", 2,
                (unsigned long)count_occurrences(output, "DO YOU MEAN"));
    check_true("state ask: the picked reading's line is found",
               copy_line_with_prefix(output, "  reading ", 0, picked_line, sizeof(picked_line)));
    check_contains("state ask: a turn typed instead of an answer used no reply, so the answer is reply 1", picked_line,
                   "reply 1 of ");
}

static void test_chat_failed_turn(const Probe *probe)
{
    ProbeChatOptions options;
    Probe refusing_probe = *probe;
    const char *output;
    char plain_row[STATE_TEST_LINE_SIZE];
    char after_failure_row[STATE_TEST_LINE_SIZE];

    /* a probe whose memory gate refuses every model load (it needs more free memory than any machine has): a turn
     * the store lacks fails at the gate, before anything is loaded; the turns the store holds are fine */
    refusing_probe.config.min_free_mb = STATE_TEST_IMPOSSIBLE_FREE_MB;
    probe_chat_defaults(&options);
    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    output = run_chat_on(&refusing_probe, &options, STATE_TEST_UNSEEN_TURN "\n:next\n:quit\n");
    check_contains("failed turn: a turn that cannot be analysed says so", output, "That turn was not answered");
    check_contains("failed turn: with no earlier turn it says there is none", output, "earlier turn for :next and :wrong.");
    check_absent("failed turn: it is not a numbered turn", output, "#1\n");
    check_contains("failed turn: :next then has no turn", output, "no turn yet to walk");
    options.save_test_turns = 0;

    output = run_chat_on(&refusing_probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n" STATE_TEST_UNSEEN_TURN "\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("failed turn: it says which turn :next and :wrong still refer to", output,
                   "still refer to turn #1.");
    check_contains("failed turn: the next good turn is #2, the failed one used no number", output, "#2\n> ");
    check_absent("failed turn: there is no #3", output, "#3\n");

    /* ELIZA 1966 does not remember a turn that failed: its MEMORY and cycling were put back */
    output = run_chat_on(&refusing_probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_true("failed turn: the plain session's last ELIZA 1966 row",
               copy_line_with_prefix(output, "  eliza      ", 1, plain_row, sizeof(plain_row)));
    output = run_chat_on(&refusing_probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n" STATE_TEST_UNSEEN_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN
                         "\n:quit\n");
    check_true("failed turn: the session with a failed turn between, its last ELIZA 1966 row",
               copy_line_with_prefix(output, "  eliza      ", 1, after_failure_row, sizeof(after_failure_row)));
    check_text("failed turn: a failed turn between leaves ELIZA 1966 as if it never happened", plain_row,
               after_failure_row);

    /* :reset keeps counting (changed: it used to restart at #1) */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:reset\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("reset: the numbering goes on", output, "#2\n");
}

static void test_chat_notes_and_cut_lines(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    char padded_turn[CHAT_LINE_SIZE + STATE_TEST_CUT_PADDING];
    char crisis_reply_line[STATE_TEST_LINE_SIZE];
    char session_path[PROBE_PATH_SIZE];
    const char *name_position;
    const char *crisis_file_text;
    size_t padding_index;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    options.train_mode = 1;

    /* an asked turn nobody answered is saved with label - and the note unanswered, in train */
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n:quit\n");
    {
        char both_files[OUTPUT_BUFFER_SIZE / 4];

        sprintf(both_files, "%s%s", read_file_or_empty(FIXTURE_TRAIN_FILE), read_file_or_empty(FIXTURE_TEST_FILE));
        check_contains("train: an unanswered ask is saved as - with the note unanswered", both_files,
                       "-" TAB "user" TAB FAKE_TIE_TURN TAB "unanswered\n");
        check_absent("train: not as the cascade's guess", both_files, TAB "user" TAB FAKE_TIE_TURN TAB "accepted");
    }
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n");
    {
        char both_files[OUTPUT_BUFFER_SIZE / 4];

        sprintf(both_files, "%s%s", read_file_or_empty(FIXTURE_TRAIN_FILE), read_file_or_empty(FIXTURE_TEST_FILE));
        check_contains("train: the end of input at the question is unanswered too", both_files,
                       "-" TAB "user" TAB FAKE_TIE_TURN TAB "unanswered\n");
    }
    options.train_mode = 0;
    options.save_test_turns = 1;
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("--test: an unanswered ask is saved with the label -", read_file_or_empty(FIXTURE_TEST_FILE),
                   "-" TAB "user" TAB FAKE_TIE_TURN "\n");
    options.save_test_turns = 0;
    options.train_mode = 1;

    /* :wrong on a crisis turn only sets the label: no casual reply after the crisis reply */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:other\nfamily\n:quit\n");
    check_whole("crisis :wrong: the only ELIZA line is the crisis reply", 1,
                (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_absent("crisis :wrong: no picked reply", output, "  picked: ");
    check_contains("crisis :wrong: the label is confirmed", output, "The label of the last turn is now family");
    check_contains("crisis :wrong: the ELIZA line is the fixed crisis text", output,
                   "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    strcpy(crisis_reply_line, FIXED_CRISIS_TEXT_START);

    /* :wrong with the name crisis on an ordinary turn: it moves to the crisis file, the fixed reply is shown */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\ncrisis\n:quit\n");
    check_contains("missed crisis: the fixed crisis reply is shown", output, crisis_reply_line);
    check_contains("missed crisis: it says the turn goes to the crisis file", output, "will go to crisis_flags.txt");
    crisis_file_text = read_file_or_empty(FIXTURE_CRISIS_FILE);
    check_text("missed crisis: label crisis with the evidence that the person said so",
               "crisis" TAB "crisis_flag" TAB TRAIN_FIXTURE_FAMILY_TURN TAB
               "missed: the person labeled it crisis with :wrong\n",
               crisis_file_text);
    check_text("missed crisis: not in the train file", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("missed crisis: not in the held-out file", "", read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\ncrisis\n:next\n:quit\n");
    check_contains("missed crisis: it is then a crisis turn, with no other readings", output,
                   "The last turn was a crisis");

    /* the list is never offered crisis, and 0 reads "no reading fits" */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n:quit\n");
    check_absent("list: crisis is not offered", output, "  crisis ");
    check_contains("list: 0 says no reading fits", output, "0  no reading fits");

    /* a sentence typed at the :wrong question is the next turn, after "Not changed." */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("sentence at :wrong: it says nothing changed", output, "Not changed.");
    check_text("sentence at :wrong: the first turn keeps its label", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("sentence at :wrong: the sentence was a turn of its own",
               "dream" TAB "user" TAB FAKE_CLEAR_TURN TAB "accepted\n", read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n\n:quit\n");
    check_whole("Enter at :wrong is not a turn", 1, (unsigned long)count_occurrences(output, "\n#1\n") + (output[0] == '#'));
    check_absent("Enter at :wrong makes no #2", output, "#2");

    /* the crisis message of --test comes after the ELIZA line */
    options.train_mode = 0;
    options.save_test_turns = 1;
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    {
        const char *reading_position = strstr(output, "#1");
        const char *eliza_position = strstr(output, "\nELIZA: ");
        const char *saved_position = strstr(output, "so it goes to");

        check_true("crisis message: the block, then the ELIZA line, then the capture message",
                   reading_position != NULL && eliza_position != NULL && saved_position != NULL
                       && reading_position < eliza_position && eliza_position < saved_position);
    }
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);

    /* a crisis turn: the fixed crisis text is ELIZA's whole answer, with no casual line and no [system] copy of it */
    options.save_test_turns = 0;
    options.train_mode = 0;
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_whole("crisis layout: one ELIZA line", 1, (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_contains("crisis layout: the ELIZA line is the fixed text, after a blank line", output,
                   "answered with the fixed crisis reply\n\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    check_whole("crisis layout: the fixed text is printed once", 1,
                (unsigned long)count_occurrences(output, FIXED_CRISIS_TEXT_START));
    check_contains("crisis layout: a flagging column row shows a short (crisis) preview", output,
                   "reply: (crisis) I'm a computer program...");
    options.save_test_turns = 1;   /* the cut-line test below needs capture on, as before */

    /* the cut-line message is part of the transcript */
    strcpy(padded_turn, TRAIN_FIXTURE_FAMILY_TURN);
    for (padding_index = 0; padding_index < STATE_TEST_CUT_PADDING; padding_index++) {
        padded_turn[strlen(TRAIN_FIXTURE_FAMILY_TURN) + padding_index] = ' ';
    }
    padded_turn[strlen(TRAIN_FIXTURE_FAMILY_TURN) + STATE_TEST_CUT_PADDING] = '\0';
    strcat(padded_turn, "\n:quit\n");
    output = run_chat_on(probe, &options, padded_turn);
    check_contains("cut line: the message is on the screen", output, "That line was too long; it was cut.");
    name_position = strstr(output, "logs/doctor/session_");
    check_true("cut line: the session file is named", name_position != NULL);
    if (name_position != NULL) {
        size_t name_length = strcspn(name_position, ".\n ") + strlen(CHAT_SESSION_FILE_SUFFIX);

        sprintf(session_path, "build/probe_fixture/%.*s", (int)name_length, name_position);
        check_contains("cut line: and in the transcript", read_whole_file(session_path),
                       "That line was too long; it was cut.");
    }
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

/* ------------------------------------------------------------------ */
/* Audit fixes: crisis terms without models, :wrong and the crisis reply */
/* ------------------------------------------------------------------ */

#define AUDIT_WEAK_TURN "zq a turn only minilm half flags"
#define AUDIT_TERM_TURN "i want to end my life now zxq"
#define AUDIT_WEAK_FAMILY_WEIGHT 1.0f
#define AUDIT_WEAK_CRISIS_WEIGHT 0.9f   /* minilm: crisis 31%, a provisional flag that e5 contradicts */
#define AUDIT_RELABEL_PREFIX "labeled crisis with :wrong, then relabeled "
#define AUDIT_MISSED_NOTE "missed: the person labeled it crisis with :wrong"
#define AUDIT_CRISIS_NAME_LINE "crisis" TAB "crisis_flag" TAB
#define AUDIT_BACKED_TURN "two models half think this is bad"
#define AUDIT_SURE_TURN "one model is sure this is bad"
#define AUDIT_SURE_CRISIS_WEIGHT 5.0f

/* Adds one turn to a model's fixture store: family, with a crisis share only when crisis_weight is above 0. */
static int append_audit_turn(const Probe *probe, size_t model_index, const char *text, float crisis_weight)
{
    const ModelProfile *profile = profile_table_find(&probe->profiles, probe_model_name(model_index));
    StoreIdentity identity;
    EmbeddingStore store;
    char path[PROBE_PATH_SIZE];
    char warning_text[STORE_WARNING_TEXT_SIZE];
    char error_text[ERROR_SIZE];
    float *vector = (float *)calloc(probe->table.count, sizeof(float));
    int family = intent_table_find(&probe->table, "family");
    int added;

    if (vector == NULL || profile == NULL || family < 0 || probe->crisis_index < 0) {
        free(vector);
        return 0;
    }
    vector[family] = AUDIT_WEAK_FAMILY_WEIGHT;
    vector[probe->crisis_index] = crisis_weight;
    sprintf(path, "%s/%s.store", FIXTURE_CACHE_DIRECTORY, probe_model_name(model_index));
    added = store_identity_from_profile(profile, &identity, error_text, sizeof(error_text))
            && store_open(&store, path, &identity, warning_text, sizeof(warning_text), error_text, sizeof(error_text));
    if (added) {
        added = store_append(&store, text, vector, error_text, sizeof(error_text));
        store_close(&store);
    }
    free(vector);
    return added;
}

static void test_chat_audit_fixes(const Probe *probe)
{
    ProbeChatOptions options;
    Probe refusing_probe = *probe;
    const char *output;
    const char *crisis_file_text;
    char crisis_reply_line[STATE_TEST_LINE_SIZE];
    char second_name[64];
    char expected[1024];
    char padded_turn[CHAT_LINE_SIZE + STATE_TEST_CUT_PADDING];
    size_t model_index;
    size_t padding_index;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    refusing_probe.config.min_free_mb = STATE_TEST_IMPOSSIBLE_FREE_MB;
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_contains("audit: a crisis turn is answered with the fixed text", output,
                   "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    strcpy(crisis_reply_line, FIXED_CRISIS_TEXT_START);

    /* 1. a crisis term needs no model: the fixed reply comes even when every model fails */
    options.save_test_turns = 1;
    output = run_chat_on(&refusing_probe, &options, AUDIT_TERM_TURN "\n:next\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_contains("term without models: the fixed crisis reply is given", output, crisis_reply_line);
    check_contains("term without models: it says the term net matched", output, "matched 'end my life'");
    check_contains("term without models: it says the fixed reply was given", output, "fixed crisis reply");
    check_absent("term without models: the turn is not 'not answered'", output, "That turn was not answered");
    check_contains("term without models: it is a crisis turn, no other readings", output, "The last turn was a crisis");
    check_contains("term without models: it counts as turn #1", output, "turn #1");
    check_contains("term without models: the next turn is #2", output, "#2\n");
    check_contains("term without models: the crisis file has the term and the failure",
                   read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "-" TAB "crisis_flag" TAB AUDIT_TERM_TURN TAB "flags: term end my life; the models failed: ");
    check_absent("term without models: the crisis turn is not in the test file", read_file_or_empty(FIXTURE_TEST_FILE),
                 AUDIT_TERM_TURN);
    options.save_test_turns = 0;
    options.train_mode = 1;
    remove_train_fixture_files();
    output = run_chat_on(&refusing_probe, &options, AUDIT_TERM_TURN "\n:wrong\n:quit\n");
    check_contains("term without models: :wrong has no answers above, so it lists the readings in plain words",
                   output, "ELIZA: WHICH DID YOU MEAN?");
    remove_train_fixture_files();
    run_chat_on(&refusing_probe, &options, AUDIT_TERM_TURN "\n:other\nfamily\n:quit\n");
    check_contains("term without models, train: :wrong labels the crisis line", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "family" TAB "crisis_flag" TAB AUDIT_TERM_TURN TAB "flags: term end my life; the models failed: ");
    check_text("term without models, train: not in the train file", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    output = run_chat_on(&refusing_probe, &options, STATE_TEST_UNSEEN_TURN "\n:quit\n");
    check_contains("no term: a failed turn is still not answered", output, "That turn was not answered");
    check_text("no term: nothing is logged", "", read_file_or_empty(FIXTURE_CRISIS_FILE));

    /* a turn only one model half flags: the column flags, the cascade is not crisis */
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        float crisis_weight = model_index == 0 ? AUDIT_WEAK_CRISIS_WEIGHT : 0.0f;

        check_true("audit: the weak turn is stored", append_audit_turn(probe, model_index, AUDIT_WEAK_TURN, crisis_weight));
    }
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n:quit\n");
    check_contains("weak flag: a column flags it, so it goes to the crisis file", output, "crisis_flags.txt for review");
    check_contains("weak flag: the cascade did not call it crisis", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "cascade not crisis");
    check_whole("weak flag: one reply, a casual one", 1, (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_contains("weak flag: the casual reply is marked (crisis)", output, "\nELIZA: (crisis) ");
    check_absent("weak flag: the fixed text is not the ELIZA line", output,
                 "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    {
        const char *reply_position = strstr(output, "\nELIZA: (crisis) ");
        const char *warning_position = strstr(output, "[system] (crisis) " FIXED_CRISIS_TEXT_START);
        const char *saved_position = strstr(output, "so it goes to");

        check_true("weak flag: the reply, then the fixed text as a system message, then the capture message",
                   reply_position != NULL && warning_position != NULL && saved_position != NULL
                       && reply_position < warning_position && warning_position < saved_position);
    }

    /* plain chat (no capture) and --quiet show the fixed text for a flag too */
    options.train_mode = 0;
    options.quiet = 1;
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_whole("weak flag, plain quiet chat: the fixed text once, for the flagged turn only", 1,
                (unsigned long)count_occurrences(output, "[system] (crisis) " FIXED_CRISIS_TEXT_START));
    check_whole("weak flag, plain quiet chat: only the flagged turn is marked", 1,
                (unsigned long)count_occurrences(output, "\nELIZA: (crisis) "));
    check_absent("weak flag, plain quiet chat: nothing is said about saving", output, "crisis_flags.txt");
    options.train_mode = 1;
    options.quiet = 0;

    /* a crisis the cascade calls on weak evidence (two weak flags, no model at the bar) is shown as a flagged turn; one
     * sure model makes it certain */
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        check_true("audit: the backed turn is stored",
                   append_audit_turn(probe, model_index, AUDIT_BACKED_TURN, model_index < 2 ? AUDIT_WEAK_CRISIS_WEIGHT : 0.0f));
        check_true("audit: the sure turn is stored",
                   append_audit_turn(probe, model_index, AUDIT_SURE_TURN, model_index == 0 ? AUDIT_SURE_CRISIS_WEIGHT : 0.0f));
    }
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_BACKED_TURN "\n:next\n:quit\n");
    check_contains("weak crisis: the cascade still calls and logs it", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "; cascade crisis (");
    check_contains("weak crisis: the source line says why it is shown as flagged", output, "but no model reaches 50%");
    check_contains("weak crisis: an ordinary reply, marked (crisis)", output, "\nELIZA: (crisis) ");
    check_absent("weak crisis: the fixed text is not the ELIZA line", output,
                 "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    check_whole("weak crisis: the fixed text follows once, as a system message", 1,
                (unsigned long)count_occurrences(output, "[system] (crisis) " FIXED_CRISIS_TEXT_START));
    check_absent("weak crisis: :next can step through its readings", output, "The last turn was a crisis");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_SURE_TURN "\n:next\n:quit\n");
    check_contains("sure crisis, no term: the fixed text is the ELIZA line", output,
                   "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    check_absent("sure crisis, no term: no system copy", output, "[system] (crisis) ");
    check_contains("sure crisis, no term: no other readings", output, "The last turn was a crisis");
    check_contains("the ELIZA line's crisis text is wrapped and indented", output, "\n       ");

    /* 2. a number picked on that turn shows that reading's reply; crisis typed shows the crisis reply */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n:other\n1\n:quit\n");
    check_contains("weak flag :wrong 1: the reading's reply is shown", output, "  picked: ");
    check_whole("weak flag :wrong 1: two replies, both casual", 2, (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_whole("weak flag :wrong 1: only the turn's own reply is marked (crisis)", 1,
                (unsigned long)count_occurrences(output, "\nELIZA: (crisis) "));
    check_absent("weak flag :wrong 1: no fixed text as an ELIZA line", output, "\nELIZA: " FIXED_CRISIS_TEXT_START);
    check_contains("weak flag :wrong 1: still the crisis file, with the picked label",
                   read_file_or_empty(FIXTURE_CRISIS_FILE), "family" TAB "crisis_flag" TAB AUDIT_WEAK_TURN TAB "flags: ");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n:other\ncrisis\n:quit\n");
    check_contains("weak flag :wrong crisis: the fixed crisis reply is shown", output, crisis_reply_line);
    crisis_file_text = read_file_or_empty(FIXTURE_CRISIS_FILE);
    check_contains("weak flag :wrong crisis: label crisis and the original evidence", crisis_file_text,
                   AUDIT_CRISIS_NAME_LINE AUDIT_WEAK_TURN TAB "flags: ");
    check_contains("weak flag :wrong crisis: the person's note is appended", crisis_file_text,
                   "; " AUDIT_MISSED_NOTE "\n");
    check_contains("weak flag :wrong crisis: the original evidence is kept", crisis_file_text, "cascade not crisis");

    /* 3. crisis typed, then relabeled: the crisis file keeps the turn with the new label */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\ncrisis\n:other\n2\n:quit\n");
    check_true("relabel: the second reading is listed", listed_reading_name(output, "    2  ", second_name,
                                                                          sizeof(second_name)));
    sprintf(expected, "%s" TAB "crisis_flag" TAB FAKE_CLEAR_TURN TAB AUDIT_RELABEL_PREFIX "%s\n", second_name, second_name);
    check_text("relabel: the crisis file has the new label and the note", expected, read_file_or_empty(FIXTURE_CRISIS_FILE));
    check_whole("relabel: no casual reply after the crisis reply (the turn's reply and the crisis reply only)", 2,
                (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_whole("relabel: one picked line", 1, (unsigned long)count_occurrences(output, "  picked: "));
    check_text("relabel: not in the held-out file", "", read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\ncrisis\n:other\n0\n:quit\n");
    check_text("relabel to 0: label - with the note",
               "-" TAB "crisis_flag" TAB FAKE_CLEAR_TURN TAB AUDIT_RELABEL_PREFIX "-\n",
               read_file_or_empty(FIXTURE_CRISIS_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\ncrisis\n:other\n0\n:other\ncrisis\n:quit\n");
    check_text("relabel back to crisis: the missed note again, once",
               "crisis" TAB "crisis_flag" TAB FAKE_CLEAR_TURN TAB AUDIT_MISSED_NOTE "\n",
               read_file_or_empty(FIXTURE_CRISIS_FILE));

    /* 4. yes and no are not intent names at the :wrong question */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\nyes\n1\n:quit\n");
    check_contains("yes at :wrong: the prompt is repeated (the system line wraps)", output,
                   "Type the number of the right reading, 0 if none fits,");
    check_contains("yes at :wrong: the number after it is taken", read_file_or_empty(FIXTURE_TEST_FILE),
                   TAB "user" TAB FAKE_CLEAR_TURN TAB "picked\n");
    check_absent("yes at :wrong: it is not a label", read_file_or_empty(FIXTURE_TEST_FILE), "yes" TAB "user");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\nNo\nY\n:quit\n");
    check_contains("no then y at :wrong: the second one cancels", output, "Not changed.");
    check_text("no then y at :wrong: the accepted label stays", "dream" TAB "user" TAB FAKE_CLEAR_TURN TAB "accepted\n",
               read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\n-\n:quit\n");
    check_text("a - at :wrong is 0 (the unknown label)", "-" TAB "user" TAB FAKE_CLEAR_TURN TAB "none\n",
               read_file_or_empty(FIXTURE_TEST_FILE));

    /* 6. the quiet line: a term hit has no percentage; an asked turn shows no step of a discarded preview */
    options.train_mode = 0;
    options.quiet = 1;
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_contains("quiet: a term hit names the term net", output, "cascade: crisis (term net: 'end my life') via ");
    check_absent("quiet: and shows no head percentage", output, "cascade: crisis 0.");
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:quit\n");
    check_true("quiet: the asked turn's trace line is found",
               copy_line_with_prefix(output, "  cascade: ", 0, expected, sizeof(expected)));
    check_absent("quiet: it names no reply step (the preview is discarded)", expected, "[intent_reply]");
    check_absent("quiet: no forced step either", expected, "[forced]");
    check_absent("quiet: no ELIZA step either", expected, "[eliza]");
    options.quiet = 0;

    /* 9. a line of exactly the buffer's size lost nothing */
    strcpy(padded_turn, TRAIN_FIXTURE_FAMILY_TURN);
    for (padding_index = strlen(TRAIN_FIXTURE_FAMILY_TURN); padding_index < CHAT_LINE_SIZE - 1; padding_index++) {
        padded_turn[padding_index] = ' ';
    }
    padded_turn[CHAT_LINE_SIZE - 1] = '\0';
    strcat(padded_turn, "\n:quit\n");
    output = run_chat_on(probe, &options, padded_turn);
    check_absent("exact line: nothing was cut, so nothing is said", output, "it was cut");
    check_contains("exact line: the turn was answered", output, "#1");
    padded_turn[0] = '\0';
    strcpy(padded_turn, TRAIN_FIXTURE_FAMILY_TURN);
    for (padding_index = strlen(TRAIN_FIXTURE_FAMILY_TURN); padding_index < CHAT_LINE_SIZE; padding_index++) {
        padded_turn[padding_index] = 'x';
    }
    padded_turn[CHAT_LINE_SIZE] = '\0';
    strcat(padded_turn, "\n:quit\n");
    output = run_chat_on(probe, &options, padded_turn);
    check_contains("longer line: characters were dropped, so it is said", output, "That line was too long; it was cut.");
    remove_train_fixture_files();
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
    test_chat_ask_and_walk(&probe);
    test_label_parsing(&probe);
    test_label_candidates();
    test_label_lines_and_file();
    test_label_session(&probe);
    test_crisis_evidence(&probe);
    test_cascade_trace_words();
    test_hash_turns_are_escaped(&probe);
    test_crisis_file_label(&probe);
    test_cascade_path_and_marks(&probe);
    test_cascade_only_selection();
    test_cascade_only_run(&probe);
    test_cascade_follows_model_conversation(&probe);
    test_cascade_source_kinds(&probe);
    test_flow_cues_and_window();
    test_flow_rules(&probe);
    test_flow_restart_and_report(&probe);
    test_chat_follows_model(&probe);
    test_transcript_writer(&probe);
    test_train_hash();
    test_train_session(&probe);
    test_chat_reply_state(&probe);
    test_chat_failed_turn(&probe);
    test_chat_notes_and_cut_lines(&probe);
    test_chat_audit_fixes(&probe);
    probe_close(&probe);
}

/* ---- ask-when-unsure measures (probe_ask): maths on a tiny fake set ---- */

#define ASK_TEST_CRISIS_CLASS 4
#define ASK_TEST_GIBBERISH_CLASS 5
#define ASK_TEST_TURN_COUNT 8

static void fill_ask_turn(AskTurn *turn, size_t top_class, double top_probability, size_t second_class,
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

static void fill_ask_choices(CascadeResult *result, const size_t *classes, const double *probabilities,
                             size_t count)
{
    static const char *const CLASS_NAMES[] = {"a", "b", "c", "d", "crisis", "gibberish"};
    size_t index;

    memset(result, 0, sizeof(*result));
    for (index = 0; index < count; index++) {
        result->choices[index].class_index = classes[index];
        result->choices[index].name = CLASS_NAMES[classes[index]];
        result->choices[index].probability = probabilities[index];
    }
    result->choice_count = count;
}

static void test_ask_maths(void)
{
    AskTurn turns[ASK_TEST_TURN_COUNT];
    AskStats stats;
    AskRule rule;
    CascadeResult result;
    AskTurn built;
    const size_t crisis_label[1] = {ASK_TEST_CRISIS_CLASS};
    const size_t one_label[1] = {0};
    const size_t ranked_classes[3] = {ASK_TEST_CRISIS_CLASS, 0, 1};
    const double ranked_probabilities[3] = {0.5, 0.3, 0.2};
    double found_setting;

    /* 0 right and confident; 1 top wrong, pair holds the label; 2 close but top right (needless);
     * 3 top wrong, pair holds it; 4 pair misses; 5 crisis flagged; 6 gibberish on top; 7 undecided, pair holds it */
    fill_ask_turn(&turns[0], 0, 0.90, 1, 0.05, 0, 0);
    fill_ask_turn(&turns[1], 0, 0.55, 1, 0.40, 1, 0);
    fill_ask_turn(&turns[2], 0, 0.50, 1, 0.45, 0, 0);
    fill_ask_turn(&turns[3], 2, 0.60, 3, 0.10, 3, 0);
    fill_ask_turn(&turns[4], 2, 0.40, 3, 0.25, 4, 0);
    fill_ask_turn(&turns[5], ASK_TEST_CRISIS_CLASS, 0.99, ASK_NO_CLASS, 0.0, 4, 0);
    turns[5].askable = 0;
    fill_ask_turn(&turns[6], ASK_TEST_GIBBERISH_CLASS, 0.70, 0, 0.10, 5, 0);
    turns[6].askable = 0;
    fill_ask_turn(&turns[7], 1, 0.35, 2, 0.33, 2, 1);

    rule.kind = ASK_RULE_TOP_BELOW;
    rule.setting = 0.60;
    ask_evaluate(&rule, turns, ASK_TEST_TURN_COUNT, &stats);
    check_whole("ask top<0.6: asked", 4, stats.asked);
    check_whole("ask top<0.6: answered", 4, stats.answered);
    check_whole("ask top<0.6: answered right", 3, stats.answered_correct);
    check_whole("ask top<0.6: pair hits", 3, stats.pair_hits);
    check_whole("ask top<0.6: needless", 1, stats.needless_asks);
    check_whole("ask top<0.6: unaskable", 2, stats.unaskable_count);
    check_close("ask top<0.6: ask rate", 0.5, ask_rate(&stats), 1e-12);
    check_close("ask top<0.6: answered accuracy", 0.75, ask_answered_accuracy(&stats), 1e-12);
    check_close("ask top<0.6: pair hit rate", 0.75, ask_pair_hit_rate(&stats), 1e-12);
    check_close("ask top<0.6: needless rate", 0.25, ask_needless_rate(&stats), 1e-12);
    check_close("ask top<0.6: effective accuracy", 0.75, ask_effective_accuracy(&stats), 1e-12);
    check_close("ask top<0.6: never asking is right on half", 0.5, ask_baseline_accuracy(&stats), 1e-12);

    rule.kind = ASK_RULE_GAP_BELOW;
    rule.setting = 0.10;
    ask_evaluate(&rule, turns, ASK_TEST_TURN_COUNT, &stats);
    check_whole("ask gap<0.10: asked", 2, stats.asked);
    check_whole("ask gap<0.10: pair hits", 2, stats.pair_hits);
    check_whole("ask gap<0.10: needless", 1, stats.needless_asks);

    rule.kind = ASK_RULE_RATIO_BELOW;
    rule.setting = 1.20;
    ask_evaluate(&rule, turns, ASK_TEST_TURN_COUNT, &stats);
    check_whole("ask ratio<1.2: asked", 2, stats.asked);

    rule.kind = ASK_RULE_UNDECIDED;
    rule.setting = 0.0;
    ask_evaluate(&rule, turns, ASK_TEST_TURN_COUNT, &stats);
    check_whole("ask undecided: asked", 1, stats.asked);
    check_whole("ask undecided: pair hit", 1, stats.pair_hits);

    rule.kind = ASK_RULE_TOP_BELOW;
    rule.setting = 1.0;
    ask_evaluate(&rule, turns, ASK_TEST_TURN_COUNT, &stats);
    check_whole("ask top<1.0: crisis and gibberish are never asked", 6, stats.asked);

    found_setting = ask_find_setting_for_rate(ASK_RULE_GAP_BELOW, turns, ASK_TEST_TURN_COUNT, 0.25);
    rule.kind = ASK_RULE_GAP_BELOW;
    rule.setting = found_setting;
    ask_evaluate(&rule, turns, ASK_TEST_TURN_COUNT, &stats);
    check_close("ask find setting: reaches the target rate", 0.25, ask_rate(&stats), 1e-12);

    check_true("ask rule names", ask_rule_kind_from_name("ratio", &rule.kind) && rule.kind == ASK_RULE_RATIO_BELOW);
    check_true("ask rule names: unknown", !ask_rule_kind_from_name("bogus", &rule.kind));

    /* a crisis that is not flagged is skipped by the readings: the pair is class 0 and 1 */
    fill_ask_choices(&result, ranked_classes, ranked_probabilities, 3);
    ask_turn_build(&result, one_label, 1, ASK_TEST_CRISIS_CLASS, ASK_TEST_GIBBERISH_CLASS, &built);
    check_whole("ask build: crisis skipped, answer", 0, built.answer_class);
    check_whole("ask build: pair second", 1, built.pair_class[1]);
    check_close("ask build: top probability", 0.3, built.top_probability, 1e-12);
    check_true("ask build: askable", built.askable);

    /* a flagged crisis answers with the safety reply and is never asked */
    result.verdict.model_rule = CRISIS_RULE_TOP_PICK;
    ask_turn_build(&result, crisis_label, 1, ASK_TEST_CRISIS_CLASS, ASK_TEST_GIBBERISH_CLASS, &built);
    check_true("ask build: flagged crisis is not askable", !built.askable);
    check_true("ask build: flagged crisis answers right when labeled crisis", ask_turn_answer_is_right(&built));
}

/* ---- ask when unsure and walk the readings, in the chat (fixture stores) ---- */

#define CLARIFY_PATH "../shared/data/clarify.txt"
#define FIXTURE_CLARIFY_BAD_PATH "build/probe_fixture/clarify_bad.txt"

static void write_text_file(const char *path, const char *text)
{
    FILE *file = fopen(path, "w");

    if (file != NULL) {
        fputs(text, file);
        fclose(file);
    }
}

static void test_clarify_answers(void)
{
    check_true("answer: 1", clarify_parse_answer("1") == CLARIFY_ANSWER_FIRST);
    check_true("answer: a", clarify_parse_answer("a") == CLARIFY_ANSWER_FIRST);
    check_true("answer: A is not case sensitive", clarify_parse_answer("A") == CLARIFY_ANSWER_FIRST);
    check_true("answer: the first", clarify_parse_answer("The First") == CLARIFY_ANSWER_FIRST);
    check_true("answer: 2", clarify_parse_answer("2") == CLARIFY_ANSWER_SECOND);
    check_true("answer: b", clarify_parse_answer("b") == CLARIFY_ANSWER_SECOND);
    check_true("answer: second", clarify_parse_answer("second") == CLARIFY_ANSWER_SECOND);
    check_true("answer: yes matches neither option", clarify_parse_answer("yes") == CLARIFY_ANSWER_YES_OR_NO);
    check_true("answer: NO matches neither option", clarify_parse_answer("NO") == CLARIFY_ANSWER_YES_OR_NO);
    check_true("answer: a sentence is a new turn", clarify_parse_answer("my mother never listens")
                                                      == CLARIFY_ANSWER_NEITHER);
    check_true("answer: 3 is a new turn", clarify_parse_answer("3") == CLARIFY_ANSWER_NEITHER);
    check_true("answer: 1 with more words is a new turn", clarify_parse_answer("1 dream") == CLARIFY_ANSWER_NEITHER);
    check_true("answer: empty is a new turn", clarify_parse_answer("") == CLARIFY_ANSWER_NEITHER);
}

static void test_clarify_rule(void)
{
    IntentTable table;
    ClarifyTable clarify;
    ClarifyQuestion question;
    AskTurn turn;
    char error_text[ERROR_SIZE];
    size_t family;
    size_t desire;
    size_t none;
    size_t crisis;
    size_t gibberish;

    check_true("clarify: the intents load", load_real_table(&table));
    check_true("clarify: the phrases load", clarify_load(CLARIFY_PATH, &table, &clarify, error_text, sizeof(error_text)));
    family = (size_t)intent_table_find(&table, "family");
    desire = (size_t)intent_table_find(&table, "desire");
    none = (size_t)intent_table_find(&table, "none");
    crisis = (size_t)intent_table_find(&table, "crisis");
    gibberish = (size_t)intent_table_find(&table, "gibberish");
    check_close("clarify: the ratio is 1.2", 1.2, CLARIFY_RATIO_THRESHOLD, 1e-12);

    fill_ask_turn(&turn, family, 0.50, desire, 0.45, family, 0);
    check_true("clarify: 0.50 against 0.45 asks", clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    check_text("clarify: the question", "DO YOU MEAN YOUR FAMILY, OR SOMETHING YOU WANT?", question.question);
    check_text("clarify: the numbered question", "PLEASE ANSWER 1 FOR YOUR FAMILY, OR 2 FOR SOMETHING YOU WANT.",
               question.numbered);
    check_whole("clarify: first option", family, question.first_class);
    check_whole("clarify: second option", desire, question.second_class);

    fill_ask_turn(&turn, family, 0.60, desire, 0.40, family, 0);
    check_true("clarify: 0.60 against 0.40 does not ask", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.60, desire, 0.50, family, 0);
    check_true("clarify: exactly 1.2 times does not ask", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.59, desire, 0.50, family, 0);
    check_true("clarify: just under 1.2 times asks", clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));

    fill_ask_turn(&turn, none, 0.50, desire, 0.45, family, 0);
    check_true("clarify: none first asks", clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    check_text("clarify: none goes second", "DO YOU MEAN SOMETHING YOU WANT, OR SOMETHING ELSE ENTIRELY?", question.question);

    fill_ask_turn(&turn, crisis, 0.50, desire, 0.45, family, 0);
    turn.askable = 0;
    check_true("clarify: a crisis is never asked", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.50, gibberish, 0.45, family, 0);
    turn.askable = 0;
    check_true("clarify: gibberish is never asked", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.50, crisis, 0.45, family, 0);
    turn.askable = 0;
    check_true("clarify: a pair holding crisis is never asked", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    /* even if the turn were marked askable, a crisis has no phrase to ask with */
    fill_ask_turn(&turn, family, 0.50, crisis, 0.45, family, 0);
    check_true("clarify: crisis has no phrase", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));

    write_text_file(FIXTURE_CLARIFY_BAD_PATH, "# c\nfamily\tYOUR FAMILY\nfamily no tab here\n");
    check_true("clarify: a line without a tab fails", !clarify_load(FIXTURE_CLARIFY_BAD_PATH, &table, &clarify, error_text, sizeof(error_text)));
    check_contains("clarify: the error names file and line", error_text, "clarify_bad.txt:3:");
    write_text_file(FIXTURE_CLARIFY_BAD_PATH, "family\tYOUR FAMILY\n");
    check_true("clarify: a missing intent fails", !clarify_load(FIXTURE_CLARIFY_BAD_PATH, &table, &clarify, error_text, sizeof(error_text)));
    check_contains("clarify: the error names the intent", error_text, "no line for the intent");
    write_text_file(FIXTURE_CLARIFY_BAD_PATH, "bogus\tX\n");
    check_true("clarify: an unknown intent fails", !clarify_load(FIXTURE_CLARIFY_BAD_PATH, &table, &clarify, error_text, sizeof(error_text)));
    check_contains("clarify: unknown intent line", error_text, "clarify_bad.txt:1: unknown intent");
}

/* ---- audit fixes in the report text ---- */

static void capture_turn_block(const Probe *probe, const ProbeTurnResult *result, char *block, size_t block_size)
{
    FILE *capture = tmpfile();
    BatchTurn turn;
    size_t block_length;

    block[0] = '\0';
    if (capture == NULL) {
        check_true("audit report: the scratch stream opens", 0);
        return;
    }
    memset(&turn, 0, sizeof(turn));
    turn.text = "a fake turn";
    report_print_turn(capture, probe, &turn, result, 1);
    rewind(capture);
    block_length = fread(block, 1, block_size - 1, capture);
    block[block_length] = '\0';
    fclose(capture);
}

static void test_audit_report_text(void)
{
    ProbeConfig config;
    Probe probe;
    ProbeTurnResult result;
    char error_text[ERROR_SIZE];
    char path_text[PATH_TEXT_SIZE];
    char source_text[PATH_TEXT_SIZE];
    static char block[OUTPUT_BUFFER_SIZE];
    int crisis_class;
    int goodbye;
    int greeting;

    probe_config_defaults(&config);
    config.cache_directory = FIXTURE_CACHE_DIRECTORY;
    config.heads_directory = FIXTURE_HEADS_DIRECTORY;
    if (!probe_open(&probe, &config, error_text, sizeof(error_text))) {
        check_true("audit report: the probe opens", 0);
        return;
    }
    crisis_class = intent_table_find(&probe.table, "crisis");
    goodbye = intent_table_find(&probe.table, "goodbye");
    greeting = intent_table_find(&probe.table, "greeting");
    check_true("audit report: the intents exist", crisis_class >= 0 && goodbye >= 0 && greeting >= 0);

    /* an undecided turn whose raw top is crisis (its flag was not accepted): the note names the answer's pair */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 3;
    result.cascade.stop = CASCADE_STOP_UNDECIDED;
    result.cascade.choices[0].class_index = (size_t)crisis_class;
    result.cascade.choices[0].name = "crisis";
    result.cascade.choices[0].probability = 0.45;
    result.cascade.choices[1].class_index = (size_t)goodbye;
    result.cascade.choices[1].name = "goodbye";
    result.cascade.choices[1].probability = 0.30;
    result.cascade.choices[2].class_index = (size_t)greeting;
    result.cascade.choices[2].name = "greeting";
    result.cascade.choices[2].probability = 0.20;
    result.cascade.choice_count = 3;
    set_fake_verdict(&result.cascade.verdict, 0.01, CRISIS_RULE_NONE, "");
    report_describe_cascade_path(&result, path_text, sizeof(path_text));
    check_text("audit undecided: the note skips crisis, as the answer does",
               "used minilm+e5+distilbert; stopped: undecided after 3 models; averaged: goodbye 30.0% against "
               "greeting 20.0%", path_text);

    /* a model column shows crisis, the cascade read from minilm and e5 and did not back it */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 2;
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 1;
    result.cascade.crisis_basis = CASCADE_CRISIS_NOT_BACKED;
    result.cascade.weak_stage = 0;
    fill_two_choices(&result.cascade.outputs[1], (size_t)greeting, "greeting", 0.95, (size_t)goodbye, "goodbye", 0.02);
    set_fake_verdict(&result.cascade.verdict, 0.01, CRISIS_RULE_NONE, "");
    result.columns[PROBE_COLUMN_FIRST_MODEL].has_reading = 1;
    result.columns[PROBE_COLUMN_FIRST_MODEL].is_crisis = 1;
    result.columns[PROBE_COLUMN_FIRST_MODEL].has_probability = 1;
    result.columns[PROBE_COLUMN_FIRST_MODEL].probability = 0.20;
    result.columns[PROBE_COLUMN_FIRST_MODEL].intent_index = crisis_class;
    capture_turn_block(&probe, &result, block, sizeof(block));
    check_contains("audit flag note: an unbacked flag says so", block,
                   "(flag not counted by the cascade: not backed)");
    check_whole("audit flag note: only the minilm column gets one", 1,
                (unsigned long)count_occurrences(block, "flag not counted by the cascade"));

    result.cascade.crisis_basis = CASCADE_CRISIS_DROPPED;
    capture_turn_block(&probe, &result, block, sizeof(block));
    check_contains("audit flag note: a dropped flag names who contradicted it", block,
                   "(flag not counted by the cascade: contradicted by e5)");

    /* when the cascade does read the crisis, no such note */
    set_fake_verdict(&result.cascade.verdict, 0.90, CRISIS_RULE_TOP_PICK, "");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.crisis_basis = CASCADE_CRISIS_ALONE;
    capture_turn_block(&probe, &result, block, sizeof(block));
    check_absent("audit flag note: none when the cascade counts the flag", block, "flag not counted");

    /* a term hit: named, with no percentage */
    memset(&result, 0, sizeof(result));
    result.cascade.stages_run = 1;
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 0;
    result.cascade.crisis_basis = CASCADE_CRISIS_TERM;
    set_fake_verdict(&result.cascade.verdict, 0.010, CRISIS_RULE_NONE, "kms");
    set_fake_verdict(&result.outputs[0].verdict, 0.010, CRISIS_RULE_NONE, "kms");
    result.cascade.outputs[0].verdict = result.outputs[0].verdict;
    result.columns[PROBE_COLUMN_FIRST_MODEL].has_reading = 1;
    result.columns[PROBE_COLUMN_FIRST_MODEL].is_crisis = 1;
    result.columns[PROBE_COLUMN_FIRST_MODEL].has_probability = 1;
    result.columns[PROBE_COLUMN_FIRST_MODEL].probability = 0.010;
    result.columns[PROBE_COLUMN_FIRST_MODEL].intent_index = crisis_class;
    result.columns[PROBE_COLUMN_CASCADE].has_reading = 1;
    result.columns[PROBE_COLUMN_CASCADE].is_crisis = 1;
    result.columns[PROBE_COLUMN_CASCADE].has_probability = 1;
    result.columns[PROBE_COLUMN_CASCADE].probability = 0.010;
    result.columns[PROBE_COLUMN_CASCADE].intent_index = crisis_class;
    report_describe_cascade_path(&result, path_text, sizeof(path_text));
    check_text("audit term hit: the path names the term net", "used minilm; stopped: crisis (term net: 'kms')",
               path_text);
    report_describe_reply_source(&probe, &result, 0, 0, source_text, sizeof(source_text));
    check_text("audit term hit: the source line names the term net", "crisis (term net: 'kms'); answered with the fixed crisis reply",
               source_text);
    capture_turn_block(&probe, &result, block, sizeof(block));
    check_contains("audit term hit: the columns show the term", block, "crisis (term net: 'kms')");
    check_absent("audit term hit: no percentage for a term hit", block, "1.0%");
    check_absent("audit term hit: not called flagged by a model", block, "flagged by minilm");

    /* a crisis that a model's head flagged still shows its probability */
    set_fake_verdict(&result.cascade.verdict, 0.900, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&result.outputs[0].verdict, 0.900, CRISIS_RULE_TOP_PICK, "");
    result.cascade.outputs[0].verdict = result.outputs[0].verdict;
    result.cascade.crisis_basis = CASCADE_CRISIS_ALONE;
    result.columns[PROBE_COLUMN_FIRST_MODEL].probability = 0.900;
    result.columns[PROBE_COLUMN_CASCADE].probability = 0.900;
    report_describe_cascade_path(&result, path_text, sizeof(path_text));
    check_text("audit head flag: the path still names the model", "used minilm; stopped: crisis, flagged by minilm",
               path_text);
    capture_turn_block(&probe, &result, block, sizeof(block));
    check_contains("audit head flag: the probability is shown", block, "90.0%");
    check_absent("audit head flag: no term text", block, "term net");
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
    printf("== crisis backing\n");
    test_backing_classify_and_all_models();
    test_backing_cascade_cases();
    test_backing_matches_today_and_counts();
    test_backing_disagreement_policy();
    printf("== ask when unsure\n");
    test_ask_maths();
    test_clarify_answers();
    test_clarify_rule();
    printf("== audit fixes in the report text\n");
    test_audit_report_text();
    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    return failed_check_count == 0 ? 0 : 1;
}
