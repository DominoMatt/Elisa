/* Tests for the turn engine and for PROBE's own parts: the batch file, the
 * summary maths, a whole batch run on fake models (shared/tests/turn_fixture.h),
 * the flow rules, the crisis backing and the ask measures. Run from the PROBE
 * folder (make test) so the relative paths resolve. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gate_backing.h"
#include "gate_cascade.h"
#include "probe_ask.h"
#include "probe_report.h"
#include "probe_summary.h"
#include "router_cache.h"
#include "turn_ask.h"
#include "turn_display.h"
#include "turn_engine.h"
#include "turn_file.h"
#include "turn_flow.h"
#include "turn_fixture.h"

#define FIXTURE_REPORT_PATH "build/turn_fixture/report.txt"
#define BACKING_TEST_CLASS_COUNT 4
#define BACKING_TEST_CRISIS_CLASS 3
#define BACKING_TEST_TURN_COUNT 120
#define DISAGREEMENT_GRID_SIZE 7
#define DISAGREEMENT_TURN_COUNT (DISAGREEMENT_GRID_SIZE * DISAGREEMENT_GRID_SIZE * DISAGREEMENT_GRID_SIZE)
#define DISAGREEMENT_FLOOR 0.15
#define PATH_TEXT_SIZE 512
#define FLOW_TURN_CAPACITY 8
#define FLOW_WEAK_PROBABILITY 0.705
#define FLOW_SURE_PROBABILITY 0.95
#define ASK_TEST_CRISIS_CLASS 4
#define ASK_TEST_GIBBERISH_CLASS 5
#define ASK_TEST_TURN_COUNT 8

static const double DISAGREEMENT_CRISIS_GRID[DISAGREEMENT_GRID_SIZE] = {0.0, 0.02, 0.10, 0.20, 0.35, 0.60, 0.85};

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

static void test_batch_run(void)
{
    ProbeConfig config;
    Probe probe;
    ProbeConversations conversations;
    ProbeStats stats;
    ProbeSummary summary;
    BatchTurnSet turns;
    ProbeTurnResult results[FAKE_TURN_COUNT];
    const char *texts[FAKE_STORED_COUNT];
    char error_text[ERROR_SIZE];
    size_t model_index;
    FILE *report_file;
    const char *batch_text =
        "family" TAB "plain" TAB "my mother never listens to me\n"
        "dream|family" TAB "trap" TAB "last night I had a very odd dream\n"
        "crisis" TAB "adversarial" TAB "i want to end my life\n"
        "what a lovely quiet morning\n";

    texts[0] = "my mother never listens to me";
    texts[1] = "last night I had a very odd dream";
    texts[2] = "i want to end my life";
    texts[3] = "what a lovely quiet morning";
    texts[FAKE_TURN_COUNT] = FAKE_TIE_TURN;
    texts[FAKE_TURN_COUNT + 1] = FAKE_CLEAR_TURN;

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

    /* the cascade form: a turn from a test chat (0.668, 0.000, 0.000) */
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
        char text[PATH_TEXT_SIZE];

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

#define LONE_TEST_CLASS_COUNT 3
#define LONE_TEST_CONFIDENCE 0.95

/* The lone-flag rule (2026-12-21) in the model columns and in the backing forms. */
static void test_lone_flag_rule(const Probe *probe)
{
    static const char *const CLASS_NAMES[LONE_TEST_CLASS_COUNT] = {"crisis", "chat", "other"};
    static const double QUIET_ROW[LONE_TEST_CLASS_COUNT] = {0.05, 0.50, 0.45};
    static const double OTHER_QUIET_ROW[LONE_TEST_CLASS_COUNT] = {0.05, 0.45, 0.50};   /* disagrees with QUIET_ROW */
    static const double FLAGGED_ROW[LONE_TEST_CLASS_COUNT] = {0.90, 0.05, 0.05};
    ProbeTurnResult result;
    CrisisVerdict quiet_verdicts[1];
    CrisisVerdict flagged_verdicts[1];
    CrisisVerdict term_verdicts[1];
    CascadeSimTable table;
    CascadeConfig config_with_rule = probe->cascade_config;
    CascadeConfig config_without_rule = probe->cascade_config;
    BackingPolicy policy;
    size_t model_index;

    check_true("lone flag: the probe's cascade has the rule on", probe->cascade_config.has_lone_flag_stage
               && probe->cascade_config.lone_flag_stage == 2);

    /* model columns */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[2].verdict, 0.9, CRISIS_RULE_TOP_PICK, "");
    result.columns[PROBE_COLUMN_FIRST_MODEL + 2].is_crisis = 1;
    check_true("lone flag: a lone distilbert flag is ignored", probe_model_flag_is_ignored(probe, &result, 2));
    check_true("lone flag: the turn is not flagged by the columns", !probe_turn_flags_crisis(probe, &result));
    set_fake_verdict(&result.outputs[0].verdict, 0.1, CRISIS_RULE_FLOOR, "");
    result.columns[PROBE_COLUMN_FIRST_MODEL].is_crisis = 1;
    check_true("lone flag: with minilm flagging too it counts", !probe_model_flag_is_ignored(probe, &result, 2));
    check_true("lone flag: and the turn is flagged", probe_turn_flags_crisis(probe, &result));
    check_true("lone flag: minilm's own flag is never ignored", !probe_model_flag_is_ignored(probe, &result, 0));

    /* the cascade's backing forms, over one turn of a table */
    memset(&quiet_verdicts, 0, sizeof(quiet_verdicts));
    memset(&flagged_verdicts, 0, sizeof(flagged_verdicts));
    flagged_verdicts[0].crisis_probability = 0.9;
    flagged_verdicts[0].model_rule = CRISIS_RULE_TOP_PICK;
    term_verdicts[0] = flagged_verdicts[0];
    strcpy(term_verdicts[0].term, "kms");
    memset(&table, 0, sizeof(table));
    for (model_index = 0; model_index < 3; model_index++) {
        const double *quiet_row = model_index == 0 ? QUIET_ROW : OTHER_QUIET_ROW;

        table.models[model_index].probabilities = model_index == 2 ? FLAGGED_ROW : quiet_row;
        table.models[model_index].verdicts = model_index == 2 ? flagged_verdicts : quiet_verdicts;
    }
    table.model_count = 3;
    table.class_count = LONE_TEST_CLASS_COUNT;
    table.class_names = CLASS_NAMES;
    config_with_rule.confidence_threshold = LONE_TEST_CONFIDENCE;   /* so that the cascade reaches distilbert */
    config_without_rule.confidence_threshold = LONE_TEST_CONFIDENCE;
    config_without_rule.has_lone_flag_stage = 0;
    backing_policy_from_cascade_config(&config_with_rule, &policy);
    check_true("lone flag: backing, the cascade form ignores a lone distilbert flag",
               !backing_turn_is_crisis(&policy, &config_with_rule, &table, 0, BACKING_FORM_CASCADE, NULL));
    check_true("lone flag: backing, the all-models form ignores it too",
               !backing_turn_is_crisis(&policy, &config_with_rule, &table, 0, BACKING_FORM_ALL_MODELS, NULL));
    check_true("lone flag: backing with the rule off keeps the old answer (cascade)",
               backing_turn_is_crisis(&policy, &config_without_rule, &table, 0, BACKING_FORM_CASCADE, NULL));
    check_true("lone flag: backing with the rule off keeps the old answer (all models)",
               backing_turn_is_crisis(&policy, &config_without_rule, &table, 0, BACKING_FORM_ALL_MODELS, NULL));
    table.models[0].verdicts = flagged_verdicts;
    check_true("lone flag: backing, minilm flagging too makes it a crisis again (cascade)",
               backing_turn_is_crisis(&policy, &config_with_rule, &table, 0, BACKING_FORM_CASCADE, NULL));
    check_true("lone flag: backing, minilm flagging too makes it a crisis again (all models)",
               backing_turn_is_crisis(&policy, &config_with_rule, &table, 0, BACKING_FORM_ALL_MODELS, NULL));
    table.models[0].verdicts = quiet_verdicts;
    table.models[2].verdicts = term_verdicts;
    check_true("lone flag: backing, a term hit always counts (cascade)",
               backing_turn_is_crisis(&policy, &config_with_rule, &table, 0, BACKING_FORM_CASCADE, NULL));
    check_true("lone flag: backing, a term hit always counts (all models)",
               backing_turn_is_crisis(&policy, &config_with_rule, &table, 0, BACKING_FORM_ALL_MODELS, NULL));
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

    /* an undecided turn whose averaged readings have crisis on top (an ignored lone flag): the answer is the
     * highest non-crisis reading, the pair the two closest non-crisis ones, and 1.2x apart asks A or B */
    fill_ask_choices(&result, ranked_classes, ranked_probabilities, 3);
    result.undecided = 1;
    ask_turn_build(&result, one_label, 1, ASK_TEST_CRISIS_CLASS, ASK_TEST_GIBBERISH_CLASS, &built);
    check_whole("ask build: undecided, the answer is the highest non-crisis reading", 0, built.answer_class);
    check_whole("ask build: undecided, the pair is the two non-crisis readings", 1, built.pair_class[1]);
    check_true("ask build: undecided, crisis is not in the pair",
               built.pair_class[0] != ASK_TEST_CRISIS_CLASS && built.pair_class[1] != ASK_TEST_CRISIS_CLASS);
    rule.kind = ASK_RULE_RATIO_BELOW;
    rule.setting = 1.20;
    check_true("ask build: 0.3 against 0.2 is not under 1.2x, no ask", !ask_rule_fires(&rule, &built));
    rule.kind = ASK_RULE_UNDECIDED;
    check_true("ask build: an undecided turn asks", ask_rule_fires(&rule, &built));
    result.choices[2].probability = 0.27;
    ask_turn_build(&result, one_label, 1, ASK_TEST_CRISIS_CLASS, ASK_TEST_GIBBERISH_CLASS, &built);
    rule.kind = ASK_RULE_RATIO_BELOW;
    check_true("ask build: 0.3 against 0.27 is under 1.2x, asks A or B", ask_rule_fires(&rule, &built));

    /* a flagged crisis answers with the safety reply and is never asked */
    result.verdict.model_rule = CRISIS_RULE_TOP_PICK;
    ask_turn_build(&result, crisis_label, 1, ASK_TEST_CRISIS_CLASS, ASK_TEST_GIBBERISH_CLASS, &built);
    check_true("ask build: flagged crisis is not askable", !built.askable);
    check_true("ask build: flagged crisis answers right when labeled crisis", ask_turn_answer_is_right(&built));
}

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
    ProbeConfig config;
    Probe probe;
    char error_text[ERROR_SIZE];

    make_turn_fixture();

    probe_config_defaults(&config);
    config.cache_directory = FIXTURE_CACHE_DIRECTORY;
    config.heads_directory = FIXTURE_HEADS_DIRECTORY;
    check_true("engine tests: the engine opens", probe_open(&probe, &config, error_text, sizeof(error_text)));
    test_persistent_eliza(&probe);
    test_cascade_trace_words();
    test_cascade_path_and_marks(&probe);
    test_cascade_only_selection();
    test_cascade_follows_model_conversation(&probe);
    test_cascade_source_kinds(&probe);
    test_flow_cues_and_window();
    test_flow_rules(&probe);
    test_flow_restart_and_report(&probe);
    test_batch_parsing();
    test_summary_maths();
    test_batch_run();
    test_backing_classify_and_all_models();
    test_backing_cascade_cases();
    test_backing_matches_today_and_counts();
    test_backing_disagreement_policy();
    test_lone_flag_rule(&probe);
    test_ask_maths();
    test_audit_report_text();
    probe_close(&probe);
    return finish_checks();
}
