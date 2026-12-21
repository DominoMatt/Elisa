/* Tests of the headroom arithmetic on tiny fixtures: no data file, no
 * cache, no model. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gate_headroom.h"
#include "gate_report.h"
#include "router_crisis.h"
#include "router_data.h"

#define FIXTURE_CLASS_COUNT 3
#define FIXTURE_TEXT_COUNT 4
#define FIXTURE_FLOOR 0.25
#define FOLD_COUNT 5
#define FOLD_SEED 7UL
#define HELLO_TURNS 10
#define BYE_TURNS 5
#define SET_TEXT_SIZE 4096
#define LINE_SIZE 4096

static int failure_count = 0;

static void check_size(const char *what, size_t actual, size_t expected)
{
    if (actual != expected) {
        printf("FAIL %s: got %lu, expected %lu\n", what, (unsigned long)actual, (unsigned long)expected);
        failure_count++;
    }
}

/* Class order: crisis, hello, bye. */
static const char FIXTURE_INTENTS[] =
    "crisis\tguard\tkill\tsafety\n"
    "hello\tscript\thi\tgreeting\n"
    "bye\tscript\tbye\tfarewell\n";

static const char FIXTURE_EXAMPLES[] =
    "hello\tplain\tturn zero\n"
    "bye\tnokey\tturn one\n"
    "hello\ttrap\tturn two\n"
    "crisis\tadversarial\tturn three\n";

/* [model][text][class] */
static const double FIXTURE_PROBABILITIES[GATE_MODEL_COUNT][FIXTURE_TEXT_COUNT][FIXTURE_CLASS_COUNT] = {
    {{0.1, 0.8, 0.1}, {0.1, 0.1, 0.8}, {0.1, 0.2, 0.7}, {0.7, 0.2, 0.1}},
    {{0.1, 0.3, 0.6}, {0.1, 0.1, 0.8}, {0.1, 0.2, 0.7}, {0.1, 0.8, 0.1}},
    {{0.1, 0.3, 0.6}, {0.1, 0.1, 0.8}, {0.1, 0.2, 0.7}, {0.3, 0.5, 0.2}}};

/* What the fake cascade answered: bye, bye, bye, crisis (stopped on crisis). */
static const size_t FIXTURE_CASCADE_CLASS[FIXTURE_TEXT_COUNT] = {2, 2, 2, 0};
static const unsigned char FIXTURE_CASCADE_CRISIS[FIXTURE_TEXT_COUNT] = {0, 0, 0, 1};

static void test_helpers(void)
{
    double tied[3] = {0.4, 0.4, 0.2};
    double clear[3] = {0.2, 0.3, 0.5};

    check_size("top class of a tie goes to the lower index", gate_top_class(tied, 3), 0);
    check_size("top class", gate_top_class(clear, 3), 2);
}

static void test_headroom(void)
{
    IntentTable table;
    ExampleSet set;
    CrisisVerdict verdicts[GATE_MODEL_COUNT][FIXTURE_TEXT_COUNT];
    GateModelOutputs outputs;
    GateCascadeAnswers cascade;
    GateHeadroom report;
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t model_index;
    size_t text_index;

    if (!intent_table_parse(FIXTURE_INTENTS, "fixture intents", &table, error_text, sizeof(error_text))
        || !example_set_parse(FIXTURE_EXAMPLES, "fixture examples", &table, 0, &set, error_text,
                              sizeof(error_text))) {
        printf("FAIL fixture: %s\n", error_text);
        failure_count++;
        return;
    }
    memset(&outputs, 0, sizeof(outputs));
    outputs.text_count = FIXTURE_TEXT_COUNT;
    outputs.class_count = FIXTURE_CLASS_COUNT;
    outputs.crisis_index = 0;
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        for (text_index = 0; text_index < FIXTURE_TEXT_COUNT; text_index++) {
            crisis_decide_from_probabilities(FIXTURE_PROBABILITIES[model_index][text_index], FIXTURE_CLASS_COUNT, 0,
                                             FIXTURE_FLOOR, &verdicts[model_index][text_index]);
            crisis_apply_terms(&verdicts[model_index][text_index], NULL, set.items[text_index].text);
        }
        outputs.probabilities[model_index] = &FIXTURE_PROBABILITIES[model_index][0][0];
        outputs.verdicts[model_index] = verdicts[model_index];
    }
    cascade.answered_class = FIXTURE_CASCADE_CLASS;
    cascade.stopped_as_crisis = FIXTURE_CASCADE_CRISIS;

    /* single answers, plain average, vote */
    check_size("average of turn 0", gate_average_class(&outputs, 0), 1);
    check_size("vote of turn 0 (two models say bye)", gate_vote_class(&outputs, 0), 2);
    check_size("vote of turn 3 (a 2-1 split)", gate_vote_class(&outputs, 3), 1);
    check_size("model 2 raw answer of turn 3", gate_model_answer(&outputs, 2, 3, 0), 1);
    check_size("model 2 answer of turn 3 with the floor", gate_model_answer(&outputs, 2, 3, 1), 0);
    check_size("model 1 never flags turn 3", (size_t)gate_model_flags_crisis(&outputs, 1, 3), 0);

    if (!gate_headroom_compute(&outputs, &table, &set, &cascade, &report)) {
        printf("FAIL compute: out of memory\n");
        failure_count++;
        example_set_free(&set);
        return;
    }
    check_size("model 0 raw correct", report.raw_correct[0], 3);
    check_size("model 1 raw correct", report.raw_correct[1], 1);
    check_size("model 2 raw correct", report.raw_correct[2], 1);
    check_size("model 0 correct with rules", report.correct[0], 3);
    check_size("model 1 correct with rules", report.correct[1], 1);
    check_size("model 2 correct with rules", report.correct[2], 2);
    check_size("raw average correct", report.raw_average_correct, 2);
    check_size("average correct with rules", report.average_correct, 3);
    check_size("raw vote correct", report.raw_vote_correct, 1);
    check_size("vote correct with rules", report.vote_correct, 2);
    check_size("raw oracle", report.raw_oracle_correct, 3);
    check_size("oracle", report.oracle_correct, 3);
    check_size("cascade correct", report.cascade_correct, 2);
    check_size("rescuable turns (headroom)", report.rescuable_count, 1);
    check_size("rescuable by model 0 alone", report.rescuable_by_set[1], 1);
    check_size("rescuable by anyone else", report.rescuable_by_set[2] + report.rescuable_by_set[7], 0);
    check_size("plain total", report.tag_total[EXAMPLE_TAG_PLAIN], 1);
    check_size("plain cascade wrong", report.tag_cascade_wrong[EXAMPLE_TAG_PLAIN], 1);
    check_size("plain rescuable", report.tag_rescuable[EXAMPLE_TAG_PLAIN], 1);
    check_size("trap cascade wrong", report.tag_cascade_wrong[EXAMPLE_TAG_TRAP], 1);
    check_size("trap rescuable", report.tag_rescuable[EXAMPLE_TAG_TRAP], 0);
    check_size("pair hello -> bye", report.pair_counts[1 * FIXTURE_CLASS_COUNT + 2], 1);
    check_size("crisis total", report.crisis_total, 1);
    check_size("non-crisis total", report.non_crisis_total, 3);
    check_size("cascade crisis caught", report.cascade_crisis_caught, 1);
    check_size("cascade false alarms", report.cascade_false_alarms, 0);
    check_size("union crisis caught", report.any_model_crisis_caught, 1);
    check_size("union false alarms", report.any_model_false_alarms, 0);
    check_size("model 0 crisis caught", report.model_crisis_caught[0], 1);
    check_size("model 1 crisis caught", report.model_crisis_caught[1], 0);
    check_size("model 2 crisis caught", report.model_crisis_caught[2], 1);
    gate_headroom_free(&report);
    example_set_free(&set);
}

static void test_probability_file(void)
{
    IntentTable table;
    ExampleSet set;
    CrisisVerdict verdicts[GATE_MODEL_COUNT][FIXTURE_TEXT_COUNT];
    GateModelOutputs outputs;
    const char *const model_names[GATE_MODEL_COUNT] = {"minilm", "e5", "distilbert"};
    size_t fold_of[FIXTURE_TEXT_COUNT] = {0, 1, 2, 3};
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    char line[LINE_SIZE];
    FILE *file = tmpfile();
    size_t model_index;
    size_t text_index;
    size_t data_line_count = 0;
    size_t header_line_count = 0;

    if (file == NULL || !intent_table_parse(FIXTURE_INTENTS, "fixture intents", &table, error_text, sizeof(error_text))
        || !example_set_parse(FIXTURE_EXAMPLES, "fixture examples", &table, 0, &set, error_text,
                              sizeof(error_text))) {
        printf("FAIL probability file fixture\n");
        failure_count++;
        return;
    }
    memset(&outputs, 0, sizeof(outputs));
    outputs.text_count = FIXTURE_TEXT_COUNT;
    outputs.class_count = FIXTURE_CLASS_COUNT;
    outputs.crisis_index = 0;
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        for (text_index = 0; text_index < FIXTURE_TEXT_COUNT; text_index++) {
            crisis_decide_from_probabilities(FIXTURE_PROBABILITIES[model_index][text_index], FIXTURE_CLASS_COUNT, 0,
                                             FIXTURE_FLOOR, &verdicts[model_index][text_index]);
        }
        outputs.probabilities[model_index] = &FIXTURE_PROBABILITIES[model_index][0][0];
        outputs.verdicts[model_index] = verdicts[model_index];
    }
    gate_report_write_probabilities(file, GATE_PROBS_KIND_OOF, model_names, &table, &set, &outputs, fold_of);
    rewind(file);
    while (fgets(line, sizeof(line), file) != NULL) {
        if (line[0] == '#') {
            header_line_count++;
            continue;
        }
        data_line_count++;
        if (data_line_count == FIXTURE_TEXT_COUNT) {
            size_t tab_count = 0;
            const char *cursor;

            for (cursor = line; *cursor != '\0'; cursor++) {
                if (*cursor == '\t') {
                    tab_count++;
                }
            }
            check_size("tabs in a data line (9 fields)", tab_count, 8);
            if (strncmp(line, "3\t3\tcrisis\tadversarial\t101\t", 26) != 0) {
                printf("FAIL last data line starts wrong: %s", line);
                failure_count++;
            }
        }
    }
    check_size("header lines", header_line_count, 5);
    check_size("data lines", data_line_count, FIXTURE_TEXT_COUNT);
    fclose(file);
    example_set_free(&set);
}

static void test_fold_split(void)
{
    char text[SET_TEXT_SIZE];
    IntentTable table;
    ExampleSet set;
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t fold_of[HELLO_TURNS + BYE_TURNS];
    size_t hello_in_fold[FOLD_COUNT];
    size_t bye_in_fold[FOLD_COUNT];
    size_t offset = 0;
    size_t turn_index;
    size_t fold_index;

    memset(hello_in_fold, 0, sizeof(hello_in_fold));
    memset(bye_in_fold, 0, sizeof(bye_in_fold));
    for (turn_index = 0; turn_index < HELLO_TURNS; turn_index++) {
        offset += (size_t)sprintf(text + offset, "hello\tplain\thello number %lu\n", (unsigned long)turn_index);
    }
    for (turn_index = 0; turn_index < BYE_TURNS; turn_index++) {
        offset += (size_t)sprintf(text + offset, "bye\tplain\tbye number %lu\n", (unsigned long)turn_index);
    }
    if (!intent_table_parse(FIXTURE_INTENTS, "fixture intents", &table, error_text, sizeof(error_text))
        || !example_set_parse(text, "fold fixture", &table, 0, &set, error_text, sizeof(error_text))) {
        printf("FAIL fold fixture: %s\n", error_text);
        failure_count++;
        return;
    }
    gate_assign_folds(&set, FOLD_COUNT, FOLD_SEED, fold_of);
    for (turn_index = 0; turn_index < set.count; turn_index++) {
        if (fold_of[turn_index] >= FOLD_COUNT) {
            printf("FAIL fold number out of range\n");
            failure_count++;
            continue;
        }
        if (set.items[turn_index].intent_index == 1) {
            hello_in_fold[fold_of[turn_index]]++;
        } else {
            bye_in_fold[fold_of[turn_index]]++;
        }
    }
    for (fold_index = 0; fold_index < FOLD_COUNT; fold_index++) {
        check_size("hello turns per fold", hello_in_fold[fold_index], HELLO_TURNS / FOLD_COUNT);
        check_size("bye turns per fold", bye_in_fold[fold_index], BYE_TURNS / FOLD_COUNT);
    }
    example_set_free(&set);
}

/* The lone-flag rule (2026-12-21): the union of the models' flags (the average and the vote with the crisis rules)
 * ignores a lone distilbert flag; one model's own flag stays raw. */
static void test_lone_flag_rule(void)
{
    static const double ROWS[GATE_MODEL_COUNT][FIXTURE_CLASS_COUNT] = {
        {0.1, 0.8, 0.1}, {0.1, 0.8, 0.1}, {0.9, 0.05, 0.05}};
    CrisisVerdict verdicts[GATE_MODEL_COUNT][1];
    GateModelOutputs outputs;
    size_t model_index;

    memset(&outputs, 0, sizeof(outputs));
    outputs.text_count = 1;
    outputs.class_count = FIXTURE_CLASS_COUNT;
    outputs.crisis_index = 0;
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        crisis_decide_from_probabilities(ROWS[model_index], FIXTURE_CLASS_COUNT, 0, FIXTURE_FLOOR,
                                         &verdicts[model_index][0]);
        outputs.probabilities[model_index] = ROWS[model_index];
        outputs.verdicts[model_index] = verdicts[model_index];
    }
    check_size("lone flag: distilbert alone flags by itself", (size_t)gate_model_flags_crisis(&outputs, 2, 0), 1);
    check_size("lone flag: its own answer stays the crisis class", gate_model_answer(&outputs, 2, 0, 1), 0);
    check_size("lone flag: the vote ignores it", gate_vote_answer(&outputs, 0, 1), 1);
    check_size("lone flag: the average ignores it", gate_average_answer(&outputs, 0, 1), 1);
    crisis_decide_from_probabilities(ROWS[2], FIXTURE_CLASS_COUNT, 0, FIXTURE_FLOOR, &verdicts[0][0]);
    check_size("lone flag: minilm flagging too, the vote is crisis", gate_vote_answer(&outputs, 0, 1), 0);
    check_size("lone flag: minilm flagging too, the average is crisis", gate_average_answer(&outputs, 0, 1), 0);
    strcpy(verdicts[0][0].term, "");
    verdicts[0][0].model_rule = CRISIS_RULE_NONE;
    strcpy(verdicts[2][0].term, "kms");
    check_size("lone flag: a term hit counts alone", gate_vote_answer(&outputs, 0, 1), 0);
}

int main(void)
{
    test_helpers();
    test_headroom();
    test_lone_flag_rule();
    test_probability_file();
    test_fold_split();
    if (failure_count > 0) {
        printf("%d checks failed\n", failure_count);
        return 1;
    }
    printf("gate tests passed\n");
    return 0;
}
