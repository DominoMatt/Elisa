/* See probe_ask.h. */
#include "probe_ask.h"

#include <string.h>

#include "router_api.h"

#define PERCENT 100.0
#define SWEEP_STEP 0.005
#define SWEEP_STEP_COUNT 200
#define RATIO_SWEEP_START 1.0
#define RATIO_SWEEP_GROWTH 1.01
#define RATIO_SWEEP_STEP_COUNT 600
#define LABEL_SIZE 32

const double ASK_TARGET_RATES[ASK_TARGET_COUNT] = {0.02, 0.05, 0.10};

static int class_is_label(const AskTurn *turn, size_t class_index)
{
    size_t label_position;

    if (class_index == ASK_NO_CLASS) {
        return 0;
    }
    for (label_position = 0; label_position < turn->label_count; label_position++) {
        if (turn->labels[label_position] == class_index) {
            return 1;
        }
    }
    return 0;
}

void ask_turn_build(const CascadeResult *result,
                    const size_t *labels,
                    size_t label_count,
                    size_t crisis_class,
                    size_t gibberish_class,
                    AskTurn *turn)
{
    RouterChoice readings[ROUTER_MAX_INTENTS];
    size_t reading_count;
    size_t label_position;
    int verdict_is_crisis;

    memset(turn, 0, sizeof(*turn));
    turn->answer_class = ASK_NO_CLASS;
    turn->pair_class[0] = ASK_NO_CLASS;
    turn->pair_class[1] = ASK_NO_CLASS;
    turn->undecided = result->undecided;
    turn->label_count = label_count > ROUTER_MAX_LABELS ? ROUTER_MAX_LABELS : label_count;
    for (label_position = 0; label_position < turn->label_count; label_position++) {
        turn->labels[label_position] = labels[label_position];
    }

    reading_count = router_readings(result->choices, result->choice_count, &result->verdict, readings,
                                    ROUTER_MAX_INTENTS);
    if (reading_count == 0) {
        return;
    }
    verdict_is_crisis = crisis_verdict_is_crisis(&result->verdict);
    turn->top_probability = readings[0].probability;
    if (verdict_is_crisis) {
        /* The fixed safety reply answers; the reading itself is not a class to compare. */
        turn->answer_class = crisis_class;
        return;
    }
    turn->answer_class = readings[0].class_index;
    turn->pair_class[0] = readings[0].class_index;
    if (reading_count < 2) {
        return;
    }
    turn->pair_class[1] = readings[1].class_index;
    turn->second_probability = readings[1].probability;

    turn->askable = 1;
    if (readings[0].class_index == gibberish_class || readings[1].class_index == gibberish_class) {
        turn->askable = 0;
    }
    if (readings[0].class_index == crisis_class || readings[1].class_index == crisis_class) {
        turn->askable = 0;
    }
}

int ask_turn_answer_is_right(const AskTurn *turn)
{
    return class_is_label(turn, turn->answer_class);
}

int ask_rule_fires(const AskRule *rule, const AskTurn *turn)
{
    double second_scaled;

    if (!turn->askable) {
        return 0;
    }
    switch (rule->kind) {
    case ASK_RULE_UNDECIDED:
        return turn->undecided;
    case ASK_RULE_TOP_BELOW:
        return turn->top_probability < rule->setting;
    case ASK_RULE_GAP_BELOW:
        return (turn->top_probability - turn->second_probability) < rule->setting;
    case ASK_RULE_RATIO_BELOW:
        /* top / second < R, written without a division so a second of 0 never asks */
        second_scaled = rule->setting * turn->second_probability;
        return turn->top_probability < second_scaled;
    }
    return 0;
}

void ask_evaluate(const AskRule *rule, const AskTurn *turns, size_t turn_count, AskStats *stats)
{
    size_t turn_index;

    memset(stats, 0, sizeof(*stats));
    stats->turn_count = turn_count;
    for (turn_index = 0; turn_index < turn_count; turn_index++) {
        const AskTurn *turn = &turns[turn_index];
        int answer_is_right = ask_turn_answer_is_right(turn);
        int pair_has_label = class_is_label(turn, turn->pair_class[0]) || class_is_label(turn, turn->pair_class[1]);

        if (!turn->askable) {
            stats->unaskable_count = stats->unaskable_count + 1;
        }
        if (answer_is_right) {
            stats->top_correct = stats->top_correct + 1;
        }
        if (ask_rule_fires(rule, turn)) {
            stats->asked = stats->asked + 1;
            if (pair_has_label) {
                stats->pair_hits = stats->pair_hits + 1;
            }
            if (answer_is_right) {
                stats->needless_asks = stats->needless_asks + 1;
            }
        } else {
            stats->answered = stats->answered + 1;
            if (answer_is_right) {
                stats->answered_correct = stats->answered_correct + 1;
            }
        }
    }
}

static double fraction(size_t part, size_t whole)
{
    if (whole == 0) {
        return 0.0;
    }
    return (double)part / (double)whole;
}

double ask_rate(const AskStats *stats)
{
    return fraction(stats->asked, stats->turn_count);
}

double ask_answered_accuracy(const AskStats *stats)
{
    return fraction(stats->answered_correct, stats->answered);
}

double ask_pair_hit_rate(const AskStats *stats)
{
    return fraction(stats->pair_hits, stats->asked);
}

double ask_needless_rate(const AskStats *stats)
{
    return fraction(stats->needless_asks, stats->asked);
}

double ask_effective_accuracy(const AskStats *stats)
{
    return fraction(stats->answered_correct + stats->pair_hits, stats->turn_count);
}

double ask_baseline_accuracy(const AskStats *stats)
{
    return fraction(stats->top_correct, stats->turn_count);
}

double ask_find_setting_for_rate(AskRuleKind kind, const AskTurn *turns, size_t turn_count, double target_rate)
{
    AskRule rule;
    AskStats stats;
    double best_setting = 0.0;
    double best_distance = 2.0;
    double setting = RATIO_SWEEP_START;
    size_t step_count = SWEEP_STEP_COUNT;
    size_t step_index;

    rule.kind = kind;
    if (kind == ASK_RULE_RATIO_BELOW) {
        step_count = RATIO_SWEEP_STEP_COUNT;
    }
    for (step_index = 1; step_index <= step_count; step_index++) {
        double rate;
        double distance;

        if (kind == ASK_RULE_RATIO_BELOW) {
            setting = setting * RATIO_SWEEP_GROWTH;
        } else {
            setting = SWEEP_STEP * (double)step_index;
        }
        rule.setting = setting;
        ask_evaluate(&rule, turns, turn_count, &stats);
        rate = ask_rate(&stats);
        distance = rate > target_rate ? rate - target_rate : target_rate - rate;
        if (distance < best_distance) {
            best_distance = distance;
            best_setting = setting;
        }
    }
    return best_setting;
}

const char *ask_rule_name(AskRuleKind kind)
{
    switch (kind) {
    case ASK_RULE_UNDECIDED:
        return "undecided";
    case ASK_RULE_TOP_BELOW:
        return "top";
    case ASK_RULE_GAP_BELOW:
        return "gap";
    case ASK_RULE_RATIO_BELOW:
        return "ratio";
    }
    return "unknown";
}

int ask_rule_kind_from_name(const char *name, AskRuleKind *kind)
{
    const AskRuleKind all_kinds[] = {ASK_RULE_UNDECIDED, ASK_RULE_TOP_BELOW, ASK_RULE_GAP_BELOW, ASK_RULE_RATIO_BELOW};
    size_t kind_index;

    for (kind_index = 0; kind_index < sizeof(all_kinds) / sizeof(all_kinds[0]); kind_index++) {
        if (strcmp(name, ask_rule_name(all_kinds[kind_index])) == 0) {
            *kind = all_kinds[kind_index];
            return 1;
        }
    }
    return 0;
}

void ask_print_table_header(FILE *out)
{
    fprintf(out, "  %-9s %8s %6s   %-16s %-14s %-14s %s\n", "setting", "ask rate", "asked", "answered acc.",
            "pair hit", "needless", "effective acc.");
}

void ask_print_table_row(FILE *out, const char *label, const AskStats *stats, const char *note)
{
    char answered_text[LABEL_SIZE];
    char pair_text[LABEL_SIZE];
    char needless_text[LABEL_SIZE];

    sprintf(answered_text, "%5.1f%% (%lu)", PERCENT * ask_answered_accuracy(stats), (unsigned long)stats->answered_correct);
    if (stats->asked == 0) {
        strcpy(pair_text, "-");
        strcpy(needless_text, "-");
    } else {
        sprintf(pair_text, "%5.1f%% (%lu/%lu)", PERCENT * ask_pair_hit_rate(stats), (unsigned long)stats->pair_hits,
                (unsigned long)stats->asked);
        sprintf(needless_text, "%5.1f%% (%lu/%lu)", PERCENT * ask_needless_rate(stats),
                (unsigned long)stats->needless_asks, (unsigned long)stats->asked);
    }
    fprintf(out, "  %-9s %7.1f%% %6lu   %-16s %-14s %-14s %5.1f%%  %s\n", label, PERCENT * ask_rate(stats),
            (unsigned long)stats->asked, answered_text, pair_text, needless_text,
            PERCENT * ask_effective_accuracy(stats), note != NULL ? note : "");
}
