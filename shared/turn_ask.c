/* See turn_ask.h. */
#include "turn_ask.h"

#include <string.h>

#include "router_api.h"

int ask_turn_has_label(const AskTurn *turn, size_t class_index)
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
    return ask_turn_has_label(turn, turn->answer_class);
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
