/* When to ask "DO YOU MEAN X, OR Y?": the rule, for one turn. No model is
 * involved: from the cascade's final ranked readings this file decides
 * whether a rule asks. PROBE measures the rules (probe_ask.h); the chat uses
 * the ratio rule.
 *
 * A rule is one of
 *   undecided   ask when the cascade ended undecided
 *   top         ask when the top probability is below the setting T
 *   gap         ask when top minus second is below the setting G
 *   ratio       ask when top is below R times second (top / second < R)
 *
 * Never asked, whatever the rule says (the pairing rules of data/clarify.txt):
 *   - a turn the cascade flags as crisis: it always gets the fixed reply, and
 *     a pair never includes crisis (the readings skip it);
 *   - gibberish as the top reading (its guard reply answers) or as the
 *     runner-up (dropped, the top reading answers).
 *
 * When a rule asks, the pair is the top two readings. */
#ifndef TURN_ASK_H
#define TURN_ASK_H

#include <stddef.h>

#include "gate_cascade.h"
#include "router_data.h"

#define ASK_NO_CLASS ((size_t)-1)
#define ASK_GIBBERISH_INTENT_NAME "gibberish"

typedef enum {
    ASK_RULE_UNDECIDED,
    ASK_RULE_TOP_BELOW,
    ASK_RULE_GAP_BELOW,
    ASK_RULE_RATIO_BELOW
} AskRuleKind;

typedef struct {
    AskRuleKind kind;
    double setting;    /* T, G or R; unused for ASK_RULE_UNDECIDED */
} AskRule;

typedef struct {
    size_t answer_class;               /* what answers when nothing is asked; ASK_NO_CLASS if none */
    size_t pair_class[2];              /* the top two readings, ASK_NO_CLASS when missing */
    double top_probability;
    double second_probability;         /* 0 when there is no second reading */
    int askable;                       /* 0: crisis, gibberish or fewer than two readings */
    int undecided;                     /* the cascade ended undecided */
    size_t label_count;
    size_t labels[ROUTER_MAX_LABELS];  /* every label that counts as right */
} AskTurn;

/* Builds the turn from the cascade's result: the ranked readings it answers
 * with (router_readings, so crisis is skipped and a crisis verdict gives the
 * single safety reading). crisis_class and gibberish_class may be ASK_NO_CLASS. */
void ask_turn_build(const CascadeResult *result,
                    const size_t *labels,
                    size_t label_count,
                    size_t crisis_class,
                    size_t gibberish_class,
                    AskTurn *turn);

/* 1 when class_index is one of the turn's labels. */
int ask_turn_has_label(const AskTurn *turn, size_t class_index);

/* 1 when the answer of the turn is a right label. */
int ask_turn_answer_is_right(const AskTurn *turn);

/* 1 when the rule asks about the turn (never for an unaskable turn). */
int ask_rule_fires(const AskRule *rule, const AskTurn *turn);

#endif
