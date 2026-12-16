/* The "how close is close" measurement for the ask-when-unsure feature
 * ("DO YOU MEAN X, OR Y?"). No model is involved: from the cascade's final
 * ranked readings of a turn and the turn's labels, this file decides whether
 * a rule would ask, and counts what asking would have cost and gained. It
 * decides no threshold: it only measures (see probe asktune and askeval).
 *
 * A rule is one of
 *   undecided   ask when the cascade ended undecided (today's behaviour)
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
 * When a rule asks, the pair is the top two readings. The person's answer is
 * taken as correct when either of the two holds a right label ("pair hit");
 * "needless" counts the asked turns whose top reading was already right. */
#ifndef PROBE_ASK_H
#define PROBE_ASK_H

#include <stddef.h>
#include <stdio.h>

#include "router_cascade.h"
#include "router_data.h"

#define ASK_NO_CLASS ((size_t)-1)
#define ASK_GIBBERISH_INTENT_NAME "gibberish"
#define ASK_TARGET_COUNT 3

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

typedef struct {
    size_t turn_count;
    size_t unaskable_count;            /* turns no rule may ask about */
    size_t asked;
    size_t answered;                   /* turn_count - asked */
    size_t answered_correct;           /* answered turns whose answer is right */
    size_t pair_hits;                  /* asked turns with a right label among the two offered */
    size_t needless_asks;              /* asked turns whose top reading was already right */
    size_t top_correct;                /* all turns: the top answer is right (nothing asked) */
} AskStats;

/* The fixed targets for the marked settings, as ask rates (fractions). */
extern const double ASK_TARGET_RATES[ASK_TARGET_COUNT];

/* Builds the turn from the cascade's result: the ranked readings it answers
 * with (router_readings, so crisis is skipped and a crisis verdict gives the
 * single safety reading). crisis_class and gibberish_class may be ASK_NO_CLASS. */
void ask_turn_build(const CascadeResult *result,
                    const size_t *labels,
                    size_t label_count,
                    size_t crisis_class,
                    size_t gibberish_class,
                    AskTurn *turn);

/* 1 when the answer of the turn is a right label. */
int ask_turn_answer_is_right(const AskTurn *turn);

/* 1 when the rule asks about the turn (never for an unaskable turn). */
int ask_rule_fires(const AskRule *rule, const AskTurn *turn);

/* Counts the whole turn list under one rule. */
void ask_evaluate(const AskRule *rule, const AskTurn *turns, size_t turn_count, AskStats *stats);

/* The measures, each a fraction from 0 to 1 (0 when the denominator is 0). */
double ask_rate(const AskStats *stats);
double ask_answered_accuracy(const AskStats *stats);
double ask_pair_hit_rate(const AskStats *stats);       /* of the asked turns */
double ask_needless_rate(const AskStats *stats);       /* of the asked turns */
double ask_effective_accuracy(const AskStats *stats);  /* answered right + pair hits, of all turns */
double ask_baseline_accuracy(const AskStats *stats);   /* never asking */

/* A fine sweep of the rule's setting (T and G in steps of 0.005, R in steps
 * of 1%): the setting whose ask rate is nearest to target_rate; the lowest
 * setting wins a tie. Not for ASK_RULE_UNDECIDED. */
double ask_find_setting_for_rate(AskRuleKind kind, const AskTurn *turns, size_t turn_count, double target_rate);

const char *ask_rule_name(AskRuleKind kind);                 /* "undecided", "top", "gap", "ratio" */
int ask_rule_kind_from_name(const char *name, AskRuleKind *kind);   /* 1 when known */

/* One table row: the label (such as "T=0.600"), the rates, and a note
 * (may be NULL). ask_print_table_header prints the column titles. */
void ask_print_table_header(FILE *out);
void ask_print_table_row(FILE *out, const char *label, const AskStats *stats, const char *note);

#endif
