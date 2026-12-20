/* The "how close is close" measurement for the ask-when-unsure feature
 * ("DO YOU MEAN X, OR Y?"). No model is involved: from the cascade's final
 * ranked readings of a turn and the turn's labels, this file decides whether
 * a rule would ask, and counts what asking would have cost and gained. It
 * decides no threshold: it only measures (see probe asktune and askeval).
 *
 * The rules, and the turns that are never asked about, are in turn_ask.h.
 *
 * When a rule asks, the pair is the top two readings. The person's answer is
 * taken as correct when either of the two holds a right label ("pair hit");
 * "needless" counts the asked turns whose top reading was already right. */
#ifndef PROBE_ASK_H
#define PROBE_ASK_H

#include <stddef.h>
#include <stdio.h>

#include "turn_ask.h"

#define ASK_TARGET_COUNT 3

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
