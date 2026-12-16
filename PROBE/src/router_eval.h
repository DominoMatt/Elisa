/* Scoring a router (or the ELIZA baseline) on a held-out example set:
 * accuracy overall, per tag, per origin and per intent, and the
 * confusion matrix. */
#ifndef ROUTER_EVAL_H
#define ROUTER_EVAL_H

#include <stddef.h>
#include <stdio.h>

#include "router_crisis.h"
#include "router_data.h"

#define EVAL_TOP_CONFUSIONS 15

typedef struct {
    size_t total;
    size_t correct;                 /* a prediction equal to either label counts */
    size_t first_label_correct;     /* strict: only the first label counts */
    size_t tag_total[EXAMPLE_TAG_COUNT];
    size_t tag_correct[EXAMPLE_TAG_COUNT];
    size_t origin_total[INTENT_ORIGIN_COUNT];
    size_t origin_correct[INTENT_ORIGIN_COUNT];
    size_t intent_total[ROUTER_MAX_INTENTS];
    size_t intent_correct[ROUTER_MAX_INTENTS];
    size_t confusion[ROUTER_MAX_INTENTS][ROUTER_MAX_INTENTS];   /* [true][predicted] */
} EvalCounts;

/* predicted[i] is the intent index chosen for set->items[i]. A prediction is
 * correct when it equals the first or the second label. A turn answered with
 * its second label is counted (tag, origin, intent row, confusion matrix)
 * under the second label, as correct; every other turn is counted under the
 * first label. */
void eval_score(const IntentTable *table, const ExampleSet *set, const size_t *predicted, EvalCounts *counts);

/* Accuracy as a fraction; 0 when total is 0. */
double eval_fraction(size_t correct, size_t total);

/* Prints the report; title names the system being scored. */
void eval_print(FILE *out, const char *title, const IntentTable *table, const EvalCounts *counts);

/* One block of the TSV matrix file: rows are true intents, columns are
 * predicted intents. */
void eval_write_matrix(FILE *out, const char *title, const IntentTable *table, const EvalCounts *counts);

/* Swaps in the baseline's answer where the head's top probability is
 * below the threshold. Writes the combined answers to combined[] and
 * returns how many fell back. */
size_t eval_apply_fallback(const size_t *head_predicted,
                           const double *head_top_probability,
                           const size_t *baseline_predicted,
                           size_t count,
                           double threshold,
                           size_t *combined);

/* The crisis safety section for one model: crisis recall and false alarms
 * under three rules (top pick only, + floor, + floor + term net), then every
 * crisis turn the last rule still misses and every false alarm, with its
 * text. verdicts has one entry per example of set; predicted[i] is the head's
 * top intent. crisis_index is the crisis intent's position (negative: none). */
void eval_print_crisis_safety(FILE *out,
                              const char *title,
                              const IntentTable *table,
                              const ExampleSet *set,
                              int crisis_index,
                              const CrisisVerdict *verdicts,
                              const size_t *predicted);

/* The same for the ensemble: flagged[i] is 1 when any model (or the term
 * net) flagged example i. */
void eval_print_crisis_ensemble(FILE *out,
                                const char *title,
                                const IntentTable *table,
                                const ExampleSet *set,
                                int crisis_index,
                                const unsigned char *flagged);

#endif
