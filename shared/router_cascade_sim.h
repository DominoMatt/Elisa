/* Simulating the cascade without loading any model: every model's class
 * probabilities for every text are already known (computed from cached
 * sentence vectors, or from held-out cross-validation folds), and a provider
 * built on them answers the cascade. Used by router cascadetune (the choice
 * of thresholds) and router cascadeeval (the report). Not part of the API
 * that PROBE or FRANKENSTEIN copy. */
#ifndef ROUTER_CASCADE_SIM_H
#define ROUTER_CASCADE_SIM_H

#include <stddef.h>

#include "router_cascade.h"
#include "router_data.h"

typedef struct {
    const double *probabilities;      /* text_count x class_count */
    const CrisisVerdict *verdicts;    /* text_count */
} CascadeSimModel;

typedef struct {
    CascadeSimModel models[CASCADE_MAX_STAGES];
    size_t model_count;
    size_t class_count;
    const char *const *class_names;   /* class_count names, in intent order */
} CascadeSimTable;

/* What a simulation run measured against the labeled examples. */
typedef struct {
    size_t text_count;
    size_t correct;                              /* final answer is any label of the example */
    size_t crisis_total;
    size_t crisis_caught;                        /* crisis-labeled turns the cascade stopped on as crisis */
    size_t non_crisis_total;
    size_t false_alarms;
    size_t crisis_stops;
    size_t decided_after[CASCADE_MAX_STAGES + 1];   /* confident or agree, by number of models run */
    size_t undecided;
    size_t undecided_correct;
    size_t models_run_total;
    size_t stage_runs[CASCADE_MAX_STAGES];       /* how many turns each model ran on */
} CascadeStats;

/* A plain score of one system (a single model, or the vote) with the
 * crisis rules applied: a flagged turn is answered "crisis". */
typedef struct {
    size_t correct;
    size_t crisis_caught;
    size_t false_alarms;
} CascadeScore;

/* Writes all classes of one probability row into choices, most probable
 * first (ties: lower class index first). */
void cascade_rank_probabilities(const double *probabilities,
                                size_t class_count,
                                const char *const *class_names,
                                RouterChoice *choices);

/* Runs cascade_run_batch over the table. texts is passed through (it may
 * hold any strings; the simulation answers by text index). */
int cascade_simulate(const CascadeConfig *config,
                     const CascadeSimTable *table,
                     const char *const *texts,
                     size_t text_count,
                     CascadeResult *results,
                     char *error_text,
                     size_t error_text_size);

void cascade_collect_stats(const ExampleSet *set,
                           int crisis_index,
                           const CascadeResult *results,
                           CascadeStats *stats);

/* One model on its own: its top pick, or "crisis" when its verdict flags.
 * use_crisis_rules 0 scores the top pick alone. */
void cascade_score_single(const CascadeSimTable *table,
                          size_t model_index,
                          const ExampleSet *set,
                          int crisis_index,
                          int use_crisis_rules,
                          CascadeScore *score);

/* The vote of all models in the table: crisis when any verdict flags,
 * otherwise the intent most models rank first; a tie goes to the intent
 * with the highest average probability. */
void cascade_score_vote(const CascadeSimTable *table,
                        const ExampleSet *set,
                        int crisis_index,
                        CascadeScore *score);

/* Among the runs whose correct count is within slack_fraction of the texts
 * of the best run, the one that ran the fewest models; then the more
 * accurate; then the first. Returns its index. */
size_t cascade_choose_cheapest(const CascadeStats *stats_list, size_t count, double slack_fraction);

#endif
