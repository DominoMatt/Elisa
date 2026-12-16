/* The headroom arithmetic of GATE: how much a perfect choice between the
 * three models could gain over the cascade. Pure functions over the models'
 * class probabilities and crisis verdicts; nothing here loads a file or a
 * model.
 *
 * A model's ANSWER for a turn is its top class, or the crisis class when its
 * verdict flags the turn (the same rule as probe cascadeeval's "crisis rules
 * applied" table). The RAW answer is the top class only (what probe eval
 * prints). A turn counts as right when the answer is any label of the
 * example.
 *
 * ORACLE: right when at least one of the three models' answers is right.
 * HEADROOM: oracle minus cascade. */
#ifndef GATE_HEADROOM_H
#define GATE_HEADROOM_H

#include <stddef.h>

#include "router_crisis.h"
#include "router_data.h"

#define GATE_MODEL_COUNT 3
#define GATE_MODEL_SET_COUNT 8        /* subsets of three models, as a bit mask 0..7 */
#define GATE_TOP_PAIR_COUNT 12

/* Every model's answers for one example set. Row t of probabilities[m] is at
 * t * class_count. */
typedef struct {
    size_t text_count;
    size_t class_count;
    int crisis_index;                                       /* negative: no crisis class */
    const double *probabilities[GATE_MODEL_COUNT];
    const CrisisVerdict *verdicts[GATE_MODEL_COUNT];
} GateModelOutputs;

/* What the cascade answered for each text. */
typedef struct {
    const size_t *answered_class;          /* text_count entries */
    const unsigned char *stopped_as_crisis; /* text_count entries: 1 when the cascade stopped on crisis */
} GateCascadeAnswers;

typedef struct {
    size_t text_count;

    /* Intent accuracy: counts of right turns. "raw" is the top pick alone. */
    size_t raw_correct[GATE_MODEL_COUNT];
    size_t correct[GATE_MODEL_COUNT];       /* with the crisis rules */
    size_t raw_average_correct;
    size_t average_correct;
    size_t raw_vote_correct;
    size_t vote_correct;
    size_t raw_oracle_correct;
    size_t oracle_correct;
    size_t cascade_correct;

    /* Turns the cascade gets wrong while at least one model is right. */
    size_t rescuable_count;
    size_t rescuable_by_set[GATE_MODEL_SET_COUNT];   /* index: bit m set when model m is right */
    size_t tag_total[EXAMPLE_TAG_COUNT];
    size_t tag_cascade_wrong[EXAMPLE_TAG_COUNT];
    size_t tag_rescuable[EXAMPLE_TAG_COUNT];
    size_t *pair_counts;                    /* class_count x class_count, [true first label][cascade answer],
                                               rescuable turns only; owned, free with gate_headroom_free */
    size_t class_count;

    /* Crisis, kept apart from intent accuracy. */
    size_t crisis_total;
    size_t non_crisis_total;
    size_t cascade_crisis_caught;
    size_t cascade_false_alarms;
    size_t any_model_crisis_caught;         /* some model (or the term net) flagged it: the union */
    size_t any_model_false_alarms;
    size_t model_crisis_caught[GATE_MODEL_COUNT];
    size_t model_false_alarms[GATE_MODEL_COUNT];
} GateHeadroom;

/* The most probable class; a tie goes to the lower class index. */
size_t gate_top_class(const double *row, size_t class_count);

/* The class with the highest probability summed over the models. */
size_t gate_average_class(const GateModelOutputs *outputs, size_t text_index);

/* The class most models rank first; a tie goes to the class with the higher
 * probability sum (the same rule as probe's three-model vote). */
size_t gate_vote_class(const GateModelOutputs *outputs, size_t text_index);

/* 1 when model_index's verdict flags the turn as crisis. */
int gate_model_flags_crisis(const GateModelOutputs *outputs, size_t model_index, size_t text_index);

/* A model's answer: its top class, or the crisis class when use_crisis_rules
 * is 1 and its verdict flags the turn. */
size_t gate_model_answer(const GateModelOutputs *outputs, size_t model_index, size_t text_index, int use_crisis_rules);

/* The average or the vote with the crisis rules: crisis when any model flags. */
size_t gate_average_answer(const GateModelOutputs *outputs, size_t text_index, int use_crisis_rules);
size_t gate_vote_answer(const GateModelOutputs *outputs, size_t text_index, int use_crisis_rules);

/* Fills report. Returns 0 when out of memory. Free with gate_headroom_free. */
int gate_headroom_compute(const GateModelOutputs *outputs,
                          const IntentTable *table,
                          const ExampleSet *set,
                          const GateCascadeAnswers *cascade,
                          GateHeadroom *report);

void gate_headroom_free(GateHeadroom *report);

/* Gives every example a fold number 0..fold_count-1; a thin wrapper kept here
 * so the fold split is tested with the headroom code (the split itself is
 * tune_assign_folds, copied from PROBE). */
void gate_assign_folds(const ExampleSet *set, size_t fold_count, unsigned long seed, size_t *fold_of);

#endif
