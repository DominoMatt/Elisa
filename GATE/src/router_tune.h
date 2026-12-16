/* Tuning on the training set only, never on the test set: stratified
 * k-fold cross-validation of the head. For each fold a head is trained on
 * the other folds and scores the held-out fold. From the held-out scores
 * come the overall accuracy for an epoch count and, for each candidate
 * crisis floor, how many crisis turns are caught and how many non-crisis
 * turns are falsely sent to crisis. Results are summed over the folds. */
#ifndef ROUTER_TUNE_H
#define ROUTER_TUNE_H

#include <stddef.h>

#include "router_data.h"

#define TUNE_FOLD_COUNT 5
#define TUNE_FOLD_SEED 1958UL
#define TUNE_MAX_FLOORS 16
#define TUNE_ERROR_TEXT_SIZE 480

/* The candidate floors, the epoch counts tried, and the share of non-crisis
 * turns that may be falsely sent to crisis (the false-alarm budget). */
#define TUNE_FLOOR_COUNT 7
#define TUNE_EPOCH_COUNT 4
#define TUNE_FALSE_ALARM_BUDGET 0.05

extern const double TUNE_FLOORS[TUNE_FLOOR_COUNT];
extern const size_t TUNE_EPOCHS[TUNE_EPOCH_COUNT];

/* Gives every example a fold number from 0 to fold_count - 1. Each intent is
 * shuffled with the seed and dealt round the folds, so every fold holds
 * about the same share of every intent, and every example is in exactly one
 * fold. fold_of has set->count entries. */
void tune_assign_folds(const ExampleSet *set, size_t fold_count, unsigned long seed, size_t *fold_of);

typedef struct {
    size_t epochs;
    size_t example_count;
    size_t correct_count;
    size_t crisis_total;
    size_t non_crisis_total;
    size_t top_caught;                         /* crisis turns the top pick catches */
    size_t top_false_alarms;
    size_t floor_caught[TUNE_MAX_FLOORS];      /* top pick or floor */
    size_t floor_false_alarms[TUNE_MAX_FLOORS];
} TuneResult;

/* Cross-validates a head trained for the given epochs on vectors (one row
 * per example of set). crisis_index is the position of the crisis intent. */
int tune_cross_validate(const IntentTable *table,
                        const ExampleSet *set,
                        const float *vectors,
                        size_t dimension,
                        int crisis_index,
                        size_t epochs,
                        const double *floors,
                        size_t floor_count,
                        TuneResult *result,
                        char *error_text,
                        size_t error_text_size);

/* The same folds and training as tune_cross_validate, but instead of
 * scores it keeps what each held-out example got: probabilities_out has
 * set->count rows of table->count class probabilities, each row from the
 * head that did not train on that example. The cascade's thresholds are
 * chosen from these (every model uses the same folds, since the folds depend
 * only on the labels and the seed). */
int tune_out_of_fold_probabilities(const IntentTable *table,
                                   const ExampleSet *set,
                                   const float *vectors,
                                   size_t dimension,
                                   size_t epochs,
                                   double *probabilities_out,
                                   char *error_text,
                                   size_t error_text_size);

/* The lowest floor whose false-alarm share of the non-crisis turns is under
 * the budget. When none is, returns the highest floor and sets
 * *within_budget to 0. */
double tune_choose_floor(const TuneResult *result,
                         const double *floors,
                         size_t floor_count,
                         double budget,
                         int *within_budget);

#endif
