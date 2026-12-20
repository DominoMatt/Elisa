#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "rng.h"
#include "router_crisis.h"
#include "router_head.h"
#include "router_tune.h"

const double TUNE_FLOORS[TUNE_FLOOR_COUNT] = {0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50};
const size_t TUNE_EPOCHS[TUNE_EPOCH_COUNT] = {50, 100, 150, 300};

void tune_assign_folds(const ExampleSet *set, size_t fold_count, unsigned long seed, size_t *fold_of)
{
    Rng rng;
    size_t *members = (size_t *)malloc((set->count + 1) * sizeof(size_t));
    size_t next_fold = 0;
    size_t intent_index;
    size_t max_intent = 0;
    size_t example_index;

    if (members == NULL) {
        for (example_index = 0; example_index < set->count; example_index++) {
            fold_of[example_index] = example_index % fold_count;
        }
        return;
    }
    rng_seed(&rng, seed);
    for (example_index = 0; example_index < set->count; example_index++) {
        if (set->items[example_index].intent_index > max_intent) {
            max_intent = set->items[example_index].intent_index;
        }
    }
    for (intent_index = 0; intent_index <= max_intent; intent_index++) {
        size_t member_count = 0;
        size_t member_index;

        for (example_index = 0; example_index < set->count; example_index++) {
            if (set->items[example_index].intent_index == intent_index) {
                members[member_count] = example_index;
                member_count++;
            }
        }
        /* Fisher-Yates shuffle of this intent's examples. */
        for (member_index = member_count; member_index > 1; member_index--) {
            size_t swap_with = rng_next_below(&rng, member_index);
            size_t held = members[member_index - 1];

            members[member_index - 1] = members[swap_with];
            members[swap_with] = held;
        }
        /* The dealing continues where the previous intent stopped, so the
         * fold sizes stay balanced even for intents with few examples. */
        for (member_index = 0; member_index < member_count; member_index++) {
            fold_of[members[member_index]] = next_fold;
            next_fold = (next_fold + 1) % fold_count;
        }
    }
    free(members);
}

typedef struct {
    ExampleSet set;
    float *vectors;
} Subset;

static void subset_free(Subset *subset)
{
    free(subset->set.items);
    free(subset->vectors);
    subset->set.items = NULL;
    subset->vectors = NULL;
    subset->set.count = 0;
}

/* Copies the examples whose fold is (or, with want_inside 0, is not) the
 * given fold. The texts are shared with the full set, not copied. */
static int subset_build(const ExampleSet *set, const float *vectors, size_t dimension, const size_t *fold_of,
                        size_t fold, int want_inside, Subset *subset)
{
    size_t example_index;
    size_t count = 0;

    subset->set.items = (Example *)malloc((set->count + 1) * sizeof(Example));
    subset->vectors = (float *)malloc((set->count + 1) * dimension * sizeof(float));
    subset->set.count = 0;
    if (subset->set.items == NULL || subset->vectors == NULL) {
        subset_free(subset);
        return 0;
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        int is_inside = fold_of[example_index] == fold;

        if (is_inside == want_inside) {
            subset->set.items[count] = set->items[example_index];
            memcpy(subset->vectors + count * dimension, vectors + example_index * dimension,
                   dimension * sizeof(float));
            count++;
        }
    }
    subset->set.count = count;
    return 1;
}

static void score_held_out_fold(const Head *head, const Subset *held_out, size_t dimension, int crisis_index,
                                const double *floors, size_t floor_count, TuneResult *result)
{
    size_t example_index;

    for (example_index = 0; example_index < held_out->set.count; example_index++) {
        const Example *example = &held_out->set.items[example_index];
        double probabilities[ROUTER_MAX_INTENTS];
        size_t top_index = 0;
        size_t class_index;
        int is_crisis_turn = crisis_index >= 0 && example->intent_index == (size_t)crisis_index;
        double crisis_probability = 0.0;
        size_t floor_index;

        head_probabilities(head, held_out->vectors + example_index * dimension, probabilities);
        for (class_index = 1; class_index < head->class_count; class_index++) {
            if (probabilities[class_index] > probabilities[top_index]) {
                top_index = class_index;
            }
        }
        if (crisis_index >= 0) {
            crisis_probability = probabilities[crisis_index];
        }
        result->example_count++;
        if (example_label_matches(example, top_index)) {
            result->correct_count++;
        }
        if (crisis_index < 0) {
            continue;
        }
        {
            int top_is_crisis = top_index == (size_t)crisis_index;

            if (is_crisis_turn) {
                result->crisis_total++;
                result->top_caught += top_is_crisis ? 1 : 0;
            } else {
                result->non_crisis_total++;
                result->top_false_alarms += top_is_crisis ? 1 : 0;
            }
            for (floor_index = 0; floor_index < floor_count; floor_index++) {
                int flagged = top_is_crisis || crisis_probability >= floors[floor_index];

                if (!flagged) {
                    continue;
                }
                if (is_crisis_turn) {
                    result->floor_caught[floor_index]++;
                } else {
                    result->floor_false_alarms[floor_index]++;
                }
            }
        }
    }
}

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
                        size_t error_text_size)
{
    size_t *fold_of = (size_t *)malloc((set->count + 1) * sizeof(size_t));
    size_t fold;
    int succeeded = 1;

    memset(result, 0, sizeof(*result));
    result->epochs = epochs;
    if (floor_count > TUNE_MAX_FLOORS) {
        file_util_set_error(error_text, error_text_size, "tune", 0, "too many floors");
        free(fold_of);
        return 0;
    }
    if (fold_of == NULL) {
        file_util_set_error(error_text, error_text_size, "tune", 0, "out of memory");
        return 0;
    }
    tune_assign_folds(set, TUNE_FOLD_COUNT, TUNE_FOLD_SEED, fold_of);
    for (fold = 0; fold < TUNE_FOLD_COUNT && succeeded; fold++) {
        Subset training;
        Subset held_out;
        Head head;
        HeadTrainSettings settings;
        HeadTrainOutcome outcome;

        if (!subset_build(set, vectors, dimension, fold_of, fold, 0, &training)) {
            file_util_set_error(error_text, error_text_size, "tune", 0, "out of memory");
            succeeded = 0;
            break;
        }
        if (!subset_build(set, vectors, dimension, fold_of, fold, 1, &held_out)) {
            subset_free(&training);
            file_util_set_error(error_text, error_text_size, "tune", 0, "out of memory");
            succeeded = 0;
            break;
        }
        head_default_train_settings(&settings);
        settings.epochs = epochs;
        settings.progress_every = 0;
        if (head_train(&head, "tune", table, &training.set, training.vectors, dimension, &settings, NULL, NULL,
                       &outcome, error_text, error_text_size)) {
            score_held_out_fold(&head, &held_out, dimension, crisis_index, floors, floor_count, result);
            head_free(&head);
        } else {
            succeeded = 0;
        }
        subset_free(&training);
        subset_free(&held_out);
    }
    free(fold_of);
    return succeeded;
}

int tune_out_of_fold_probabilities(const IntentTable *table,
                                   const ExampleSet *set,
                                   const float *vectors,
                                   size_t dimension,
                                   size_t epochs,
                                   double *probabilities_out,
                                   char *error_text,
                                   size_t error_text_size)
{
    size_t *fold_of = (size_t *)malloc((set->count + 1) * sizeof(size_t));
    size_t fold;
    int succeeded = 1;

    if (fold_of == NULL) {
        file_util_set_error(error_text, error_text_size, "tune", 0, "out of memory");
        return 0;
    }
    tune_assign_folds(set, TUNE_FOLD_COUNT, TUNE_FOLD_SEED, fold_of);
    for (fold = 0; fold < TUNE_FOLD_COUNT && succeeded; fold++) {
        Subset training;
        Head head;
        HeadTrainSettings settings;
        HeadTrainOutcome outcome;

        if (!subset_build(set, vectors, dimension, fold_of, fold, 0, &training)) {
            file_util_set_error(error_text, error_text_size, "tune", 0, "out of memory");
            succeeded = 0;
            break;
        }
        head_default_train_settings(&settings);
        settings.epochs = epochs;
        settings.progress_every = 0;
        if (head_train(&head, "tune", table, &training.set, training.vectors, dimension, &settings, NULL, NULL,
                       &outcome, error_text, error_text_size)) {
            size_t example_index;

            for (example_index = 0; example_index < set->count; example_index++) {
                if (fold_of[example_index] == fold) {
                    head_probabilities(&head, vectors + example_index * dimension,
                                       probabilities_out + example_index * table->count);
                }
            }
            head_free(&head);
        } else {
            succeeded = 0;
        }
        subset_free(&training);
    }
    free(fold_of);
    return succeeded;
}

double tune_choose_floor(const TuneResult *result,
                         const double *floors,
                         size_t floor_count,
                         double budget,
                         int *within_budget)
{
    size_t floor_index;

    for (floor_index = 0; floor_index < floor_count; floor_index++) {
        double false_alarm_share = 0.0;

        if (result->non_crisis_total > 0) {
            false_alarm_share = (double)result->floor_false_alarms[floor_index]
                                / (double)result->non_crisis_total;
        }
        if (false_alarm_share < budget) {
            *within_budget = 1;
            return floors[floor_index];
        }
    }
    *within_budget = 0;
    return floors[floor_count - 1];
}
