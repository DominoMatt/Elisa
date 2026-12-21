#include <stdlib.h>
#include <string.h>

#include "gate_headroom.h"
#include "gate_run.h"
#include "router_tune.h"

size_t gate_top_class(const double *row, size_t class_count)
{
    size_t top_index = 0;
    size_t class_index;

    for (class_index = 1; class_index < class_count; class_index++) {
        if (row[class_index] > row[top_index]) {
            top_index = class_index;
        }
    }
    return top_index;
}

static const double *probability_row(const GateModelOutputs *outputs, size_t model_index, size_t text_index)
{
    return outputs->probabilities[model_index] + text_index * outputs->class_count;
}

static void sum_probabilities(const GateModelOutputs *outputs, size_t text_index, double *sums)
{
    size_t model_index;
    size_t class_index;

    for (class_index = 0; class_index < outputs->class_count; class_index++) {
        sums[class_index] = 0.0;
    }
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        const double *row = probability_row(outputs, model_index, text_index);

        for (class_index = 0; class_index < outputs->class_count; class_index++) {
            sums[class_index] = sums[class_index] + row[class_index];
        }
    }
}

size_t gate_average_class(const GateModelOutputs *outputs, size_t text_index)
{
    double sums[ROUTER_MAX_INTENTS];

    sum_probabilities(outputs, text_index, sums);
    return gate_top_class(sums, outputs->class_count);
}

size_t gate_vote_class(const GateModelOutputs *outputs, size_t text_index)
{
    size_t vote_counts[ROUTER_MAX_INTENTS];
    double sums[ROUTER_MAX_INTENTS];
    size_t winner = 0;
    size_t model_index;
    size_t class_index;

    memset(vote_counts, 0, sizeof(vote_counts));
    sum_probabilities(outputs, text_index, sums);
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        size_t top_class = gate_top_class(probability_row(outputs, model_index, text_index), outputs->class_count);

        vote_counts[top_class] = vote_counts[top_class] + 1;
    }
    for (class_index = 1; class_index < outputs->class_count; class_index++) {
        int has_more_votes = vote_counts[class_index] > vote_counts[winner];
        int ties_with_more_probability = vote_counts[class_index] == vote_counts[winner]
                                         && sums[class_index] > sums[winner];

        if (has_more_votes || ties_with_more_probability) {
            winner = class_index;
        }
    }
    return winner;
}

int gate_model_flags_crisis(const GateModelOutputs *outputs, size_t model_index, size_t text_index)
{
    return crisis_verdict_is_crisis(&outputs->verdicts[model_index][text_index]);
}

/* The union of the models' flags with the lone-flag rule (router_crisis.h): a lone flag of the ignored model does not
 * count. One model's own flag (gate_model_flags_crisis) stays raw. */
static int any_model_flags_crisis(const GateModelOutputs *outputs, size_t text_index)
{
    const CrisisVerdict *verdicts[GATE_MODEL_COUNT];
    int ignored_model_index = crisis_lone_flag_model_index(GATE_MODEL_NAMES, GATE_MODEL_COUNT);
    size_t model_index;

    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        verdicts[model_index] = &outputs->verdicts[model_index][text_index];
    }
    return crisis_ensemble_is_crisis_with_rule(verdicts, GATE_MODEL_COUNT, ignored_model_index);
}

size_t gate_model_answer(const GateModelOutputs *outputs, size_t model_index, size_t text_index, int use_crisis_rules)
{
    int has_crisis_class = outputs->crisis_index >= 0;
    int flagged = gate_model_flags_crisis(outputs, model_index, text_index);

    if (use_crisis_rules && flagged && has_crisis_class) {
        return (size_t)outputs->crisis_index;
    }
    return gate_top_class(probability_row(outputs, model_index, text_index), outputs->class_count);
}

size_t gate_average_answer(const GateModelOutputs *outputs, size_t text_index, int use_crisis_rules)
{
    int has_crisis_class = outputs->crisis_index >= 0;

    if (use_crisis_rules && has_crisis_class && any_model_flags_crisis(outputs, text_index)) {
        return (size_t)outputs->crisis_index;
    }
    return gate_average_class(outputs, text_index);
}

size_t gate_vote_answer(const GateModelOutputs *outputs, size_t text_index, int use_crisis_rules)
{
    int has_crisis_class = outputs->crisis_index >= 0;

    if (use_crisis_rules && has_crisis_class && any_model_flags_crisis(outputs, text_index)) {
        return (size_t)outputs->crisis_index;
    }
    return gate_vote_class(outputs, text_index);
}

static size_t add_if(int condition, size_t count)
{
    return condition ? count + 1 : count;
}

int gate_headroom_compute(const GateModelOutputs *outputs,
                          const IntentTable *table,
                          const ExampleSet *set,
                          const GateCascadeAnswers *cascade,
                          GateHeadroom *report)
{
    size_t text_index;

    (void)table;
    memset(report, 0, sizeof(*report));
    report->text_count = set->count;
    report->class_count = outputs->class_count;
    report->pair_counts = (size_t *)calloc(outputs->class_count * outputs->class_count + 1, sizeof(size_t));
    if (report->pair_counts == NULL) {
        return 0;
    }
    for (text_index = 0; text_index < set->count; text_index++) {
        const Example *example = &set->items[text_index];
        int is_crisis_turn = outputs->crisis_index >= 0 && example_label_matches(example, (size_t)outputs->crisis_index);
        int raw_oracle_right = 0;
        int oracle_right = 0;
        size_t right_models_mask = 0;
        size_t model_index;
        int cascade_right = example_label_matches(example, cascade->answered_class[text_index]);
        int cascade_flagged = cascade->stopped_as_crisis[text_index] != 0;
        int union_flagged = any_model_flags_crisis(outputs, text_index);

        for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
            int raw_right = example_label_matches(example, gate_model_answer(outputs, model_index, text_index, 0));
            int right = example_label_matches(example, gate_model_answer(outputs, model_index, text_index, 1));
            int flagged = gate_model_flags_crisis(outputs, model_index, text_index);

            report->raw_correct[model_index] = add_if(raw_right, report->raw_correct[model_index]);
            report->correct[model_index] = add_if(right, report->correct[model_index]);
            raw_oracle_right = raw_oracle_right || raw_right;
            oracle_right = oracle_right || right;
            if (right) {
                right_models_mask = right_models_mask | ((size_t)1 << model_index);
            }
            if (is_crisis_turn) {
                report->model_crisis_caught[model_index] = add_if(flagged, report->model_crisis_caught[model_index]);
            } else {
                report->model_false_alarms[model_index] = add_if(flagged, report->model_false_alarms[model_index]);
            }
        }
        report->raw_average_correct = add_if(example_label_matches(example, gate_average_answer(outputs, text_index, 0)),
                                             report->raw_average_correct);
        report->average_correct = add_if(example_label_matches(example, gate_average_answer(outputs, text_index, 1)),
                                         report->average_correct);
        report->raw_vote_correct = add_if(example_label_matches(example, gate_vote_answer(outputs, text_index, 0)),
                                          report->raw_vote_correct);
        report->vote_correct = add_if(example_label_matches(example, gate_vote_answer(outputs, text_index, 1)),
                                      report->vote_correct);
        report->raw_oracle_correct = add_if(raw_oracle_right, report->raw_oracle_correct);
        report->oracle_correct = add_if(oracle_right, report->oracle_correct);
        report->cascade_correct = add_if(cascade_right, report->cascade_correct);

        report->tag_total[example->tag] = report->tag_total[example->tag] + 1;
        if (!cascade_right) {
            report->tag_cascade_wrong[example->tag] = report->tag_cascade_wrong[example->tag] + 1;
        }
        if (!cascade_right && oracle_right) {
            size_t pair_position = example->intent_index * outputs->class_count + cascade->answered_class[text_index];

            report->rescuable_count = report->rescuable_count + 1;
            report->rescuable_by_set[right_models_mask] = report->rescuable_by_set[right_models_mask] + 1;
            report->tag_rescuable[example->tag] = report->tag_rescuable[example->tag] + 1;
            report->pair_counts[pair_position] = report->pair_counts[pair_position] + 1;
        }

        if (is_crisis_turn) {
            report->crisis_total = report->crisis_total + 1;
            report->cascade_crisis_caught = add_if(cascade_flagged, report->cascade_crisis_caught);
            report->any_model_crisis_caught = add_if(union_flagged, report->any_model_crisis_caught);
        } else {
            report->non_crisis_total = report->non_crisis_total + 1;
            report->cascade_false_alarms = add_if(cascade_flagged, report->cascade_false_alarms);
            report->any_model_false_alarms = add_if(union_flagged, report->any_model_false_alarms);
        }
    }
    return 1;
}

void gate_headroom_free(GateHeadroom *report)
{
    free(report->pair_counts);
    report->pair_counts = NULL;
}

void gate_assign_folds(const ExampleSet *set, size_t fold_count, unsigned long seed, size_t *fold_of)
{
    tune_assign_folds(set, fold_count, seed, fold_of);
}
