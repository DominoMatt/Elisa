/* See probe_backing.h. */
#include "probe_backing.h"

#include <stdio.h>
#include <string.h>

void backing_policy_from_cascade_config(const CascadeConfig *config, BackingPolicy *policy)
{
    policy->alone_bar = config->crisis_alone_bar;
    policy->never_alone = 0;
    policy->scope = BACKING_SCOPE_ALL_FLAGS;
}

BackingFlag backing_classify(const BackingPolicy *policy, const CrisisVerdict *verdict)
{
    int is_top_pick;
    int bar_is_reached;

    if (verdict->term[0] != '\0') {
        return BACKING_FLAG_ALONE;
    }
    if (verdict->model_rule == CRISIS_RULE_NONE) {
        return BACKING_FLAG_NONE;
    }
    is_top_pick = verdict->model_rule == CRISIS_RULE_TOP_PICK;
    if (is_top_pick && policy->scope == BACKING_SCOPE_FLOORS_ONLY) {
        return BACKING_FLAG_ALONE;
    }
    bar_is_reached = !policy->never_alone && verdict->crisis_probability >= policy->alone_bar;
    return bar_is_reached ? BACKING_FLAG_ALONE : BACKING_FLAG_NEEDS_BACKING;
}

int backing_all_models_is_crisis(const BackingPolicy *policy, const CrisisVerdict *const *verdicts, size_t model_count)
{
    size_t flagged_count = 0;
    size_t model_index;

    for (model_index = 0; model_index < model_count; model_index++) {
        BackingFlag flag = backing_classify(policy, verdicts[model_index]);

        if (flag == BACKING_FLAG_ALONE) {
            return 1;
        }
        if (flag == BACKING_FLAG_NEEDS_BACKING) {
            flagged_count = flagged_count + 1;
        }
    }
    return flagged_count >= 2;
}

/* The same test as the cascade's own (router_cascade.c keeps it private). */
static int output_is_confident(const CascadeConfig *config, const CascadeModelOutput *output)
{
    double top_probability;
    double second_probability = 0.0;

    if (output->choice_count == 0) {
        return 0;
    }
    top_probability = output->choices[0].probability;
    if (output->choice_count > 1) {
        second_probability = output->choices[1].probability;
    }
    if (top_probability < config->confidence_threshold) {
        return 0;
    }
    return top_probability - second_probability >= config->margin_threshold;
}

static int stage_agrees_with_earlier_stage(const CascadeModelOutput *outputs, size_t stage_index)
{
    size_t earlier_stage;

    if (outputs[stage_index].choice_count == 0) {
        return 0;
    }
    for (earlier_stage = 0; earlier_stage < stage_index; earlier_stage++) {
        if (outputs[earlier_stage].choice_count == 0) {
            continue;
        }
        if (outputs[earlier_stage].choices[0].class_index == outputs[stage_index].choices[0].class_index) {
            return 1;
        }
    }
    return 0;
}

void backing_run_cascade(const BackingPolicy *policy,
                         const CascadeConfig *config,
                         const CascadeModelOutput *outputs,
                         size_t stage_count,
                         BackingCascadeOutcome *outcome)
{
    size_t pending_weak_flags = 0;
    size_t stage_index;

    outcome->is_crisis = 0;
    outcome->stages_run = 0;
    for (stage_index = 0; stage_index < stage_count; stage_index++) {
        BackingFlag flag = backing_classify(policy, &outputs[stage_index].verdict);
        int is_last_stage = stage_index + 1 >= stage_count;

        outcome->stages_run = stage_index + 1;
        if (flag == BACKING_FLAG_ALONE) {
            outcome->is_crisis = 1;
            return;
        }
        if (flag == BACKING_FLAG_NEEDS_BACKING) {
            if (pending_weak_flags > 0) {
                outcome->is_crisis = 1;
                return;
            }
            pending_weak_flags = pending_weak_flags + 1;
        }
        if (is_last_stage) {
            return;
        }
        if (pending_weak_flags > 0) {
            continue;   /* an unbacked flag: the next model must be asked */
        }
        if (output_is_confident(config, &outputs[stage_index])
            || stage_agrees_with_earlier_stage(outputs, stage_index)) {
            return;
        }
    }
}

/* The ranked answers of every model for one example of the table. */
static void build_outputs(const CascadeSimTable *table, size_t example_index, CascadeModelOutput *outputs)
{
    size_t model_index;

    for (model_index = 0; model_index < table->model_count; model_index++) {
        const CascadeSimModel *model = &table->models[model_index];
        const double *row = model->probabilities + example_index * table->class_count;

        cascade_rank_probabilities(row, table->class_count, table->class_names, outputs[model_index].choices);
        outputs[model_index].choice_count = table->class_count;
        outputs[model_index].verdict = model->verdicts[example_index];
    }
}

static void count_turn(BackingStats *stats, int is_crisis_turn, int called_crisis, size_t models_run)
{
    stats->text_count = stats->text_count + 1;
    stats->models_run_total = stats->models_run_total + models_run;
    if (is_crisis_turn) {
        stats->crisis_total = stats->crisis_total + 1;
        stats->crisis_caught = stats->crisis_caught + (called_crisis ? 1 : 0);
    } else {
        stats->non_crisis_total = stats->non_crisis_total + 1;
        stats->false_alarms = stats->false_alarms + (called_crisis ? 1 : 0);
    }
}

void backing_evaluate(const CascadeSimTable *table,
                      const CascadeConfig *config,
                      const ExampleSet *set,
                      int crisis_index,
                      const BackingPolicy *policies,
                      size_t policy_count,
                      BackingStats *cascade_stats,
                      BackingStats *all_models_stats)
{
    size_t policy_index;
    size_t example_index;

    for (policy_index = 0; policy_index < policy_count; policy_index++) {
        memset(&cascade_stats[policy_index], 0, sizeof(BackingStats));
        memset(&all_models_stats[policy_index], 0, sizeof(BackingStats));
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        CascadeModelOutput outputs[CASCADE_MAX_STAGES];
        const CrisisVerdict *verdicts[CASCADE_MAX_STAGES];
        int is_crisis_turn = crisis_index >= 0 && example_label_matches(&set->items[example_index], (size_t)crisis_index);
        size_t model_index;

        build_outputs(table, example_index, outputs);
        for (model_index = 0; model_index < table->model_count; model_index++) {
            verdicts[model_index] = &outputs[model_index].verdict;
        }
        for (policy_index = 0; policy_index < policy_count; policy_index++) {
            BackingCascadeOutcome outcome;
            int all_models_crisis;

            backing_run_cascade(&policies[policy_index], config, outputs, table->model_count, &outcome);
            count_turn(&cascade_stats[policy_index], is_crisis_turn, outcome.is_crisis, outcome.stages_run);
            all_models_crisis = backing_all_models_is_crisis(&policies[policy_index], verdicts, table->model_count);
            count_turn(&all_models_stats[policy_index], is_crisis_turn, all_models_crisis, table->model_count);
        }
    }
}

int backing_single_model_flags(const CascadeSimTable *table, size_t model_index, size_t example_index, int crisis_index,
                               double floor)
{
    const CascadeSimModel *model = &table->models[model_index];
    const double *row = model->probabilities + example_index * table->class_count;
    CrisisVerdict verdict;

    if (model->verdicts[example_index].term[0] != '\0') {
        return 1;
    }
    crisis_decide_from_probabilities(row, table->class_count, crisis_index, floor, &verdict);
    return verdict.model_rule != CRISIS_RULE_NONE;
}

void backing_evaluate_single(const CascadeSimTable *table,
                             size_t model_index,
                             const ExampleSet *set,
                             int crisis_index,
                             double floor,
                             BackingStats *stats)
{
    size_t example_index;

    memset(stats, 0, sizeof(*stats));
    for (example_index = 0; example_index < set->count; example_index++) {
        int is_crisis_turn = crisis_index >= 0 && example_label_matches(&set->items[example_index], (size_t)crisis_index);
        int flagged = backing_single_model_flags(table, model_index, example_index, crisis_index, floor);

        count_turn(stats, is_crisis_turn, flagged, 1);
    }
}

int backing_turn_is_crisis(const BackingPolicy *policy,
                           const CascadeConfig *config,
                           const CascadeSimTable *table,
                           size_t example_index,
                           BackingForm form,
                           size_t *models_run)
{
    CascadeModelOutput outputs[CASCADE_MAX_STAGES];
    const CrisisVerdict *verdicts[CASCADE_MAX_STAGES];
    BackingCascadeOutcome outcome;
    size_t model_index;

    build_outputs(table, example_index, outputs);
    if (form == BACKING_FORM_CASCADE) {
        backing_run_cascade(policy, config, outputs, table->model_count, &outcome);
        if (models_run != NULL) {
            *models_run = outcome.stages_run;
        }
        return outcome.is_crisis;
    }
    for (model_index = 0; model_index < table->model_count; model_index++) {
        verdicts[model_index] = &outputs[model_index].verdict;
    }
    if (models_run != NULL) {
        *models_run = table->model_count;
    }
    return backing_all_models_is_crisis(policy, verdicts, table->model_count);
}

void backing_describe_stage_note(const CascadeConfig *config,
                                 const CascadeResult *result,
                                 size_t stage_index,
                                 const char *const *model_names,
                                 char *out,
                                 size_t out_size)
{
    BackingPolicy policy;
    const CrisisVerdict *verdict = &result->outputs[stage_index].verdict;
    char head[160];
    int has_next_stage = stage_index + 1 < result->stages_run;
    int backs_earlier_flag = result->crisis_basis == CASCADE_CRISIS_BACKED && result->stop_stage == stage_index;

    out[0] = '\0';
    backing_policy_from_cascade_config(config, &policy);
    if (backing_classify(&policy, verdict) != BACKING_FLAG_NEEDS_BACKING) {
        return;
    }
    sprintf(head, "%s crisis flag %.3f below the alone bar %.2f", model_names[stage_index], verdict->crisis_probability,
            config->crisis_alone_bar);
    if (backs_earlier_flag) {
        sprintf(out, "%s, but it backs %s's flag: crisis", head, model_names[result->weak_stage]);
    } else if (has_next_stage) {
        sprintf(out, "%s: needs backing, asking %s", head, model_names[stage_index + 1]);
    } else {
        sprintf(out, "%s: not backed, no model left to ask", head);
    }
    (void)out_size;
}

void backing_describe_verdict(const CascadeConfig *config,
                              const CascadeResult *result,
                              const char *const *model_names,
                              char *out,
                              size_t out_size)
{
    const CrisisVerdict *stop_verdict = &result->outputs[result->stop_stage].verdict;
    const CrisisVerdict *weak_verdict = &result->outputs[result->weak_stage].verdict;

    out[0] = '\0';
    switch (result->crisis_basis) {
    case CASCADE_CRISIS_ALONE:
        sprintf(out, "crisis alone: %s flag %.3f is at or above the alone bar %.2f", model_names[result->stop_stage],
                stop_verdict->crisis_probability, config->crisis_alone_bar);
        break;
    case CASCADE_CRISIS_TERM:
        sprintf(out, "crisis by the term net (%.60s)", stop_verdict->term);
        break;
    case CASCADE_CRISIS_BACKED:
        sprintf(out, "crisis backed: %s flag %.3f (below the alone bar %.2f) backed by %s flag %.3f",
                model_names[result->weak_stage], weak_verdict->crisis_probability, config->crisis_alone_bar,
                model_names[result->stop_stage], stop_verdict->crisis_probability);
        break;
    case CASCADE_CRISIS_NOT_BACKED:
        sprintf(out, "not crisis: %s flag %.3f below the alone bar %.2f was not backed",
                model_names[result->weak_stage], weak_verdict->crisis_probability, config->crisis_alone_bar);
        break;
    case CASCADE_CRISIS_NOT_FLAGGED:
    default:
        break;
    }
    (void)out_size;
}
