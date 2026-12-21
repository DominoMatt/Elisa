/* See gate_backing.h. */
#include "gate_backing.h"

#include <stdio.h>
#include <string.h>

void backing_policy_from_cascade_config(const CascadeConfig *config, BackingPolicy *policy)
{
    policy->alone_bar = config->crisis_alone_bar;
    policy->never_alone = 0;
    policy->sure_bar = config->crisis_sure_bar;
    policy->contradict_bar = config->crisis_contradict_bar;
    policy->scope = BACKING_SCOPE_ALL_FLAGS;
}

BackingFlag backing_classify(const BackingPolicy *policy, const CrisisVerdict *verdict)
{
    int is_top_pick;
    int bar_is_reached;
    int sure_rule_is_on;
    int is_below_sure_bar;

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
    if (!bar_is_reached) {
        return BACKING_FLAG_NEEDS_BACKING;
    }
    /* a bar of 0 is the old rule (any flag counts at once): there is nothing to confirm */
    sure_rule_is_on = policy->sure_bar > 0.0 && policy->alone_bar > 0.0;
    is_below_sure_bar = verdict->crisis_probability < policy->sure_bar;
    if (sure_rule_is_on && is_below_sure_bar) {
        return BACKING_FLAG_PROVISIONAL;
    }
    return BACKING_FLAG_ALONE;
}

int backing_verdict_contradicts(const BackingPolicy *policy, const CrisisVerdict *verdict)
{
    int has_no_flag = backing_classify(policy, verdict) == BACKING_FLAG_NONE;
    int probability_is_low = verdict->crisis_probability < policy->contradict_bar;

    return has_no_flag && probability_is_low;
}

/* A provisional flag of model_index in the all-three form: it is dropped only
 * when no earlier model flagged and every later model contradicts it. */
static int provisional_flag_stands(const BackingPolicy *policy,
                                   const CrisisVerdict *const *verdicts,
                                   size_t model_count,
                                   size_t model_index)
{
    size_t earlier_index;
    size_t later_index;

    for (earlier_index = 0; earlier_index < model_index; earlier_index++) {
        if (backing_classify(policy, verdicts[earlier_index]) != BACKING_FLAG_NONE) {
            return 1;
        }
    }
    for (later_index = model_index + 1; later_index < model_count; later_index++) {
        if (!backing_verdict_contradicts(policy, verdicts[later_index])) {
            return 1;
        }
    }
    return model_index + 1 >= model_count;
}

int backing_all_models_is_crisis(const BackingPolicy *policy, const CrisisVerdict *const *verdicts, size_t model_count)
{
    size_t weak_flag_count = 0;
    size_t model_index;

    for (model_index = 0; model_index < model_count; model_index++) {
        BackingFlag flag = backing_classify(policy, verdicts[model_index]);

        if (flag == BACKING_FLAG_ALONE) {
            return 1;
        }
        if (flag == BACKING_FLAG_PROVISIONAL && provisional_flag_stands(policy, verdicts, model_count, model_index)) {
            return 1;
        }
        if (flag == BACKING_FLAG_NEEDS_BACKING) {
            weak_flag_count = weak_flag_count + 1;
        }
    }
    return weak_flag_count >= 2;
}

/* The same test as the cascade's own (gate_cascade.c keeps it private): on the stage's readings, which have no
 * crisis class (a crisis flag that is not counted is not a confident top). */
static int output_is_confident(const CascadeConfig *config, const CascadeModelOutput *output)
{
    RouterChoice readings[ROUTER_MAX_INTENTS];
    size_t reading_count = cascade_stage_readings(output, readings, ROUTER_MAX_INTENTS);
    double top_probability;
    double second_probability = 0.0;

    if (reading_count == 0) {
        return 0;
    }
    top_probability = readings[0].probability;
    if (reading_count > 1) {
        second_probability = readings[1].probability;
    }
    if (top_probability < config->confidence_threshold) {
        return 0;
    }
    return top_probability - second_probability >= config->margin_threshold;
}

/* As the cascade's: the stage's top reading against the raw tops of the earlier stages. */
static int stage_agrees_with_earlier_stage(const CascadeModelOutput *outputs, size_t stage_index)
{
    RouterChoice stage_readings[ROUTER_MAX_INTENTS];
    size_t earlier_stage;

    if (cascade_stage_readings(&outputs[stage_index], stage_readings, ROUTER_MAX_INTENTS) == 0) {
        return 0;
    }
    for (earlier_stage = 0; earlier_stage < stage_index; earlier_stage++) {
        if (outputs[earlier_stage].choice_count == 0) {
            continue;
        }
        if (outputs[earlier_stage].choices[0].class_index == stage_readings[0].class_index) {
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
    int provisional_is_pending = 0;   /* an earlier stage's provisional flag that no later model has backed or let stand */
    size_t stage_index;

    outcome->is_crisis = 0;
    outcome->stages_run = 0;
    for (stage_index = 0; stage_index < stage_count; stage_index++) {
        const CrisisVerdict *verdict = &outputs[stage_index].verdict;
        BackingFlag flag = backing_classify(policy, verdict);
        int is_last_stage = stage_index + 1 >= stage_count;
        int provisional_flagged_here = 0;

        outcome->stages_run = stage_index + 1;
        if (flag == BACKING_FLAG_ALONE) {
            outcome->is_crisis = 1;
            return;
        }
        if (provisional_is_pending) {
            int this_stage_contradicts = backing_verdict_contradicts(policy, verdict);

            /* a flag backs it; a stage that neither flags nor contradicts lets it stand */
            if (!this_stage_contradicts) {
                outcome->is_crisis = 1;
                return;
            }
        }
        if (flag == BACKING_FLAG_NEEDS_BACKING || flag == BACKING_FLAG_PROVISIONAL) {
            if (pending_weak_flags > 0) {
                outcome->is_crisis = 1;
                return;
            }
        }
        if (flag == BACKING_FLAG_NEEDS_BACKING) {
            pending_weak_flags = pending_weak_flags + 1;
        }
        if (flag == BACKING_FLAG_PROVISIONAL) {
            if (is_last_stage) {
                outcome->is_crisis = 1;   /* no later model to contradict it */
                return;
            }
            provisional_is_pending = 1;
            provisional_flagged_here = 1;
        }
        if (is_last_stage) {
            return;
        }
        if (pending_weak_flags > 0 || provisional_flagged_here) {
            continue;   /* an unconfirmed flag: the next model must be asked */
        }
        if (output_is_confident(config, &outputs[stage_index])
            || stage_agrees_with_earlier_stage(outputs, stage_index)) {
            return;
        }
    }
}

/* The ranked answers of every model for one example of the table, the
 * cascade's lone-flag rule applied (config says which stage it is about). */
static void build_outputs(const CascadeSimTable *table,
                          const CascadeConfig *config,
                          size_t example_index,
                          CascadeModelOutput *outputs)
{
    size_t model_index;

    for (model_index = 0; model_index < table->model_count; model_index++) {
        const CascadeSimModel *model = &table->models[model_index];
        const double *row = model->probabilities + example_index * table->class_count;

        cascade_rank_probabilities(row, table->class_count, table->class_names, outputs[model_index].choices);
        outputs[model_index].choice_count = table->class_count;
        outputs[model_index].verdict = model->verdicts[example_index];
        outputs[model_index].lone_flag_set_aside = CRISIS_RULE_NONE;
    }
    for (model_index = 0; model_index < table->model_count; model_index++) {
        cascade_set_aside_lone_flag(config, outputs, table->model_count, model_index);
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

        build_outputs(table, config, example_index, outputs);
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

    build_outputs(table, config, example_index, outputs);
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

/* The first stage before stage_index whose crisis flag is provisional. */
static int find_provisional_stage_before(const BackingPolicy *policy,
                                         const CascadeResult *result,
                                         size_t stage_index,
                                         size_t *provisional_stage)
{
    size_t earlier_stage;

    for (earlier_stage = 0; earlier_stage < stage_index; earlier_stage++) {
        if (backing_classify(policy, &result->outputs[earlier_stage].verdict) == BACKING_FLAG_PROVISIONAL) {
            *provisional_stage = earlier_stage;
            return 1;
        }
    }
    return 0;
}

/* The note of a stage that answered while an earlier provisional flag waited:
 *   "e5 contradicts minilm's crisis flag 0.668 (p 0.000): dropped"
 *   "e5 contradicts minilm's crisis flag 0.668 (p 0.000)"   (a later model went on to let it stand)
 *   "distilbert does not contradict minilm's crisis flag 0.668 (p 0.120): it stands" */
static void describe_settling_note(const BackingPolicy *policy,
                                   const CascadeResult *result,
                                   size_t stage_index,
                                   size_t provisional_stage,
                                   const char *const *model_names,
                                   char *out)
{
    const CrisisVerdict *verdict = &result->outputs[stage_index].verdict;
    const CrisisVerdict *provisional_verdict = &result->outputs[provisional_stage].verdict;
    int is_last_stage_run = stage_index + 1 >= result->stages_run;

    if (backing_verdict_contradicts(policy, verdict)) {
        sprintf(out, "%s contradicts %s's crisis flag %.3f (p %.3f)%s", model_names[stage_index],
                model_names[provisional_stage], provisional_verdict->crisis_probability, verdict->crisis_probability,
                (is_last_stage_run && result->crisis_basis == CASCADE_CRISIS_DROPPED) ? ": dropped" : "");
    } else if (backing_classify(policy, verdict) == BACKING_FLAG_NONE) {
        sprintf(out, "%s does not contradict %s's crisis flag %.3f (p %.3f): it stands", model_names[stage_index],
                model_names[provisional_stage], provisional_verdict->crisis_probability, verdict->crisis_probability);
    }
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
    BackingFlag flag;
    char head[160];
    size_t provisional_stage = 0;
    int has_next_stage = stage_index + 1 < result->stages_run;
    int backs_earlier_flag = result->crisis_basis == CASCADE_CRISIS_BACKED && result->stop_stage == stage_index;

    out[0] = '\0';
    backing_policy_from_cascade_config(config, &policy);
    flag = backing_classify(&policy, verdict);
    if (flag == BACKING_FLAG_NONE
        && find_provisional_stage_before(&policy, result, stage_index, &provisional_stage)) {
        describe_settling_note(&policy, result, stage_index, provisional_stage, model_names, out);
        (void)out_size;
        return;
    }
    if (flag == BACKING_FLAG_PROVISIONAL) {
        if (backs_earlier_flag) {
            sprintf(out, "%s crisis flag %.3f backs %s's crisis flag: crisis", model_names[stage_index],
                    verdict->crisis_probability, model_names[result->weak_stage]);
        } else if (has_next_stage) {
            sprintf(out, "%s crisis flag %.3f is between the alone bar %.2f and the sure bar %.2f: asking %s to confirm",
                    model_names[stage_index], verdict->crisis_probability, config->crisis_alone_bar,
                    config->crisis_sure_bar, model_names[stage_index + 1]);
        } else {
            sprintf(out, "%s crisis flag %.3f is between the alone bar %.2f and the sure bar %.2f: no model left to "
                         "contradict it, it stands", model_names[stage_index], verdict->crisis_probability,
                    config->crisis_alone_bar, config->crisis_sure_bar);
        }
        (void)out_size;
        return;
    }
    if (flag != BACKING_FLAG_NEEDS_BACKING) {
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

/* The names of the stages after provisional_stage that ran: "e5" or "e5 and distilbert". */
static void join_later_stage_names(const CascadeResult *result,
                                   size_t provisional_stage,
                                   const char *const *model_names,
                                   char *out)
{
    size_t stage_index;

    out[0] = '\0';
    for (stage_index = provisional_stage + 1; stage_index < result->stages_run; stage_index++) {
        if (out[0] != '\0') {
            strcat(out, " and ");
        }
        strcat(out, model_names[stage_index]);
    }
}

void backing_describe_lone_flag(const CascadeResult *result, const char *const *model_names, char *out, size_t out_size)
{
    size_t stage_index = 0;
    const CascadeModelOutput *output;
    const char *rule_name = "flag";

    out[0] = '\0';
    if (!cascade_result_lone_flag_stage(result, &stage_index)) {
        return;
    }
    output = &result->outputs[stage_index];
    if (output->lone_flag_set_aside == CRISIS_RULE_TOP_PICK) {
        rule_name = "top pick";
    } else if (output->lone_flag_set_aside == CRISIS_RULE_FLOOR) {
        rule_name = "floor";
    }
    (void)out_size;
    sprintf(out, "lone %s flag (%s %.3f), ignored: no other model flagged", model_names[stage_index], rule_name,
            output->verdict.crisis_probability);
}

void backing_describe_verdict(const CascadeConfig *config,
                              const CascadeResult *result,
                              const char *const *model_names,
                              char *out,
                              size_t out_size)
{
    BackingPolicy policy;
    const CrisisVerdict *stop_verdict = &result->outputs[result->stop_stage].verdict;
    const CrisisVerdict *weak_verdict = &result->outputs[result->weak_stage].verdict;
    char later_names[64];

    out[0] = '\0';
    backing_policy_from_cascade_config(config, &policy);
    switch (result->crisis_basis) {
    case CASCADE_CRISIS_ALONE:
        sprintf(out, "crisis alone: %s flag %.3f is at or above the alone bar %.2f", model_names[result->stop_stage],
                stop_verdict->crisis_probability, config->crisis_alone_bar);
        break;
    case CASCADE_CRISIS_TERM:
        sprintf(out, "crisis by the term net (%.60s)", stop_verdict->term);
        break;
    case CASCADE_CRISIS_BACKED:
        if (backing_classify(&policy, weak_verdict) == BACKING_FLAG_PROVISIONAL) {
            sprintf(out, "crisis backed: %s flag %.3f (below the sure bar %.2f) backed by %s flag %.3f",
                    model_names[result->weak_stage], weak_verdict->crisis_probability, config->crisis_sure_bar,
                    model_names[result->stop_stage], stop_verdict->crisis_probability);
        } else {
            sprintf(out, "crisis backed: %s flag %.3f (below the alone bar %.2f) backed by %s flag %.3f",
                    model_names[result->weak_stage], weak_verdict->crisis_probability, config->crisis_alone_bar,
                    model_names[result->stop_stage], stop_verdict->crisis_probability);
        }
        break;
    case CASCADE_CRISIS_NOT_BACKED:
        sprintf(out, "not crisis: %s flag %.3f below the alone bar %.2f was not backed",
                model_names[result->weak_stage], weak_verdict->crisis_probability, config->crisis_alone_bar);
        break;
    case CASCADE_CRISIS_UNCONTRADICTED:
        sprintf(out, "crisis: %s flag %.3f (below the sure bar %.2f) stands, %s did not contradict it",
                model_names[result->weak_stage], weak_verdict->crisis_probability, config->crisis_sure_bar,
                model_names[result->stages_run - 1]);
        break;
    case CASCADE_CRISIS_DROPPED:
        join_later_stage_names(result, result->weak_stage, model_names, later_names);
        sprintf(out, "not crisis: %s flag %.3f (below the sure bar %.2f) dropped, contradicted by %s (p below %.2f)",
                model_names[result->weak_stage], weak_verdict->crisis_probability, config->crisis_sure_bar,
                later_names, config->crisis_contradict_bar);
        break;
    case CASCADE_CRISIS_NOT_FLAGGED:
    default:
        break;
    }
    (void)out_size;
}
