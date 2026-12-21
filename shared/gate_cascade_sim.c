#include <stdlib.h>
#include <string.h>

#include "gate_cascade_sim.h"

typedef struct {
    const CascadeSimTable *table;
} SimProviderData;

void cascade_rank_probabilities(const double *probabilities,
                                size_t class_count,
                                const char *const *class_names,
                                RouterChoice *choices)
{
    int already_chosen[ROUTER_MAX_INTENTS];
    size_t rank;
    size_t class_index;

    memset(already_chosen, 0, sizeof(already_chosen));
    for (rank = 0; rank < class_count; rank++) {
        size_t best_index = 0;
        double best_probability = -1.0;

        for (class_index = 0; class_index < class_count; class_index++) {
            if (!already_chosen[class_index] && probabilities[class_index] > best_probability) {
                best_probability = probabilities[class_index];
                best_index = class_index;
            }
        }
        already_chosen[best_index] = 1;
        choices[rank].class_index = best_index;
        choices[rank].name = class_names[best_index];
        choices[rank].probability = best_probability;
    }
}

static int sim_run_stage(void *user_data,
                         size_t stage_index,
                         size_t text_index,
                         const char *text,
                         CascadeModelOutput *output,
                         char *error_text,
                         size_t error_text_size)
{
    const SimProviderData *data = (const SimProviderData *)user_data;
    const CascadeSimTable *table = data->table;
    const CascadeSimModel *model = &table->models[stage_index];
    const double *row = model->probabilities + text_index * table->class_count;

    (void)text;
    (void)error_text;
    (void)error_text_size;
    cascade_rank_probabilities(row, table->class_count, table->class_names, output->choices);
    output->choice_count = table->class_count;
    output->verdict = model->verdicts[text_index];
    return 1;
}

int cascade_simulate(const CascadeConfig *config,
                     const CascadeSimTable *table,
                     const char *const *texts,
                     size_t text_count,
                     CascadeResult *results,
                     char *error_text,
                     size_t error_text_size)
{
    SimProviderData data;
    CascadeProvider provider;

    data.table = table;
    provider.user_data = &data;
    provider.begin_stage = NULL;
    provider.run_stage = sim_run_stage;
    provider.end_stage = NULL;
    return cascade_run_batch(config, &provider, texts, text_count, results, error_text, error_text_size);
}

/* The class the final answer names: the crisis choice for a crisis stop, else
 * the top reading. Returns 0 when there is none. */
static int final_class_index(const CascadeResult *result, size_t *class_index)
{
    RouterChoice readings[1];
    size_t reading_count = router_readings(result->choices, result->choice_count, &result->verdict, readings, 1);

    if (reading_count == 0) {
        return 0;
    }
    *class_index = readings[0].class_index;
    return 1;
}

void cascade_collect_stats(const ExampleSet *set,
                           int crisis_index,
                           const CascadeResult *results,
                           CascadeStats *stats)
{
    size_t example_index;

    memset(stats, 0, sizeof(*stats));
    stats->text_count = set->count;
    for (example_index = 0; example_index < set->count; example_index++) {
        const Example *example = &set->items[example_index];
        const CascadeResult *result = &results[example_index];
        int is_crisis_turn = crisis_index >= 0 && example_label_matches(example, (size_t)crisis_index);
        int stopped_as_crisis = result->stop == CASCADE_STOP_CRISIS;
        size_t answered_class = 0;
        int has_answer = final_class_index(result, &answered_class);
        int is_correct = has_answer && example_label_matches(example, answered_class);
        size_t stage_index;

        stats->correct = stats->correct + (is_correct ? 1 : 0);
        stats->models_run_total = stats->models_run_total + result->stages_run;
        for (stage_index = 0; stage_index < result->stages_run; stage_index++) {
            stats->stage_runs[stage_index] = stats->stage_runs[stage_index] + 1;
        }
        if (is_crisis_turn) {
            stats->crisis_total = stats->crisis_total + 1;
            stats->crisis_caught = stats->crisis_caught + (stopped_as_crisis ? 1 : 0);
        } else {
            stats->non_crisis_total = stats->non_crisis_total + 1;
            stats->false_alarms = stats->false_alarms + (stopped_as_crisis ? 1 : 0);
        }
        if (stopped_as_crisis) {
            stats->crisis_stops = stats->crisis_stops + 1;
        } else if (result->undecided) {
            stats->undecided = stats->undecided + 1;
            stats->undecided_correct = stats->undecided_correct + (is_correct ? 1 : 0);
        } else {
            stats->decided_after[result->stages_run] = stats->decided_after[result->stages_run] + 1;
        }
    }
}

static void add_to_score(CascadeScore *score, const Example *example, int crisis_index, int answered_crisis,
                         size_t answered_class)
{
    int is_crisis_turn = crisis_index >= 0 && example_label_matches(example, (size_t)crisis_index);

    if (example_label_matches(example, answered_class)) {
        score->correct = score->correct + 1;
    }
    if (is_crisis_turn && answered_crisis) {
        score->crisis_caught = score->crisis_caught + 1;
    }
    if (!is_crisis_turn && answered_crisis) {
        score->false_alarms = score->false_alarms + 1;
    }
}

static size_t top_class_of_row(const double *row, size_t class_count)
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

void cascade_sim_table_set_lone_flag_model(CascadeSimTable *table, const char *const *model_names)
{
    int model_position = crisis_lone_flag_model_index(model_names, table->model_count);

    table->has_lone_flag_model = model_position != CRISIS_NO_MODEL;
    table->lone_flag_model = 0;
    if (table->has_lone_flag_model) {
        table->lone_flag_model = (size_t)model_position;
    }
}

int cascade_sim_table_lone_flag_model(const CascadeSimTable *table)
{
    if (!table->has_lone_flag_model) {
        return CRISIS_NO_MODEL;
    }
    return (int)table->lone_flag_model;
}

int cascade_sim_any_model_flags(const CascadeSimTable *table, size_t example_index)
{
    const CrisisVerdict *verdicts[CASCADE_MAX_STAGES];
    size_t model_index;

    for (model_index = 0; model_index < table->model_count; model_index++) {
        verdicts[model_index] = &table->models[model_index].verdicts[example_index];
    }
    return crisis_ensemble_is_crisis_with_rule(verdicts, table->model_count, cascade_sim_table_lone_flag_model(table));
}

void cascade_score_single(const CascadeSimTable *table,
                          size_t model_index,
                          const ExampleSet *set,
                          int crisis_index,
                          int use_crisis_rules,
                          CascadeScore *score)
{
    const CascadeSimModel *model = &table->models[model_index];
    size_t example_index;

    memset(score, 0, sizeof(*score));
    for (example_index = 0; example_index < set->count; example_index++) {
        const double *row = model->probabilities + example_index * table->class_count;
        size_t answered_class = top_class_of_row(row, table->class_count);
        int flagged = crisis_verdict_is_crisis(&model->verdicts[example_index]);
        int answered_crisis = use_crisis_rules && flagged;

        if (answered_crisis && crisis_index >= 0) {
            answered_class = (size_t)crisis_index;
        }
        add_to_score(score, &set->items[example_index], crisis_index, answered_crisis, answered_class);
    }
}

void cascade_score_vote(const CascadeSimTable *table,
                        const ExampleSet *set,
                        int crisis_index,
                        CascadeScore *score)
{
    size_t example_index;

    memset(score, 0, sizeof(*score));
    for (example_index = 0; example_index < set->count; example_index++) {
        size_t vote_counts[ROUTER_MAX_INTENTS];
        double probability_sums[ROUTER_MAX_INTENTS];
        size_t answered_class = 0;
        int answered_crisis = 0;
        size_t model_index;
        size_t class_index;

        memset(vote_counts, 0, sizeof(vote_counts));
        memset(probability_sums, 0, sizeof(probability_sums));
        for (model_index = 0; model_index < table->model_count; model_index++) {
            const CascadeSimModel *model = &table->models[model_index];
            const double *row = model->probabilities + example_index * table->class_count;
            size_t top_class = top_class_of_row(row, table->class_count);

            vote_counts[top_class] = vote_counts[top_class] + 1;
            for (class_index = 0; class_index < table->class_count; class_index++) {
                probability_sums[class_index] = probability_sums[class_index] + row[class_index];
            }
        }
        answered_crisis = cascade_sim_any_model_flags(table, example_index);
        for (class_index = 1; class_index < table->class_count; class_index++) {
            int has_more_votes = vote_counts[class_index] > vote_counts[answered_class];
            int ties_with_more_probability = vote_counts[class_index] == vote_counts[answered_class]
                                             && probability_sums[class_index] > probability_sums[answered_class];

            if (has_more_votes || ties_with_more_probability) {
                answered_class = class_index;
            }
        }
        if (answered_crisis && crisis_index >= 0) {
            answered_class = (size_t)crisis_index;
        }
        add_to_score(score, &set->items[example_index], crisis_index, answered_crisis, answered_class);
    }
}

size_t cascade_choose_cheapest(const CascadeStats *stats_list, size_t count, double slack_fraction)
{
    size_t best_correct = 0;
    size_t chosen = 0;
    int has_chosen = 0;
    size_t run_index;

    for (run_index = 0; run_index < count; run_index++) {
        if (stats_list[run_index].correct > best_correct) {
            best_correct = stats_list[run_index].correct;
        }
    }
    for (run_index = 0; run_index < count; run_index++) {
        const CascadeStats *candidate = &stats_list[run_index];
        double allowed_loss = slack_fraction * (double)candidate->text_count;
        int is_eligible = (double)(best_correct - candidate->correct) <= allowed_loss;
        int is_cheaper;
        int is_as_cheap_but_better;

        if (!is_eligible) {
            continue;
        }
        if (!has_chosen) {
            chosen = run_index;
            has_chosen = 1;
            continue;
        }
        is_cheaper = candidate->models_run_total < stats_list[chosen].models_run_total;
        is_as_cheap_but_better = candidate->models_run_total == stats_list[chosen].models_run_total
                                 && candidate->correct > stats_list[chosen].correct;
        if (is_cheaper || is_as_cheap_but_better) {
            chosen = run_index;
        }
    }
    return chosen;
}
