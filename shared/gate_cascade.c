#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "gate_backing.h"
#include "gate_cascade.h"

#define CASCADE_CONFIG_LINE_SIZE 256
#define CASCADE_CONFIG_NAME "cascade"

void cascade_default_config(CascadeConfig *config)
{
    config->stage_count = CASCADE_MAX_STAGES;
    config->confidence_threshold = CASCADE_DEFAULT_CONFIDENCE;
    config->margin_threshold = CASCADE_DEFAULT_MARGIN;
    config->crisis_alone_bar = CASCADE_DEFAULT_CRISIS_ALONE_BAR;
    config->crisis_sure_bar = CASCADE_DEFAULT_CRISIS_SURE_BAR;
    config->crisis_contradict_bar = CASCADE_DEFAULT_CRISIS_CONTRADICT_BAR;
    config->has_lone_flag_stage = 0;
    config->lone_flag_stage = 0;
}

void cascade_config_set_lone_flag_stage(CascadeConfig *config, const char *const *stage_names, size_t stage_count)
{
    int stage_position = crisis_lone_flag_model_index(stage_names, stage_count);

    config->has_lone_flag_stage = stage_position != CRISIS_NO_MODEL;
    config->lone_flag_stage = 0;
    if (config->has_lone_flag_stage) {
        config->lone_flag_stage = (size_t)stage_position;
    }
}

int cascade_lone_flag_stage(const CascadeConfig *config)
{
    if (!config->has_lone_flag_stage) {
        return CRISIS_NO_MODEL;
    }
    return (int)config->lone_flag_stage;
}

int cascade_flag_is_lone_ignored(const CascadeConfig *config,
                                 const CascadeModelOutput *outputs,
                                 size_t output_count,
                                 size_t stage_index)
{
    const CrisisVerdict *verdicts[CASCADE_MAX_STAGES];
    size_t verdict_index;

    for (verdict_index = 0; verdict_index < output_count && verdict_index < CASCADE_MAX_STAGES; verdict_index++) {
        verdicts[verdict_index] = &outputs[verdict_index].verdict;
    }
    return crisis_flag_is_lone_ignored(verdicts, verdict_index, stage_index, cascade_lone_flag_stage(config));
}

int cascade_set_aside_lone_flag(const CascadeConfig *config,
                                CascadeModelOutput *outputs,
                                size_t output_count,
                                size_t stage_index)
{
    CascadeModelOutput *output = &outputs[stage_index];
    int flag_is_lone = cascade_flag_is_lone_ignored(config, outputs, output_count, stage_index);

    output->lone_flag_set_aside = CRISIS_RULE_NONE;
    if (!flag_is_lone) {
        return 0;
    }
    output->lone_flag_set_aside = output->verdict.model_rule;
    output->verdict.model_rule = CRISIS_RULE_NONE;
    return 1;
}

int cascade_result_lone_flag_stage(const CascadeResult *result, size_t *stage_index)
{
    size_t stage;

    for (stage = 0; stage < result->stages_run; stage++) {
        if (result->outputs[stage].lone_flag_set_aside != CRISIS_RULE_NONE) {
            *stage_index = stage;
            return 1;
        }
    }
    return 0;
}

const char *cascade_stop_name(CascadeStop stop)
{
    switch (stop) {
    case CASCADE_STOP_CRISIS:
        return "crisis";
    case CASCADE_STOP_CONFIDENT:
        return "confident";
    case CASCADE_STOP_AGREE:
        return "agree";
    case CASCADE_STOP_UNDECIDED:
    default:
        return "undecided";
    }
}

/* ------------------------------------------------------------------ */
/* The thresholds file                                                  */
/* ------------------------------------------------------------------ */

static int parse_threshold_line(const char *line, const char *file_name, int line_number,
                                CascadeConfig *config, int *found_confidence, int *found_margin,
                                char *error_text, size_t error_text_size)
{
    char key[CASCADE_CONFIG_LINE_SIZE];
    char value_text[CASCADE_CONFIG_LINE_SIZE];
    char extra[CASCADE_CONFIG_LINE_SIZE];
    double value = 0.0;
    int field_count = sscanf(line, "%255s %255s %255s", key, value_text, extra);

    if (field_count != 2) {
        file_util_set_error(error_text, error_text_size, file_name, line_number,
                            "expected a name and one number, like \"confidence 0.70\"");
        return 0;
    }
    if (!file_util_parse_double(value_text, &value) || value < 0.0 || value > 1.0) {
        file_util_set_error(error_text, error_text_size, file_name, line_number,
                            "expected a number from 0 to 1");
        return 0;
    }
    if (strcmp(key, CASCADE_CONFIG_CONFIDENCE_KEY) == 0) {
        config->confidence_threshold = value;
        *found_confidence = 1;
        return 1;
    }
    if (strcmp(key, CASCADE_CONFIG_MARGIN_KEY) == 0) {
        config->margin_threshold = value;
        *found_margin = 1;
        return 1;
    }
    if (strcmp(key, CASCADE_CONFIG_CRISIS_BAR_KEY) == 0) {
        config->crisis_alone_bar = value;
        return 1;
    }
    if (strcmp(key, CASCADE_CONFIG_CRISIS_SURE_BAR_KEY) == 0) {
        config->crisis_sure_bar = value;
        return 1;
    }
    if (strcmp(key, CASCADE_CONFIG_CRISIS_CONTRADICT_BAR_KEY) == 0) {
        config->crisis_contradict_bar = value;
        return 1;
    }
    file_util_set_error(error_text, error_text_size, file_name, line_number,
                        "expected \"confidence\", \"margin\", \"crisis_alone_bar\", \"crisis_sure_bar\" or "
                        "\"crisis_contradict_bar\"");
    return 0;
}

int cascade_config_parse(const char *text,
                         const char *file_name,
                         CascadeConfig *config,
                         char *error_text,
                         size_t error_text_size)
{
    char line[CASCADE_CONFIG_LINE_SIZE];
    size_t position = 0;
    int line_number = 0;
    int found_confidence = 0;
    int found_margin = 0;

    cascade_default_config(config);
    while (file_util_next_line(text, &position, line, sizeof(line))) {
        char *trimmed;

        line_number = line_number + 1;
        trimmed = file_util_trim(line);
        if (trimmed[0] == '\0' || trimmed[0] == '#') {
            continue;
        }
        if (!parse_threshold_line(trimmed, file_name, line_number, config, &found_confidence, &found_margin,
                                  error_text, error_text_size)) {
            return 0;
        }
    }
    if (!found_confidence || !found_margin) {
        file_util_set_error(error_text, error_text_size, file_name, 0,
                            "expected both a \"confidence\" line and a \"margin\" line");
        return 0;
    }
    return 1;
}

int cascade_config_load(const char *path, CascadeConfig *config, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    int parsed;

    if (text == NULL) {
        return 0;
    }
    parsed = cascade_config_parse(text, path, config, error_text, error_text_size);
    free(text);
    return parsed;
}

int cascade_config_save(const char *path,
                        const CascadeConfig *config,
                        const char *header_comment,
                        char *error_text,
                        size_t error_text_size)
{
    FILE *file = fopen(path, "wb");
    const char *position = header_comment;

    if (file == NULL) {
        file_util_set_error(error_text, error_text_size, path, 0, "cannot write the file");
        return 0;
    }
    while (*position != '\0') {
        const char *line_end = strchr(position, '\n');
        size_t line_length = line_end == NULL ? strlen(position) : (size_t)(line_end - position);

        fprintf(file, "# %.*s\n", (int)line_length, position);
        if (line_end == NULL) {
            break;
        }
        position = line_end + 1;
    }
    fprintf(file, "%s %.2f\n", CASCADE_CONFIG_CONFIDENCE_KEY, config->confidence_threshold);
    fprintf(file, "%s %.2f\n", CASCADE_CONFIG_MARGIN_KEY, config->margin_threshold);
    if (fclose(file) != 0) {
        file_util_set_error(error_text, error_text_size, path, 0, "cannot write the file");
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Averaging                                                            */
/* ------------------------------------------------------------------ */

size_t cascade_average_choices(const CascadeModelOutput *outputs,
                               size_t output_count,
                               RouterChoice *choices,
                               size_t capacity)
{
    double probability_sums[ROUTER_MAX_INTENTS];
    const char *class_names[ROUTER_MAX_INTENTS];
    int class_is_present[ROUTER_MAX_INTENTS];
    int already_chosen[ROUTER_MAX_INTENTS];
    size_t present_count = 0;
    size_t written_count = 0;
    size_t output_index;
    size_t choice_index;
    size_t class_index;

    memset(probability_sums, 0, sizeof(probability_sums));
    memset(class_names, 0, sizeof(class_names));
    memset(class_is_present, 0, sizeof(class_is_present));
    memset(already_chosen, 0, sizeof(already_chosen));
    if (output_count == 0) {
        return 0;
    }
    for (output_index = 0; output_index < output_count; output_index++) {
        const CascadeModelOutput *output = &outputs[output_index];

        for (choice_index = 0; choice_index < output->choice_count; choice_index++) {
            const RouterChoice *choice = &output->choices[choice_index];

            probability_sums[choice->class_index] = probability_sums[choice->class_index] + choice->probability;
            class_names[choice->class_index] = choice->name;
            if (!class_is_present[choice->class_index]) {
                class_is_present[choice->class_index] = 1;
                present_count = present_count + 1;
            }
        }
    }
    while (written_count < capacity && written_count < present_count) {
        size_t best_index = 0;
        double best_sum = -1.0;

        for (class_index = 0; class_index < ROUTER_MAX_INTENTS; class_index++) {
            int is_candidate = class_is_present[class_index] && !already_chosen[class_index];

            if (is_candidate && probability_sums[class_index] > best_sum) {
                best_sum = probability_sums[class_index];
                best_index = class_index;
            }
        }
        already_chosen[best_index] = 1;
        choices[written_count].class_index = best_index;
        choices[written_count].name = class_names[best_index];
        choices[written_count].probability = best_sum / (double)output_count;
        written_count = written_count + 1;
    }
    return written_count;
}

/* ------------------------------------------------------------------ */
/* The stopping rules                                                   */
/* ------------------------------------------------------------------ */

size_t cascade_stage_readings(const CascadeModelOutput *output, RouterChoice *readings, size_t capacity)
{
    size_t reading_count = 0;
    size_t rank;

    for (rank = 0; rank < output->choice_count && reading_count < capacity; rank++) {
        const RouterChoice *choice = &output->choices[rank];
        int choice_is_crisis = choice->name != NULL && strcmp(choice->name, CRISIS_INTENT_NAME) == 0;
        int stage_has_flag = output->verdict.model_rule != CRISIS_RULE_NONE;
        int stage_flag_was_ignored = output->lone_flag_set_aside != CRISIS_RULE_NONE;
        int crisis_is_set_aside = stage_has_flag || stage_flag_was_ignored;

        /* A flag's crisis is set aside, and so is the crisis of a lone flag that was ignored: it counts for
         * nothing, neither as a flag nor as confidence. The readings left are not renormalised. A crisis
         * runner-up no model flagged must still narrow the margin and keep the cascade going. */
        if (choice_is_crisis && crisis_is_set_aside) {
            continue;
        }
        readings[reading_count] = *choice;
        reading_count = reading_count + 1;
    }
    return reading_count;
}

static int output_is_confident(const CascadeConfig *config, const CascadeModelOutput *output)
{
    RouterChoice readings[ROUTER_MAX_INTENTS];
    size_t reading_count = cascade_stage_readings(output, readings, ROUTER_MAX_INTENTS);
    double top_probability;
    double second_probability = 0.0;
    double margin;

    if (reading_count == 0) {
        return 0;
    }
    top_probability = readings[0].probability;
    if (reading_count > 1) {
        second_probability = readings[1].probability;
    }
    margin = top_probability - second_probability;
    if (top_probability < config->confidence_threshold) {
        return 0;
    }
    return margin >= config->margin_threshold;
}

/* The earlier stage whose top intent equals the top intent of stage_index,
 * or stage_index itself when there is none. The top of stage_index is its top
 * reading (the crisis class is not one: its flag was not counted). An earlier
 * stage is compared by its raw top: one whose top is crisis, a flag that is
 * still open, agrees with nothing, so the cascade asks the next model before
 * it dismisses that flag. */
static size_t find_agreeing_stage(const CascadeResult *result, size_t stage_index)
{
    RouterChoice stage_readings[ROUTER_MAX_INTENTS];
    size_t earlier_stage;

    /* A stage whose lone flag was ignored has only leftover readings (often a few percent): they settle nothing,
     * so they must not agree with an earlier model either. */
    if (result->outputs[stage_index].lone_flag_set_aside != CRISIS_RULE_NONE) {
        return stage_index;
    }
    if (cascade_stage_readings(&result->outputs[stage_index], stage_readings, ROUTER_MAX_INTENTS) == 0) {
        return stage_index;
    }
    for (earlier_stage = 0; earlier_stage < stage_index; earlier_stage++) {
        const CascadeModelOutput *earlier = &result->outputs[earlier_stage];

        if (earlier->choice_count == 0) {
            continue;
        }
        if (earlier->choices[0].class_index == stage_readings[0].class_index) {
            return earlier_stage;
        }
    }
    return stage_index;
}

static void copy_choices(const CascadeModelOutput *output, CascadeResult *result)
{
    size_t choice_index;

    for (choice_index = 0; choice_index < output->choice_count; choice_index++) {
        result->choices[choice_index] = output->choices[choice_index];
    }
    result->choice_count = output->choice_count;
}

/* The earlier stage whose crisis flag is below the alone bar (needs backing),
 * if any. Returns 1 and sets weak_stage when there is one. */
static int find_earlier_weak_stage(const BackingPolicy *policy,
                                   const CascadeResult *result,
                                   size_t stage_index,
                                   size_t *weak_stage)
{
    size_t earlier_stage;

    for (earlier_stage = 0; earlier_stage < stage_index; earlier_stage++) {
        BackingFlag earlier_flag = backing_classify(policy, &result->outputs[earlier_stage].verdict);

        if (earlier_flag == BACKING_FLAG_NEEDS_BACKING) {
            *weak_stage = earlier_stage;
            return 1;
        }
    }
    return 0;
}

/* The earlier stage whose crisis flag is provisional (from the alone bar up
 * to the sure bar), if any. Returns 1 and sets provisional_stage when there is one. */
static int find_earlier_provisional_stage(const BackingPolicy *policy,
                                          const CascadeResult *result,
                                          size_t stage_index,
                                          size_t *provisional_stage)
{
    size_t earlier_stage;

    for (earlier_stage = 0; earlier_stage < stage_index; earlier_stage++) {
        BackingFlag earlier_flag = backing_classify(policy, &result->outputs[earlier_stage].verdict);

        if (earlier_flag == BACKING_FLAG_PROVISIONAL) {
            *provisional_stage = earlier_stage;
            return 1;
        }
    }
    return 0;
}

/* Stops the cascade with a crisis whose flag is the one of flagged_stage. */
static void stop_with_crisis(CascadeResult *result, size_t flagged_stage, CascadeCrisisBasis basis)
{
    const CascadeModelOutput *flagged_output = &result->outputs[flagged_stage];

    result->crisis_basis = basis;
    result->stop = CASCADE_STOP_CRISIS;
    result->stop_stage = flagged_stage;
    result->verdict = flagged_output->verdict;
    copy_choices(flagged_output, result);
}

/* An earlier provisional flag is waiting for the answer of stage_index.
 * Returns 1 when the turn is a crisis now (a flag backs it, or this model
 * does not contradict it). Returns 0 when this model contradicts it: the
 * flag is dropped for now (crisis_basis DROPPED) and the ordinary rules go
 * on; a later model that does not contradict still lets it stand. */
static int provisional_flag_is_settled(const BackingPolicy *policy,
                                       CascadeResult *result,
                                       size_t stage_index,
                                       size_t provisional_stage,
                                       BackingFlag flag)
{
    const CrisisVerdict *verdict = &result->outputs[stage_index].verdict;

    result->weak_stage = provisional_stage;
    if (flag != BACKING_FLAG_NONE) {
        stop_with_crisis(result, stage_index, CASCADE_CRISIS_BACKED);
        return 1;
    }
    if (!backing_verdict_contradicts(policy, verdict)) {
        stop_with_crisis(result, provisional_stage, CASCADE_CRISIS_UNCONTRADICTED);
        return 1;
    }
    result->crisis_basis = CASCADE_CRISIS_DROPPED;
    return 0;
}

/* The crisis part of the stopping rules. Returns 1 when the turn is a crisis
 * (the stop fields are filled); 0 when the other rules go on. A weak flag
 * that nothing backs yet, or a provisional flag the next model has yet to
 * settle, is recorded in result->weak_stage and *weak_flag_is_pending is set:
 * the cascade must not stop on it. */
static int crisis_stops_here(const CascadeConfig *config,
                             CascadeResult *result,
                             size_t stage_index,
                             int *weak_flag_is_pending)
{
    const CascadeModelOutput *output = &result->outputs[stage_index];
    BackingPolicy policy;
    BackingFlag flag;
    size_t weak_stage = 0;
    size_t provisional_stage = 0;
    int has_earlier_weak_flag;
    int has_earlier_provisional_flag;
    int is_last_stage = stage_index + 1 >= config->stage_count;

    backing_policy_from_cascade_config(config, &policy);
    flag = backing_classify(&policy, &output->verdict);
    has_earlier_weak_flag = find_earlier_weak_stage(&policy, result, stage_index, &weak_stage);
    has_earlier_provisional_flag = find_earlier_provisional_stage(&policy, result, stage_index, &provisional_stage);
    *weak_flag_is_pending = has_earlier_weak_flag;
    if (has_earlier_weak_flag) {
        result->weak_stage = weak_stage;
        result->crisis_basis = CASCADE_CRISIS_NOT_BACKED;
    }
    if (flag == BACKING_FLAG_ALONE) {
        result->crisis_basis = output->verdict.term[0] != '\0' ? CASCADE_CRISIS_TERM : CASCADE_CRISIS_ALONE;
        result->stop = CASCADE_STOP_CRISIS;
        copy_choices(output, result);
        return 1;
    }
    if (has_earlier_provisional_flag
        && provisional_flag_is_settled(&policy, result, stage_index, provisional_stage, flag)) {
        return 1;
    }
    if (flag == BACKING_FLAG_NONE) {
        return 0;
    }
    if (has_earlier_weak_flag) {
        result->crisis_basis = CASCADE_CRISIS_BACKED;
        result->stop = CASCADE_STOP_CRISIS;
        copy_choices(output, result);
        return 1;
    }
    if (flag == BACKING_FLAG_PROVISIONAL) {
        if (is_last_stage) {
            result->crisis_basis = CASCADE_CRISIS_ALONE;   /* no later model is left to contradict it */
            result->stop = CASCADE_STOP_CRISIS;
            copy_choices(output, result);
            return 1;
        }
        result->weak_stage = stage_index;
        *weak_flag_is_pending = 1;
        return 0;
    }
    result->weak_stage = stage_index;
    result->crisis_basis = CASCADE_CRISIS_NOT_BACKED;
    *weak_flag_is_pending = 1;
    return 0;
}

/* Ranks the choices from the average of the two agreeing stages only, so the
 * intent they agree on is first. A third stage that disagreed must not outvote
 * the pair. Returns the number of choices written. */
static size_t average_agreeing_pair(CascadeResult *result, size_t agreeing_stage, size_t stage_index)
{
    CascadeModelOutput pair[2];

    pair[0] = result->outputs[agreeing_stage];
    pair[1] = result->outputs[stage_index];
    return cascade_average_choices(pair, 2, result->choices, ROUTER_MAX_INTENTS);
}

/* Called after stage_index has answered. Returns 1 and fills the result's
 * stop fields when the cascade ends here. */
static int stop_after_stage(const CascadeConfig *config, CascadeResult *result, size_t stage_index)
{
    const CascadeModelOutput *output = &result->outputs[stage_index];
    int is_last_stage = stage_index + 1 >= config->stage_count;
    int weak_flag_is_pending = 0;
    size_t agreeing_stage;

    result->stop_stage = stage_index;
    result->verdict = output->verdict;
    if (crisis_stops_here(config, result, stage_index, &weak_flag_is_pending)) {
        return 1;
    }
    if (weak_flag_is_pending && !is_last_stage) {
        return 0;   /* an unbacked flag: the next model must be asked */
    }
    if (weak_flag_is_pending) {
        /* the turn is not a crisis: this stage's own flag must not read as one */
        result->verdict.model_rule = CRISIS_RULE_NONE;
    }
    if (output_is_confident(config, output)) {
        result->stop = CASCADE_STOP_CONFIDENT;
        copy_choices(output, result);
        return 1;
    }
    agreeing_stage = find_agreeing_stage(result, stage_index);
    if (agreeing_stage != stage_index) {
        result->stop = CASCADE_STOP_AGREE;
        result->agree_stage = agreeing_stage;
        result->choice_count = average_agreeing_pair(result, agreeing_stage, stage_index);
        return 1;
    }
    if (is_last_stage) {
        result->stop = CASCADE_STOP_UNDECIDED;
        result->undecided = 1;
        result->choice_count = cascade_average_choices(result->outputs, stage_index + 1, result->choices,
                                                       ROUTER_MAX_INTENTS);
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Running                                                              */
/* ------------------------------------------------------------------ */

int cascade_run_batch(const CascadeConfig *config,
                      const CascadeProvider *provider,
                      const char *const *texts,
                      size_t text_count,
                      CascadeResult *results,
                      char *error_text,
                      size_t error_text_size)
{
    unsigned char *is_finished;
    size_t text_index;
    size_t stage_index;

    if (config->stage_count == 0 || config->stage_count > CASCADE_MAX_STAGES) {
        file_util_set_error(error_text, error_text_size, CASCADE_CONFIG_NAME, 0,
                            "the stage count must be from 1 to the maximum");
        return 0;
    }
    is_finished = (unsigned char *)calloc(text_count + 1, 1);
    if (is_finished == NULL) {
        file_util_set_error(error_text, error_text_size, CASCADE_CONFIG_NAME, 0, "out of memory");
        return 0;
    }
    for (text_index = 0; text_index < text_count; text_index++) {
        memset(&results[text_index], 0, sizeof(results[text_index]));
    }
    for (stage_index = 0; stage_index < config->stage_count; stage_index++) {
        size_t waiting_count = 0;

        for (text_index = 0; text_index < text_count; text_index++) {
            if (!is_finished[text_index]) {
                waiting_count = waiting_count + 1;
            }
        }
        if (waiting_count == 0) {
            break;
        }
        if (provider->begin_stage != NULL) {
            if (!provider->begin_stage(provider->user_data, stage_index, error_text, error_text_size)) {
                free(is_finished);
                return 0;
            }
        }
        for (text_index = 0; text_index < text_count; text_index++) {
            CascadeResult *result = &results[text_index];
            int answered;

            if (is_finished[text_index]) {
                continue;
            }
            answered = provider->run_stage(provider->user_data, stage_index, text_index, texts[text_index],
                                           &result->outputs[stage_index], error_text, error_text_size);
            if (!answered) {
                if (provider->end_stage != NULL) {
                    provider->end_stage(provider->user_data, stage_index);
                }
                free(is_finished);
                return 0;
            }
            result->stages_run = stage_index + 1;
            cascade_set_aside_lone_flag(config, result->outputs, result->stages_run, stage_index);
            is_finished[text_index] = (unsigned char)stop_after_stage(config, result, stage_index);
        }
        if (provider->end_stage != NULL) {
            provider->end_stage(provider->user_data, stage_index);
        }
    }
    free(is_finished);
    return 1;
}
