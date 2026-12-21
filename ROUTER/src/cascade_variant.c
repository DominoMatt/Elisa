#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cascade_variant.h"

#define NAME_PREVIEW_LENGTH 40

int cascade_variant_find_model(const char *name, const char *const *names, size_t name_count)
{
    size_t name_index;

    for (name_index = 0; name_index < name_count; name_index++) {
        if (strcmp(name, names[name_index]) == 0) {
            return (int)name_index;
        }
    }
    return CASCADE_VARIANT_NONE;
}

static int resolve_one_name(const char *option_name,
                            const char *value,
                            const char *const *names,
                            size_t name_count,
                            int *found_index,
                            char *error_text,
                            size_t error_text_size)
{
    *found_index = CASCADE_VARIANT_NONE;
    if (value == NULL) {
        return 1;
    }
    *found_index = cascade_variant_find_model(value, names, name_count);
    if (*found_index == CASCADE_VARIANT_NONE) {
        sprintf(error_text, "%s expects a model name, found \"%.*s\"", option_name, NAME_PREVIEW_LENGTH, value);
        (void)error_text_size;
        return 0;
    }
    return 1;
}

int cascade_variant_resolve(const char *leave_out_name,
                            const char *no_crisis_name,
                            const char *const *names,
                            size_t name_count,
                            CascadeVariant *variant,
                            char *error_text,
                            size_t error_text_size)
{
    size_t name_index;

    memset(variant, 0, sizeof(*variant));
    if (!resolve_one_name("--leave-out", leave_out_name, names, name_count, &variant->leave_out_index, error_text,
                          error_text_size)) {
        return 0;
    }
    if (!resolve_one_name("--no-crisis-from", no_crisis_name, names, name_count, &variant->no_crisis_index,
                          error_text, error_text_size)) {
        return 0;
    }
    if (variant->leave_out_index != CASCADE_VARIANT_NONE && variant->leave_out_index == variant->no_crisis_index) {
        sprintf(error_text, "--leave-out and --no-crisis-from name the same model (%.*s): that model is not in the cascade",
                NAME_PREVIEW_LENGTH, leave_out_name);
        return 0;
    }
    for (name_index = 0; name_index < name_count; name_index++) {
        int is_left_out = (int)name_index == variant->leave_out_index;

        if (is_left_out) {
            continue;
        }
        if (variant->stage_count >= CASCADE_MAX_STAGES) {
            sprintf(error_text, "more models than the cascade has stages (%d)", CASCADE_MAX_STAGES);
            return 0;
        }
        variant->stage_model_index[variant->stage_count] = name_index;
        variant->stage_count = variant->stage_count + 1;
    }
    return 1;
}

int cascade_variant_is_active(const CascadeVariant *variant)
{
    return variant->leave_out_index != CASCADE_VARIANT_NONE || variant->no_crisis_index != CASCADE_VARIANT_NONE;
}

CrisisVerdict *cascade_variant_neutralise(const CrisisVerdict *verdicts, size_t count)
{
    CrisisVerdict *copies = (CrisisVerdict *)malloc((count + 1) * sizeof(CrisisVerdict));
    size_t verdict_index;

    if (copies == NULL) {
        return NULL;
    }
    for (verdict_index = 0; verdict_index < count; verdict_index++) {
        copies[verdict_index] = verdicts[verdict_index];
        copies[verdict_index].model_rule = CRISIS_RULE_NONE;
        copies[verdict_index].term[0] = '\0';
    }
    return copies;
}

void cascade_variant_build_table(const CascadeVariant *variant,
                                 const CascadeSimTable *full,
                                 const CrisisVerdict *neutral_verdicts,
                                 CascadeSimTable *out)
{
    size_t stage_index;

    memset(out, 0, sizeof(*out));
    for (stage_index = 0; stage_index < variant->stage_count; stage_index++) {
        size_t model_index = variant->stage_model_index[stage_index];

        out->models[stage_index] = full->models[model_index];
        if ((int)model_index == variant->no_crisis_index && neutral_verdicts != NULL) {
            out->models[stage_index].verdicts = neutral_verdicts;
        }
    }
    out->model_count = variant->stage_count;
    out->class_count = full->class_count;
    out->class_names = full->class_names;
}
