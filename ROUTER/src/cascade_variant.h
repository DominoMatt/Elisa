/* The two measurement variants of router cascadeeval, kept apart from main.c
 * so the tests can reach them without a model:
 *
 *   --leave-out NAME        the table of the cascade has the other models only,
 *                           in their usual order.
 *   --no-crisis-from NAME   that model still routes, but its crisis verdict
 *                           never counts (see cascade_variant_neutralise).
 *
 * Both can be given together when they name different models. */
#ifndef CASCADE_VARIANT_H
#define CASCADE_VARIANT_H

#include <stddef.h>

#include "gate_cascade.h"
#include "gate_cascade_sim.h"
#include "router_crisis.h"

#define CASCADE_VARIANT_NONE (-1)

typedef struct {
    int leave_out_index;                              /* index in the full model list, or NONE */
    int no_crisis_index;                              /* index in the full model list, or NONE */
    size_t stage_count;                               /* models left in the cascade */
    size_t stage_model_index[CASCADE_MAX_STAGES];     /* full-list index of each stage, in order */
} CascadeVariant;

/* The position of name in names, or CASCADE_VARIANT_NONE. */
int cascade_variant_find_model(const char *name, const char *const *names, size_t name_count);

/* Reads the two option values (either may be NULL). Returns 0 with a message
 * in error_text for an unknown name, for the same model named twice, or for a
 * list of more models than the cascade has stages. */
int cascade_variant_resolve(const char *leave_out_name,
                            const char *no_crisis_name,
                            const char *const *names,
                            size_t name_count,
                            CascadeVariant *variant,
                            char *error_text,
                            size_t error_text_size);

int cascade_variant_is_active(const CascadeVariant *variant);

/* A copy of count verdicts in which the crisis flag is cleared: no model rule
 * and no term hit. The probability and the floor stay, so a later model still
 * sees what this model thought of the crisis class. Free with free(). NULL
 * when out of memory. */
CrisisVerdict *cascade_variant_neutralise(const CrisisVerdict *verdicts, size_t count);

/* The table of the variant: the models of full that are not left out, in
 * order. neutral_verdicts replaces the verdicts of the no-crisis model (it may
 * be NULL when there is none). */
void cascade_variant_build_table(const CascadeVariant *variant,
                                 const CascadeSimTable *full,
                                 const CrisisVerdict *neutral_verdicts,
                                 CascadeSimTable *out);

#endif
