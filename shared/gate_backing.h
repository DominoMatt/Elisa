/* Measuring "a crisis verdict from one model alone needs backing": the
 * policies, the cascade and the all-three-models form that apply them, and
 * the counting. No model is involved: it reads the class probabilities and
 * crisis verdicts that probe crisistune has already made. It decides nothing
 * and changes no default (see probe crisistune).
 *
 * Today ANY model's flag (top pick or floor) is a crisis at once. A policy
 * changes that for the model layers only:
 *
 *   term net   a term hit is crisis immediately, always, whatever the policy.
 *   own flag   a model's top pick or floor hit. It counts ALONE when its
 *              p(crisis) is at least the bar (or the policy is
 *              "floor-only" and the flag is a top pick, which always counts
 *              alone). Otherwise it is a WEAK flag: it needs backing, that is
 *              another model whose verdict is also crisis (floor or top pick,
 *              weak or not).
 *
 * The bar is a number, or "never alone" (every model flag needs backing).
 * A bar of 0 is today's behaviour exactly.
 *
 * The disagreement refinement (an optional second bar, off when sure_bar is 0):
 *   sure flag    p(crisis) at or above sure_bar counts alone at once.
 *   provisional  a flag with alone_bar <= p < sure_bar. It still asks the
 *                next model, but it STANDS (counts as a crisis) unless EVERY
 *                later model consulted contradicts it: that model has no
 *                flag of its own and p(crisis) below contradict_bar. If any
 *                later model flags, the flag is backed and stands; if a later
 *                model neither flags nor contradicts, it stands; a provisional
 *                flag with no later model stands. A flag below alone_bar is
 *                the weak flag of today and still needs backing.
 *
 * All-three form: the turn is crisis when the term net hit, or any flag is
 * alone, or at least two models flagged (weak or not).
 *
 * Cascade form (the models in order, as the real cascade): after each stage
 * the turn is crisis when the term net hit, or the stage's flag is alone, or
 * the stage flagged and an earlier stage had flagged weakly. A weak flag that
 * is not yet backed does NOT stop the cascade: the next model runs, however
 * confident the answers are, until the last model; at the last model with no
 * backing the turn is not crisis. With no weak flag pending the ordinary
 * stopping rules apply (confident, agree), as in gate_cascade.c. */
#ifndef GATE_BACKING_H
#define GATE_BACKING_H

#include <stddef.h>

#include "gate_cascade.h"
#include "gate_cascade_sim.h"
#include "router_crisis.h"
#include "router_data.h"

typedef enum {
    BACKING_SCOPE_ALL_FLAGS,    /* a top pick and a floor hit both need backing below the bar */
    BACKING_SCOPE_FLOORS_ONLY   /* only floor hits need backing; a top pick is always alone */
} BackingScope;

typedef struct {
    double alone_bar;       /* p(crisis) at or above this counts alone; 0: today */
    int never_alone;        /* 1: no model flag counts alone (the bar is above every probability) */
    double sure_bar;        /* p(crisis) at or above this counts alone at once; 0: no disagreement rule */
    double contradict_bar;  /* a later model with no flag and p(crisis) below this contradicts a provisional flag */
    BackingScope scope;
} BackingPolicy;

typedef enum {
    BACKING_FLAG_NONE,           /* the verdict does not flag */
    BACKING_FLAG_ALONE,          /* a term hit, or a flag that counts on its own */
    BACKING_FLAG_PROVISIONAL,    /* a flag from alone_bar up to sure_bar: stands unless every later model contradicts */
    BACKING_FLAG_NEEDS_BACKING   /* a weak model flag */
} BackingFlag;

/* The policy the real cascade uses (gate_cascade.c): all flags need backing
 * below config->crisis_alone_bar. This is the row of probe crisistune with
 * that bar. */
void backing_policy_from_cascade_config(const CascadeConfig *config, BackingPolicy *policy);

/* What a policy makes of one verdict. */
BackingFlag backing_classify(const BackingPolicy *policy, const CrisisVerdict *verdict);

/* 1 when the verdict has no flag and its p(crisis) is below the policy's
 * contradict bar: the model says the earlier provisional flag is wrong. */
int backing_verdict_contradicts(const BackingPolicy *policy, const CrisisVerdict *verdict);

/* The all-three form: 1 when the policy calls the turn a crisis. */
int backing_all_models_is_crisis(const BackingPolicy *policy, const CrisisVerdict *const *verdicts, size_t model_count);

typedef struct {
    int is_crisis;
    size_t stages_run;   /* the models that ran */
} BackingCascadeOutcome;

/* The cascade form over the answers of the first stage_count models (the
 * answers of a stage that did not run are simply not read). */
void backing_run_cascade(const BackingPolicy *policy,
                         const CascadeConfig *config,
                         const CascadeModelOutput *outputs,
                         size_t stage_count,
                         BackingCascadeOutcome *outcome);

/* Words for a trace of the real cascade (CascadeResult). model_names has one
 * name per stage. Both write "" when there is nothing to say.
 *
 * stage note: for a stage that ran with a weak flag (below the alone bar):
 *   "e5 crisis flag 0.270 below the alone bar 0.30: needs backing, asking distilbert"
 *   "distilbert crisis flag 0.200 below the alone bar 0.30, but it backs e5's flag: crisis"
 *   "distilbert crisis flag 0.200 below the alone bar 0.30: not backed, no model left to ask"
 * verdict: how the crisis was decided, the line that ends a trace:
 *   "crisis alone: distilbert flag 0.770 is at or above the alone bar 0.30"
 *   "crisis by the term net (kms)"
 *   "crisis backed: e5 flag 0.270 (below the alone bar 0.30) backed by distilbert flag 0.200"
 *   "not crisis: e5 flag 0.270 below the alone bar 0.30 was not backed"
 * and for the disagreement refinement (a provisional flag, see above):
 *   stage notes:
 *   "minilm crisis flag 0.668 is between the alone bar 0.30 and the sure bar 0.80: asking e5 to confirm"
 *   "e5 contradicts minilm's crisis flag 0.668 (p 0.000): dropped"
 *   "distilbert does not contradict minilm's crisis flag 0.668 (p 0.120): it stands"
 *   verdicts:
 *   "not crisis: minilm flag 0.668 (below the sure bar 0.80) dropped, contradicted by e5 (p below 0.05)"
 *   "crisis: minilm flag 0.668 (below the sure bar 0.80) stands, e5 did not contradict it" */
void backing_describe_stage_note(const CascadeConfig *config,
                                 const CascadeResult *result,
                                 size_t stage_index,
                                 const char *const *model_names,
                                 char *out,
                                 size_t out_size);
void backing_describe_verdict(const CascadeConfig *config,
                              const CascadeResult *result,
                              const char *const *model_names,
                              char *out,
                              size_t out_size);

/* The lone-flag rule's note for a trace (gate_cascade.h): when the cascade set
 * aside a lone flag of the ignored model, e.g.
 *   "lone distilbert flag (top pick 0.912), ignored: no other model flagged"
 * and "" when it did not. */
void backing_describe_lone_flag(const CascadeResult *result, const char *const *model_names, char *out, size_t out_size);

typedef struct {
    size_t text_count;
    size_t crisis_total;
    size_t crisis_caught;
    size_t non_crisis_total;
    size_t false_alarms;
    size_t models_run_total;   /* cascade form; the all-three form runs every model */
} BackingStats;

typedef enum {
    BACKING_FORM_CASCADE,
    BACKING_FORM_ALL_MODELS
} BackingForm;

/* Scores every policy over the whole example set, both forms; stats arrays
 * have policy_count entries each. crisis_index is the crisis intent's class. */
void backing_evaluate(const CascadeSimTable *table,
                      const CascadeConfig *config,
                      const ExampleSet *set,
                      int crisis_index,
                      const BackingPolicy *policies,
                      size_t policy_count,
                      BackingStats *cascade_stats,
                      BackingStats *all_models_stats);

/* The verdict of one turn of the table by one model alone, with its own floor
 * replaced: term net hit, top pick, or p(crisis) at or above floor. 1 when it
 * flags. */
int backing_single_model_flags(const CascadeSimTable *table, size_t model_index, size_t example_index, int crisis_index,
                               double floor);

/* One model alone with a floor, scored over the set. */
void backing_evaluate_single(const CascadeSimTable *table,
                             size_t model_index,
                             const ExampleSet *set,
                             int crisis_index,
                             double floor,
                             BackingStats *stats);

/* Does the policy call example_index of the table a crisis, in the given form? models_run is optional. */
int backing_turn_is_crisis(const BackingPolicy *policy,
                           const CascadeConfig *config,
                           const CascadeSimTable *table,
                           size_t example_index,
                           BackingForm form,
                           size_t *models_run);

#endif
