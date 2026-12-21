/* The routing cascade: ask the models one after another and stop as soon as
 * the intent is determined, so most turns cost one small model, not three.
 *
 * The stages are the models in a fixed order (MiniLM, e5, DistilBERT:
 * cheapest first). After each stage the cascade stops when
 *
 *   1. CRISIS     the stage's crisis verdict flags the turn and the flag
 *                 counts (see below). Crisis stops the cascade at once,
 *                 whatever the other models would say.
 *   2. CONFIDENT  the stage's top probability is at or above
 *                 confidence_threshold AND the gap between its first and
 *                 second probability is at least margin_threshold.
 *   3. AGREE      from the second stage on: the stage's top intent is the
 *                 top intent of an earlier stage that ran.
 *
 * Which crisis flags count (the user's decision of 2026-12-16, the policy of
 * gate_backing.[ch], "all flags" scope): the term net always counts at once.
 * A model's own flag (top pick or floor) counts on its own only when its
 * p(crisis) is at least config.crisis_alone_bar (CASCADE_DEFAULT_CRISIS_ALONE_BAR,
 * 0.30). A weaker flag is pending and needs BACKING: a later model's crisis
 * flag of any strength. A pending flag does not stop the cascade: the next
 * model runs, however confident the answers are; at the last model with no
 * backing the turn is not crisis (it then ends by the other rules). A bar of
 * 0 gives the older rule (any flag counts at once). The result says how the
 * crisis was decided (crisis_basis).
 *
 * The disagreement refinement (the user's decision of 2026-12-16, measured by
 * probe crisistune): a lone flag at or above config.crisis_sure_bar
 * (CASCADE_DEFAULT_CRISIS_SURE_BAR) counts at once. A flag from the alone bar
 * up to the sure bar is PROVISIONAL: it asks the next model, and it stands
 * (a crisis) unless EVERY later model consulted contradicts it, that is has no
 * flag of its own and p(crisis) below config.crisis_contradict_bar. A later
 * flag backs it; a later model that neither flags nor contradicts lets it
 * stand; with no later model left it stands. A sure bar of 0 turns this off.
 * The lone-flag rule (the user's decision of 2026-12-21, router_crisis.h):
 * a flag of the model CRISIS_LONE_FLAG_IGNORED_MODEL (DistilBERT) does not
 * count when no other model that ran flags crisis, by head or by term. The
 * cascade clears the model_rule of that stage's verdict (the probabilities
 * stay, so DistilBERT still routes) and records the cleared rule in the
 * output's lone_flag_set_aside; the rest of the cascade then works as if the
 * model had not flagged. A term hit always counts. Switch it on with
 * cascade_config_set_lone_flag_stage.
 * Single models used alone (probe reply
 * --model, the model columns) keep their own floor and never go through this.
 *
 * When the last stage has run and none of this applies, the cascade is
 * UNDECIDED: the probabilities of all the models that ran are averaged and
 * ranked. The result is marked undecided, so a later "ask A or B" feature can
 * offer the two best readings (choices[0] and choices[1]). The top of the
 * average is still the answer when nobody asks.
 *
 * The ranked choices of a result (what router_readings takes):
 *   CRISIS     the choices of the stage that flagged
 *   CONFIDENT  the confident stage's own choices
 *   AGREE      the average of the two agreeing stages only
 *   UNDECIDED  the average over the stages that ran
 * result.verdict is the verdict of the stage that ended the cascade.
 *
 * Using it (from any layer that compiles ../shared):
 *
 *     CascadeConfig config;
 *     cascade_config_load("heads/cascade.doctor.txt", &config, error, sizeof(error));
 *     config.stage_count = 3;
 *     CascadeProvider provider;      ... your callbacks, see below ...
 *     const char *texts[1] = {"my mother hates me"};
 *     CascadeResult *results = calloc(1, sizeof(CascadeResult));
 *     cascade_run_batch(&config, &provider, texts, 1, results, error, sizeof(error));
 *     RouterChoice readings[16];
 *     size_t reading_count = router_readings(results[0].choices, results[0].choice_count,
 *                                            &results[0].verdict, readings, 16);
 *     ... readings[0] is the answer; results[0].undecided says "ask A or B" ...
 *
 * The provider is how the cascade gets a model's answer, so the same logic
 * runs on real sessions, on cached vectors and on fakes in tests:
 *
 *   begin_stage(stage)   called before the first text of a stage (may be
 *                        NULL). A serial provider opens the stage's model
 *                        here, after the memory gate check.
 *   run_stage(stage, text_index, text, output)
 *                        fills output with ALL the classes ranked, most
 *                        probable first (choice_count = class count; every
 *                        model has the same classes), and the crisis
 *                        verdict. The names in the choices must stay valid
 *                        until the results are no longer used (they usually
 *                        point into the heads, which the caller keeps open).
 *   end_stage(stage)     called after the last text of a stage (may be
 *                        NULL). A serial provider frees the model here.
 *
 * cascade_run_batch works stage by stage: every text goes through stage 0,
 * then only the texts that did not stop go through stage 1, and so on. A
 * model is therefore opened at most once per batch, never two at the same
 * time in serial mode.
 * The decision for each text depends only on that text's own answers, so
 * batch and one-text-at-a-time runs give identical results. */
#ifndef GATE_CASCADE_H
#define GATE_CASCADE_H

#include <stddef.h>

#include "router_api.h"
#include "router_crisis.h"
#include "router_data.h"

#define CASCADE_MAX_STAGES 3
#define CASCADE_ERROR_TEXT_SIZE 480
#define CASCADE_DEFAULT_CONFIDENCE 0.70
#define CASCADE_DEFAULT_MARGIN 0.10
#define CASCADE_CONFIG_CONFIDENCE_KEY "confidence"
#define CASCADE_CONFIG_MARGIN_KEY "margin"
/* A model's lone crisis flag counts on its own from this p(crisis) up. This
 * tracked default is what a thresholds file without a crisis_alone_bar line
 * gets, so the git-ignored heads/cascade.*.txt cannot silently change it. */
#define CASCADE_DEFAULT_CRISIS_ALONE_BAR 0.30
#define CASCADE_CONFIG_CRISIS_BAR_KEY "crisis_alone_bar"
/* From this p(crisis) a lone flag counts at once; between the alone bar and
 * this it stands unless every later model consulted contradicts it. 0: off. */
#define CASCADE_DEFAULT_CRISIS_SURE_BAR 0.80
#define CASCADE_CONFIG_CRISIS_SURE_BAR_KEY "crisis_sure_bar"
/* A later model with no crisis flag and p(crisis) below this contradicts a provisional flag. */
#define CASCADE_DEFAULT_CRISIS_CONTRADICT_BAR 0.05
#define CASCADE_CONFIG_CRISIS_CONTRADICT_BAR_KEY "crisis_contradict_bar"

typedef struct {
    size_t stage_count;            /* 1 to CASCADE_MAX_STAGES */
    double confidence_threshold;   /* top probability at or above this: confident */
    double margin_threshold;       /* top minus second at least this; 0 turns the margin off */
    double crisis_alone_bar;       /* a model's crisis flag alone counts from this p(crisis); 0: any flag counts */
    double crisis_sure_bar;        /* from this p(crisis) a flag counts at once, below it (down to the alone bar) it is provisional; 0: off */
    double crisis_contradict_bar;  /* a later model with no flag and p(crisis) below this contradicts a provisional flag */
    int has_lone_flag_stage;       /* 1: the lone-flag rule is on (see below); a zeroed config has it off */
    size_t lone_flag_stage;        /* the stage of the model CRISIS_LONE_FLAG_IGNORED_MODEL, when the rule is on */
} CascadeConfig;

typedef enum {
    CASCADE_STOP_CRISIS,
    CASCADE_STOP_CONFIDENT,
    CASCADE_STOP_AGREE,
    CASCADE_STOP_UNDECIDED
} CascadeStop;

/* How the cascade decided about crisis for one turn. */
typedef enum {
    CASCADE_CRISIS_NOT_FLAGGED,   /* no stage flagged the turn */
    CASCADE_CRISIS_TERM,          /* crisis: the term net hit */
    CASCADE_CRISIS_ALONE,         /* crisis: a model's flag at or above the bar */
    CASCADE_CRISIS_BACKED,        /* crisis: a weak flag (weak_stage) backed by the flag of stop_stage */
    CASCADE_CRISIS_NOT_BACKED,    /* NOT crisis: a weak flag (weak_stage) no later model backed */
    CASCADE_CRISIS_UNCONTRADICTED, /* crisis: a provisional flag (weak_stage = stop_stage) a later model did not contradict */
    CASCADE_CRISIS_DROPPED        /* NOT crisis: a provisional flag (weak_stage) every later model consulted contradicted */
} CascadeCrisisBasis;

/* One model's answer for one text. */
typedef struct {
    RouterChoice choices[ROUTER_MAX_INTENTS];
    size_t choice_count;
    CrisisVerdict verdict;
    CrisisRule lone_flag_set_aside;   /* the head's rule of a lone flag the cascade set aside (verdict.model_rule is
                                         NONE then), else NONE; filled by the cascade, not by the provider */
} CascadeModelOutput;

typedef struct {
    CascadeModelOutput outputs[CASCADE_MAX_STAGES];   /* the first stages_run are filled */
    size_t stages_run;
    CascadeStop stop;
    size_t stop_stage;     /* the stage that crisis flagged, was confident, or agreed (the last one for undecided) */
    size_t agree_stage;    /* AGREE only: the earlier stage whose top intent it shares */
    int undecided;         /* 1 when stop is CASCADE_STOP_UNDECIDED */
    CascadeCrisisBasis crisis_basis;
    size_t weak_stage;     /* BACKED and NOT_BACKED: the stage whose flag was below the alone bar; UNCONTRADICTED, DROPPED
                              and a BACKED provisional flag: the stage whose flag was provisional (below the sure bar) */
    RouterChoice choices[ROUTER_MAX_INTENTS];   /* the final ranking, see above */
    size_t choice_count;
    CrisisVerdict verdict;
} CascadeResult;

typedef int (*CascadeBeginStage)(void *user_data, size_t stage_index, char *error_text, size_t error_text_size);

typedef int (*CascadeRunStage)(void *user_data,
                               size_t stage_index,
                               size_t text_index,
                               const char *text,
                               CascadeModelOutput *output,
                               char *error_text,
                               size_t error_text_size);

typedef void (*CascadeEndStage)(void *user_data, size_t stage_index);

typedef struct {
    void *user_data;
    CascadeBeginStage begin_stage;   /* may be NULL */
    CascadeRunStage run_stage;
    CascadeEndStage end_stage;       /* may be NULL */
} CascadeProvider;

void cascade_default_config(CascadeConfig *config);

/* Switches the lone-flag rule on for the stage whose name is
 * CRISIS_LONE_FLAG_IGNORED_MODEL in stage_names (one name per stage, in
 * stage order); off when no stage has that name. Call it after the stage
 * count is set. */
void cascade_config_set_lone_flag_stage(CascadeConfig *config, const char *const *stage_names, size_t stage_count);

/* The stage the rule is about, or CRISIS_NO_MODEL. */
int cascade_lone_flag_stage(const CascadeConfig *config);

/* 1 when the flag of outputs[stage_index] is a lone flag of the ignored model
 * (see crisis_flag_is_lone_ignored): only the first output_count outputs
 * count as models that ran. */
int cascade_flag_is_lone_ignored(const CascadeConfig *config,
                                 const CascadeModelOutput *outputs,
                                 size_t output_count,
                                 size_t stage_index);

/* Applies the rule to one stage: when its flag is a lone flag of the ignored
 * model, records it in lone_flag_set_aside and clears the verdict's
 * model_rule. Returns 1 when it did. Otherwise sets lone_flag_set_aside to
 * NONE. */
int cascade_set_aside_lone_flag(const CascadeConfig *config,
                                CascadeModelOutput *outputs,
                                size_t output_count,
                                size_t stage_index);

/* The stage whose lone flag was set aside in this result; returns 0 when none. */
int cascade_result_lone_flag_stage(const CascadeResult *result, size_t *stage_index);

/* The thresholds file: "#" comment lines, then "confidence X" and
 * "margin X" (numbers from 0 to 1), and optionally "crisis_alone_bar X",
 * "crisis_sure_bar X" and "crisis_contradict_bar X" (the defaults,
 * CASCADE_DEFAULT_CRISIS_*, apply when a line is absent; cascade_config_save
 * does not write them). The stage count is not stored; the
 * parsed config has CASCADE_MAX_STAGES. Errors read "file:LINE: message". */
int cascade_config_parse(const char *text,
                         const char *file_name,
                         CascadeConfig *config,
                         char *error_text,
                         size_t error_text_size);

int cascade_config_load(const char *path, CascadeConfig *config, char *error_text, size_t error_text_size);

/* Writes the thresholds file, header_comment first (each of its lines is
 * written with a leading "# "). */
int cascade_config_save(const char *path,
                        const CascadeConfig *config,
                        const char *header_comment,
                        char *error_text,
                        size_t error_text_size);

/* Runs the cascade for text_count texts (results has text_count entries,
 * zeroed or not: every entry is overwritten). Returns 0 with a message when
 * a provider callback fails; the results are then not usable. */
int cascade_run_batch(const CascadeConfig *config,
                      const CascadeProvider *provider,
                      const char *const *texts,
                      size_t text_count,
                      CascadeResult *results,
                      char *error_text,
                      size_t error_text_size);

/* "crisis", "confident", "agree" or "undecided". */
const char *cascade_stop_name(CascadeStop stop);

/* Averages the probabilities of the first output_count outputs (all with the
 * same classes) into choices, ranked, ties by lower class index. Returns the
 * number of choices written, at most capacity. */
size_t cascade_average_choices(const CascadeModelOutput *outputs,
                               size_t output_count,
                               RouterChoice *choices,
                               size_t capacity);

/* The stage's choices without the crisis class, in rank order: what the
 * confident and agree tests look at when the stage's crisis flag is not
 * counted (a crisis top that does not stop the cascade is not a reading).
 * Returns the number written, at most capacity. */
size_t cascade_stage_readings(const CascadeModelOutput *output, RouterChoice *readings, size_t capacity);

#endif
