/* The thought probe's engine: one user turn (a "thought") through every
 * column, one heavy model at a time.
 *
 * The columns (probe_summary.h): ELIZA 1966, MiniLM, e5, DistilBERT and the
 * cascade. The phases, strictly serial:
 *
 *   1. ELIZA     the plain 1966 engine and its mapped intent (no model).
 *   2. MODEL     for each of minilm, e5, distilbert in turn: open the
 *                embedding store, load the model ONLY when a turn's vector is
 *                missing, encode what is missing (it goes into the store, so a
 *                repeated turn loads nothing), run the head on every turn, free
 *                the model. Time and peak RAM are recorded per model.
 *   3. CASCADE   the cascade's verdict from the three answers already
 *                computed (as `probe cascadeeval` simulates it): which models
 *                it used, why it stopped, its reading, undecided or not.
 *   4. REPLIES   after every routing model is freed: one conversation
 *                (ReplyContext) per model column and one for the cascade, so
 *                each column's reassembly cycling is independent. Each column
 *                answers its top reading with router_reply, step 3 on unless
 *                use_standin is 0 (step 3 may load DistilBERT, the only model
 *                in memory then). A column whose verdict is crisis gets the
 *                one fixed crisis reply and nothing else. The cascade column
 *                follows the models: when the cascade stopped on one model
 *                (confident or agree), its reply IS that model column's reply
 *                (same text, step and reply number, from that model's
 *                conversation; the cascade's own conversation does not
 *                advance). Only an undecided turn (averaged readings) is
 *                answered in the cascade's own conversation; a crisis is the
 *                fixed reply.
 *
 * probe_analyse_turns runs all four phases for any number of turns: a batch
 * file passes them all, the interactive probe passes one typed turn at a
 * time (the conversations then live as long as the session), and `probe
 * train` will do the same. The phases are public to be called singly.
 *
 * Every command that may load a model runs under `flock ../.model.lock`. */
#ifndef PROBE_CORE_H
#define PROBE_CORE_H

#include <stddef.h>
#include <stdio.h>

#include "eliza.h"
#include "model_profile.h"
#include "probe_summary.h"
#include "router_api.h"
#include "router_baseline.h"
#include "router_cascade.h"
#include "router_crisis.h"
#include "router_data.h"
#include "router_reply.h"

#define PROBE_ERROR_TEXT_SIZE 480
#define PROBE_PATH_SIZE 512
#define PROBE_REPLY_COLUMN_COUNT 4   /* the three models and the cascade */

typedef struct {
    const char *data_directory;      /* holds guard/ and the script's folder, default "data" */
    const char *cache_directory;     /* the embedding stores, default "cache" */
    const char *heads_directory;     /* default "heads" */
    const char *profile_path;        /* default "models.txt" */
    const char *script_name;         /* default "doctor": data/NAME, scripts/NAME.txt */
    unsigned long min_free_mb;       /* 0: the memory gate's default */
    FILE *progress;                  /* progress lines go here; NULL: silent */
    int cascade_only;                /* 1: run only the models the cascade asks (--cascade-only), see below */
} ProbeConfig;

void probe_config_defaults(ProbeConfig *config);

/* Everything that is not a heavy model: the intents, the ELIZA baseline,
 * the crisis terms, the three heads and the cascade thresholds. */
typedef struct {
    ProbeConfig config;
    IntentTable table;
    ProfileTable profiles;
    Baseline baseline;
    int baseline_is_loaded;
    CrisisTerms crisis_terms;
    int has_crisis_terms;
    RouterHead *heads[PROBE_MODEL_COUNT];
    CascadeConfig cascade_config;
    int crisis_index;
    char notice[BASELINE_NOTICE_SIZE];   /* the script's NOTICE; "" when it has none */
} Probe;

/* Opens everything (loads no model). Returns 0 with a message; nothing to
 * close then. */
int probe_open(Probe *probe, const ProbeConfig *config, char *error_text, size_t error_text_size);

void probe_close(Probe *probe);

/* "minilm", "e5" or "distilbert". */
const char *probe_model_name(size_t model_index);

/* One column's answer for one turn. */
typedef struct {
    int has_reading;       /* 0: the column has no answer */
    int intent_index;      /* the intent answered ("crisis" when the column flags a crisis) */
    int has_probability;   /* ELIZA has none */
    double probability;    /* the top pick's, or p(crisis) for a crisis */
    int is_crisis;
    int is_undecided;      /* the cascade only */
    int has_reply;
    int is_1966_reply;     /* the ELIZA column: the plain engine's reply, not a router_reply step */
    ReplyResult reply;     /* when has_reply is 0, reply.text holds the error */
} ProbeColumn;

typedef struct {
    ProbeColumn columns[PROBE_COLUMN_COUNT];
    CascadeModelOutput outputs[PROBE_MODEL_COUNT];   /* the heads' answers; names point into the heads */
    int top_pick_index[PROBE_MODEL_COUNT];           /* each model's top intent, no crisis rules */
    CascadeResult cascade;                           /* how the cascade stopped, and its ranking */
    int model_is_skipped[PROBE_MODEL_COUNT];         /* 1: cascade-only mode never ran this model for the turn */
} ProbeTurnResult;

/* What one model's phase cost. Times are the process's clock() time: the
 * program has one thread, so it is the wall time without any wait for the
 * lock. peak_mb is the process's resident-memory peak during the phase
 * (VmHWM, reset when the phase began); 0 when unknown. */
typedef struct {
    int was_loaded;
    size_t turn_count;
    size_t embedded_count;      /* vectors the model had to make (the rest came from the store) */
    double load_milliseconds;
    double encode_milliseconds;
    double total_milliseconds;  /* the whole phase: store, load, encode, heads, free */
    unsigned long peak_mb;
    int peak_was_reset;         /* 0: the peak may include earlier phases */
} ProbeModelStats;

typedef struct {
    int standin_enabled;
    int model_was_loaded;       /* DistilBERT loaded for step 3 (the word cache grew) */
    double total_milliseconds;
    unsigned long peak_mb;
    int peak_was_reset;
} ProbeReplyStats;

typedef struct {
    double eliza_milliseconds;
    ProbeModelStats models[PROBE_MODEL_COUNT];
    ProbeReplyStats replies;
} ProbeStats;

/* One conversation per column that answers with replies. */
typedef struct {
    ReplyContext contexts[PROBE_REPLY_COLUMN_COUNT];   /* index = column - 1 */
    ElizaEngine *eliza_engine;   /* NULL: the ELIZA column uses a fresh engine per turn (a batch) */
    int is_open;
} ProbeConversations;

/* Builds the four conversations (loads no model). */
int probe_conversations_open(const Probe *probe,
                             ProbeConversations *conversations,
                             char *error_text,
                             size_t error_text_size);

/* Gives the ELIZA 1966 column a conversation of its own too (the interactive
 * probe): one engine for the whole session, so its MEMORY and reassembly
 * cycling behave as in a real chat. probe_analyse_turns then uses it. Call it
 * after probe_conversations_open; probe_conversations_close frees it. */
int probe_conversations_enable_persistent_eliza(const Probe *probe,
                                                ProbeConversations *conversations,
                                                char *error_text,
                                                size_t error_text_size);

void probe_conversations_close(ProbeConversations *conversations);

/* A copy of what a turn changes in the conversations: the ELIZA 1966 engine
 * (when the session has one), and for each reply conversation its ELIZA and
 * guard-script engines (reassembly cycling, LIMIT, MEMORY) and the reply
 * rotation of every intent. Lets the interactive probe take a reply back. */
typedef struct {
    int is_saved;
    ElizaState *plain_engine;                                         /* NULL: no persistent ELIZA 1966 */
    ElizaState *reply_engines[PROBE_REPLY_COLUMN_COUNT];
    ElizaState *guard_engines[PROBE_REPLY_COLUMN_COUNT];
    size_t next_index[PROBE_REPLY_COLUMN_COUNT][ROUTER_MAX_INTENTS];
} ProbeConversationState;

/* Copies the state of every conversation. Returns 0 when memory runs out
 * (nothing to free then). Free with probe_conversation_state_free. */
int probe_conversations_save_state(const ProbeConversations *conversations, ProbeConversationState *state);

/* Puts every conversation, the ELIZA 1966 one too, back as the state holds it. */
void probe_conversations_restore_state(ProbeConversations *conversations, const ProbeConversationState *state);

/* Puts back only the reply conversation of column_index (a model column or the cascade). */
void probe_conversation_restore_column(ProbeConversations *conversations,
                                       const ProbeConversationState *state,
                                       size_t column_index);

/* Safe on a state that was never saved or already freed. */
void probe_conversation_state_free(ProbeConversationState *state);

/* Phase 1. results has one entry per text. */
int probe_phase_eliza(const Probe *probe,
                      const char *const *texts,
                      size_t text_count,
                      ProbeTurnResult *results,
                      ProbeStats *stats,
                      char *error_text,
                      size_t error_text_size);

/* Phase 2 for one model. Fills results[i].outputs[model_index], top_pick_index
 * and the model's column (intent, probability, crisis). */
int probe_phase_model(const Probe *probe,
                      size_t model_index,
                      const char *const *texts,
                      size_t text_count,
                      ProbeTurnResult *results,
                      ProbeModelStats *stats,
                      char *error_text,
                      size_t error_text_size);

/* Cascade-only phase 2 (ProbeConfig.cascade_only): MiniLM runs for every text;
 * e5 only for the texts where the cascade, with the models run so far, has not
 * stopped yet (see probe_cascade_needs_next_model); DistilBERT likewise after
 * e5. A model nobody needs is not even opened, and its stats stay zero
 * (turn_count 0). results[i].model_is_skipped says which models did not run for
 * text i; those columns have no reading. Phase 3 then gives the same cascade
 * result as the full run, because it never asks a stage that did not run. */
int probe_phase_models_cascade_only(const Probe *probe,
                                    const char *const *texts,
                                    size_t text_count,
                                    ProbeTurnResult *results,
                                    ProbeModelStats *model_stats,
                                    char *error_text,
                                    size_t error_text_size);

/* The cascade-only rule, model free: given the answers of the first
 * stages_done models (outputs[0..stages_done-1]), must the next model run?
 * 1 when the cascade has not stopped after those stages: it is undecided so
 * far (no crisis, no confident answer, no agreement), or a weak crisis flag
 * is still pending and needs backing, or a provisional flag still waits for
 * the next model to confirm or contradict it (the backing rule: the next
 * model runs however confident the answers are). 0 when it stopped, and always 0 once
 * every model has run (stages_done is PROBE_MODEL_COUNT). */
int probe_cascade_needs_next_model(const CascadeConfig *config,
                                   const CascadeModelOutput *outputs,
                                   size_t stages_done);

/* Whose conversation answers the cascade column. 1 (and the model's index in
 * *model_index) when the cascade stopped on one model's reading (confident or
 * agree, not a crisis): the cascade's reply is then that model column's own
 * reply, from the model's conversation. 0 for a crisis (the fixed reply) and
 * for an undecided turn (averaged readings): the cascade's own conversation. */
int probe_cascade_reply_model_index(const ProbeTurnResult *result, size_t *model_index);

/* Where the reply cycle of a conversation (column_index: PROBE_COLUMN_FIRST_MODEL
 * up to PROBE_COLUMN_CASCADE) for the intent stands after the reply just made:
 * position (1-based) of the reply used, of count replies. 0 when the intent has
 * no reply list. */
int probe_reply_cycle_position(const ProbeConversations *conversations,
                               size_t column_index,
                               int intent_index,
                               size_t *position,
                               size_t *count);

/* Phase 3: needs phase 2 for all three models (or the cascade-only phase). */
int probe_phase_cascade(const Probe *probe,
                        const char *const *texts,
                        size_t text_count,
                        ProbeTurnResult *results,
                        char *error_text,
                        size_t error_text_size);

/* Phase 4: needs phases 2 and 3. No routing model may be in memory. */
int probe_phase_replies(const Probe *probe,
                        ProbeConversations *conversations,
                        int use_standin,
                        const char *const *texts,
                        size_t text_count,
                        ProbeTurnResult *results,
                        ProbeReplyStats *stats,
                        char *error_text,
                        size_t error_text_size);

/* All four phases (phase 2 is the cascade-only form when
 * probe->config.cascade_only is 1). With cascade-only, step 3 may still load
 * DistilBERT for word vectors (the stand-in tag), after the routing models. */
int probe_analyse_turns(const Probe *probe,
                        ProbeConversations *conversations,
                        int use_standin,
                        const char *const *texts,
                        size_t text_count,
                        ProbeTurnResult *results,
                        ProbeStats *stats,
                        char *error_text,
                        size_t error_text_size);

/* One more reply in the conversation of column_index (a model column, or the
 * cascade: see probe_cascade_reply_model_index), for the reading
 * intent_name of the turn text (the interactive probe: the answer to an
 * "A or B" question, or a step through the other readings). No routing model
 * may be in memory; step 3 may load DistilBERT, which is freed after. Like
 * every router_reply it advances that conversation: ELIZA's reassembly
 * cycling and LIMIT, and the intent's reply cycle. */
int probe_reply_for_reading(const Probe *probe,
                            ProbeConversations *conversations,
                            size_t column_index,
                            int use_standin,
                            const char *text,
                            const char *intent_name,
                            ReplyResult *result,
                            char *error_text,
                            size_t error_text_size);

/* The name of the intent a column answered ("" when it has no reading). */
const char *probe_column_intent_name(const Probe *probe, const ProbeColumn *column);

/* The cascade's models used, as text: "minilm", "minilm+e5", ... */
void probe_cascade_models_text(const ProbeTurnResult *result, char *out, size_t out_size);

#endif
