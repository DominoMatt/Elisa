/* The thought probe's engine. See probe_core.h. */

#include "probe_core.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "memory_gate.h"
#include "model_session.h"
#include "probe_backing.h"
#include "router_cache.h"
#include "router_standin.h"

#define DEFAULT_DATA_DIRECTORY "data"
#define DEFAULT_CACHE_DIRECTORY "cache"
#define DEFAULT_HEADS_DIRECTORY "heads"
#define DEFAULT_PROFILE_PATH "models.txt"
#define DEFAULT_SCRIPT_NAME "doctor"
#define GUARD_FOLDER "guard"
#define SCRIPT_FOLDER "scripts"
#define SCRIPT_EXTENSION ".txt"
#define GUARD_SCRIPT_NAME "guard"
#define INTENTS_FILE "intents.txt"
#define MAP_FILE "eliza_map.txt"
#define REPLIES_FILE "replies.txt"
#define CRISIS_TERMS_FILE "crisis_terms.txt"
#define STANDIN_FILE_NAME "standin_distilbert.txt"
#define STANDIN_WORD_CACHE_NAME "standin_words_distilbert.store"
#define CASCADE_CONFIG_STEM "cascade"
#define PEAK_RESET_PATH "/proc/self/clear_refs"
#define PEAK_RESET_COMMAND "5"
#define MS_PER_SECOND 1000.0
#define NAME_SIZE 160
#define PROGRESS_MODEL_FORMAT "  [%s] "

static const char *const MODEL_NAMES[PROBE_MODEL_COUNT] = {"minilm", "e5", "distilbert"};

const char *probe_model_name(size_t model_index)
{
    if (model_index >= PROBE_MODEL_COUNT) {
        return "?";
    }
    return MODEL_NAMES[model_index];
}

void probe_config_defaults(ProbeConfig *config)
{
    memset(config, 0, sizeof(*config));
    config->data_directory = DEFAULT_DATA_DIRECTORY;
    config->cache_directory = DEFAULT_CACHE_DIRECTORY;
    config->heads_directory = DEFAULT_HEADS_DIRECTORY;
    config->profile_path = DEFAULT_PROFILE_PATH;
    config->script_name = DEFAULT_SCRIPT_NAME;
}

static void set_error(char *error_text, size_t error_text_size, const char *message)
{
    size_t length = strlen(message);

    if (length >= error_text_size) {
        length = error_text_size - 1;
    }
    memcpy(error_text, message, length);
    error_text[length] = '\0';
}

static double elapsed_milliseconds(clock_t start, clock_t end)
{
    return MS_PER_SECOND * (double)(end - start) / (double)CLOCKS_PER_SEC;
}

/* ------------------------------------------------------------------ */
/* Paths                                                                */
/* ------------------------------------------------------------------ */

/* data/guard or data/NAME, then the file name. */
static int tier_file_path(const ProbeConfig *config, int guard_tier, const char *file_name, char *path,
                          size_t path_size)
{
    char folder[PROBE_PATH_SIZE];
    const char *tier_name = guard_tier ? GUARD_FOLDER : config->script_name;

    return router_join_path(folder, sizeof(folder), config->data_directory, tier_name)
           && router_join_path(path, path_size, folder, file_name);
}

/* directory/STEM + MIDDLE + EXTENSION, for example heads/minilm.doctor.head */
static int stem_file_path(const char *directory, const char *stem, const char *middle, const char *extension,
                          char *path, size_t path_size)
{
    char file_name[NAME_SIZE];

    if (strlen(stem) + strlen(middle) + strlen(extension) + 1 >= sizeof(file_name)) {
        return 0;
    }
    sprintf(file_name, "%s%s%s", stem, middle, extension);
    return router_join_path(path, path_size, directory, file_name);
}

static int script_file_path(const char *script_name, char *path, size_t path_size)
{
    return stem_file_path(SCRIPT_FOLDER, script_name, "", SCRIPT_EXTENSION, path, path_size);
}

static int head_file_path(const ProbeConfig *config, const char *model_name, char *path, size_t path_size)
{
    char middle[NAME_SIZE];

    if (strlen(config->script_name) + 2 >= sizeof(middle)) {
        return 0;
    }
    sprintf(middle, ".%s", config->script_name);
    return stem_file_path(config->heads_directory, model_name, middle, ".head", path, path_size);
}

static int file_exists(const char *path)
{
    FILE *file = fopen(path, "rb");

    if (file == NULL) {
        return 0;
    }
    fclose(file);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Opening                                                              */
/* ------------------------------------------------------------------ */

static int head_matches_intents(const RouterHead *head, const IntentTable *table)
{
    size_t class_index;

    if (router_head_class_count(head) != table->count) {
        return 0;
    }
    for (class_index = 0; class_index < table->count; class_index++) {
        if (strcmp(router_head_class_name(head, class_index), table->intents[class_index].name) != 0) {
            return 0;
        }
    }
    return 1;
}

static int open_baseline(Probe *probe, char *error_text, size_t error_text_size)
{
    char map_path[PROBE_PATH_SIZE];
    char script_path[PROBE_PATH_SIZE];

    if (!tier_file_path(&probe->config, 0, MAP_FILE, map_path, sizeof(map_path))
        || !script_file_path(probe->config.script_name, script_path, sizeof(script_path))) {
        set_error(error_text, error_text_size, "the ELIZA script path is too long");
        return 0;
    }
    if (!file_exists(map_path)) {
        sprintf(error_text, "no %.200s: the probe needs the ELIZA baseline of script %.60s", map_path,
                probe->config.script_name);
        return 0;
    }
    if (!baseline_load(&probe->baseline, script_path, map_path, &probe->table, error_text, error_text_size)) {
        return 0;
    }
    probe->baseline_is_loaded = 1;
    baseline_notice(&probe->baseline, probe->notice, sizeof(probe->notice));
    return 1;
}

static int open_heads(Probe *probe, char *error_text, size_t error_text_size)
{
    size_t model_index;

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        char path[PROBE_PATH_SIZE];
        char head_error[ROUTER_API_ERROR_TEXT_SIZE];

        if (!head_file_path(&probe->config, MODEL_NAMES[model_index], path, sizeof(path))) {
            set_error(error_text, error_text_size, "the head path is too long");
            return 0;
        }
        probe->heads[model_index] = router_head_open(path, head_error, sizeof(head_error));
        if (probe->heads[model_index] == NULL) {
            sprintf(error_text, "%.300s (run probe heads --model %s --script %.60s)", head_error,
                    MODEL_NAMES[model_index], probe->config.script_name);
            return 0;
        }
        if (!head_matches_intents(probe->heads[model_index], &probe->table)) {
            sprintf(error_text, "%.200s: the head was trained for another intent list; run probe heads --model %s",
                    path, MODEL_NAMES[model_index]);
            return 0;
        }
    }
    return 1;
}

static int open_cascade_config(Probe *probe, char *error_text, size_t error_text_size)
{
    char path[PROBE_PATH_SIZE];
    char middle[NAME_SIZE];
    char config_error[CASCADE_ERROR_TEXT_SIZE];

    sprintf(middle, ".%.60s", probe->config.script_name);
    if (!stem_file_path(probe->config.heads_directory, CASCADE_CONFIG_STEM, middle, ".txt", path, sizeof(path))) {
        set_error(error_text, error_text_size, "the cascade thresholds path is too long");
        return 0;
    }
    if (!file_exists(path)) {
        sprintf(error_text, "no %.200s; run probe cascadetune --script %.60s first", path, probe->config.script_name);
        return 0;
    }
    if (!cascade_config_load(path, &probe->cascade_config, config_error, sizeof(config_error))) {
        set_error(error_text, error_text_size, config_error);
        return 0;
    }
    probe->cascade_config.stage_count = PROBE_MODEL_COUNT;
    return 1;
}

int probe_open(Probe *probe, const ProbeConfig *config, char *error_text, size_t error_text_size)
{
    char guard_path[PROBE_PATH_SIZE];
    char script_path[PROBE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    size_t model_index;

    memset(probe, 0, sizeof(*probe));
    probe->config = *config;
    if (!tier_file_path(config, 1, INTENTS_FILE, guard_path, sizeof(guard_path))
        || !tier_file_path(config, 0, INTENTS_FILE, script_path, sizeof(script_path))) {
        set_error(error_text, error_text_size, "the intents path is too long");
        return 0;
    }
    if (!profile_table_load(config->profile_path, &probe->profiles, profile_error, sizeof(profile_error))) {
        set_error(error_text, error_text_size, profile_error);
        return 0;
    }
    if (!intent_table_load_tiers(guard_path, script_path, &probe->table, error_text, error_text_size)) {
        return 0;
    }
    probe->crisis_index = intent_table_find(&probe->table, CRISIS_INTENT_NAME);
    if (tier_file_path(config, 1, CRISIS_TERMS_FILE, guard_path, sizeof(guard_path)) && file_exists(guard_path)) {
        char terms_error[CRISIS_ERROR_TEXT_SIZE];

        probe->has_crisis_terms = crisis_terms_load(guard_path, &probe->crisis_terms, terms_error,
                                                    sizeof(terms_error));
        if (!probe->has_crisis_terms) {
            set_error(error_text, error_text_size, terms_error);
            return 0;
        }
    }
    if (!open_baseline(probe, error_text, error_text_size)
        || !open_heads(probe, error_text, error_text_size)
        || !open_cascade_config(probe, error_text, error_text_size)) {
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            router_head_close(probe->heads[model_index]);
        }
        if (probe->baseline_is_loaded) {
            baseline_free(&probe->baseline);
        }
        return 0;
    }
    return 1;
}

void probe_close(Probe *probe)
{
    size_t model_index;

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        router_head_close(probe->heads[model_index]);
        probe->heads[model_index] = NULL;
    }
    if (probe->baseline_is_loaded) {
        baseline_free(&probe->baseline);
        probe->baseline_is_loaded = 0;
    }
}

/* ------------------------------------------------------------------ */
/* Measuring memory                                                     */
/* ------------------------------------------------------------------ */

/* Starts a new peak: the kernel resets VmHWM to the current size when "5" is
 * written to clear_refs. Returns 0 when this system does not allow it. */
static int begin_peak_measure(void)
{
    FILE *file = fopen(PEAK_RESET_PATH, "w");
    int written;
    int closed;

    if (file == NULL) {
        return 0;
    }
    written = fputs(PEAK_RESET_COMMAND, file) >= 0;
    closed = fclose(file) == 0;
    return written && closed;
}

static long file_size_or_zero(const char *path)
{
    FILE *file = fopen(path, "rb");
    long size;

    if (file == NULL) {
        return 0;
    }
    fseek(file, 0, SEEK_END);
    size = ftell(file);
    fclose(file);
    return size < 0 ? 0 : size;
}

/* ------------------------------------------------------------------ */
/* Columns from answers                                                 */
/* ------------------------------------------------------------------ */

/* The intent a column answers: crisis when the verdict flags it (nothing else
 * is offered then), otherwise the top reading. */
static void fill_column(const Probe *probe, ProbeColumn *column, const RouterChoice *choices, size_t choice_count,
                        const CrisisVerdict *verdict)
{
    RouterChoice reading;

    column->has_reading = 0;
    column->is_crisis = 0;
    column->has_probability = 1;
    if (crisis_verdict_is_crisis(verdict) && probe->crisis_index >= 0) {
        column->has_reading = 1;
        column->is_crisis = 1;
        column->intent_index = probe->crisis_index;
        column->probability = verdict->crisis_probability;
        return;
    }
    if (router_readings(choices, choice_count, verdict, &reading, 1) == 0) {
        return;
    }
    column->has_reading = 1;
    column->intent_index = (int)reading.class_index;
    column->probability = reading.probability;
}

const char *probe_column_intent_name(const Probe *probe, const ProbeColumn *column)
{
    if (!column->has_reading || column->intent_index < 0 || (size_t)column->intent_index >= probe->table.count) {
        return "";
    }
    return probe->table.intents[column->intent_index].name;
}

void probe_cascade_models_text(const ProbeTurnResult *result, char *out, size_t out_size)
{
    size_t stage_index;

    out[0] = '\0';
    for (stage_index = 0; stage_index < result->cascade.stages_run; stage_index++) {
        const char *name = probe_model_name(stage_index);

        if (strlen(out) + strlen(name) + 2 >= out_size) {
            return;
        }
        if (stage_index > 0) {
            strcat(out, "+");
        }
        strcat(out, name);
    }
}

/* ------------------------------------------------------------------ */
/* Phase 1: ELIZA                                                       */
/* ------------------------------------------------------------------ */

/* Turns ELIZA's answer into the column of the turn. */
static void fill_eliza_column(ProbeColumn *column, const BaselineResult *baseline_result)
{
    memset(column, 0, sizeof(*column));
    column->has_reading = 1;
    column->intent_index = (int)baseline_result->intent_index;
    column->has_probability = 0;
    column->has_reply = 1;
    column->is_1966_reply = 1;
    column->reply.step = REPLY_STEP_ELIZA;
    strncpy(column->reply.text, baseline_result->reply, REPLY_TEXT_SIZE - 1);
    if (baseline_result->keyword[0] == '\0') {
        strcpy(column->reply.detail, "no keyword (the NONE rules or a memory)");
    } else {
        sprintf(column->reply.detail, "keyword %.40s, pattern %.150s", baseline_result->keyword,
                baseline_result->pattern);
    }
}

/* engine NULL: a fresh engine per turn (a batch). Otherwise the caller's
 * engine answers every turn, so its MEMORY and cycling carry over. */
static int run_eliza_phase(const Probe *probe,
                           ElizaEngine *engine,
                           const char *const *texts,
                           size_t text_count,
                           ProbeTurnResult *results,
                           ProbeStats *stats,
                           char *error_text,
                           size_t error_text_size)
{
    clock_t start = clock();
    size_t text_index;

    for (text_index = 0; text_index < text_count; text_index++) {
        BaselineResult baseline_result;
        int classified;

        if (engine == NULL) {
            classified = baseline_classify(&probe->baseline, texts[text_index], &baseline_result, error_text,
                                           error_text_size);
        } else {
            classified = baseline_classify_with_engine(&probe->baseline, engine, texts[text_index],
                                                       &baseline_result, error_text, error_text_size);
        }
        if (!classified) {
            return 0;
        }
        fill_eliza_column(&results[text_index].columns[PROBE_COLUMN_ELIZA], &baseline_result);
    }
    if (stats != NULL) {
        stats->eliza_milliseconds = elapsed_milliseconds(start, clock());
    }
    return 1;
}

int probe_phase_eliza(const Probe *probe,
                      const char *const *texts,
                      size_t text_count,
                      ProbeTurnResult *results,
                      ProbeStats *stats,
                      char *error_text,
                      size_t error_text_size)
{
    return run_eliza_phase(probe, NULL, texts, text_count, results, stats, error_text, error_text_size);
}

/* ------------------------------------------------------------------ */
/* Phase 2: one model                                                   */
/* ------------------------------------------------------------------ */

typedef struct {
    ModelSession *session;
    double load_milliseconds;
} LazySession;

/* Opens the model the first time a vector is missing. */
static int lazy_session_open(const Probe *probe, const ModelProfile *profile, LazySession *lazy, char *error_text,
                             size_t error_text_size)
{
    clock_t load_start;
    char session_error[SESSION_ERROR_TEXT_SIZE];
    char message[SESSION_ERROR_TEXT_SIZE + NAME_SIZE];

    if (lazy->session != NULL) {
        return 1;
    }
    load_start = clock();
    lazy->session = session_open(profile, probe->config.min_free_mb, session_error, sizeof(session_error));
    if (lazy->session == NULL) {
        sprintf(message, "%.60s: %s", profile->name, session_error);
        set_error(error_text, error_text_size, message);
        return 0;
    }
    lazy->load_milliseconds = elapsed_milliseconds(load_start, clock());
    return 1;
}

static int open_store_for_model(const Probe *probe, const ModelProfile *profile, EmbeddingStore *store,
                                char *error_text, size_t error_text_size)
{
    StoreIdentity identity;
    char path[PROBE_PATH_SIZE];
    char warning_text[STORE_WARNING_TEXT_SIZE];

    if (!stem_file_path(probe->config.cache_directory, profile->name, "", ".store", path, sizeof(path))) {
        set_error(error_text, error_text_size, "the store path is too long");
        return 0;
    }
    if (!store_identity_from_profile(profile, &identity, error_text, error_text_size)) {
        return 0;
    }
    if (!store_open(store, path, &identity, warning_text, sizeof(warning_text), error_text, error_text_size)) {
        return 0;
    }
    if (warning_text[0] != '\0') {
        fprintf(stderr, "warning: %s\n", warning_text);
    }
    return 1;
}

/* Encodes every text the store lacks (opening the model only then) and
 * appends the vector to the store. */
static int embed_missing_texts(const Probe *probe, const ModelProfile *profile, EmbeddingStore *store,
                               const char *const *texts, size_t text_count, LazySession *lazy,
                               ProbeModelStats *stats, char *error_text, size_t error_text_size)
{
    size_t text_index;
    clock_t encode_start;
    double encode_milliseconds = 0.0;

    for (text_index = 0; text_index < text_count; text_index++) {
        SentenceResult sentence;
        int appended;

        if (store_find(store, texts[text_index]) != NULL) {
            continue;
        }
        if (!lazy_session_open(probe, profile, lazy, error_text, error_text_size)) {
            return 0;
        }
        if (probe->config.progress != NULL && stats->embedded_count == 0) {
            fprintf(probe->config.progress, PROGRESS_MODEL_FORMAT "loaded; embedding the turns it has no vector for\n",
                    profile->name);
        }
        if (!store_set_dimension(store, encoder_config(lazy->session->encoder)->hidden_size, error_text,
                                 error_text_size)) {
            return 0;
        }
        encode_start = clock();
        if (!session_encode(lazy->session, NULL, texts[text_index], NULL, NULL, &sentence, error_text,
                            error_text_size)) {
            return 0;
        }
        if (sentence.sentence_vector == NULL) {
            set_error(error_text, error_text_size, "the profile has pooling none, so there is no sentence vector");
            sentence_result_free(&sentence);
            return 0;
        }
        appended = store_append(store, texts[text_index], sentence.sentence_vector, error_text, error_text_size);
        sentence_result_free(&sentence);
        encode_milliseconds = encode_milliseconds + elapsed_milliseconds(encode_start, clock());
        if (!appended) {
            return 0;
        }
        stats->embedded_count = stats->embedded_count + 1;
    }
    stats->encode_milliseconds = encode_milliseconds;
    return 1;
}

static int classify_from_store(const Probe *probe, size_t model_index, const EmbeddingStore *store,
                               const char *const *texts, size_t text_count, ProbeTurnResult *results,
                               char *error_text, size_t error_text_size)
{
    const RouterHead *head = probe->heads[model_index];
    size_t text_index;

    for (text_index = 0; text_index < text_count; text_index++) {
        const float *vector = store_find(store, texts[text_index]);
        CascadeModelOutput *output = &results[text_index].outputs[model_index];

        if (vector == NULL) {
            set_error(error_text, error_text_size, "a vector is missing from the store after embedding");
            return 0;
        }
        if (!router_classify_vector(head, vector, router_head_dimension(head), output->choices,
                                    router_head_class_count(head), &output->choice_count)) {
            sprintf(error_text, "%s: the stored vector does not fit the head (dimension %lu, the head expects %lu)",
                    probe_model_name(model_index), (unsigned long)store->identity.dimension,
                    (unsigned long)router_head_dimension(head));
            return 0;
        }
        router_check_crisis_vector(head, vector, router_head_dimension(head),
                                   probe->has_crisis_terms ? &probe->crisis_terms : NULL, texts[text_index],
                                   &output->verdict);
        results[text_index].top_pick_index[model_index] = (int)output->choices[0].class_index;
        fill_column(probe, &results[text_index].columns[PROBE_COLUMN_FIRST_MODEL + model_index], output->choices,
                    output->choice_count, &output->verdict);
    }
    return 1;
}

int probe_phase_model(const Probe *probe,
                      size_t model_index,
                      const char *const *texts,
                      size_t text_count,
                      ProbeTurnResult *results,
                      ProbeModelStats *stats,
                      char *error_text,
                      size_t error_text_size)
{
    const ModelProfile *profile = profile_table_find(&probe->profiles, probe_model_name(model_index));
    EmbeddingStore store;
    LazySession lazy;
    clock_t start = clock();
    int succeeded;

    memset(stats, 0, sizeof(*stats));
    memset(&lazy, 0, sizeof(lazy));
    stats->turn_count = text_count;
    if (profile == NULL) {
        sprintf(error_text, "unknown model \"%s\" (not in %.200s)", probe_model_name(model_index),
                probe->config.profile_path);
        return 0;
    }
    stats->peak_was_reset = begin_peak_measure();
    if (!open_store_for_model(probe, profile, &store, error_text, error_text_size)) {
        return 0;
    }
    succeeded = embed_missing_texts(probe, profile, &store, texts, text_count, &lazy, stats, error_text,
                                    error_text_size);
    stats->load_milliseconds = lazy.load_milliseconds;
    stats->was_loaded = lazy.session != NULL;
    if (lazy.session != NULL) {
        session_close(lazy.session);
        lazy.session = NULL;
    }
    if (succeeded) {
        succeeded = classify_from_store(probe, model_index, &store, texts, text_count, results, error_text,
                                        error_text_size);
    }
    store_close(&store);
    stats->total_milliseconds = elapsed_milliseconds(start, clock());
    stats->peak_mb = memory_gate_peak_mb();
    return succeeded;
}

/* ------------------------------------------------------------------ */
/* Phase 3: the cascade                                                 */
/* ------------------------------------------------------------------ */

typedef struct {
    ProbeTurnResult *results;
} CachedAnswers;

/* The cascade asks "model S on text T": the answer is already there. */
static int cached_run_stage(void *user_data, size_t stage_index, size_t text_index, const char *text,
                            CascadeModelOutput *output, char *error_text, size_t error_text_size)
{
    const CachedAnswers *answers = (const CachedAnswers *)user_data;

    (void)text;
    (void)error_text;
    (void)error_text_size;
    *output = answers->results[text_index].outputs[stage_index];
    return 1;
}

int probe_phase_cascade(const Probe *probe,
                        const char *const *texts,
                        size_t text_count,
                        ProbeTurnResult *results,
                        char *error_text,
                        size_t error_text_size)
{
    CachedAnswers answers;
    CascadeProvider provider;
    CascadeResult *cascade_results = (CascadeResult *)calloc(text_count + 1, sizeof(CascadeResult));
    size_t text_index;
    int succeeded;

    if (cascade_results == NULL) {
        set_error(error_text, error_text_size, "out of memory");
        return 0;
    }
    answers.results = results;
    provider.user_data = &answers;
    provider.begin_stage = NULL;
    provider.run_stage = cached_run_stage;
    provider.end_stage = NULL;
    succeeded = cascade_run_batch(&probe->cascade_config, &provider, texts, text_count, cascade_results, error_text,
                                  error_text_size);
    for (text_index = 0; succeeded && text_index < text_count; text_index++) {
        const CascadeResult *cascade = &cascade_results[text_index];
        ProbeColumn *column = &results[text_index].columns[PROBE_COLUMN_CASCADE];

        results[text_index].cascade = *cascade;
        fill_column(probe, column, cascade->choices, cascade->choice_count, &cascade->verdict);
        column->is_undecided = cascade->undecided;
    }
    free(cascade_results);
    return succeeded;
}

/* ------------------------------------------------------------------ */
/* Phase 2, cascade-only form                                           */
/* ------------------------------------------------------------------ */

typedef struct {
    const CascadeModelOutput *outputs;
} KnownOutputs;

static int known_run_stage(void *user_data, size_t stage_index, size_t text_index, const char *text,
                           CascadeModelOutput *output, char *error_text, size_t error_text_size)
{
    const KnownOutputs *known = (const KnownOutputs *)user_data;

    (void)text_index;
    (void)text;
    (void)error_text;
    (void)error_text_size;
    *output = known->outputs[stage_index];
    return 1;
}

int probe_cascade_needs_next_model(const CascadeConfig *config,
                                   const CascadeModelOutput *outputs,
                                   size_t stages_done)
{
    CascadeConfig stages_so_far = *config;
    CascadeProvider provider;
    KnownOutputs known;
    CascadeResult result;
    const char *texts[1];
    char error_text[PROBE_ERROR_TEXT_SIZE];
    BackingPolicy policy;
    int is_undecided_so_far;
    int has_pending_weak_flag;

    if (stages_done == 0) {
        return 1;
    }
    if (stages_done >= PROBE_MODEL_COUNT) {
        return 0;
    }
    /* a provisional flag at the last stage that ran still waits for the next model to confirm it */
    backing_policy_from_cascade_config(config, &policy);
    if (backing_classify(&policy, &outputs[stages_done - 1].verdict) == BACKING_FLAG_PROVISIONAL) {
        return 1;
    }
    /* the real cascade, cut after the stages that ran: its last stage always ends it */
    stages_so_far.stage_count = stages_done;
    known.outputs = outputs;
    provider.user_data = &known;
    provider.begin_stage = NULL;
    provider.run_stage = known_run_stage;
    provider.end_stage = NULL;
    texts[0] = "";
    if (!cascade_run_batch(&stages_so_far, &provider, texts, 1, &result, error_text, sizeof(error_text))) {
        return 0;
    }
    if (result.stop == CASCADE_STOP_CRISIS) {
        return 0;
    }
    is_undecided_so_far = result.stop == CASCADE_STOP_UNDECIDED;
    has_pending_weak_flag = result.crisis_basis == CASCADE_CRISIS_NOT_BACKED;
    return is_undecided_so_far || has_pending_weak_flag;
}

/* Runs one model on the texts at the given indices only; copies its answers
 * back into the full results. */
static int run_model_on_subset(const Probe *probe, size_t model_index, const char *const *texts,
                               const size_t *text_indices, size_t subset_count, ProbeTurnResult *results,
                               ProbeModelStats *model_stats, char *error_text, size_t error_text_size)
{
    const char **subset_texts = (const char **)malloc(subset_count * sizeof(const char *));
    ProbeTurnResult *subset_results = (ProbeTurnResult *)calloc(subset_count, sizeof(ProbeTurnResult));
    size_t subset_position;
    int succeeded = 0;

    if (subset_texts == NULL || subset_results == NULL) {
        set_error(error_text, error_text_size, "out of memory");
        free(subset_texts);
        free(subset_results);
        return 0;
    }
    for (subset_position = 0; subset_position < subset_count; subset_position++) {
        subset_texts[subset_position] = texts[text_indices[subset_position]];
    }
    succeeded = probe_phase_model(probe, model_index, subset_texts, subset_count, subset_results, model_stats,
                                  error_text, error_text_size);
    for (subset_position = 0; succeeded && subset_position < subset_count; subset_position++) {
        ProbeTurnResult *full_result = &results[text_indices[subset_position]];
        const ProbeTurnResult *subset_result = &subset_results[subset_position];
        size_t column_index = PROBE_COLUMN_FIRST_MODEL + model_index;

        full_result->outputs[model_index] = subset_result->outputs[model_index];
        full_result->top_pick_index[model_index] = subset_result->top_pick_index[model_index];
        full_result->columns[column_index] = subset_result->columns[column_index];
        full_result->model_is_skipped[model_index] = 0;
    }
    free(subset_texts);
    free(subset_results);
    return succeeded;
}

int probe_phase_models_cascade_only(const Probe *probe,
                                    const char *const *texts,
                                    size_t text_count,
                                    ProbeTurnResult *results,
                                    ProbeModelStats *model_stats,
                                    char *error_text,
                                    size_t error_text_size)
{
    size_t *text_indices = (size_t *)malloc((text_count + 1) * sizeof(size_t));
    size_t model_index;
    size_t text_index;
    int succeeded = 1;

    if (text_indices == NULL) {
        set_error(error_text, error_text_size, "out of memory");
        return 0;
    }
    for (text_index = 0; text_index < text_count; text_index++) {
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            results[text_index].model_is_skipped[model_index] = 1;
        }
    }
    for (model_index = 0; succeeded && model_index < PROBE_MODEL_COUNT; model_index++) {
        size_t subset_count = 0;

        memset(&model_stats[model_index], 0, sizeof(model_stats[model_index]));
        for (text_index = 0; text_index < text_count; text_index++) {
            int model_is_needed = model_index == 0;

            if (model_index > 0) {
                model_is_needed = probe_cascade_needs_next_model(&probe->cascade_config, results[text_index].outputs,
                                                                 model_index)
                                  && !results[text_index].model_is_skipped[model_index - 1];
            }
            if (model_is_needed) {
                text_indices[subset_count] = text_index;
                subset_count = subset_count + 1;
            }
        }
        if (subset_count == 0) {
            continue;
        }
        if (probe->config.progress != NULL) {
            fprintf(probe->config.progress, PROGRESS_MODEL_FORMAT "routing %lu of %lu turns (cascade only)\n",
                    probe_model_name(model_index), (unsigned long)subset_count, (unsigned long)text_count);
        }
        succeeded = run_model_on_subset(probe, model_index, texts, text_indices, subset_count, results,
                                        &model_stats[model_index], error_text, error_text_size);
    }
    free(text_indices);
    return succeeded;
}

int probe_cascade_reply_model_index(const ProbeTurnResult *result, size_t *model_index)
{
    const CascadeResult *cascade = &result->cascade;
    int stopped_on_one_model = cascade->stop == CASCADE_STOP_CONFIDENT || cascade->stop == CASCADE_STOP_AGREE;

    if (!stopped_on_one_model || crisis_verdict_is_crisis(&cascade->verdict)) {
        return 0;
    }
    if (cascade->stop_stage >= PROBE_MODEL_COUNT) {
        return 0;
    }
    *model_index = cascade->stop_stage;
    return 1;
}

int probe_reply_cycle_position(const ProbeConversations *conversations,
                               int intent_index,
                               size_t *position,
                               size_t *count)
{
    const ReplyList *list;

    if (intent_index < 0 || (size_t)intent_index >= ROUTER_MAX_INTENTS) {
        return 0;
    }
    list = &conversations->spoken.lists[intent_index];
    if (list->count == 0) {
        return 0;
    }
    *count = list->count;
    /* next_index is the reply the cycle gives next, so the one just used is the one before it */
    *position = list->next_index == 0 ? list->count : list->next_index;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Phase 4: the replies                                                 */
/* ------------------------------------------------------------------ */

int probe_conversations_open(const Probe *probe,
                             ProbeConversations *conversations,
                             char *error_text,
                             size_t error_text_size)
{
    char guard_replies_path[PROBE_PATH_SIZE];
    char script_replies_path[PROBE_PATH_SIZE];
    char guard_script_path[PROBE_PATH_SIZE];

    memset(conversations, 0, sizeof(*conversations));
    if (!tier_file_path(&probe->config, 1, REPLIES_FILE, guard_replies_path, sizeof(guard_replies_path))
        || !tier_file_path(&probe->config, 0, REPLIES_FILE, script_replies_path, sizeof(script_replies_path))
        || !script_file_path(GUARD_SCRIPT_NAME, guard_script_path, sizeof(guard_script_path))) {
        set_error(error_text, error_text_size, "the replies path is too long");
        return 0;
    }
    if (!reply_context_load(&conversations->spoken, &probe->table, &probe->baseline, guard_replies_path,
                            script_replies_path, guard_script_path, error_text, error_text_size)) {
        return 0;
    }
    probe_flow_load(probe->config.data_directory, probe->config.script_name, &conversations->flow_data);
    conversations->is_open = 1;
    return 1;
}

int probe_conversations_enable_persistent_eliza(const Probe *probe,
                                                ProbeConversations *conversations,
                                                char *error_text,
                                                size_t error_text_size)
{
    char script_file_name[NAME_SIZE];

    if (conversations->eliza_engine != NULL) {
        return 1;
    }
    sprintf(script_file_name, "%.60s%s", probe->config.script_name, SCRIPT_EXTENSION);
    conversations->eliza_engine = eliza_load_script_from_string(probe->baseline.script_text, script_file_name,
                                                                error_text, error_text_size);
    return conversations->eliza_engine != NULL;
}

void probe_conversations_close(ProbeConversations *conversations)
{
    if (!conversations->is_open) {
        return;
    }
    reply_context_free(&conversations->spoken);
    if (conversations->eliza_engine != NULL) {
        eliza_free(conversations->eliza_engine);
        conversations->eliza_engine = NULL;
    }
    conversations->is_open = 0;
}

int probe_conversations_save_state(const ProbeConversations *conversations, ProbeConversationState *state)
{
    const ReplyContext *context = &conversations->spoken;
    size_t intent_index;

    memset(state, 0, sizeof(*state));
    if (conversations->eliza_engine != NULL) {
        state->plain_engine = eliza_state_save(conversations->eliza_engine);
        if (state->plain_engine == NULL) {
            return 0;
        }
    }
    if (context->engine != NULL) {
        state->reply_engine = eliza_state_save(context->engine);
        if (state->reply_engine == NULL) {
            probe_conversation_state_free(state);
            return 0;
        }
    }
    if (context->guard_engine != NULL) {
        state->guard_engine = eliza_state_save(context->guard_engine);
        if (state->guard_engine == NULL) {
            probe_conversation_state_free(state);
            return 0;
        }
    }
    for (intent_index = 0; intent_index < ROUTER_MAX_INTENTS; intent_index++) {
        state->next_index[intent_index] = context->lists[intent_index].next_index;
    }
    state->flow_state = conversations->flow_state;
    state->is_saved = 1;
    return 1;
}

void probe_conversation_restore_spoken(ProbeConversations *conversations, const ProbeConversationState *state)
{
    ReplyContext *context = &conversations->spoken;
    size_t intent_index;

    if (!state->is_saved) {
        return;
    }
    if (context->engine != NULL) {
        eliza_state_restore(context->engine, state->reply_engine);
    }
    if (context->guard_engine != NULL) {
        eliza_state_restore(context->guard_engine, state->guard_engine);
    }
    for (intent_index = 0; intent_index < ROUTER_MAX_INTENTS; intent_index++) {
        context->lists[intent_index].next_index = state->next_index[intent_index];
    }
    conversations->flow_state = state->flow_state;
}

void probe_conversations_restore_state(ProbeConversations *conversations, const ProbeConversationState *state)
{
    if (!state->is_saved) {
        return;
    }
    if (conversations->eliza_engine != NULL) {
        eliza_state_restore(conversations->eliza_engine, state->plain_engine);
    }
    probe_conversation_restore_spoken(conversations, state);
}

void probe_conversation_state_free(ProbeConversationState *state)
{
    eliza_state_free(state->plain_engine);
    state->plain_engine = NULL;
    eliza_state_free(state->reply_engine);
    state->reply_engine = NULL;
    eliza_state_free(state->guard_engine);
    state->guard_engine = NULL;
    state->is_saved = 0;
}

/* Switches step 3 on for a conversation. Each call reopens the word-vector
 * cache, so it sees every vector another conversation added. No model is
 * loaded here. */
static int enable_standin_step(const Probe *probe, ReplyContext *context, char *error_text, size_t error_text_size)
{
    char calibration_path[PROBE_PATH_SIZE];
    char cache_path[PROBE_PATH_SIZE];
    const ModelProfile *profile = profile_table_find(&probe->profiles, STANDIN_MODEL_NAME);

    if (profile == NULL) {
        sprintf(error_text, "step 3 needs the model \"%s\" in %.200s (or give --no-standin)", STANDIN_MODEL_NAME,
                probe->config.profile_path);
        return 0;
    }
    if (!router_join_path(calibration_path, sizeof(calibration_path), probe->config.data_directory,
                          STANDIN_FILE_NAME)
        || !router_join_path(cache_path, sizeof(cache_path), probe->config.cache_directory,
                             STANDIN_WORD_CACHE_NAME)) {
        set_error(error_text, error_text_size, "the stand-in file path is too long");
        return 0;
    }
    return reply_context_enable_standin(context, calibration_path, profile, cache_path, probe->config.min_free_mb,
                                        error_text, error_text_size);
}

/* One turn's answer for one column, in the column's own conversation. */
static void reply_for_one_turn(const Probe *probe, ReplyContext *context, ProbeColumn *column, const char *text)
{
    char error_text[REPLY_ERROR_TEXT_SIZE];
    const char *intent_name;

    column->has_reply = 0;
    if (!column->has_reading) {
        return;
    }
    intent_name = probe_column_intent_name(probe, column);
    if (router_reply(context, text, intent_name, &column->reply, error_text, sizeof(error_text))) {
        column->has_reply = 1;
    } else {
        memset(&column->reply, 0, sizeof(column->reply));
        strncpy(column->reply.text, error_text, REPLY_TEXT_SIZE - 1);
    }
}

/* ------------------------------------------------------------------ */
/* The spoken turn and the conversation-flow rules (probe_flow.h)       */
/* ------------------------------------------------------------------ */

#define GOODBYE_INTENT_NAME "goodbye"
#define GREETING_INTENT_NAME "greeting"
#define PERCENT_FACTOR 100.0
#define FLOW_NOTE_SIZE 200

static int intent_has_name(const Probe *probe, int intent_index, const char *name)
{
    if (intent_index < 0 || (size_t)intent_index >= probe->table.count) {
        return 0;
    }
    return strcmp(probe->table.intents[intent_index].name, name) == 0;
}

/* Rule: a goodbye the cascade is not sure of, in a turn with no farewell cue,
 * takes the cascade's next reading. Changes the column so reports show it.
 * Returns 1 and writes the trace note when it switched. */
static int switch_weak_goodbye(const Probe *probe, const ProbeConversations *conversations,
                               ProbeTurnResult *result, const char *text, char *note)
{
    ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    const RouterChoice *next_reading;
    double goodbye_probability;
    int reading_is_goodbye;
    int below_bar;
    int has_cue;

    reading_is_goodbye = column->has_reading && !column->is_crisis
                         && intent_has_name(probe, column->intent_index, GOODBYE_INTENT_NAME);
    if (!reading_is_goodbye || result->cascade.choice_count < 2) {
        return 0;
    }
    goodbye_probability = column->probability;
    below_bar = goodbye_probability < GOODBYE_SURE_BAR;
    has_cue = probe_flow_has_farewell_cue(&conversations->flow_data, text);
    next_reading = &result->cascade.choices[1];
    if (!below_bar || has_cue || (int)next_reading->class_index == probe->crisis_index) {
        return 0;
    }
    column->intent_index = (int)next_reading->class_index;
    column->probability = next_reading->probability;
    sprintf(note, "goodbye %.1f%% below %.2f and no farewell cue: answered %.60s",
            PERCENT_FACTOR * goodbye_probability, GOODBYE_SURE_BAR, next_reading->name);
    return 1;
}

/* Rule: no spoken reply twice within the window. Asks the reply step again
 * (the rotation or the ELIZA reassembly moves on) and takes the first reply
 * that is new; keeps the last one when every try repeats. Returns 1 and the
 * trace note when the first reply was a repeat. */
static int avoid_repeated_reply(const Probe *probe, ProbeConversations *conversations, ProbeColumn *column,
                                const char *text, char *note, int *repeat_was_kept)
{
    const ProbeFlowState *flow_state = &conversations->flow_state;
    char repeated_text[REPLY_TEXT_SIZE];
    size_t retry_count = 0;
    int was_repeat = probe_flow_reply_was_recent(flow_state, column->reply.text);

    *repeat_was_kept = 0;
    if (!was_repeat) {
        return 0;
    }
    strcpy(repeated_text, column->reply.text);
    while (retry_count < FLOW_REPEAT_RETRIES && column->has_reply
           && probe_flow_reply_was_recent(flow_state, column->reply.text)) {
        reply_for_one_turn(probe, &conversations->spoken, column, text);
        retry_count++;
    }
    if (column->has_reply && probe_flow_reply_was_recent(flow_state, column->reply.text)) {
        sprintf(note, "repeat of \"%.100s\" kept after %d tries", repeated_text, FLOW_REPEAT_RETRIES);
        *repeat_was_kept = 1;
    } else {
        sprintf(note, "repeat of \"%.100s\" avoided", repeated_text);
    }
    return 1;
}

/* Rules welcome back and second hello, on the reply the column speaks. */
static void apply_stage_rules(const Probe *probe, ProbeConversations *conversations, ProbeColumn *column)
{
    ProbeFlowCounts *flow_counts = &conversations->flow_counts;
    const ProbeFlowData *flow_data = &conversations->flow_data;
    const ProbeFlowState *flow_state = &conversations->flow_state;
    int is_goodbye = intent_has_name(probe, column->intent_index, GOODBYE_INTENT_NAME);
    int is_greeting = intent_has_name(probe, column->intent_index, GREETING_INTENT_NAME);
    int is_first_turn = flow_state->spoken_turn_count == 0;

    if (flow_state->previous_was_goodbye && !is_goodbye) {
        if (is_greeting && flow_data->has_welcome_back) {
            strcpy(column->reply.text, flow_data->welcome_back);
            probe_flow_append_detail(&column->reply, "welcome back after a goodbye");
            flow_counts->welcome_back++;
        } else if (!is_greeting && flow_data->has_welcome_back_prefix
                   && probe_flow_prefix_reply(&column->reply, flow_data->welcome_back_prefix)) {
            probe_flow_append_detail(&column->reply, "welcome back after a goodbye");
            flow_counts->welcome_back++;
        }
    } else if (is_greeting && !is_first_turn && !flow_state->previous_was_goodbye && flow_data->has_hello_again) {
        strcpy(column->reply.text, flow_data->hello_again);
        probe_flow_append_detail(&column->reply, "second hello");
        flow_counts->second_hello++;
    }
}

/* The cascade column's reply, as spoken: the flow rules around one reply
 * step, then the conversation's flow memory moves on. */
static void speak_cascade_turn(const Probe *probe, ProbeConversations *conversations, ProbeTurnResult *result,
                               const char *text)
{
    ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    ProbeFlowState *flow_state = &conversations->flow_state;
    char switch_note[FLOW_NOTE_SIZE];
    char repeat_note[FLOW_NOTE_SIZE];
    int did_switch = switch_weak_goodbye(probe, conversations, result, text, switch_note);
    int did_avoid_repeat = 0;
    int repeat_was_kept = 0;

    reply_for_one_turn(probe, &conversations->spoken, column, text);
    if (column->has_reply && !column->is_crisis) {
        did_avoid_repeat = avoid_repeated_reply(probe, conversations, column, text, repeat_note, &repeat_was_kept);
    }
    if (column->has_reply) {
        probe_flow_remember_reply(flow_state, column->reply.text);
        if (did_switch) {
            probe_flow_append_detail(&column->reply, switch_note);
            conversations->flow_counts.weak_goodbye++;
        }
        if (did_avoid_repeat) {
            probe_flow_append_detail(&column->reply, repeat_note);
            if (repeat_was_kept) {
                conversations->flow_counts.repeat_kept++;
            } else {
                conversations->flow_counts.repeat_avoided++;
            }
        }
        if (!column->is_crisis) {
            apply_stage_rules(probe, conversations, column);
        }
    }
    flow_state->previous_was_goodbye = column->has_reading && !column->is_crisis
                                       && intent_has_name(probe, column->intent_index, GOODBYE_INTENT_NAME);
    flow_state->spoken_turn_count++;
}

/* A fresh conversation in the middle of a run: ELIZA's engines, the reply
 * rotations and the flow memory start again. The flow counts keep counting. */
static int start_fresh_conversation(ProbeConversations *conversations, char *error_text, size_t error_text_size)
{
    memset(&conversations->flow_state, 0, sizeof(conversations->flow_state));
    return reply_context_reset(&conversations->spoken, error_text, error_text_size);
}

/* The turn's replies: the model columns preview, the cascade column speaks.
 * Every preview is made from the conversation as it stands before the turn
 * and then taken back, so a preview advances nothing; the cascade column's
 * reply is made last, from the same state, and kept. The conversation thus
 * advances once per turn, by the reply the user is shown, and the model that
 * the cascade stopped on shows that very reply. */
static int reply_for_turns(const Probe *probe, ProbeConversations *conversations, const char *const *texts,
                           size_t text_count, ProbeTurnResult *results, char *error_text, size_t error_text_size)
{
    ReplyContext *spoken = &conversations->spoken;
    size_t text_index;

    for (text_index = 0; text_index < text_count; text_index++) {
        ProbeTurnResult *result = &results[text_index];
        ProbeConversationState state_before_turn;
        size_t model_index;
        int turn_restarts = conversations->restart_before_turn != NULL
                            && conversations->restart_before_turn[text_index];

        if (turn_restarts && !start_fresh_conversation(conversations, error_text, error_text_size)) {
            return 0;
        }
        if (!probe_conversations_save_state(conversations, &state_before_turn)) {
            set_error(error_text, error_text_size, "Out of memory: the replies could not be made.");
            return 0;
        }
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            ProbeColumn *model_column = &result->columns[PROBE_COLUMN_FIRST_MODEL + model_index];

            reply_for_one_turn(probe, spoken, model_column, texts[text_index]);
            probe_conversation_restore_spoken(conversations, &state_before_turn);
        }
        speak_cascade_turn(probe, conversations, result, texts[text_index]);
        probe_conversation_state_free(&state_before_turn);
    }
    return 1;
}

int probe_phase_replies(const Probe *probe,
                        ProbeConversations *conversations,
                        int use_standin,
                        const char *const *texts,
                        size_t text_count,
                        ProbeTurnResult *results,
                        ProbeReplyStats *stats,
                        char *error_text,
                        size_t error_text_size)
{
    ReplyContext *spoken = &conversations->spoken;
    char word_cache_path[PROBE_PATH_SIZE];
    clock_t start = clock();
    long word_cache_size_before = 0;
    long word_cache_size_after = 0;

    memset(stats, 0, sizeof(*stats));
    stats->standin_enabled = use_standin;
    stats->peak_was_reset = begin_peak_measure();
    if (router_join_path(word_cache_path, sizeof(word_cache_path), probe->config.cache_directory,
                         STANDIN_WORD_CACHE_NAME)) {
        word_cache_size_before = file_size_or_zero(word_cache_path);
    }
    if (use_standin) {
        if (!enable_standin_step(probe, spoken, error_text, error_text_size)) {
            return 0;
        }
    } else {
        reply_context_set_standin_enabled(spoken, 0);
    }
    if (probe->config.progress != NULL) {
        fprintf(probe->config.progress, PROGRESS_MODEL_FORMAT "replies, step 3 %s\n", "spoken conversation",
                use_standin ? "on" : "off");
    }
    if (!reply_for_turns(probe, conversations, texts, text_count, results, error_text, error_text_size)) {
        reply_context_release_model(spoken);
        return 0;
    }
    reply_context_release_model(spoken);
    if (router_join_path(word_cache_path, sizeof(word_cache_path), probe->config.cache_directory,
                         STANDIN_WORD_CACHE_NAME)) {
        word_cache_size_after = file_size_or_zero(word_cache_path);
    }
    stats->model_was_loaded = word_cache_size_after > word_cache_size_before;
    stats->total_milliseconds = elapsed_milliseconds(start, clock());
    stats->peak_mb = memory_gate_peak_mb();
    return 1;
}

int probe_reply_for_reading(const Probe *probe,
                            ProbeConversations *conversations,
                            int use_standin,
                            const char *text,
                            const char *intent_name,
                            ReplyResult *result,
                            char *error_text,
                            size_t error_text_size)
{
    ReplyContext *context = &conversations->spoken;
    int replied;

    if (use_standin) {
        if (!enable_standin_step(probe, context, error_text, error_text_size)) {
            return 0;
        }
    } else {
        reply_context_set_standin_enabled(context, 0);
    }
    replied = router_reply(context, text, intent_name, result, error_text, error_text_size);
    reply_context_release_model(context);
    if (replied) {
        /* the user chose this reading: its reply is spoken as it is, with no flow rule applied */
        probe_flow_remember_reply(&conversations->flow_state, result->text);
        conversations->flow_state.previous_was_goodbye = strcmp(intent_name, GOODBYE_INTENT_NAME) == 0;
        conversations->flow_state.spoken_turn_count++;
    }
    return replied;
}

/* ------------------------------------------------------------------ */
/* All four phases                                                      */
/* ------------------------------------------------------------------ */

int probe_analyse_turns(const Probe *probe,
                        ProbeConversations *conversations,
                        int use_standin,
                        const char *const *texts,
                        size_t text_count,
                        ProbeTurnResult *results,
                        ProbeStats *stats,
                        char *error_text,
                        size_t error_text_size)
{
    size_t model_index;

    memset(stats, 0, sizeof(*stats));
    memset(results, 0, text_count * sizeof(ProbeTurnResult));
    if (!run_eliza_phase(probe, conversations->eliza_engine, texts, text_count, results, stats, error_text,
                         error_text_size)) {
        return 0;
    }
    if (probe->config.cascade_only) {
        if (!probe_phase_models_cascade_only(probe, texts, text_count, results, stats->models, error_text,
                                             error_text_size)) {
            return 0;
        }
    } else {
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            if (probe->config.progress != NULL) {
                fprintf(probe->config.progress, PROGRESS_MODEL_FORMAT "routing %lu turns (one model in memory at a time)\n",
                        probe_model_name(model_index), (unsigned long)text_count);
            }
            if (!probe_phase_model(probe, model_index, texts, text_count, results, &stats->models[model_index],
                                   error_text, error_text_size)) {
                return 0;
            }
        }
    }
    if (!probe_phase_cascade(probe, texts, text_count, results, error_text, error_text_size)) {
        return 0;
    }
    return probe_phase_replies(probe, conversations, use_standin, texts, text_count, results, &stats->replies,
                               error_text, error_text_size);
}
