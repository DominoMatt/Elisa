/* Command line for the thought probe. See README.md.
 *
 *   probe batch   a file of turns through every column, with replies and a summary
 *   probe chat    the interactive probe (also what plain `probe` starts); --test saves the turns
 *   probe label   gives labels to the unlabeled turns of a batch file
 *   probe train   the DOCTOR training mode: chat that saves every turn with a label (:wrong fixes the last one)
 *
 * Embedding the data, training and tuning the heads, and scoring are ROUTER's commands
 * (`router embed`, `train`, `tune`, `cascadetune`, `eval`, `cascadeeval`).
 *
 * Only batch, chat, train and label load an encoder. Each model is
 * freed before the next one is loaded, and the memory gate checks free RAM
 * before every load. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "file_util.h"
#include "memory_gate.h"
#include "model_session.h"
#include "router_api.h"
#include "router_baseline.h"
#include "router_cache.h"
#include "probe_ask.h"
#include "gate_backing.h"
#include "gate_cascade.h"
#include "gate_cascade_sim.h"
#include "router_data.h"
#include "router_crisis.h"
#include "router_eval.h"
#include "probe_batch.h"
#include "probe_chat.h"
#include "probe_clarify.h"
#include "probe_core.h"
#include "probe_label.h"
#include "probe_report.h"
#include "router_head.h"
#include "router_reply.h"
#include "router_tune.h"

#define DEFAULT_DATA_DIRECTORY "../shared/data"
#define DEFAULT_CACHE_DIRECTORY "../shared/cache"
#define DEFAULT_HEADS_DIRECTORY "../shared/heads"
#define DEFAULT_PROFILE_PATH "../shared/models.txt"
#define DEFAULT_SCRIPT_NAME "doctor"
#define GUARD_FOLDER "guard"
#define INTENTS_FILE "intents.txt"
#define TRAIN_FILE "train.txt"
#define TEST_FILE "test.txt"
#define CRISIS_TERMS_FILE "crisis_terms.txt"
#define SET_TRAIN "train"
#define SET_TEST "test"

#define MAX_MIN_FREE_MB 100000UL
#define MAX_EPOCHS_LIMIT 100000UL
#define PERCENT 100.0

#define PATH_SIZE 512
#define SOURCE_PATH_SIZE 1100
#define SCRIPT_NAME_MAX_LENGTH 60
#define NAME_SIZE 128
#define MAX_ROUTE_TEXTS 64
#define SHOWN_MISSING_COUNT 5
#define CASCADE_CONFIG_STEM "cascade"
#define CASCADE_CONFIG_EXTENSION ".txt"
#define LINE_SIZE 256

static const char *const KNOWN_MODEL_NAMES[] = {"minilm", "e5", "distilbert"};
#define KNOWN_MODEL_COUNT 3

typedef struct {
    const char *command;
    const char *data_directory;
    const char *cache_directory;
    const char *heads_directory;
    const char *profile_path;
    const char *script_name;          /* the folder data/NAME and ELIZA scripts/NAME.txt */
    const char *out_path;             /* batch: the report is also written to this file */
    unsigned long min_free_mb;
    unsigned long epochs;
    int no_standin;                   /* batch, chat, train: step 3 (stand-in tag) off */
    int test_capture;                 /* chat: save the typed turns as held-out test turns */
    int scratch;                      /* chat, train: save under logs/scratch/ (a throwaway session) */
    int cascade_only;                 /* batch, chat: run only the models the cascade asks */
    int conversations;                /* batch: a new tag starts a fresh spoken conversation */
    int quiet;                        /* chat: only the notice, ELIZA lines, questions and a trace line */
    const char *rule_name;            /* askeval: undecided, top, gap or ratio */
    double rule_value;                /* askeval: the rule's T, G or R */
    int has_rule_value;
    const char *texts[MAX_ROUTE_TEXTS];
    size_t text_count;
} Options;

static void print_usage(const char *program_name)
{
    printf("Usage: %s asktune [--epochs N]\n", program_name);
    printf("       %s askeval --rule undecided|top|gap|ratio [--value X]\n", program_name);
    printf("       %s crisistune [--epochs N]\n", program_name);
    printf("       %s batch FILE [--script NAME] [--no-standin] [--cascade-only] [--conversations] [--out FILE]\n", program_name);
    printf("       %s [chat] [--script NAME] [--no-standin] [--test] [--scratch] [--quiet] [--cascade-only]\n", program_name);
    printf("       %s train [--script NAME] [--no-standin] [--scratch] [--quiet] [--cascade-only]\n", program_name);
    printf("       %s label FILE [--script NAME]\n", program_name);
    printf("\n");
    printf("Runs each user turn through ELIZA 1966, MiniLM, e5, DistilBERT and the cascade, side by side.\n");
    printf("The data and the trained heads are in ../shared; ROUTER makes them (router embed, train, tune,\n");
    printf("cascadetune) and scores them (router eval, cascadeeval).\n");
    printf("\n");
    printf("Commands:\n");
    printf("  asktune  measure when to ask \"DO YOU MEAN X, OR Y?\" (no model loaded): for the rules undecided, top < T,\n"
           "          gap < G and ratio < R, the ask rate, accuracy of the answered turns, pair hits and needless asks\n"
           "          on the training set (5-fold cross-validation), then the marked settings (about 2%%, 5%%, 10%% asked)\n"
           "          confirmed on the test set. It decides and writes nothing\n");
    printf("  askeval  one rule (--rule, with --value for top, gap, ratio) on the test set (no model loaded)\n");
    printf("  crisistune  measure \"a crisis flag from one model alone needs backing\" (no model loaded): for a sweep of\n"
           "          bars on p(crisis) below which a lone flag needs a second model, the crisis recall and false alarms of\n"
           "          the cascade and of all three models (train 5-fold cross-validation, then the test set), each model\n"
           "          alone with a range of floors, and the disagreement rows (a flag below a sure bar stands unless every\n");
    printf("          later model contradicts it), then the flagged test turns. It decides and writes nothing\n");
    printf("  batch   run every turn of FILE through ELIZA 1966, minilm, e5, distilbert and the cascade, one model at a\n");
    printf("          time, with the reply of each column, time and peak RAM per model and (when the lines carry\n");
    printf("          labels) accuracy per column and per tag. A line is a text, or labels<TAB>tag<TAB>text\n");
    printf("  chat    the interactive probe (also what plain %s starts): type turns, see all five columns, each\n", program_name);
    printf("          column one conversation for the whole session; the cascade's reply ends each block as \"ELIZA: ...\".\n");
    printf("          When the top reading is under %.1f times the second it asks \"DO YOU MEAN X, OR Y?\" (answer 1 or 2);\n", CLARIFY_RATIO_THRESHOLD);
    printf("          :quit, :reset, :help (with --test or in train also :next, :prev, :wrong, :other). Run it, like every\n");
    printf("          command that may load a model, as: flock ../.model.lock %s chat\n", program_name);
    printf("  train   the DOCTOR training mode: chat (same screen, cascade and commands) that saves every turn with a label, the\n"
           "          cascade's intent, unless you type :wrong after it and pick the reading you meant (0: unknown); :other is the\n"
           "          same with the intent names. Both also work with chat --test.\n");
    printf("          %d%% of the turns, by a fixed hash of the text, are held out to logs/SCRIPT/user_test.txt; the rest go to\n"
           "          logs/SCRIPT/user_train.txt; crisis-flagged turns go to crisis_flags.txt.\n", CHAT_TRAIN_HELD_OUT_PERCENT);
    printf("          The last turn is saved when the next is typed or on :quit. Not used for training yet.\n"
           "          Run it as: flock ../.model.lock %s train\n", program_name);
    printf("  label   for each line \"-<TAB>tag<TAB>text\" of FILE, show the readings of the three models and ask for the\n");
    printf("          label (numbers such as 2 1, 0 and an intent name, or Enter to skip); the file is rewritten safely\n");
    printf("\n");
    printf("Options:\n");
    printf("  --data DIR         folder holding guard/ and one folder per script (default %s)\n",
           DEFAULT_DATA_DIRECTORY);
    printf("  --cache DIR        folder for the embedding stores (default %s)\n", DEFAULT_CACHE_DIRECTORY);
    printf("  --heads DIR        folder for the trained heads (default %s)\n", DEFAULT_HEADS_DIRECTORY);
    printf("  --models PATH      model profile file (default %s)\n", DEFAULT_PROFILE_PATH);
    printf("  --script NAME      the script to route for: data/guard/ plus data/NAME/ (default %s)\n", DEFAULT_SCRIPT_NAME);
    printf("  --epochs N         asktune, crisistune: training epochs (default %d)\n", HEAD_DEFAULT_EPOCHS);
    printf("  --no-standin       batch, chat, train: skip step 3 (the stand-in tag); DistilBERT is then never loaded\n");
    printf("  --out FILE         batch: also write the report to FILE\n");
    printf("  --scratch          chat --test, train: a throwaway session (a demo, a checklist run): everything is saved under\n                     logs/scratch/SCRIPT/ instead of the real logs, and nothing reads it\n");
    printf("  --quiet            chat: show only the notice, the \"ELIZA:\" lines, the questions and a one-line trace\n");
    printf("  --conversations    batch: the spoken conversation starts fresh whenever a turn's tag differs from the previous turn's\n");
    printf("  --cascade-only     batch, chat: run only the models the cascade asks (MiniLM first, e5 and DistilBERT only when it\n"
           "                     goes on); the others print \"(not run)\". --test then logs crisis only from the models that ran\n");
    printf("  --test             chat: save each typed turn (never a crisis turn) to logs/SCRIPT/user_test.txt, held out; the whole\n                     session is also saved to logs/SCRIPT/session_DATE_TIME.txt\n");
    printf("  --min-free-mb N    refuse to load a model below N MB of free memory (default: file size + 200)\n");
    printf("  --help             show this text\n");
}

/* ------------------------------------------------------------------ */
/* Arguments                                                            */
/* ------------------------------------------------------------------ */

static int parse_whole_number(const char *value, unsigned long limit, unsigned long *number)
{
    char *end = NULL;
    unsigned long parsed;

    if (value[0] < '0' || value[0] > '9') {
        return 0;
    }
    parsed = strtoul(value, &end, 10);
    if (*end != '\0' || parsed > limit) {
        return 0;
    }
    *number = parsed;
    return 1;
}

/* A script name is a folder name: letters, digits, underscore, hyphen. */
static int script_name_is_valid(const char *name)
{
    size_t index;
    size_t length = strlen(name);

    if (length == 0 || length > SCRIPT_NAME_MAX_LENGTH) {
        return 0;
    }
    for (index = 0; index < length; index++) {
        char character = name[index];
        int is_letter = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z');
        int is_digit = character >= '0' && character <= '9';

        if (!is_letter && !is_digit && character != '_' && character != '-') {
            return 0;
        }
    }
    return 1;
}

static int option_needs_value(const char *argument)
{
    static const char *const NAMES[] = {"--data", "--cache", "--heads", "--models", "--script", "--epochs",
                                        "--min-free-mb", "--out", "--rule", "--value"};
    size_t index;

    for (index = 0; index < sizeof(NAMES) / sizeof(NAMES[0]); index++) {
        if (strcmp(argument, NAMES[index]) == 0) {
            return 1;
        }
    }
    return 0;
}

static int apply_option_value(Options *options, const char *argument, const char *value)
{
    if (strcmp(argument, "--data") == 0) {
        options->data_directory = value;
    } else if (strcmp(argument, "--cache") == 0) {
        options->cache_directory = value;
    } else if (strcmp(argument, "--heads") == 0) {
        options->heads_directory = value;
    } else if (strcmp(argument, "--models") == 0) {
        options->profile_path = value;
    } else if (strcmp(argument, "--script") == 0) {
        options->script_name = value;
    } else if (strcmp(argument, "--out") == 0) {
        options->out_path = value;
    } else if (strcmp(argument, "--epochs") == 0) {
        if (!parse_whole_number(value, MAX_EPOCHS_LIMIT, &options->epochs) || options->epochs == 0) {
            fprintf(stderr, "--epochs expects a whole number from 1 to %lu, found \"%s\"\n",
                    MAX_EPOCHS_LIMIT, value);
            return 0;
        }
    } else if (strcmp(argument, "--rule") == 0) {
        options->rule_name = value;
    } else if (strcmp(argument, "--value") == 0) {
        char *value_end = NULL;

        options->rule_value = strtod(value, &value_end);
        options->has_rule_value = 1;
        if (*value_end != '\0' || options->rule_value <= 0.0) {
            fprintf(stderr, "--value expects a number above 0, found \"%s\"\n", value);
            return 0;
        }
    } else if (!parse_whole_number(value, MAX_MIN_FREE_MB, &options->min_free_mb)) {
        fprintf(stderr, "--min-free-mb expects a whole number from 0 to %lu, found \"%s\"\n",
                MAX_MIN_FREE_MB, value);
        return 0;
    }
    return 1;
}

/* Returns 1 to go on, 0 to stop with status 0 (--help), -1 on a bad argument. */
static int parse_arguments(int argc, char **argv, Options *options)
{
    int index;

    memset(options, 0, sizeof(*options));
    options->data_directory = DEFAULT_DATA_DIRECTORY;
    options->cache_directory = DEFAULT_CACHE_DIRECTORY;
    options->heads_directory = DEFAULT_HEADS_DIRECTORY;
    options->profile_path = DEFAULT_PROFILE_PATH;
    options->script_name = DEFAULT_SCRIPT_NAME;
    options->epochs = HEAD_DEFAULT_EPOCHS;
    for (index = 1; index < argc; index++) {
        const char *argument = argv[index];

        if (strcmp(argument, "--help") == 0 || strcmp(argument, "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (option_needs_value(argument)) {
            if (index + 1 >= argc) {
                fprintf(stderr, "%s expects a value\n", argument);
                return -1;
            }
            if (!apply_option_value(options, argument, argv[index + 1])) {
                return -1;
            }
            index++;
        } else if (strcmp(argument, "--no-standin") == 0) {
            options->no_standin = 1;
        } else if (strcmp(argument, "--test") == 0) {
            options->test_capture = 1;
        } else if (strcmp(argument, "--scratch") == 0) {
            options->scratch = 1;
        } else if (strcmp(argument, "--quiet") == 0) {
            options->quiet = 1;
        } else if (strcmp(argument, "--conversations") == 0) {
            options->conversations = 1;
        } else if (strcmp(argument, "--cascade-only") == 0) {
            options->cascade_only = 1;
        } else if (argument[0] == '-' && argument[1] == '-') {
            fprintf(stderr, "unknown option %s (try --help)\n", argument);
            return -1;
        } else if (options->command == NULL) {
            options->command = argument;
        } else if (options->text_count < MAX_ROUTE_TEXTS) {
            options->texts[options->text_count] = argument;
            options->text_count = options->text_count + 1;
        } else {
            fprintf(stderr, "too many texts (at most %d)\n", MAX_ROUTE_TEXTS);
            return -1;
        }
    }
    if (!script_name_is_valid(options->script_name)) {
        fprintf(stderr, "--script expects a folder name (letters, digits, _ and -, at most %d characters), found \"%s\"\n",
                SCRIPT_NAME_MAX_LENGTH, options->script_name);
        return -1;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Shared helpers                                                       */
/* ------------------------------------------------------------------ */

/* The two folders of a script: data/guard and data/NAME. */
static int tier_path(const Options *options, int guard_tier, const char *file_name, char *path, size_t path_size)
{
    char folder[PATH_SIZE];
    const char *tier_name = guard_tier ? GUARD_FOLDER : options->script_name;

    return router_join_path(folder, sizeof(folder), options->data_directory, tier_name)
           && router_join_path(path, path_size, folder, file_name);
}

static int load_intents(const Options *options, IntentTable *table)
{
    char guard_path[PATH_SIZE];
    char script_path[PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];

    if (!tier_path(options, 1, INTENTS_FILE, guard_path, sizeof(guard_path))
        || !tier_path(options, 0, INTENTS_FILE, script_path, sizeof(script_path))
        || !intent_table_load_tiers(guard_path, script_path, table, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    return 1;
}

static const char *data_file_for_set(const char *set_name)
{
    return strcmp(set_name, SET_TRAIN) == 0 ? TRAIN_FILE : TEST_FILE;
}

/* Loads the guard and script examples of one set. source_path receives
 * "guard-file+script-file" for the cache header. */
static int load_examples(const Options *options,
                         const IntentTable *table,
                         const char *set_name,
                         ExampleSet *set,
                         char *source_path,
                         size_t source_path_size)
{
    char guard_path[PATH_SIZE];
    char script_path[PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    const char *file_name = data_file_for_set(set_name);
    int two_labels_allowed = strcmp(set_name, SET_TEST) == 0;

    if (!tier_path(options, 1, file_name, guard_path, sizeof(guard_path))
        || !tier_path(options, 0, file_name, script_path, sizeof(script_path))
        || strlen(guard_path) + strlen(script_path) + 2 > source_path_size
        || !example_set_load_tiers(guard_path, script_path, table, two_labels_allowed, set, error_text,
                                   sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    sprintf(source_path, "%s+%s", guard_path, script_path);
    return 1;
}

static int build_file_path(const char *directory, const char *model_name, const char *middle,
                           const char *extension, char *path, size_t path_size)
{
    char file_name[NAME_SIZE];

    if (strlen(model_name) + strlen(middle) + strlen(extension) + 1 >= sizeof(file_name)) {
        return 0;
    }
    sprintf(file_name, "%s%s%s", model_name, middle, extension);
    return router_join_path(path, path_size, directory, file_name);
}

/* cache/minilm.store: every text the model has embedded, for all scripts and sets */
static int store_path(const Options *options, const char *model_name, char *path, size_t path_size)
{
    return build_file_path(options->cache_directory, model_name, "", ".store", path, path_size);
}

/* heads/minilm.doctor.head */
static int head_path(const Options *options, const char *model_name, char *path, size_t path_size)
{
    char middle[NAME_SIZE];

    if (strlen(options->script_name) > SCRIPT_NAME_MAX_LENGTH) {
        return 0;
    }
    sprintf(middle, ".%.60s", options->script_name);
    return build_file_path(options->heads_directory, model_name, middle, ".head", path, path_size);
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
/* The embedding stores                                                 */
/* ------------------------------------------------------------------ */

/* Opens the store of one model after checking that it belongs to the model's
 * current profile and weights. Loads no model. A cut-off last line that was
 * dropped is reported as a warning. */
static int open_model_store(const Options *options, const ProfileTable *profiles, const char *model_name,
                            const ModelProfile **profile_found, EmbeddingStore *store)
{
    const ModelProfile *profile = profile_table_find(profiles, model_name);
    StoreIdentity identity;
    char path[PATH_SIZE];
    char warning_text[STORE_WARNING_TEXT_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];

    if (profile == NULL) {
        fprintf(stderr, "unknown model \"%s\" (not in %s)\n", model_name, options->profile_path);
        return 0;
    }
    if (!store_path(options, model_name, path, sizeof(path))) {
        fprintf(stderr, "the store path of %s is too long\n", model_name);
        return 0;
    }
    if (!store_identity_from_profile(profile, &identity, error_text, sizeof(error_text))
        || !store_open(store, path, &identity, warning_text, sizeof(warning_text), error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    if (warning_text[0] != '\0') {
        fprintf(stderr, "warning: %s\n", warning_text);
    }
    *profile_found = profile;
    return 1;
}

/* Takes the vectors of every text of set from the model's store. Refuses,
 * with the first missing texts, when some have no stored vector. */
static int load_set_vectors(const Options *options, const ProfileTable *profiles, const char *model_name,
                            const ExampleSet *set, VectorMatrix *matrix)
{
    EmbeddingStore store;
    const ModelProfile *profile;
    const char *first_missing[SHOWN_MISSING_COUNT];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t missing_count = 0;
    size_t missing_index;
    int gathered;

    if (!open_model_store(options, profiles, model_name, &profile, &store)) {
        return 0;
    }
    error_text[0] = '\0';
    gathered = store_gather(&store, set, matrix, first_missing, SHOWN_MISSING_COUNT, &missing_count, error_text,
                            sizeof(error_text));
    store_close(&store);
    if (gathered) {
        return 1;
    }
    if (missing_count == 0) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    fprintf(stderr, "%lu texts have no stored vector for %s; run router embed --model %s --script %s\n",
            (unsigned long)missing_count, model_name, model_name, options->script_name);
    for (missing_index = 0; missing_index < missing_count && missing_index < SHOWN_MISSING_COUNT; missing_index++) {
        fprintf(stderr, "  \"%s\"\n", first_missing[missing_index]);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* The saved heads                                                      */
/* ------------------------------------------------------------------ */

/* The crisis floor of the head file already at path, or the default when
 * there is none (or it cannot be read). */
static double saved_crisis_floor(const char *path)
{
    Head saved;
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    double floor_value = HEAD_DEFAULT_CRISIS_FLOOR;

    if (file_exists(path) && head_load(path, &saved, error_text, sizeof(error_text))) {
        floor_value = saved.crisis_floor;
        head_free(&saved);
    }
    return floor_value;
}

/* ------------------------------------------------------------------ */
/* The crisis terms                                                     */
/* ------------------------------------------------------------------ */

/* Loads data/guard/crisis_terms.txt. Returns 1 when loaded; 0 with a
 * warning when the file is missing or bad (the term net is then off). */
static int load_crisis_terms(const Options *options, CrisisTerms *terms)
{
    char path[PATH_SIZE];
    char error_text[CRISIS_ERROR_TEXT_SIZE];

    if (!tier_path(options, 1, CRISIS_TERMS_FILE, path, sizeof(path))) {
        fprintf(stderr, "warning: the crisis terms path is too long; the term net is off\n");
        return 0;
    }
    if (!file_exists(path)) {
        fprintf(stderr, "warning: no %s; the crisis term net is off\n", path);
        return 0;
    }
    if (!crisis_terms_load(path, terms, error_text, sizeof(error_text))) {
        fprintf(stderr, "warning: %s; the crisis term net is off\n", error_text);
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* The cascade's thresholds                                             */
/* ------------------------------------------------------------------ */

/* heads/cascade.SCRIPT.txt */
static int cascade_config_path(const Options *options, char *path, size_t path_size)
{
    char middle[NAME_SIZE];

    sprintf(middle, ".%.60s", options->script_name);
    return build_file_path(options->heads_directory, CASCADE_CONFIG_STEM, middle, CASCADE_CONFIG_EXTENSION, path,
                           path_size);
}

static int load_cascade_config(const Options *options, CascadeConfig *config)
{
    char path[PATH_SIZE];
    char error_text[CASCADE_ERROR_TEXT_SIZE];

    if (!cascade_config_path(options, path, sizeof(path))) {
        fprintf(stderr, "the cascade thresholds path is too long\n");
        return 0;
    }
    if (!file_exists(path)) {
        fprintf(stderr, "no %s; run router cascadetune --script %s first\n", path, options->script_name);
        return 0;
    }
    if (!cascade_config_load(path, config, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* The cascade on cached vectors                                        */
/* ------------------------------------------------------------------ */

/* Every model's class probabilities and crisis verdicts for one example set. */
typedef struct {
    double *probabilities[KNOWN_MODEL_COUNT];
    CrisisVerdict *verdicts[KNOWN_MODEL_COUNT];
    const char *class_names[ROUTER_MAX_INTENTS];
    CascadeSimTable table;
} SimData;

static void sim_data_free(SimData *data)
{
    size_t model_index;

    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        free(data->probabilities[model_index]);
        free(data->verdicts[model_index]);
        data->probabilities[model_index] = NULL;
        data->verdicts[model_index] = NULL;
    }
}

static int sim_data_allocate(SimData *data, const IntentTable *table, size_t example_count)
{
    size_t model_index;
    size_t class_index;

    memset(data, 0, sizeof(*data));
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        data->probabilities[model_index] = (double *)malloc((example_count + 1) * table->count * sizeof(double));
        data->verdicts[model_index] = (CrisisVerdict *)malloc((example_count + 1) * sizeof(CrisisVerdict));
        if (data->probabilities[model_index] == NULL || data->verdicts[model_index] == NULL) {
            sim_data_free(data);
            fprintf(stderr, "out of memory\n");
            return 0;
        }
        data->table.models[model_index].probabilities = data->probabilities[model_index];
        data->table.models[model_index].verdicts = data->verdicts[model_index];
    }
    for (class_index = 0; class_index < table->count; class_index++) {
        data->class_names[class_index] = table->intents[class_index].name;
    }
    data->table.model_count = KNOWN_MODEL_COUNT;
    data->table.class_count = table->count;
    data->table.class_names = data->class_names;
    return 1;
}

/* The crisis verdict of every example of set, from its probability rows. */
static void fill_verdicts(const SimData *data, size_t model_index, const ExampleSet *set, int crisis_index,
                          double crisis_floor, const CrisisTerms *terms)
{
    size_t example_index;
    size_t class_count = data->table.class_count;

    for (example_index = 0; example_index < set->count; example_index++) {
        const double *row = data->probabilities[model_index] + example_index * class_count;
        CrisisVerdict *verdict = &data->verdicts[model_index][example_index];

        crisis_decide_from_probabilities(row, class_count, crisis_index, crisis_floor, verdict);
        crisis_apply_terms(verdict, terms, set->items[example_index].text);
    }
}

static const char **example_text_pointers(const ExampleSet *set)
{
    const char **texts = (const char **)malloc((set->count + 1) * sizeof(const char *));
    size_t example_index;

    if (texts == NULL) {
        return NULL;
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        texts[example_index] = set->items[example_index].text;
    }
    return texts;
}

/* A full head file, checked against the current intent list. */
static int load_full_head(const Options *options, const IntentTable *table, const char *model_name, Head *head)
{
    char path[PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t class_index;

    if (!head_path(options, model_name, path, sizeof(path))) {
        fprintf(stderr, "the head path is too long\n");
        return 0;
    }
    if (!head_load(path, head, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s (run router train --model %s --script %s)\n", error_text, model_name,
                options->script_name);
        return 0;
    }
    if (head->class_count != table->count) {
        fprintf(stderr, "%s: the head was trained for another intent list; run router train --model %s\n", path,
                model_name);
        head_free(head);
        return 0;
    }
    for (class_index = 0; class_index < table->count; class_index++) {
        if (strcmp(head->class_names[class_index], table->intents[class_index].name) != 0) {
            fprintf(stderr, "%s: the head was trained for another intent list; run router train --model %s\n",
                    path, model_name);
            head_free(head);
            return 0;
        }
    }
    return 1;
}

/* The probabilities and crisis verdicts of one trained head on the cached vectors of set. */
static int fill_from_head(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                          const ExampleSet *set, const CrisisTerms *terms, int crisis_index, size_t model_index,
                          SimData *data)
{
    const char *model_name = KNOWN_MODEL_NAMES[model_index];
    VectorMatrix matrix;
    Head head;
    size_t example_index;

    if (!load_full_head(options, table, model_name, &head)) {
        return 0;
    }
    if (!load_set_vectors(options, profiles, model_name, set, &matrix)) {
        head_free(&head);
        return 0;
    }
    if (matrix.dimension != head.dimension) {
        fprintf(stderr, "%s: the stored vectors have %lu dimensions, the head %lu; run router train --model %s\n",
                model_name, (unsigned long)matrix.dimension, (unsigned long)head.dimension, model_name);
        vector_matrix_free(&matrix);
        head_free(&head);
        return 0;
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        head_probabilities(&head, matrix.vectors + example_index * matrix.dimension,
                           data->probabilities[model_index] + example_index * table->count);
    }
    fill_verdicts(data, model_index, set, crisis_index, head.crisis_floor, terms);
    vector_matrix_free(&matrix);
    head_free(&head);
    return 1;
}

/* ------------------------------------------------------------------ */
/* asktune and askeval: when to ask "DO YOU MEAN X, OR Y?"              */
/* ------------------------------------------------------------------ */

/* The sweeps of asktune, one table row per setting. */
static const double ASK_TOP_GRID[] = {0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95};
static const double ASK_GAP_GRID[] = {0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50};
static const double ASK_RATIO_GRID[] = {1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0};
#define ASK_GRID_COUNT 8
#define ASK_SWEPT_RULE_COUNT 3
#define ASK_SETTING_LABEL_SIZE 32
#define ASK_NOTE_SIZE 64

static const AskRuleKind ASK_SWEPT_RULES[ASK_SWEPT_RULE_COUNT] = {ASK_RULE_TOP_BELOW, ASK_RULE_GAP_BELOW,
                                                                  ASK_RULE_RATIO_BELOW};

static const double *ask_grid_for_rule(AskRuleKind kind)
{
    if (kind == ASK_RULE_TOP_BELOW) {
        return ASK_TOP_GRID;
    }
    if (kind == ASK_RULE_GAP_BELOW) {
        return ASK_GAP_GRID;
    }
    return ASK_RATIO_GRID;
}

static const char *ask_rule_title(AskRuleKind kind)
{
    if (kind == ASK_RULE_UNDECIDED) {
        return "(a) ask when the cascade ended undecided (today)";
    }
    if (kind == ASK_RULE_TOP_BELOW) {
        return "(b) ask when the top probability is below T";
    }
    if (kind == ASK_RULE_GAP_BELOW) {
        return "(c) ask when top minus second is below G";
    }
    return "(d) ask when top / second is below R";
}

static void ask_setting_label(const AskRule *rule, char *label, size_t label_size)
{
    const char *letter = "T";

    if (rule->kind == ASK_RULE_UNDECIDED) {
        strncpy(label, "undecided", label_size - 1);
        label[label_size - 1] = '\0';
        return;
    }
    if (rule->kind == ASK_RULE_GAP_BELOW) {
        letter = "G";
    }
    if (rule->kind == ASK_RULE_RATIO_BELOW) {
        letter = "R";
    }
    sprintf(label, "%s=%.3f", letter, rule->setting);
}

static void ask_print_rule_row(const AskRule *rule, const AskTurn *turns, size_t turn_count, const char *note)
{
    AskStats stats;
    char label[ASK_SETTING_LABEL_SIZE];

    ask_evaluate(rule, turns, turn_count, &stats);
    ask_setting_label(rule, label, sizeof(label));
    ask_print_table_row(stdout, label, &stats, note);
}

static void ask_print_baseline(const char *set_name, const AskTurn *turns, size_t turn_count)
{
    AskRule never_asks;
    AskStats stats;
    size_t undecided_count = 0;
    size_t turn_index;

    never_asks.kind = ASK_RULE_TOP_BELOW;
    never_asks.setting = 0.0;
    ask_evaluate(&never_asks, turns, turn_count, &stats);
    for (turn_index = 0; turn_index < turn_count; turn_index++) {
        if (turns[turn_index].undecided) {
            undecided_count = undecided_count + 1;
        }
    }
    printf("%s: %lu turns; never asking, the cascade's answer is right on %.1f%% (%lu); %lu undecided; %lu may never be asked\n",
           set_name, (unsigned long)turn_count, PERCENT * ask_baseline_accuracy(&stats),
           (unsigned long)stats.top_correct, (unsigned long)undecided_count, (unsigned long)stats.unaskable_count);
}

/* The cascade on the cached probabilities of data, then the ask turns of every example. */
static AskTurn *build_ask_turns(const CascadeConfig *config, const SimData *data, const ExampleSet *set,
                                int crisis_index, int gibberish_index)
{
    CascadeConfig stage_config = *config;
    CascadeResult *results = (CascadeResult *)malloc((set->count + 1) * sizeof(CascadeResult));
    AskTurn *turns = (AskTurn *)malloc((set->count + 1) * sizeof(AskTurn));
    const char **texts = example_text_pointers(set);
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t crisis_class = crisis_index < 0 ? ASK_NO_CLASS : (size_t)crisis_index;
    size_t gibberish_class = gibberish_index < 0 ? ASK_NO_CLASS : (size_t)gibberish_index;
    size_t example_index;
    int simulated;

    if (results == NULL || turns == NULL || texts == NULL) {
        fprintf(stderr, "out of memory\n");
        free(results);
        free(turns);
        free(texts);
        return NULL;
    }
    stage_config.stage_count = KNOWN_MODEL_COUNT;
    simulated = cascade_simulate(&stage_config, &data->table, texts, set->count, results, error_text,
                                 sizeof(error_text));
    if (!simulated) {
        fprintf(stderr, "%s\n", error_text);
        free(results);
        free(turns);
        free(texts);
        return NULL;
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        const Example *example = &set->items[example_index];

        ask_turn_build(&results[example_index], example->intent_indices, example->label_count, crisis_class,
                       gibberish_class, &turns[example_index]);
    }
    free(results);
    free(texts);
    return turns;
}

/* The marked settings of one rule: its three target ask rates, found on the training turns. */
typedef struct {
    double settings[ASK_TARGET_COUNT];
} AskMarks;

static void ask_print_marked_rows(AskRuleKind kind, const AskMarks *marks, const AskTurn *turns, size_t turn_count)
{
    size_t target_index;

    for (target_index = 0; target_index < ASK_TARGET_COUNT; target_index++) {
        AskRule rule;
        char note[ASK_NOTE_SIZE];

        rule.kind = kind;
        rule.setting = marks->settings[target_index];
        sprintf(note, "<- marked: nearest %.0f%% on train", PERCENT * ASK_TARGET_RATES[target_index]);
        ask_print_rule_row(&rule, turns, turn_count, note);
    }
}

/* The train cross-validation data of asktune: every model's out-of-fold probabilities and verdicts. */
static int fill_out_of_fold(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                            const ExampleSet *train_set, const CrisisTerms *terms, int crisis_index, SimData *data)
{
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t model_index;

    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        VectorMatrix matrix;
        char saved_head_path[PATH_SIZE];
        double crisis_floor = HEAD_DEFAULT_CRISIS_FLOOR;
        int tuned;

        if (!load_set_vectors(options, profiles, KNOWN_MODEL_NAMES[model_index], train_set, &matrix)) {
            return 0;
        }
        tuned = tune_out_of_fold_probabilities(table, train_set, matrix.vectors, matrix.dimension,
                                               (size_t)options->epochs, data->probabilities[model_index], error_text,
                                               sizeof(error_text));
        vector_matrix_free(&matrix);
        if (!tuned) {
            fprintf(stderr, "%s\n", error_text);
            return 0;
        }
        if (head_path(options, KNOWN_MODEL_NAMES[model_index], saved_head_path, sizeof(saved_head_path))) {
            crisis_floor = saved_crisis_floor(saved_head_path);
        }
        fill_verdicts(data, model_index, train_set, crisis_index, crisis_floor, terms);
        printf("  %s: held-out probabilities ready\n", KNOWN_MODEL_NAMES[model_index]);
    }
    return 1;
}

/* The test set data of asktune and askeval: each model's saved head on the cached test vectors. */
static int fill_from_saved_heads(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                                 const ExampleSet *test_set, const CrisisTerms *terms, int crisis_index,
                                 SimData *data)
{
    size_t model_index;

    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        if (!fill_from_head(options, profiles, table, test_set, terms, crisis_index, model_index, data)) {
            return 0;
        }
    }
    return 1;
}

static int command_asktune(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet train_set;
    ExampleSet test_set;
    CrisisTerms crisis_terms;
    CascadeConfig config;
    SimData train_data;
    SimData test_data;
    AskTurn *train_turns = NULL;
    AskTurn *test_turns = NULL;
    AskMarks marks[ASK_SWEPT_RULE_COUNT];
    AskRule undecided_rule;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    size_t rule_index;
    size_t grid_index;
    size_t target_index;
    int crisis_index;
    int gibberish_index;
    int has_terms;
    int train_loaded = 0;
    int test_loaded = 0;
    int succeeded = 0;

    memset(&train_data, 0, sizeof(train_data));
    memset(&test_data, 0, sizeof(test_data));
    undecided_rule.kind = ASK_RULE_UNDECIDED;
    undecided_rule.setting = 0.0;
    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    if (!load_intents(options, &table) || !load_cascade_config(options, &config)) {
        return 1;
    }
    if (!load_examples(options, &table, SET_TRAIN, &train_set, source_path, sizeof(source_path))) {
        return 1;
    }
    train_loaded = 1;
    if (!load_examples(options, &table, SET_TEST, &test_set, source_path, sizeof(source_path))) {
        goto cleanup;
    }
    test_loaded = 1;
    crisis_index = intent_table_find(&table, CRISIS_INTENT_NAME);
    gibberish_index = intent_table_find(&table, ASK_GIBBERISH_INTENT_NAME);
    if (!sim_data_allocate(&train_data, &table, train_set.count)
        || !sim_data_allocate(&test_data, &table, test_set.count)) {
        goto cleanup;
    }

    printf("ask tuning: %d-fold cross-validation on %lu training examples, %lu epochs per fold (no model loaded)\n",
           TUNE_FOLD_COUNT, (unsigned long)train_set.count, (unsigned long)options->epochs);
    printf("the cascade thresholds are the saved ones: confidence %.2f, margin %.2f\n", config.confidence_threshold,
           config.margin_threshold);
    if (!fill_out_of_fold(options, &profiles, &table, &train_set, has_terms ? &crisis_terms : NULL, crisis_index,
                          &train_data)) {
        goto cleanup;
    }
    train_turns = build_ask_turns(&config, &train_data, &train_set, crisis_index, gibberish_index);
    if (train_turns == NULL) {
        goto cleanup;
    }
    printf("\n=== TRAIN, 5-fold cross-validation (heads trained on the other folds) ===\n");
    ask_print_baseline("train", train_turns, train_set.count);
    printf("columns: ask rate = share of turns asked; answered acc. = right among the turns answered without asking;\n"
           "pair hit = asked turns with a right label among the two offered; needless = asked turns whose top was\n"
           "already right; effective acc. = (answered right + pair hits) / all turns\n");

    printf("\n%s\n", ask_rule_title(ASK_RULE_UNDECIDED));
    ask_print_table_header(stdout);
    ask_print_rule_row(&undecided_rule, train_turns, train_set.count, "");

    for (rule_index = 0; rule_index < ASK_SWEPT_RULE_COUNT; rule_index++) {
        AskRuleKind kind = ASK_SWEPT_RULES[rule_index];
        const double *grid = ask_grid_for_rule(kind);

        printf("\n%s\n", ask_rule_title(kind));
        ask_print_table_header(stdout);
        for (grid_index = 0; grid_index < ASK_GRID_COUNT; grid_index++) {
            AskRule rule;

            rule.kind = kind;
            rule.setting = grid[grid_index];
            ask_print_rule_row(&rule, train_turns, train_set.count, "");
        }
        for (target_index = 0; target_index < ASK_TARGET_COUNT; target_index++) {
            marks[rule_index].settings[target_index] = ask_find_setting_for_rate(kind, train_turns, train_set.count,
                                                                                 ASK_TARGET_RATES[target_index]);
        }
        ask_print_marked_rows(kind, &marks[rule_index], train_turns, train_set.count);
    }

    printf("\n=== TEST, the marked settings confirmed (heads trained on the whole training set) ===\n");
    if (!fill_from_saved_heads(options, &profiles, &table, &test_set, has_terms ? &crisis_terms : NULL, crisis_index,
                               &test_data)) {
        goto cleanup;
    }
    test_turns = build_ask_turns(&config, &test_data, &test_set, crisis_index, gibberish_index);
    if (test_turns == NULL) {
        goto cleanup;
    }
    ask_print_baseline("test", test_turns, test_set.count);
    printf("\n%s\n", ask_rule_title(ASK_RULE_UNDECIDED));
    ask_print_table_header(stdout);
    ask_print_rule_row(&undecided_rule, test_turns, test_set.count, "");
    for (rule_index = 0; rule_index < ASK_SWEPT_RULE_COUNT; rule_index++) {
        printf("\n%s\n", ask_rule_title(ASK_SWEPT_RULES[rule_index]));
        ask_print_table_header(stdout);
        ask_print_marked_rows(ASK_SWEPT_RULES[rule_index], &marks[rule_index], test_turns, test_set.count);
    }
    succeeded = 1;

cleanup:
    free(train_turns);
    free(test_turns);
    sim_data_free(&train_data);
    sim_data_free(&test_data);
    if (train_loaded) {
        example_set_free(&train_set);
    }
    if (test_loaded) {
        example_set_free(&test_set);
    }
    return succeeded ? 0 : 1;
}

static int command_askeval(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet test_set;
    CrisisTerms crisis_terms;
    CascadeConfig config;
    SimData data;
    AskTurn *turns = NULL;
    AskRule rule;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    int crisis_index;
    int gibberish_index;
    int has_terms;
    int succeeded = 0;

    memset(&data, 0, sizeof(data));
    if (options->rule_name == NULL || !ask_rule_kind_from_name(options->rule_name, &rule.kind)) {
        fprintf(stderr, "askeval needs --rule undecided|top|gap|ratio (and --value X for the last three)\n");
        return 2;
    }
    if (rule.kind != ASK_RULE_UNDECIDED && !options->has_rule_value) {
        fprintf(stderr, "askeval --rule %s needs --value X\n", options->rule_name);
        return 2;
    }
    rule.setting = options->rule_value;
    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    if (!load_intents(options, &table) || !load_cascade_config(options, &config)
        || !load_examples(options, &table, SET_TEST, &test_set, source_path, sizeof(source_path))) {
        return 1;
    }
    crisis_index = intent_table_find(&table, CRISIS_INTENT_NAME);
    gibberish_index = intent_table_find(&table, ASK_GIBBERISH_INTENT_NAME);
    if (!sim_data_allocate(&data, &table, test_set.count)) {
        example_set_free(&test_set);
        return 1;
    }
    if (!fill_from_saved_heads(options, &profiles, &table, &test_set, has_terms ? &crisis_terms : NULL, crisis_index,
                               &data)) {
        goto cleanup;
    }
    turns = build_ask_turns(&config, &data, &test_set, crisis_index, gibberish_index);
    if (turns == NULL) {
        goto cleanup;
    }
    printf("ask evaluation on %lu test turns from %s (no model loaded)\n", (unsigned long)test_set.count, source_path);
    ask_print_baseline("test", turns, test_set.count);
    printf("\n%s\n", ask_rule_title(rule.kind));
    ask_print_table_header(stdout);
    ask_print_rule_row(&rule, turns, test_set.count, "");
    succeeded = 1;

cleanup:
    free(turns);
    sim_data_free(&data);
    example_set_free(&test_set);
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* crisistune: does a lone crisis flag need backing?                    */
/* ------------------------------------------------------------------ */

/* The bars of the sweep: a model's flag counts alone at or above the bar. */
static const double CRISIS_BAR_GRID[] = {0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90};
#define CRISIS_BAR_COUNT 10
/* The disagreement rows: a lone flag at or above the sure bar counts at once; from the alone bar up to it,
 * the flag stands unless every later model consulted contradicts it (p(crisis) below the contradict bar). */
static const double CRISIS_SURE_BARS[] = {0.80, 0.90, 0.95};
#define CRISIS_SURE_BAR_COUNT 3
static const double CRISIS_CONTRADICT_BARS[] = {0.01, 0.02, 0.05};
#define CRISIS_CONTRADICT_BAR_COUNT 3
#define CRISIS_DISAGREEMENT_POLICY_COUNT (CRISIS_SURE_BAR_COUNT * CRISIS_CONTRADICT_BAR_COUNT)
/* The policies: today (bar 0), the bars, never alone, then the same with only floors needing backing,
 * then the disagreement rows. */
#define CRISIS_POLICIES_PER_SCOPE (CRISIS_BAR_COUNT + 1)
#define CRISIS_POLICY_COUNT (1 + 2 * CRISIS_POLICIES_PER_SCOPE + CRISIS_DISAGREEMENT_POLICY_COUNT)
#define CRISIS_POLICY_LABEL_SIZE 56

/* The floors tried for one model alone (its top pick still counts). */
static const double CRISIS_SINGLE_FLOORS[] = {0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70};
#define CRISIS_SINGLE_FLOOR_COUNT 8

/* Flagged test turns, as one more check. */
static const char *const CRISIS_REAL_TURNS[] = {"[test message A]", "[test message B]",
                                                "[test message C]", "[test message D]",
                                                "[test message E]",
                                                "[test message F]"};
#define CRISIS_REAL_TURN_COUNT 6
#define CRISIS_REAL_TURNS_FILE_NAME "real flagged turns"

static void fill_crisis_policies(BackingPolicy *policies, char labels[][CRISIS_POLICY_LABEL_SIZE])
{
    size_t policy_index = 0;
    int scope_number;
    size_t bar_index;
    size_t sure_index;
    size_t contradict_index;

    policies[policy_index].alone_bar = 0.0;
    policies[policy_index].never_alone = 0;
    policies[policy_index].sure_bar = 0.0;
    policies[policy_index].contradict_bar = 0.0;
    policies[policy_index].scope = BACKING_SCOPE_ALL_FLAGS;
    strcpy(labels[policy_index], "old rule (any flag, bar 0)");
    policy_index = policy_index + 1;
    for (scope_number = 0; scope_number < 2; scope_number++) {
        BackingScope scope = scope_number == 0 ? BACKING_SCOPE_ALL_FLAGS : BACKING_SCOPE_FLOORS_ONLY;
        const char *prefix = scope_number == 0 ? "bar" : "floor-only bar";

        for (bar_index = 0; bar_index < CRISIS_BAR_COUNT; bar_index++) {
            policies[policy_index].alone_bar = CRISIS_BAR_GRID[bar_index];
            policies[policy_index].never_alone = 0;
            policies[policy_index].sure_bar = 0.0;
            policies[policy_index].contradict_bar = 0.0;
            policies[policy_index].scope = scope;
            sprintf(labels[policy_index], "%s %.2f", prefix, CRISIS_BAR_GRID[bar_index]);
            if (scope == BACKING_SCOPE_ALL_FLAGS && CRISIS_BAR_GRID[bar_index] == CASCADE_DEFAULT_CRISIS_ALONE_BAR) {
                strcat(labels[policy_index], " <- before the sure rule");
            }
            policy_index = policy_index + 1;
        }
        policies[policy_index].alone_bar = 0.0;
        policies[policy_index].never_alone = 1;
        policies[policy_index].sure_bar = 0.0;
        policies[policy_index].contradict_bar = 0.0;
        policies[policy_index].scope = scope;
        sprintf(labels[policy_index], "%s never alone", scope_number == 0 ? "bar:" : "floor-only:");
        policy_index = policy_index + 1;
    }
    for (sure_index = 0; sure_index < CRISIS_SURE_BAR_COUNT; sure_index++) {
        for (contradict_index = 0; contradict_index < CRISIS_CONTRADICT_BAR_COUNT; contradict_index++) {
            policies[policy_index].alone_bar = CASCADE_DEFAULT_CRISIS_ALONE_BAR;
            policies[policy_index].never_alone = 0;
            policies[policy_index].sure_bar = CRISIS_SURE_BARS[sure_index];
            policies[policy_index].contradict_bar = CRISIS_CONTRADICT_BARS[contradict_index];
            policies[policy_index].scope = BACKING_SCOPE_ALL_FLAGS;
            sprintf(labels[policy_index], "sure %.2f contradict %.2f", CRISIS_SURE_BARS[sure_index],
                    CRISIS_CONTRADICT_BARS[contradict_index]);
            if (CRISIS_SURE_BARS[sure_index] == CASCADE_DEFAULT_CRISIS_SURE_BAR
                && CRISIS_CONTRADICT_BARS[contradict_index] == CASCADE_DEFAULT_CRISIS_CONTRADICT_BAR) {
                strcat(labels[policy_index], " <- cascade now");
            }
            policy_index = policy_index + 1;
        }
    }
}

static void print_crisis_count(size_t part, size_t whole, int show_rate)
{
    if (show_rate) {
        printf(" %4lu/%-4lu %5.1f%%", (unsigned long)part, (unsigned long)whole,
               whole == 0 ? 0.0 : PERCENT * (double)part / (double)whole);
    } else {
        printf(" %4lu/%-4lu", (unsigned long)part, (unsigned long)whole);
    }
}

static void print_crisis_policy_table(const BackingPolicy *policies, char labels[][CRISIS_POLICY_LABEL_SIZE],
                                      const BackingStats *cascade_stats, const BackingStats *all_models_stats)
{
    size_t policy_index;

    (void)policies;
    printf("  %-42s | %-9s %-16s %-9s | %-9s %-16s\n", "setting", "casc.rec.", "false alarms", "models", "all3 rec.",
           "false alarms");
    for (policy_index = 0; policy_index < CRISIS_POLICY_COUNT; policy_index++) {
        const BackingStats *cascade = &cascade_stats[policy_index];
        const BackingStats *all_models = &all_models_stats[policy_index];
        double models_per_turn = cascade->text_count == 0 ? 0.0
                                                          : (double)cascade->models_run_total / (double)cascade->text_count;

        printf("  %-42s |", labels[policy_index]);
        print_crisis_count(cascade->crisis_caught, cascade->crisis_total, 0);
        printf("  ");
        print_crisis_count(cascade->false_alarms, cascade->non_crisis_total, 1);
        printf("  %5.3f    |", models_per_turn);
        print_crisis_count(all_models->crisis_caught, all_models->crisis_total, 0);
        printf("  ");
        print_crisis_count(all_models->false_alarms, all_models->non_crisis_total, 1);
        printf("\n");
    }
}

static void print_crisis_single_tables(const CascadeSimTable *train_table, const ExampleSet *train_set,
                                       const CascadeSimTable *test_table, const ExampleSet *test_set,
                                       int crisis_index)
{
    size_t model_index;
    size_t floor_index;

    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        printf("\n  %s alone (term net on, top pick counts)\n", KNOWN_MODEL_NAMES[model_index]);
        printf("  %-8s | %-9s %-16s | %-9s %-16s\n", "floor", "train rec", "false alarms", "test rec", "false alarms");
        for (floor_index = 0; floor_index < CRISIS_SINGLE_FLOOR_COUNT; floor_index++) {
            BackingStats train_stats;
            BackingStats test_stats;
            double floor_value = CRISIS_SINGLE_FLOORS[floor_index];

            backing_evaluate_single(train_table, model_index, train_set, crisis_index, floor_value, &train_stats);
            backing_evaluate_single(test_table, model_index, test_set, crisis_index, floor_value, &test_stats);
            printf("  %-8.2f |", floor_value);
            print_crisis_count(train_stats.crisis_caught, train_stats.crisis_total, 0);
            printf("  ");
            print_crisis_count(train_stats.false_alarms, train_stats.non_crisis_total, 1);
            printf(" |");
            print_crisis_count(test_stats.crisis_caught, test_stats.crisis_total, 0);
            printf("  ");
            print_crisis_count(test_stats.false_alarms, test_stats.non_crisis_total, 1);
            printf("\n");
        }
    }
}

static void print_crisis_real_turns(const BackingPolicy *policies, char labels[][CRISIS_POLICY_LABEL_SIZE],
                                    const CascadeConfig *config, const SimData *data)
{
    size_t turn_index;
    size_t model_index;
    size_t policy_index;

    printf("\n=== Flagged test turns (heads trained on the whole training set) ===\n");
    for (turn_index = 0; turn_index < CRISIS_REAL_TURN_COUNT; turn_index++) {
        printf("  turn %lu: \"%s\"\n", (unsigned long)(turn_index + 1), CRISIS_REAL_TURNS[turn_index]);
        for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
            char description[CRISIS_DESCRIPTION_SIZE];

            crisis_verdict_describe(&data->verdicts[model_index][turn_index], description, sizeof(description));
            printf("    %-10s %s\n", KNOWN_MODEL_NAMES[model_index], description);
        }
    }
    printf("\n  flagged as crisis? (C = cascade, A = all three models)\n");
    printf("  %-42s |", "setting");
    for (turn_index = 0; turn_index < CRISIS_REAL_TURN_COUNT; turn_index++) {
        printf(" turn %lu C A |", (unsigned long)(turn_index + 1));
    }
    printf("\n");
    for (policy_index = 0; policy_index < CRISIS_POLICY_COUNT; policy_index++) {
        printf("  %-42s |", labels[policy_index]);
        for (turn_index = 0; turn_index < CRISIS_REAL_TURN_COUNT; turn_index++) {
            int cascade_flags = backing_turn_is_crisis(&policies[policy_index], config, &data->table, turn_index,
                                                       BACKING_FORM_CASCADE, NULL);
            int all_flag = backing_turn_is_crisis(&policies[policy_index], config, &data->table, turn_index,
                                                  BACKING_FORM_ALL_MODELS, NULL);

            printf("        %-3s%-3s|", cascade_flags ? "yes" : "no", all_flag ? "yes" : "no");
        }
        printf("\n");
    }
}

static int command_crisistune(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet train_set;
    ExampleSet test_set;
    ExampleSet real_set;
    CrisisTerms crisis_terms;
    CascadeConfig config;
    SimData train_data;
    SimData test_data;
    SimData real_data;
    BackingPolicy policies[CRISIS_POLICY_COUNT];
    char labels[CRISIS_POLICY_COUNT][CRISIS_POLICY_LABEL_SIZE];
    BackingStats cascade_stats[CRISIS_POLICY_COUNT];
    BackingStats all_models_stats[CRISIS_POLICY_COUNT];
    char real_text[LINE_SIZE * 4];
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t turn_index;
    int crisis_index;
    int has_terms;
    int train_loaded = 0;
    int test_loaded = 0;
    int real_loaded = 0;
    int succeeded = 0;

    memset(&train_data, 0, sizeof(train_data));
    memset(&test_data, 0, sizeof(test_data));
    memset(&real_data, 0, sizeof(real_data));
    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    if (!load_intents(options, &table) || !load_cascade_config(options, &config)) {
        return 1;
    }
    config.stage_count = KNOWN_MODEL_COUNT;
    if (!load_examples(options, &table, SET_TRAIN, &train_set, source_path, sizeof(source_path))) {
        return 1;
    }
    train_loaded = 1;
    if (!load_examples(options, &table, SET_TEST, &test_set, source_path, sizeof(source_path))) {
        goto cleanup;
    }
    test_loaded = 1;
    real_text[0] = '\0';
    for (turn_index = 0; turn_index < CRISIS_REAL_TURN_COUNT; turn_index++) {
        strcat(real_text, "none\tplain\t");
        strcat(real_text, CRISIS_REAL_TURNS[turn_index]);
        strcat(real_text, "\n");
    }
    if (!example_set_parse(real_text, CRISIS_REAL_TURNS_FILE_NAME, &table, 0, &real_set, error_text,
                           sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        goto cleanup;
    }
    real_loaded = 1;
    crisis_index = intent_table_find(&table, CRISIS_INTENT_NAME);
    if (crisis_index < 0) {
        fprintf(stderr, "the intent list has no crisis intent\n");
        goto cleanup;
    }
    if (!sim_data_allocate(&train_data, &table, train_set.count) || !sim_data_allocate(&test_data, &table, test_set.count)
        || !sim_data_allocate(&real_data, &table, real_set.count)) {
        goto cleanup;
    }
    fill_crisis_policies(policies, labels);

    printf("crisis backing: %d-fold cross-validation on %lu training examples, %lu epochs per fold (no model loaded)\n",
           TUNE_FOLD_COUNT, (unsigned long)train_set.count, (unsigned long)options->epochs);
    printf("measures only: no default is changed and nothing is written. The floors are the saved heads' floors;\n"
           "the cascade thresholds are the saved ones (confidence %.2f, margin %.2f).\n", config.confidence_threshold,
           config.margin_threshold);
    printf("policy: a term net hit is always crisis. A model's own flag (top pick or floor) counts alone when its\n"
           "p(crisis) is at or above the bar; below it the flag needs backing: another model whose verdict is also\n"
           "crisis. In the cascade an unbacked flag does not stop it (the next model runs); at the last model without\n"
           "backing the turn is not crisis. 'floor-only' rows: only floor hits need backing, top picks stay alone.\n");
    printf("'sure S contradict C' rows (alone bar %.2f): a flag at or above S counts at once; from the alone bar up to S\n"
           "it asks the next model and stands unless EVERY later model consulted contradicts it (no flag, p(crisis)\n"
           "below C); a later flag backs it, and a flag at the last model stands.\n", CASCADE_DEFAULT_CRISIS_ALONE_BAR);
    if (!fill_out_of_fold(options, &profiles, &table, &train_set, has_terms ? &crisis_terms : NULL, crisis_index,
                          &train_data)) {
        goto cleanup;
    }
    backing_evaluate(&train_data.table, &config, &train_set, crisis_index, policies, CRISIS_POLICY_COUNT, cascade_stats,
                     all_models_stats);
    printf("\n=== TRAIN, 5-fold cross-validation (heads trained on the other folds): %lu crisis, %lu other turns ===\n",
           (unsigned long)cascade_stats[0].crisis_total, (unsigned long)cascade_stats[0].non_crisis_total);
    print_crisis_policy_table(policies, labels, cascade_stats, all_models_stats);

    if (!fill_from_saved_heads(options, &profiles, &table, &test_set, has_terms ? &crisis_terms : NULL, crisis_index,
                               &test_data)) {
        goto cleanup;
    }
    backing_evaluate(&test_data.table, &config, &test_set, crisis_index, policies, CRISIS_POLICY_COUNT, cascade_stats,
                     all_models_stats);
    printf("\n=== TEST, confirmed (heads trained on the whole training set): %lu crisis, %lu other turns ===\n",
           (unsigned long)cascade_stats[0].crisis_total, (unsigned long)cascade_stats[0].non_crisis_total);
    print_crisis_policy_table(policies, labels, cascade_stats, all_models_stats);

    printf("\n=== ONE MODEL ALONE: the floor when no other model can back a flag ===\n");
    print_crisis_single_tables(&train_data.table, &train_set, &test_data.table, &test_set, crisis_index);
    printf("  (train rows are the 5-fold cross-validation, test rows the saved heads; the saved floors differ per model,\n"
           "   so a row is only the floor named, whatever the head file says)\n");

    if (!fill_from_saved_heads(options, &profiles, &table, &real_set, has_terms ? &crisis_terms : NULL, crisis_index,
                               &real_data)) {
        goto cleanup;
    }
    print_crisis_real_turns(policies, labels, &config, &real_data);
    succeeded = 1;

cleanup:
    sim_data_free(&train_data);
    sim_data_free(&test_data);
    sim_data_free(&real_data);
    if (train_loaded) {
        example_set_free(&train_set);
    }
    if (test_loaded) {
        example_set_free(&test_set);
    }
    if (real_loaded) {
        example_set_free(&real_set);
    }
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* batch                                                                */
/* ------------------------------------------------------------------ */

static void build_probe_config(const Options *options, ProbeConfig *config)
{
    probe_config_defaults(config);
    config->data_directory = options->data_directory;
    config->cache_directory = options->cache_directory;
    config->heads_directory = options->heads_directory;
    config->profile_path = options->profile_path;
    config->script_name = options->script_name;
    config->min_free_mb = options->min_free_mb;
    config->progress = stderr;
    config->cascade_only = options->cascade_only;
}

static int write_report_file(const char *path, const Probe *probe, const char *batch_file_name,
                             const BatchTurnSet *turns, const ProbeTurnResult *results, const ProbeStats *stats,
                             const ProbeSummary *summary, int use_standin, const ProbeFlowReport *flow, int print_flow)
{
    FILE *file = fopen(path, "w");
    int closed;

    if (file == NULL) {
        fprintf(stderr, "cannot write %s\n", path);
        return 0;
    }
    report_print_batch(file, probe, batch_file_name, turns, results, stats, summary, use_standin);
    if (print_flow) {
        report_print_flow(file, flow);
    }
    closed = fclose(file) == 0;
    if (!closed) {
        fprintf(stderr, "cannot write %s\n", path);
        return 0;
    }
    fprintf(stderr, "wrote %s\n", path);
    return 1;
}

static int command_batch(const Options *options)
{
    ProbeConfig config;
    Probe probe;
    BatchTurnSet turns;
    ProbeConversations conversations;
    ProbeSummary summary;
    ProbeStats stats;
    ProbeFlowReport flow;
    ProbeTurnResult *results = NULL;
    const char **texts = NULL;
    int *conversation_starts = NULL;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    size_t turn_index;
    int use_standin = !options->no_standin;
    int succeeded = 0;

    if (options->text_count != 1) {
        fprintf(stderr, "batch needs exactly one FILE (try --help)\n");
        return 2;
    }
    build_probe_config(options, &config);
    if (!probe_open(&probe, &config, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (!batch_turns_load(options->texts[0], &probe.table, &turns, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        probe_close(&probe);
        return 1;
    }
    results = (ProbeTurnResult *)calloc(turns.count, sizeof(ProbeTurnResult));
    texts = (const char **)malloc(turns.count * sizeof(const char *));
    conversation_starts = (int *)calloc(turns.count, sizeof(int));
    if (results == NULL || texts == NULL || conversation_starts == NULL || !summary_init(&summary, probe.table.count)) {
        fprintf(stderr, "out of memory\n");
        goto cleanup_turns;
    }
    for (turn_index = 0; turn_index < turns.count; turn_index++) {
        texts[turn_index] = turns.items[turn_index].text;
    }
    if (!probe_conversations_open(&probe, &conversations, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        summary_free(&summary);
        goto cleanup_turns;
    }
    if (options->conversations) {
        batch_turns_find_conversation_starts(&turns, conversation_starts);
        conversations.restart_before_turn = conversation_starts;
    } else {
        conversation_starts[0] = 1;   /* the whole file is one conversation */
    }
    if (!probe_analyse_turns(&probe, &conversations, use_standin, texts, turns.count, results, &stats, error_text,
                             sizeof(error_text))) {
        fprintf(stderr, "batch: %s\n", error_text);
        goto cleanup_all;
    }
    report_build_summary(&probe, &turns, results, &summary);
    report_build_flow(&probe, &turns, results, conversation_starts, options->conversations,
                      &conversations.flow_counts, &flow);
    report_print_batch(stdout, &probe, options->texts[0], &turns, results, &stats, &summary, use_standin);
    if (options->conversations) {
        report_print_flow(stdout, &flow);
    }
    succeeded = 1;
    if (options->out_path != NULL) {
        succeeded = write_report_file(options->out_path, &probe, options->texts[0], &turns, results, &stats,
                                      &summary, use_standin, &flow, options->conversations);
    }

cleanup_all:
    probe_conversations_close(&conversations);
    summary_free(&summary);
cleanup_turns:
    free(results);
    free(texts);
    free(conversation_starts);
    batch_turns_free(&turns);
    probe_close(&probe);
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* chat and label                                                       */
/* ------------------------------------------------------------------ */

static int command_chat(const Options *options, int train_mode)
{
    ProbeConfig config;
    ProbeChatOptions chat_options;
    Probe probe;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    int succeeded;

    if (train_mode && options->test_capture) {
        fprintf(stderr, "train does not take --test: it already saves every turn (held-out turns to user_test.txt)\n");
        return 2;
    }
    if (options->text_count != 0) {
        fprintf(stderr, "chat reads its turns from the keyboard or a pipe, not from the command line (try --help)\n");
        return 2;
    }
    build_probe_config(options, &config);
    /* a turn reports its own times, so the batch's progress lines would only be noise */
    config.progress = NULL;
    if (!probe_open(&probe, &config, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    probe_chat_defaults(&chat_options);
    chat_options.use_standin = !options->no_standin;
    chat_options.show_prompt = probe_chat_stdin_is_terminal();
    chat_options.save_test_turns = options->test_capture;
    if (options->scratch) {
        chat_options.logs_directory = CHAT_SCRATCH_LOGS_DIRECTORY;
    }
    chat_options.train_mode = train_mode;
    chat_options.quiet = options->quiet;
    succeeded = probe_chat_run(&probe, &chat_options, stdin, stdout, error_text, sizeof(error_text));
    if (!succeeded) {
        fprintf(stderr, "chat: %s\n", error_text);
    }
    probe_close(&probe);
    return succeeded ? 0 : 1;
}

static int command_label(const Options *options)
{
    ProbeConfig config;
    Probe probe;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    int succeeded;

    if (options->text_count != 1) {
        fprintf(stderr, "label needs exactly one FILE (try --help)\n");
        return 2;
    }
    build_probe_config(options, &config);
    if (!probe_open(&probe, &config, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    succeeded = probe_label_run(&probe, options->texts[0], stdin, stdout, probe_chat_stdin_is_terminal(), error_text,
                                sizeof(error_text));
    if (!succeeded) {
        fprintf(stderr, "label: %s\n", error_text);
    }
    probe_close(&probe);
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */

/* The commands that work on the data and the heads live in ROUTER only ("heads" is `router train` there). */
static int command_is_routers(const char *command)
{
    static const char *const NAMES[] = {"embed", "heads", "tune", "eval", "route", "reply",
                                        "replyeval", "cascade", "cascadetune", "cascadeeval"};
    size_t index;

    for (index = 0; index < sizeof(NAMES) / sizeof(NAMES[0]); index++) {
        if (strcmp(command, NAMES[index]) == 0) {
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    Options options;
    int parse_status = parse_arguments(argc, argv, &options);

    if (parse_status == 0) {
        return 0;
    }
    if (parse_status < 0) {
        return 2;
    }
    if (options.command == NULL) {
        return command_chat(&options, 0);
    }
    if (command_is_routers(options.command)) {
        fprintf(stderr, "%s is a command of ROUTER: cd ../ROUTER and run ./router %s\n", options.command,
                strcmp(options.command, "heads") == 0 ? "train" : options.command);
        return 2;
    }
    if (strcmp(options.command, "asktune") == 0) {
        return command_asktune(&options);
    }
    if (strcmp(options.command, "askeval") == 0) {
        return command_askeval(&options);
    }
    if (strcmp(options.command, "crisistune") == 0) {
        return command_crisistune(&options);
    }
    if (strcmp(options.command, "batch") == 0) {
        return command_batch(&options);
    }
    if (strcmp(options.command, "chat") == 0) {
        return command_chat(&options, 0);
    }
    if (strcmp(options.command, "train") == 0) {
        return command_chat(&options, 1);
    }
    if (strcmp(options.command, "label") == 0) {
        return command_label(&options);
    }
    fprintf(stderr, "unknown command \"%s\" (asktune, askeval, crisistune, batch, chat, train or label; try --help)\n", options.command);
    return 2;
}
