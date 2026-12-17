/* Command line for the thought probe. See README.md.
 *
 *   probe embed   models read the texts, new vectors go to the embedding store
 *   probe heads   the store's vectors train the logistic head (no model loaded)
 *   probe tune    5-fold cross-validation on the training set: the crisis floor and the epochs
 *   probe eval    the store and the heads are scored against ELIZA 1966
 *   probe route   a sentence is routed by each model, one at a time
 *   probe reply   route with one model, then the reply for each reading
 *   probe cascade a sentence goes through MiniLM, e5, DistilBERT only as far as needed
 *   probe cascadetune  cross-validation on the training set: the cascade's thresholds
 *   probe cascadeeval  the cascade simulated on the test set (no model loaded)
 *   probe batch   a file of turns through every column, with replies and a summary
 *   probe chat    the interactive probe (also what plain `probe` starts); --test saves the turns
 *   probe label   gives labels to the unlabeled turns of a batch file
 *   probe train   the DOCTOR training mode: chat that saves every turn with a label (:wrong fixes the last one)
 *
 * The head training command is `probe heads`.
 *
 * Only embed, route, reply, cascade, batch, chat, train and label load an encoder. Each model is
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
#include "probe_backing.h"
#include "router_cascade.h"
#include "router_cascade_sim.h"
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

#define DEFAULT_DATA_DIRECTORY "data"
#define DEFAULT_CACHE_DIRECTORY "cache"
#define DEFAULT_HEADS_DIRECTORY "heads"
#define DEFAULT_PROFILE_PATH "models.txt"
#define DEFAULT_SCRIPT_NAME "doctor"
#define GUARD_FOLDER "guard"
#define ELIZA_SCRIPT_FOLDER "scripts"
#define ELIZA_SCRIPT_EXTENSION ".txt"
#define GUARD_SCRIPT_NAME "guard"
#define INTENTS_FILE "intents.txt"
#define MAP_FILE "eliza_map.txt"
#define TRAIN_FILE "train.txt"
#define TEST_FILE "test.txt"
#define CRISIS_TERMS_FILE "crisis_terms.txt"
#define REPLIES_FILE "replies.txt"
#define ALL_MODELS_NAME "all"
#define SET_TRAIN "train"
#define SET_TEST "test"
#define SET_ALL "all"

#define DEFAULT_FALLBACK_THRESHOLD 0.5
#define MAX_MIN_FREE_MB 100000UL
#define MAX_EPOCHS_LIMIT 100000UL
#define MS_PER_SECOND 1000.0
#define PERCENT 100.0
#define KEEP_SAVED_FLOOR (-1.0)
#define SYSTEM_MESSAGE_PREFIX "[system] "
#define SYSTEM_MESSAGE_WIDTH 72
#define EMBED_PROGRESS_EVERY 25

#define PATH_SIZE 512
#define SOURCE_PATH_SIZE 1100
#define SCRIPT_NAME_MAX_LENGTH 60
#define SET_NAME_MAX_LENGTH 20
#define NAME_SIZE 128
#define MAX_UNMAPPED_SHOWN 64
#define MAX_ROUTE_TEXTS 64
#define ROUTE_TOP_COUNT 5
#define ROUTE_SHOWN_CHOICES 3
#define SHOWN_MISSING_COUNT 5
#define REPLY_SHOWN_READINGS 5
#define REPLY_DEFAULT_MODEL "e5"
#define REPLYEVAL_EXAMPLES_PER_STEP 3
#define REPLYEVAL_SHOWN_TEXT 70
#define CASCADE_CONFIG_STEM "cascade"
#define CASCADE_CONFIG_EXTENSION ".txt"
#define MODEL_TIMES_FILE "model_times.txt"
#define CASCADE_TUNE_SLACK_FRACTION 0.005
#define CASCADE_SHOWN_CHOICES 3
#define CASCADE_TIMING_MARKER "--- timing (these lines differ from run to run) ---"
#define LINE_SIZE 256
#define STANDIN_FILE_STEM "standin_"
#define STANDIN_FILE_EXTENSION ".txt"
#define STANDIN_WORD_CACHE_STEM "standin_words_"
#define STANDIN_WORD_CACHE_EXTENSION ".store"

static const char *const KNOWN_MODEL_NAMES[] = {"minilm", "e5", "distilbert"};
#define KNOWN_MODEL_COUNT 3

typedef struct {
    const char *command;
    const char *model_name;           /* NULL: default for the command */
    const char *set_name;
    const char *data_directory;
    const char *cache_directory;
    const char *heads_directory;
    const char *profile_path;
    const char *script_name;          /* the folder data/NAME and ELIZA scripts/NAME.txt */
    const char *eliza_script_path;    /* NULL: scripts/NAME.txt */
    const char *map_path;             /* NULL: DATA/NAME/eliza_map.txt */
    const char *matrix_path;
    const char *out_path;             /* batch: the report is also written to this file */
    unsigned long min_free_mb;
    unsigned long epochs;
    int rebuild;                      /* embed: delete the store first */
    int no_standin;                   /* reply, replyeval, cascade: step 3 (stand-in tag) off */
    int test_capture;                 /* chat: save the typed turns as held-out test turns */
    int scratch;                      /* chat, train: save under logs/scratch/ (a throwaway session) */
    int cascade_only;                 /* batch, chat: run only the models the cascade asks */
    int conversations;                /* batch: a new tag starts a fresh spoken conversation */
    int quiet;                        /* chat: only the notice, ELIZA lines, questions and a trace line */
    double threshold;
    const char *rule_name;            /* askeval: undecided, top, gap or ratio */
    double rule_value;                /* askeval: the rule's T, G or R */
    int has_rule_value;
    const char *texts[MAX_ROUTE_TEXTS];
    size_t text_count;
} Options;

static void print_usage(const char *program_name)
{
    printf("Usage: %s embed --model NAME|all [--set train|test|all] [--script NAME] [--rebuild]\n", program_name);
    printf("       %s heads --model NAME|all\n", program_name);
    printf("       %s tune --model NAME|all [--epochs N]\n", program_name);
    printf("       %s eval [--model NAME|all] [--threshold X] [--matrix FILE]\n", program_name);
    printf("       %s route [--model NAME|all] \"text\" [\"text\" ...]\n", program_name);
    printf("       %s reply [--model NAME] [--no-standin] \"text\" [\"text\" ...]\n", program_name);
    printf("       %s replyeval [--model NAME|all] [--no-standin]\n", program_name);
    printf("       %s cascade \"text\" [\"text\" ...]\n", program_name);
    printf("       %s cascadetune [--epochs N]\n", program_name);
    printf("       %s cascadeeval\n", program_name);
    printf("       %s asktune [--epochs N]\n", program_name);
    printf("       %s askeval --rule undecided|top|gap|ratio [--value X]\n", program_name);
    printf("       %s crisistune [--epochs N]\n", program_name);
    printf("       %s batch FILE [--script NAME] [--no-standin] [--cascade-only] [--conversations] [--out FILE]\n", program_name);
    printf("       %s [chat] [--script NAME] [--no-standin] [--test] [--scratch] [--quiet] [--cascade-only]\n", program_name);
    printf("       %s train [--script NAME] [--no-standin] [--scratch] [--quiet] [--cascade-only]\n", program_name);
    printf("       %s label FILE [--script NAME]\n", program_name);
    printf("\n");
    printf("Routes a user turn to an intent by meaning: an encoder turns the text into a\n");
    printf("vector, a logistic-regression head (BACKPROP's softmax network with no hidden\n");
    printf("layer) picks the intent. ELIZA's 1966 keyword match is the baseline.\n");
    printf("\n");
    printf("Commands:\n");
    printf("  embed   encode every text of the data that the model has not embedded before and\n");
    printf("          append it to cache/NAME.store (loads no model when nothing is missing;\n");
    printf("          NAME all runs minilm, e5, distilbert one at a time)\n");
    printf("  heads   train the head on the stored vectors of the training texts (no model is loaded)\n");
    printf("          and write heads/NAME.SCRIPT.head\n");
    printf("  tune    5-fold cross-validation on the training set only: prints accuracy per epoch count and\n");
    printf("          crisis recall and false alarms per floor, and writes the chosen crisis floor into the head\n");
    printf("  eval    score ELIZA 1966 and every trained head on the test set (no model loaded)\n");
    printf("  route   embed the given text(s) with each model in turn and print the top 3 intents\n");
    printf("  reply   route with ONE model (default %s) and print the reply for the top reading and the\n", REPLY_DEFAULT_MODEL);
    printf("          next %d readings, each with its step (eliza, forced, standin, intent_reply, crisis)\n", REPLY_SHOWN_READINGS - 1);
    printf("  replyeval  for the correctly routed test turns, count which step answered (no routing model loaded; step 3\n"
           "          loads DistilBERT only for a word vector that is not in cache/standin_words_distilbert.store)\n");
    printf("  cascade  ask MiniLM first; only when it is unsure free it and ask e5, then DistilBERT. Prints the\n");
    printf("          models that ran, why it stopped, the readings and the reply for the top reading\n");
    printf("  cascadetune  5-fold cross-validation on the training set (no model loaded): chooses the confidence and\n");
    printf("          margin thresholds and writes %s/%s.SCRIPT%s\n", DEFAULT_HEADS_DIRECTORY, CASCADE_CONFIG_STEM,
           CASCADE_CONFIG_EXTENSION);
    printf("  cascadeeval  simulate the cascade on the cached test vectors (no model loaded) and compare it with\n");
    printf("          each model alone and the three-model vote\n");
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
    printf("          The last turn is saved when the next is typed or on :quit. Not used by %s heads yet.\n"
           "          Run it as: flock ../.model.lock %s train\n", program_name, program_name);
    printf("  label   for each line \"-<TAB>tag<TAB>text\" of FILE, show the readings of the three models and ask for the\n");
    printf("          label (numbers such as 2 1, 0 and an intent name, or Enter to skip); the file is rewritten safely\n");
    printf("\n");
    printf("Options:\n");
    printf("  --model NAME       minilm, e5, distilbert or all (default: all)\n");
    printf("  --set SET          train, test or all (embed only; default all)\n");
    printf("  --data DIR         folder holding guard/ and one folder per script (default %s)\n",
           DEFAULT_DATA_DIRECTORY);
    printf("  --cache DIR        folder for the embedding stores (default %s)\n", DEFAULT_CACHE_DIRECTORY);
    printf("  --heads DIR        folder for the trained heads (default %s)\n", DEFAULT_HEADS_DIRECTORY);
    printf("  --models PATH      model profile file (default %s)\n", DEFAULT_PROFILE_PATH);
    printf("  --script NAME      the script to route for: data/guard/ plus data/NAME/ (default %s)\n", DEFAULT_SCRIPT_NAME);
    printf("  --eliza PATH       the ELIZA script file for the baseline (default scripts/NAME.txt)\n");
    printf("  --map PATH         ELIZA keyword to intent map (default DATA/NAME/eliza_map.txt; no map: no baseline)\n");
    printf("  --epochs N         training epochs (default %d)\n", HEAD_DEFAULT_EPOCHS);
    printf("  --threshold X      below this top probability the ELIZA answer is used (default %.2f)\n",
           DEFAULT_FALLBACK_THRESHOLD);
    printf("  --no-standin       reply, replyeval, cascade: skip step 3 (the stand-in tag); DistilBERT is then never loaded\n");
    printf("  --rebuild          embed: delete the model's store first and embed every text again\n");
    printf("  --matrix FILE      eval: also write the full confusion matrices as TSV\n");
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
    static const char *const NAMES[] = {"--model", "--set", "--data", "--cache", "--heads", "--models",
                                        "--script", "--eliza", "--map", "--epochs", "--threshold", "--matrix",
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
    if (strcmp(argument, "--model") == 0) {
        options->model_name = value;
    } else if (strcmp(argument, "--set") == 0) {
        options->set_name = value;
    } else if (strcmp(argument, "--data") == 0) {
        options->data_directory = value;
    } else if (strcmp(argument, "--cache") == 0) {
        options->cache_directory = value;
    } else if (strcmp(argument, "--heads") == 0) {
        options->heads_directory = value;
    } else if (strcmp(argument, "--models") == 0) {
        options->profile_path = value;
    } else if (strcmp(argument, "--script") == 0) {
        options->script_name = value;
    } else if (strcmp(argument, "--eliza") == 0) {
        options->eliza_script_path = value;
    } else if (strcmp(argument, "--map") == 0) {
        options->map_path = value;
    } else if (strcmp(argument, "--matrix") == 0) {
        options->matrix_path = value;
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
    } else if (strcmp(argument, "--threshold") == 0) {
        char *end = NULL;

        options->threshold = strtod(value, &end);
        if (*end != '\0' || options->threshold < 0.0 || options->threshold > 1.0) {
            fprintf(stderr, "--threshold expects a number from 0 to 1, found \"%s\"\n", value);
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
    options->set_name = SET_ALL;
    options->data_directory = DEFAULT_DATA_DIRECTORY;
    options->cache_directory = DEFAULT_CACHE_DIRECTORY;
    options->heads_directory = DEFAULT_HEADS_DIRECTORY;
    options->profile_path = DEFAULT_PROFILE_PATH;
    options->script_name = DEFAULT_SCRIPT_NAME;
    options->epochs = HEAD_DEFAULT_EPOCHS;
    options->threshold = DEFAULT_FALLBACK_THRESHOLD;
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
        } else if (strcmp(argument, "--rebuild") == 0) {
            options->rebuild = 1;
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

static double elapsed_milliseconds(clock_t start, clock_t end)
{
    return MS_PER_SECOND * (double)(end - start) / (double)CLOCKS_PER_SEC;
}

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

/* The model names to work on: one name, or the known three for "all". */
static size_t selected_models(const Options *options, const char **names)
{
    size_t index;

    if (options->model_name == NULL || strcmp(options->model_name, ALL_MODELS_NAME) == 0) {
        for (index = 0; index < KNOWN_MODEL_COUNT; index++) {
            names[index] = KNOWN_MODEL_NAMES[index];
        }
        return KNOWN_MODEL_COUNT;
    }
    names[0] = options->model_name;
    return 1;
}

static int model_was_asked_for_by_name(const Options *options)
{
    return options->model_name != NULL && strcmp(options->model_name, ALL_MODELS_NAME) != 0;
}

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

/* Opens a head through the API and checks it belongs to the current intent list. */
static RouterHead *open_checked_head(const Options *options, const IntentTable *table, const char *model_name)
{
    char path[PATH_SIZE];
    char error_text[ROUTER_API_ERROR_TEXT_SIZE];
    RouterHead *head;

    if (!head_path(options, model_name, path, sizeof(path))) {
        fprintf(stderr, "the head path is too long\n");
        return NULL;
    }
    head = router_head_open(path, error_text, sizeof(error_text));
    if (head == NULL) {
        fprintf(stderr, "%s (run probe heads --model %s --script %s)\n", error_text, model_name,
                options->script_name);
        return NULL;
    }
    if (!head_matches_intents(head, table)) {
        fprintf(stderr, "%s: the head was trained for another intent list; run probe heads --model %s --script %s\n",
                path, model_name, options->script_name);
        router_head_close(head);
        return NULL;
    }
    return head;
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
    fprintf(stderr, "%lu texts have no stored vector for %s; run probe embed --model %s --script %s\n",
            (unsigned long)missing_count, model_name, model_name, options->script_name);
    for (missing_index = 0; missing_index < missing_count && missing_index < SHOWN_MISSING_COUNT; missing_index++) {
        fprintf(stderr, "  \"%s\"\n", first_missing[missing_index]);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* embed                                                                */
/* ------------------------------------------------------------------ */

/* Loads the model, encodes the texts, appends each vector to the store as it
 * is made (so an interrupted run keeps its work), frees the model. */
static int embed_missing_texts(const Options *options, const ModelProfile *profile, EmbeddingStore *store,
                               const char **missing_texts, size_t missing_count)
{
    char error_text[SESSION_ERROR_TEXT_SIZE];
    ModelSession *session;
    size_t dimension;
    size_t text_index;
    int succeeded = 1;

    printf("embedding with %s (one model in memory at a time)\n", profile->name);
    session = session_open(profile, options->min_free_mb, error_text, sizeof(error_text));
    if (session == NULL) {
        fprintf(stderr, "%s: %s\n", profile->name, error_text);
        return 0;
    }
    dimension = encoder_config(session->encoder)->hidden_size;
    if (!store_set_dimension(store, dimension, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        session_close(session);
        return 0;
    }
    for (text_index = 0; text_index < missing_count && succeeded; text_index++) {
        SentenceResult result;

        if (!session_encode(session, NULL, missing_texts[text_index], NULL, NULL, &result, error_text,
                            sizeof(error_text))) {
            fprintf(stderr, "%s: text %lu: %s\n", profile->name, (unsigned long)(text_index + 1), error_text);
            succeeded = 0;
            break;
        }
        if (result.sentence_vector == NULL) {
            fprintf(stderr, "%s: the profile has pooling none, so there is no sentence vector\n", profile->name);
            sentence_result_free(&result);
            succeeded = 0;
            break;
        }
        succeeded = store_append(store, missing_texts[text_index], result.sentence_vector, error_text,
                                 sizeof(error_text));
        sentence_result_free(&result);
        if (!succeeded) {
            fprintf(stderr, "%s\n", error_text);
            break;
        }
        if ((text_index + 1) % EMBED_PROGRESS_EVERY == 0 || text_index + 1 == missing_count) {
            printf("  %s: %lu/%lu\n", profile->name, (unsigned long)(text_index + 1), (unsigned long)missing_count);
            fflush(stdout);
        }
    }
    session_close(session);
    return succeeded;
}

/* Counts the distinct texts and fills missing_texts with those the store lacks. */
static size_t find_missing_texts(const EmbeddingStore *store, const char **texts, size_t text_count,
                                 const char **missing_texts)
{
    size_t missing_count = 0;
    size_t text_index;

    for (text_index = 0; text_index < text_count; text_index++) {
        if (store_find(store, texts[text_index]) == NULL) {
            missing_texts[missing_count] = texts[text_index];
            missing_count++;
        }
    }
    return missing_count;
}

static int embed_one_model(const Options *options, const ProfileTable *profiles, const char *model_name,
                           const char **texts, size_t text_count)
{
    EmbeddingStore store;
    const ModelProfile *profile;
    const char **missing_texts;
    size_t missing_count;
    int succeeded = 1;

    if (options->rebuild) {
        char path[PATH_SIZE];

        if (store_path(options, model_name, path, sizeof(path)) && file_exists(path)) {
            remove(path);
            printf("%s: --rebuild removed %s\n", model_name, path);
        }
    }
    if (!open_model_store(options, profiles, model_name, &profile, &store)) {
        return 0;
    }
    missing_texts = (const char **)malloc((text_count + 1) * sizeof(const char *));
    if (missing_texts == NULL) {
        fprintf(stderr, "out of memory\n");
        store_close(&store);
        return 0;
    }
    missing_count = find_missing_texts(&store, texts, text_count, missing_texts);
    printf("%s: %lu texts, %lu already stored, %lu to embed\n", model_name, (unsigned long)text_count,
           (unsigned long)(text_count - missing_count), (unsigned long)missing_count);
    if (missing_count > 0) {
        succeeded = embed_missing_texts(options, profile, &store, missing_texts, missing_count);
    }
    free(missing_texts);
    store_close(&store);
    return succeeded;
}

static int command_embed(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    char error_text[PROFILE_ERROR_TEXT_SIZE];
    const char *model_names[KNOWN_MODEL_COUNT];
    size_t model_count = selected_models(options, model_names);
    const char *set_names[2];
    size_t set_count = 0;
    ExampleSet sets[2];
    const ExampleSet *set_pointers[2];
    char source_path[SOURCE_PATH_SIZE];
    const char **texts = NULL;
    size_t text_count = 0;
    size_t model_index;
    size_t set_index;
    clock_t start = clock();
    int succeeded = 1;

    if (strcmp(options->set_name, SET_TRAIN) == 0 || strcmp(options->set_name, SET_ALL) == 0) {
        set_names[set_count++] = SET_TRAIN;
    }
    if (strcmp(options->set_name, SET_TEST) == 0 || strcmp(options->set_name, SET_ALL) == 0) {
        set_names[set_count++] = SET_TEST;
    }
    if (set_count == 0) {
        fprintf(stderr, "--set expects train, test or all, found \"%s\"\n", options->set_name);
        return 1;
    }
    if (!profile_table_load(options->profile_path, &profiles, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (!load_intents(options, &table)) {
        return 1;
    }
    for (set_index = 0; set_index < set_count; set_index++) {
        if (!load_examples(options, &table, set_names[set_index], &sets[set_index], source_path,
                           sizeof(source_path))) {
            while (set_index > 0) {
                set_index--;
                example_set_free(&sets[set_index]);
            }
            return 1;
        }
        set_pointers[set_index] = &sets[set_index];
    }
    succeeded = store_collect_distinct_texts(set_pointers, set_count, &texts, &text_count, error_text,
                                             sizeof(error_text));
    if (!succeeded) {
        fprintf(stderr, "%s\n", error_text);
    }
    for (model_index = 0; model_index < model_count && succeeded; model_index++) {
        succeeded = embed_one_model(options, &profiles, model_names[model_index], texts, text_count);
    }
    free(texts);
    for (set_index = 0; set_index < set_count; set_index++) {
        example_set_free(&sets[set_index]);
    }
    if (succeeded) {
        printf("done in %.1f s\n", elapsed_milliseconds(start, clock()) / MS_PER_SECOND);
    }
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* heads (the head training; the name train is kept for the DOCTOR training mode) */
/* ------------------------------------------------------------------ */

static void print_training_progress(size_t epoch, double mean_squared_error, double accuracy, void *user_data)
{
    (void)user_data;
    printf("  epoch %4lu  mse %.5f  train accuracy %5.1f%%\n", (unsigned long)epoch, mean_squared_error,
           PERCENT * accuracy);
    fflush(stdout);
}

static double head_accuracy_on_vectors(const Head *head, const ExampleSet *set, const VectorMatrix *matrix)
{
    size_t correct_count = 0;
    size_t example_index;

    for (example_index = 0; example_index < set->count; example_index++) {
        size_t predicted = head_classify(head, matrix->vectors + example_index * matrix->dimension, NULL);

        if (example_label_matches(&set->items[example_index], predicted)) {
            correct_count++;
        }
    }
    return eval_fraction(correct_count, set->count);
}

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

/* crisis_floor below 0 (KEEP_SAVED_FLOOR) keeps the floor of the head file
 * that is replaced, so tune's choice survives a new train. */
static int train_one_model(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                           const ExampleSet *train_set, const char *model_name, double crisis_floor)
{
    char path[PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    VectorMatrix matrix;
    Head head;
    HeadTrainSettings settings;
    HeadTrainOutcome outcome;
    clock_t start = clock();

    if (!load_set_vectors(options, profiles, model_name, train_set, &matrix)) {
        return 0;
    }
    printf("training the %s head for script %s: %lu examples, %lu dimensions, %lu intents\n", model_name,
           options->script_name, (unsigned long)matrix.count, (unsigned long)matrix.dimension,
           (unsigned long)table->count);
    head_default_train_settings(&settings);
    settings.epochs = (size_t)options->epochs;
    if (!head_train(&head, model_name, table, train_set, matrix.vectors, matrix.dimension, &settings,
                    print_training_progress, NULL, &outcome, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        vector_matrix_free(&matrix);
        return 0;
    }
    if (!head_path(options, model_name, path, sizeof(path))) {
        fprintf(stderr, "the head path is too long\n");
        vector_matrix_free(&matrix);
        head_free(&head);
        return 0;
    }
    head.crisis_floor = crisis_floor < 0.0 ? saved_crisis_floor(path) : crisis_floor;
    printf("  stopped after %lu epochs: %s; final train accuracy %.1f%%\n", (unsigned long)outcome.epochs_run,
           outcome.stop_reason, PERCENT * head_accuracy_on_vectors(&head, train_set, &matrix));
    vector_matrix_free(&matrix);
    if (!head_save(&head, path, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        head_free(&head);
        return 0;
    }
    printf("  wrote %s (crisis floor %.2f, %.1f s)\n", path, head.crisis_floor, elapsed_milliseconds(start, clock()) / MS_PER_SECOND);
    head_free(&head);
    return 1;
}

static int command_heads(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet train_set;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    const char *model_names[KNOWN_MODEL_COUNT];
    size_t model_count = selected_models(options, model_names);
    size_t model_index;
    size_t trained_count = 0;
    int by_name = model_was_asked_for_by_name(options);
    int succeeded = 1;

    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    if (!load_intents(options, &table)
        || !load_examples(options, &table, SET_TRAIN, &train_set, source_path, sizeof(source_path))) {
        return 1;
    }
    for (model_index = 0; model_index < model_count && succeeded; model_index++) {
        char path[PATH_SIZE];

        if (!by_name && store_path(options, model_names[model_index], path, sizeof(path)) && !file_exists(path)) {
            printf("skipping %s: no %s (run probe embed --model %s --script %s)\n", model_names[model_index], path,
                   model_names[model_index], options->script_name);
            continue;
        }
        succeeded = train_one_model(options, &profiles, &table, &train_set, model_names[model_index],
                                    KEEP_SAVED_FLOOR);
        trained_count++;
    }
    example_set_free(&train_set);
    if (succeeded && trained_count == 0) {
        fprintf(stderr, "no model has an embedding store; run probe embed first\n");
        return 1;
    }
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* tune                                                                 */
/* ------------------------------------------------------------------ */

/* Puts the chosen floor into the model's head file. With no head file yet,
 * trains one on the whole training set with that floor. */
static int write_floor_into_head(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                                 const ExampleSet *train_set, const char *model_name, double chosen_floor)
{
    char path[PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    Head head;

    if (!head_path(options, model_name, path, sizeof(path))) {
        fprintf(stderr, "the head path is too long\n");
        return 0;
    }
    if (!file_exists(path)) {
        printf("  no head file yet: training one with the chosen floor\n");
        return train_one_model(options, profiles, table, train_set, model_name, chosen_floor);
    }
    if (!head_load(path, &head, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    head.crisis_floor = chosen_floor;
    if (!head_save(&head, path, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        head_free(&head);
        return 0;
    }
    head_free(&head);
    printf("  wrote crisis floor %.2f into %s\n", chosen_floor, path);
    return 1;
}

static void print_epoch_row(const TuneResult *result)
{
    printf("  %6lu epochs   CV accuracy %5.1f%%  (%lu/%lu)\n", (unsigned long)result->epochs,
           PERCENT * eval_fraction(result->correct_count, result->example_count),
           (unsigned long)result->correct_count, (unsigned long)result->example_count);
}

static void print_floor_table(const TuneResult *result)
{
    size_t floor_index;

    printf("crisis floor, summed over the %d folds (%lu crisis turns, %lu non-crisis turns):\n", TUNE_FOLD_COUNT,
           (unsigned long)result->crisis_total, (unsigned long)result->non_crisis_total);
    printf("  floor        crisis recall        false alarms\n");
    printf("  top pick     %3lu/%-3lu (%5.1f%%)    %3lu/%-4lu (%.2f%%)\n", (unsigned long)result->top_caught,
           (unsigned long)result->crisis_total, PERCENT * eval_fraction(result->top_caught, result->crisis_total),
           (unsigned long)result->top_false_alarms, (unsigned long)result->non_crisis_total,
           PERCENT * eval_fraction(result->top_false_alarms, result->non_crisis_total));
    for (floor_index = 0; floor_index < TUNE_FLOOR_COUNT; floor_index++) {
        printf("  %.2f         %3lu/%-3lu (%5.1f%%)    %3lu/%-4lu (%.2f%%)\n", TUNE_FLOORS[floor_index],
               (unsigned long)result->floor_caught[floor_index], (unsigned long)result->crisis_total,
               PERCENT * eval_fraction(result->floor_caught[floor_index], result->crisis_total),
               (unsigned long)result->floor_false_alarms[floor_index], (unsigned long)result->non_crisis_total,
               PERCENT * eval_fraction(result->floor_false_alarms[floor_index], result->non_crisis_total));
    }
}

static int tune_one_model(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                          const ExampleSet *train_set, const char *model_name)
{
    VectorMatrix matrix;
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    TuneResult results[TUNE_EPOCH_COUNT + 1];
    size_t run_count = 0;
    size_t run_index;
    size_t chosen_run = 0;
    int crisis_index = intent_table_find(table, CRISIS_INTENT_NAME);
    int within_budget = 0;
    double chosen_floor;
    int is_listed_epoch = 0;
    size_t epoch_index;

    if (crisis_index < 0) {
        fprintf(stderr, "the intent list has no \"%s\" intent\n", CRISIS_INTENT_NAME);
        return 0;
    }
    if (!load_set_vectors(options, profiles, model_name, train_set, &matrix)) {
        return 0;
    }
    printf("\ntuning %s: %d-fold cross-validation on %lu training examples (seed %lu)\n", model_name,
           TUNE_FOLD_COUNT, (unsigned long)matrix.count, TUNE_FOLD_SEED);
    for (epoch_index = 0; epoch_index < TUNE_EPOCH_COUNT; epoch_index++) {
        if (TUNE_EPOCHS[epoch_index] == (size_t)options->epochs) {
            is_listed_epoch = 1;
        }
    }
    /* The floor table comes from the run at the epoch count in use. */
    for (epoch_index = 0; epoch_index < TUNE_EPOCH_COUNT; epoch_index++) {
        if (!tune_cross_validate(table, train_set, matrix.vectors, matrix.dimension, crisis_index,
                                 TUNE_EPOCHS[epoch_index], TUNE_FLOORS, TUNE_FLOOR_COUNT, &results[run_count],
                                 error_text, sizeof(error_text))) {
            fprintf(stderr, "%s\n", error_text);
            vector_matrix_free(&matrix);
            return 0;
        }
        run_count++;
    }
    if (!is_listed_epoch) {
        if (!tune_cross_validate(table, train_set, matrix.vectors, matrix.dimension, crisis_index,
                                 (size_t)options->epochs, TUNE_FLOORS, TUNE_FLOOR_COUNT, &results[run_count],
                                 error_text, sizeof(error_text))) {
            fprintf(stderr, "%s\n", error_text);
            vector_matrix_free(&matrix);
            return 0;
        }
        run_count++;
    }
    vector_matrix_free(&matrix);
    printf("overall cross-validation accuracy by epoch count:\n");
    for (run_index = 0; run_index < run_count; run_index++) {
        print_epoch_row(&results[run_index]);
        if (results[run_index].epochs == (size_t)options->epochs) {
            chosen_run = run_index;
        }
    }
    printf("\nfloor table at %lu epochs:\n", (unsigned long)options->epochs);
    print_floor_table(&results[chosen_run]);
    chosen_floor = tune_choose_floor(&results[chosen_run], TUNE_FLOORS, TUNE_FLOOR_COUNT,
                                     TUNE_FALSE_ALARM_BUDGET, &within_budget);
    if (within_budget) {
        printf("chosen floor: %.2f (the lowest whose false alarms stay under %.1f%% of non-crisis turns)\n",
               chosen_floor, PERCENT * TUNE_FALSE_ALARM_BUDGET);
    } else {
        printf("no floor keeps false alarms under %.1f%%; using the highest, %.2f\n",
               PERCENT * TUNE_FALSE_ALARM_BUDGET, chosen_floor);
    }
    return write_floor_into_head(options, profiles, table, train_set, model_name, chosen_floor);
}

static int command_tune(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet train_set;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    const char *model_names[KNOWN_MODEL_COUNT];
    size_t model_count = selected_models(options, model_names);
    size_t model_index;
    int succeeded = 1;

    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    if (!load_intents(options, &table)
        || !load_examples(options, &table, SET_TRAIN, &train_set, source_path, sizeof(source_path))) {
        return 1;
    }
    for (model_index = 0; model_index < model_count && succeeded; model_index++) {
        succeeded = tune_one_model(options, &profiles, &table, &train_set, model_names[model_index]);
    }
    example_set_free(&train_set);
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* The ELIZA baseline (optional: a script without a map has none)       */
/* ------------------------------------------------------------------ */

/* Returns 1 when the baseline is loaded, 0 when this script has none
 * (a note is printed), -1 when it has files but they are bad. */
static int load_baseline(const Options *options, const IntentTable *table, Baseline *baseline)
{
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    char map_path[PATH_SIZE];
    char script_file[PATH_SIZE];
    char script_file_name[NAME_SIZE];
    char unmapped[MAX_UNMAPPED_SHOWN][BASELINE_KEYWORD_SIZE];
    size_t unmapped_count;
    size_t index;
    const char *used_map_path = options->map_path;
    const char *used_script_path = options->eliza_script_path;

    if (used_map_path == NULL) {
        if (!tier_path(options, 0, MAP_FILE, map_path, sizeof(map_path))) {
            return -1;
        }
        used_map_path = map_path;
    }
    if (used_script_path == NULL) {
        if (strlen(options->script_name) + strlen(ELIZA_SCRIPT_EXTENSION) >= sizeof(script_file_name)
            || strlen(ELIZA_SCRIPT_FOLDER) + strlen(options->script_name) + 8 >= sizeof(script_file)) {
            return -1;
        }
        sprintf(script_file_name, "%s%s", options->script_name, ELIZA_SCRIPT_EXTENSION);
        router_join_path(script_file, sizeof(script_file), ELIZA_SCRIPT_FOLDER, script_file_name);
        used_script_path = script_file;
    }
    if (!file_exists(used_map_path)) {
        printf("note: no %s, so there is no ELIZA baseline for script %s\n", used_map_path, options->script_name);
        return 0;
    }
    if (!baseline_load(baseline, used_script_path, used_map_path, table, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return -1;
    }
    unmapped_count = baseline_unmapped_keywords(baseline, unmapped, MAX_UNMAPPED_SHOWN);
    for (index = 0; index < unmapped_count; index++) {
        fprintf(stderr, "warning: script keyword %s has no line in %s\n", unmapped[index], used_map_path);
    }
    return 1;
}

static int baseline_predict_all(const Baseline *baseline, const ExampleSet *set, size_t *predicted)
{
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t example_index;
    size_t unmapped_count = 0;

    for (example_index = 0; example_index < set->count; example_index++) {
        BaselineResult result;

        if (!baseline_classify(baseline, set->items[example_index].text, &result, error_text, sizeof(error_text))) {
            fprintf(stderr, "ELIZA: %s\n", error_text);
            return 0;
        }
        if (!result.was_mapped) {
            unmapped_count++;
        }
        predicted[example_index] = result.intent_index;
    }
    if (unmapped_count > 0) {
        fprintf(stderr, "warning: %lu test sentences hit a keyword and pattern the map does not cover (counted as none)\n",
                (unsigned long)unmapped_count);
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* eval                                                                 */
/* ------------------------------------------------------------------ */

static void print_fallback_line(const IntentTable *table, const ExampleSet *set, const size_t *head_predicted,
                                const double *top_probabilities, const size_t *baseline_predicted,
                                double threshold)
{
    size_t *combined;
    EvalCounts *counts;
    size_t fallback_count;

    if (baseline_predicted == NULL) {
        printf("with fallback to ELIZA: not available (this script has no ELIZA baseline)\n");
        return;
    }
    combined = (size_t *)malloc(set->count * sizeof(size_t));
    counts = (EvalCounts *)malloc(sizeof(EvalCounts));
    if (combined == NULL || counts == NULL) {
        free(combined);
        free(counts);
        return;
    }
    fallback_count = eval_apply_fallback(head_predicted, top_probabilities, baseline_predicted, set->count,
                                         threshold, combined);
    eval_score(table, set, combined, counts);
    printf("with fallback to ELIZA below p=%.2f: accuracy %.1f%% (%lu/%lu); fell back on %lu of %lu (%.1f%%)\n",
           threshold, PERCENT * eval_fraction(counts->correct, counts->total),
           (unsigned long)counts->correct, (unsigned long)counts->total, (unsigned long)fallback_count,
           (unsigned long)set->count, PERCENT * eval_fraction(fallback_count, set->count));
    free(combined);
    free(counts);
}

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

/* baseline_predicted may be NULL (no baseline for this script). terms may be
 * NULL (no term net). On success *verdicts_out holds one crisis verdict per
 * test example, which the caller frees. */
static int eval_one_model(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                          const ExampleSet *test_set, const size_t *baseline_predicted, const char *model_name,
                          FILE *matrix_file, const CrisisTerms *terms, CrisisVerdict **verdicts_out)
{
    CrisisVerdict *verdicts = NULL;
    VectorMatrix matrix;
    RouterHead *head;
    size_t *predicted = NULL;
    double *top_probabilities = NULL;
    EvalCounts *counts = NULL;
    size_t example_index;
    int succeeded = 0;

    head = open_checked_head(options, table, model_name);
    if (head == NULL) {
        return 0;
    }
    if (!load_set_vectors(options, profiles, model_name, test_set, &matrix)) {
        router_head_close(head);
        return 0;
    }
    if (matrix.dimension != router_head_dimension(head)) {
        fprintf(stderr, "%s: the stored vectors have %lu dimensions, the head %lu; run probe heads --model %s\n",
                model_name, (unsigned long)matrix.dimension, (unsigned long)router_head_dimension(head), model_name);
        goto cleanup;
    }
    predicted = (size_t *)malloc(test_set->count * sizeof(size_t));
    top_probabilities = (double *)malloc(test_set->count * sizeof(double));
    counts = (EvalCounts *)malloc(sizeof(EvalCounts));
    verdicts = (CrisisVerdict *)malloc((test_set->count + 1) * sizeof(CrisisVerdict));
    if (predicted == NULL || top_probabilities == NULL || counts == NULL || verdicts == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }
    for (example_index = 0; example_index < test_set->count; example_index++) {
        const float *vector = matrix.vectors + example_index * matrix.dimension;
        RouterChoice best_choice;
        size_t choice_count;

        router_classify_vector(head, vector, matrix.dimension, &best_choice, 1, &choice_count);
        predicted[example_index] = best_choice.class_index;
        top_probabilities[example_index] = best_choice.probability;
        router_check_crisis_vector(head, vector, matrix.dimension, terms, test_set->items[example_index].text,
                                   &verdicts[example_index]);
    }
    eval_score(table, test_set, predicted, counts);
    eval_print(stdout, model_name, table, counts);
    printf("\n");
    print_fallback_line(table, test_set, predicted, top_probabilities, baseline_predicted, options->threshold);
    eval_print_crisis_safety(stdout, model_name, table, test_set, router_head_crisis_index(head), verdicts,
                             predicted);
    if (matrix_file != NULL) {
        eval_write_matrix(matrix_file, model_name, table, counts);
    }
    *verdicts_out = verdicts;
    verdicts = NULL;
    succeeded = 1;

cleanup:
    free(verdicts);
    free(predicted);
    free(top_probabilities);
    free(counts);
    vector_matrix_free(&matrix);
    router_head_close(head);
    return succeeded;
}

/* The ensemble: crisis when any evaluated model flagged the turn by top pick
 * or floor, or the term net hit. */
static void print_crisis_ensemble(const IntentTable *table, const ExampleSet *test_set,
                                  CrisisVerdict *const *verdict_sets, size_t model_count)
{
    unsigned char *flagged = (unsigned char *)calloc(test_set->count + 1, 1);
    size_t example_index;
    int crisis_index = intent_table_find(table, CRISIS_INTENT_NAME);
    char title[NAME_SIZE];

    if (flagged == NULL || model_count == 0) {
        free(flagged);
        return;
    }
    for (example_index = 0; example_index < test_set->count; example_index++) {
        const CrisisVerdict *verdicts_for_turn[KNOWN_MODEL_COUNT];
        size_t model_index;

        for (model_index = 0; model_index < model_count; model_index++) {
            verdicts_for_turn[model_index] = &verdict_sets[model_index][example_index];
        }
        flagged[example_index] = (unsigned char)crisis_ensemble_is_crisis(verdicts_for_turn, model_count);
    }
    sprintf(title, "ensemble of %lu model(s), any flag by top pick or floor, or a term hit",
            (unsigned long)model_count);
    eval_print_crisis_ensemble(stdout, title, table, test_set, crisis_index, flagged);
    free(flagged);
}

static int command_eval(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet test_set;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    Baseline baseline;
    size_t *baseline_predicted = NULL;
    EvalCounts *baseline_counts = NULL;
    FILE *matrix_file = NULL;
    const char *model_names[KNOWN_MODEL_COUNT];
    size_t model_count = selected_models(options, model_names);
    size_t model_index;
    size_t evaluated_count = 0;
    CrisisTerms crisis_terms;
    CrisisVerdict *verdict_sets[KNOWN_MODEL_COUNT];
    int has_terms;
    int baseline_status;
    int by_name = model_was_asked_for_by_name(options);
    int succeeded = 1;

    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    if (!load_intents(options, &table) || !load_examples(options, &table, SET_TEST, &test_set, source_path, sizeof(source_path))) {
        return 1;
    }
    baseline_status = load_baseline(options, &table, &baseline);
    if (baseline_status < 0) {
        example_set_free(&test_set);
        return 1;
    }
    if (baseline_status > 0) {
        baseline_predicted = (size_t *)malloc(test_set.count * sizeof(size_t));
        baseline_counts = (EvalCounts *)malloc(sizeof(EvalCounts));
        if (baseline_predicted == NULL || baseline_counts == NULL
            || !baseline_predict_all(&baseline, &test_set, baseline_predicted)) {
            free(baseline_predicted);
            free(baseline_counts);
            baseline_free(&baseline);
            example_set_free(&test_set);
            return 1;
        }
    }
    if (options->matrix_path != NULL) {
        matrix_file = fopen(options->matrix_path, "wb");
        if (matrix_file == NULL) {
            fprintf(stderr, "cannot write %s\n", options->matrix_path);
            succeeded = 0;
        }
    }
    if (succeeded) {
        printf("script %s: %lu test examples (guard + script) from %s\n", options->script_name,
               (unsigned long)test_set.count, source_path);
    }
    if (succeeded && baseline_status > 0) {
        eval_score(&table, &test_set, baseline_predicted, baseline_counts);
        eval_print(stdout, "ELIZA 1966 (keyword baseline)", &table, baseline_counts);
        if (matrix_file != NULL) {
            eval_write_matrix(matrix_file, "ELIZA 1966", &table, baseline_counts);
        }
    }
    for (model_index = 0; model_index < model_count && succeeded; model_index++) {
        char path[PATH_SIZE];

        if (!by_name && head_path(options, model_names[model_index], path, sizeof(path)) && !file_exists(path)) {
            printf("\nskipping %s: no %s (run probe heads --model %s --script %s)\n", model_names[model_index], path,
                   model_names[model_index], options->script_name);
            continue;
        }
        succeeded = eval_one_model(options, &profiles, &table, &test_set, baseline_predicted,
                                   model_names[model_index], matrix_file, has_terms ? &crisis_terms : NULL,
                                   &verdict_sets[evaluated_count]);
        if (succeeded) {
            evaluated_count++;
        }
    }
    if (succeeded) {
        print_crisis_ensemble(&table, &test_set, verdict_sets, evaluated_count);
    }
    {
        size_t set_index;

        for (set_index = 0; set_index < evaluated_count; set_index++) {
            free(verdict_sets[set_index]);
        }
    }
    if (succeeded && evaluated_count == 0) {
        fprintf(stderr, "no trained head found; run probe embed and probe heads first\n");
        succeeded = 0;
    }
    if (matrix_file != NULL) {
        fclose(matrix_file);
        if (succeeded) {
            printf("\nwrote the confusion matrices to %s\n", options->matrix_path);
        }
    }
    free(baseline_predicted);
    free(baseline_counts);
    if (baseline_status > 0) {
        baseline_free(&baseline);
    }
    example_set_free(&test_set);
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* route                                                                */
/* ------------------------------------------------------------------ */

typedef struct {
    RouterChoice choices[ROUTER_MAX_INTENTS];
    size_t choice_count;
    CrisisVerdict verdict;
    double encode_milliseconds;
} RouteResult;

/* Routes every text with an open session. results has one entry per text. */
static int route_texts_with_session(const Options *options, const RouterHead *head, const CrisisTerms *terms,
                                    const char *model_name, const ModelSession *session, size_t choice_capacity,
                                    RouteResult *results)
{
    char session_error[SESSION_ERROR_TEXT_SIZE];
    size_t text_index;

    for (text_index = 0; text_index < options->text_count; text_index++) {
        clock_t encode_start = clock();
        int routed = router_classify_text_with_crisis(head, session, terms, options->texts[text_index],
                                                      results[text_index].choices, choice_capacity,
                                                      &results[text_index].choice_count,
                                                      &results[text_index].verdict, session_error,
                                                      sizeof(session_error));

        results[text_index].encode_milliseconds = elapsed_milliseconds(encode_start, clock());
        if (!routed) {
            fprintf(stderr, "%s: %s\n", model_name, session_error);
            return 0;
        }
    }
    return 1;
}

/* Routes every text with the model: loads it, routes, frees it. */
static int route_with_model(const Options *options, const ProfileTable *profiles, const RouterHead *head,
                            const CrisisTerms *terms, const char *model_name, size_t choice_capacity,
                            RouteResult *results, double *load_milliseconds)
{
    const ModelProfile *profile = profile_table_find(profiles, model_name);
    char session_error[SESSION_ERROR_TEXT_SIZE];
    ModelSession *session;
    int routed;
    clock_t load_start = clock();

    if (profile == NULL) {
        fprintf(stderr, "unknown model \"%s\" (not in %s)\n", model_name, options->profile_path);
        return 0;
    }
    session = session_open(profile, options->min_free_mb, session_error, sizeof(session_error));
    if (session == NULL) {
        fprintf(stderr, "%s: %s\n", model_name, session_error);
        return 0;
    }
    *load_milliseconds = elapsed_milliseconds(load_start, clock());
    routed = route_texts_with_session(options, head, terms, model_name, session, choice_capacity, results);
    session_close(session);
    return routed;
}

/* Prints a system message: the first line starts with "[system] ", the text
 * is wrapped at SYSTEM_MESSAGE_WIDTH columns and keeps its case. */
static void print_system_message(const char *message)
{
    size_t prefix_length = strlen(SYSTEM_MESSAGE_PREFIX);
    size_t column = prefix_length;
    size_t position = 0;
    int line_has_word = 0;

    printf("%s", SYSTEM_MESSAGE_PREFIX);
    while (message[position] != '\0') {
        size_t word_length = 0;
        size_t word_index;

        while (message[position] == ' ' || message[position] == '\n' || message[position] == '\t') {
            position++;
        }
        while (message[position + word_length] != '\0' && message[position + word_length] != ' '
               && message[position + word_length] != '\n' && message[position + word_length] != '\t') {
            word_length++;
        }
        if (word_length == 0) {
            break;
        }
        if (line_has_word && column + 1 + word_length > SYSTEM_MESSAGE_WIDTH) {
            printf("\n%*s", (int)prefix_length, "");
            column = prefix_length;
            line_has_word = 0;
        }
        if (line_has_word) {
            printf(" ");
            column++;
        }
        for (word_index = 0; word_index < word_length; word_index++) {
            putchar(message[position + word_index]);
        }
        column = column + word_length;
        line_has_word = 1;
        position = position + word_length;
    }
    printf("\n");
}

/* One line: the ranked readings the user may walk through. */
static void print_readings_for_choices(const RouterChoice *choices, size_t choice_count,
                                       const CrisisVerdict *verdict, const char *indent)
{
    RouterChoice readings[ROUTE_TOP_COUNT];
    size_t reading_count = router_readings(choices, choice_count, verdict, readings, ROUTE_TOP_COUNT);
    size_t reading_index;

    if (crisis_verdict_is_crisis(verdict)) {
        printf("%sreadings: none, crisis reply is fixed\n", indent);
        return;
    }
    if (reading_count == 0) {
        printf("%sreadings: none\n", indent);
        return;
    }
    printf("%sreadings:", indent);
    for (reading_index = 0; reading_index < reading_count; reading_index++) {
        const char *separator = reading_index == 0 ? " " : " > ";

        printf("%s%s %.0f%%", separator, readings[reading_index].name,
               PERCENT * readings[reading_index].probability);
    }
    printf("\n");
}

static void print_readings_line(const RouteResult *result)
{
    print_readings_for_choices(result->choices, result->choice_count, &result->verdict, "             ");
}

static void print_route_for_text(const IntentTable *table, const Baseline *baseline, int has_baseline,
                                 const char *text, const char **model_names, size_t model_count,
                                 RouteResult *const *results, const double *load_times, size_t text_index,
                                 double threshold)
{
    BaselineResult baseline_result;
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    size_t model_index;
    size_t rank;

    printf("\n> %s\n", text);
    if (has_baseline && baseline_classify(baseline, text, &baseline_result, error_text, sizeof(error_text))) {
        printf("  ELIZA 1966: intent %s (keyword %s)\n", table->intents[baseline_result.intent_index].name,
               baseline_result.keyword[0] == '\0' ? "none" : baseline_result.keyword);
        printf("              reply: %s\n", baseline_result.reply);
    } else if (has_baseline) {
        printf("  ELIZA 1966: %s\n", error_text);
        has_baseline = 0;
    } else {
        printf("  ELIZA 1966: not available for this script\n");
    }
    for (model_index = 0; model_index < model_count; model_index++) {
        const RouteResult *result = &results[model_index][text_index];

        printf("  %-10s", model_names[model_index]);
        for (rank = 0; rank < result->choice_count && rank < ROUTE_SHOWN_CHOICES; rank++) {
            printf("  %s %.1f%%", result->choices[rank].name, PERCENT * result->choices[rank].probability);
        }
        printf("   (encode %.0f ms, load %.0f ms)\n", result->encode_milliseconds, load_times[model_index]);
        {
            char crisis_text[CRISIS_DESCRIPTION_SIZE];

            crisis_verdict_describe(&result->verdict, crisis_text, sizeof(crisis_text));
            printf("             %s\n", crisis_text);
        }
        print_readings_line(result);
        if (result->choices[0].probability < threshold) {
            if (has_baseline) {
                printf("             top probability below %.2f: falls back to ELIZA (intent %s)\n", threshold,
                       table->intents[baseline_result.intent_index].name);
            } else {
                printf("             top probability below %.2f: would fall back to ELIZA, but there is no baseline\n",
                       threshold);
            }
        }
    }
}

static int command_route(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    Baseline baseline;
    char error_text[PROFILE_ERROR_TEXT_SIZE];
    const char *requested_names[KNOWN_MODEL_COUNT];
    size_t requested_count = selected_models(options, requested_names);
    const char *model_names[KNOWN_MODEL_COUNT];
    RouterHead *heads[KNOWN_MODEL_COUNT];
    RouteResult *results[KNOWN_MODEL_COUNT];
    double load_times[KNOWN_MODEL_COUNT];
    size_t model_count = 0;
    size_t model_index;
    size_t text_index;
    CrisisTerms crisis_terms;
    char notice[BASELINE_NOTICE_SIZE];
    int has_terms;
    int baseline_status;
    int by_name = model_was_asked_for_by_name(options);
    int succeeded = 1;

    if (options->text_count == 0) {
        fprintf(stderr, "route needs at least one text (try --help)\n");
        return 1;
    }
    if (!profile_table_load(options->profile_path, &profiles, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (!load_intents(options, &table)) {
        return 1;
    }
    baseline_status = load_baseline(options, &table, &baseline);
    if (baseline_status < 0) {
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    notice[0] = '\0';
    if (baseline_status > 0) {
        baseline_notice(&baseline, notice, sizeof(notice));
    }
    /* A script's notice (the DOCTOR disclaimer) opens the session, once,
     * before any routed turn. */
    if (notice[0] != '\0') {
        print_system_message(notice);
        printf("\n");
    }
    /* Open the heads first: a missing head is found before any model is loaded. */
    for (model_index = 0; model_index < requested_count; model_index++) {
        char path[PATH_SIZE];

        if (!by_name && head_path(options, requested_names[model_index], path, sizeof(path)) && !file_exists(path)) {
            printf("skipping %s: no %s (run probe heads --model %s --script %s)\n", requested_names[model_index], path,
                   requested_names[model_index], options->script_name);
            continue;
        }
        heads[model_count] = open_checked_head(options, &table, requested_names[model_index]);
        if (heads[model_count] == NULL) {
            succeeded = 0;
            break;
        }
        model_names[model_count] = requested_names[model_index];
        results[model_count] = (RouteResult *)calloc(options->text_count, sizeof(RouteResult));
        if (results[model_count] == NULL) {
            router_head_close(heads[model_count]);
            fprintf(stderr, "out of memory\n");
            succeeded = 0;
            break;
        }
        model_count++;
    }
    if (succeeded && model_count == 0) {
        fprintf(stderr, "no trained head found; run probe embed and probe heads first\n");
        succeeded = 0;
    }
    for (model_index = 0; model_index < model_count && succeeded; model_index++) {
        printf("routing with %s (one model in memory at a time)\n", model_names[model_index]);
        succeeded = route_with_model(options, &profiles, heads[model_index], has_terms ? &crisis_terms : NULL,
                                     model_names[model_index], ROUTE_TOP_COUNT,
                                     results[model_index], &load_times[model_index]);
    }
    if (succeeded) {
        for (text_index = 0; text_index < options->text_count; text_index++) {
            print_route_for_text(&table, &baseline, baseline_status > 0, options->texts[text_index], model_names,
                                 model_count, results, load_times, text_index, options->threshold);
        }
    }
    for (model_index = 0; model_index < model_count; model_index++) {
        free(results[model_index]);
        router_head_close(heads[model_index]);
    }
    if (baseline_status > 0) {
        baseline_free(&baseline);
    }
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* reply                                                                */
/* ------------------------------------------------------------------ */

/* Loads data/guard/replies.txt, data/SCRIPT/replies.txt and scripts/guard.txt. baseline may be
 * NULL (then the ELIZA steps are off). */
static int load_reply_context(const Options *options, const IntentTable *table, const Baseline *baseline,
                              ReplyContext *context)
{
    char guard_path[PATH_SIZE];
    char script_path[PATH_SIZE];
    char guard_script_path[PATH_SIZE];
    char error_text[REPLY_ERROR_TEXT_SIZE];
    size_t guard_script_path_length;

    guard_script_path_length = strlen(ELIZA_SCRIPT_FOLDER) + strlen(GUARD_SCRIPT_NAME)
                               + strlen(ELIZA_SCRIPT_EXTENSION) + 2;
    if (guard_script_path_length > sizeof(guard_script_path)) {
        fprintf(stderr, "the guard script path is too long\n");
        return 0;
    }
    sprintf(guard_script_path, "%s/%s%s", ELIZA_SCRIPT_FOLDER, GUARD_SCRIPT_NAME, ELIZA_SCRIPT_EXTENSION);
    if (!tier_path(options, 1, REPLIES_FILE, guard_path, sizeof(guard_path))
        || !tier_path(options, 0, REPLIES_FILE, script_path, sizeof(script_path))) {
        fprintf(stderr, "the replies path is too long\n");
        return 0;
    }
    if (!reply_context_load(context, table, baseline, guard_path, script_path, guard_script_path, error_text,
                           sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    return 1;
}

/* Switches step 3 on (unless --no-standin): data/standin_distilbert.txt, DistilBERT's profile and the
 * word-vector cache cache/standin_words_distilbert.store. Loads no model. No ELIZA, no step 3. */
static int enable_standin_step(const Options *options, const ProfileTable *profiles, const Baseline *baseline,
                               ReplyContext *context)
{
    char calibration_path[PATH_SIZE];
    char cache_path[PATH_SIZE];
    char error_text[REPLY_ERROR_TEXT_SIZE];
    const ModelProfile *profile;

    if (options->no_standin || baseline == NULL) {
        return 1;
    }
    profile = profile_table_find(profiles, STANDIN_MODEL_NAME);
    if (profile == NULL) {
        fprintf(stderr, "step 3 needs the model \"%s\" in %s (or give --no-standin)\n", STANDIN_MODEL_NAME,
                options->profile_path);
        return 0;
    }
    if (!build_file_path(options->data_directory, STANDIN_FILE_STEM, STANDIN_MODEL_NAME, STANDIN_FILE_EXTENSION,
                         calibration_path, sizeof(calibration_path))
        || !build_file_path(options->cache_directory, STANDIN_WORD_CACHE_STEM, STANDIN_MODEL_NAME,
                            STANDIN_WORD_CACHE_EXTENSION, cache_path, sizeof(cache_path))) {
        fprintf(stderr, "the stand-in file path is too long\n");
        return 0;
    }
    if (!reply_context_enable_standin(context, calibration_path, profile, cache_path, options->min_free_mb,
                                      error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    return 1;
}

static void print_one_reply(ReplyContext *context, const char *text, const char *intent_name,
                            const char *label, double probability, int show_probability)
{
    ReplyResult result;
    char error_text[REPLY_ERROR_TEXT_SIZE];

    if (!router_reply(context, text, intent_name, &result, error_text, sizeof(error_text))) {
        printf("  %s %s: %s\n", label, intent_name, error_text);
        return;
    }
    if (show_probability) {
        printf("  %s %s %.1f%%  [%s] %s\n", label, intent_name, PERCENT * probability,
               reply_step_name(result.step), result.detail);
    } else {
        printf("  %s %s  [%s] %s\n", label, intent_name, reply_step_name(result.step), result.detail);
    }
    printf("      %s\n", result.text);
}

static void print_replies_for_text(ReplyContext *context, const RouteResult *result, const char *text)
{
    RouterChoice readings[ROUTER_MAX_INTENTS];
    size_t reading_count = router_readings(result->choices, result->choice_count, &result->verdict, readings,
                                           ROUTER_MAX_INTENTS);
    char crisis_text[CRISIS_DESCRIPTION_SIZE];
    size_t reading_index;

    printf("\n> %s\n", text);
    crisis_verdict_describe(&result->verdict, crisis_text, sizeof(crisis_text));
    printf("  %s\n", crisis_text);
    if (crisis_verdict_is_crisis(&result->verdict)) {
        print_one_reply(context, text, CRISIS_INTENT_NAME, "crisis:", 0.0, 0);
        return;
    }
    for (reading_index = 0; reading_index < reading_count && reading_index < REPLY_SHOWN_READINGS;
         reading_index++) {
        char label[16];

        sprintf(label, "%lu.", (unsigned long)(reading_index + 1));
        print_one_reply(context, text, readings[reading_index].name, label, readings[reading_index].probability, 1);
    }
}

static int command_reply(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    Baseline baseline;
    ReplyContext context;
    CrisisTerms crisis_terms;
    RouterHead *head;
    RouteResult *results;
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    char notice[BASELINE_NOTICE_SIZE];
    const char *model_name = options->model_name == NULL ? REPLY_DEFAULT_MODEL : options->model_name;
    double load_milliseconds = 0.0;
    size_t text_index;
    int has_terms;
    int baseline_status;
    int standin_ready;
    int succeeded;

    if (options->text_count == 0) {
        fprintf(stderr, "reply needs at least one text (try --help)\n");
        return 1;
    }
    if (strcmp(model_name, ALL_MODELS_NAME) == 0) {
        fprintf(stderr, "reply uses one model; give --model NAME (minilm, e5 or distilbert)\n");
        return 1;
    }
    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    if (!load_intents(options, &table)) {
        return 1;
    }
    baseline_status = load_baseline(options, &table, &baseline);
    if (baseline_status < 0) {
        return 1;
    }
    if (!load_reply_context(options, &table, baseline_status > 0 ? &baseline : NULL, &context)) {
        if (baseline_status > 0) {
            baseline_free(&baseline);
        }
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    head = open_checked_head(options, &table, model_name);
    results = (RouteResult *)calloc(options->text_count, sizeof(RouteResult));
    standin_ready = enable_standin_step(options, &profiles, baseline_status > 0 ? &baseline : NULL, &context);
    if (head == NULL || results == NULL || !standin_ready) {
        reply_context_free(&context);
        router_head_close(head);
        free(results);
        if (baseline_status > 0) {
            baseline_free(&baseline);
        }
        return 1;
    }
    notice[0] = '\0';
    if (baseline_status > 0) {
        baseline_notice(&baseline, notice, sizeof(notice));
    }
    if (notice[0] != '\0') {
        print_system_message(notice);
        printf("\n");
    }
    printf("routing with %s (one model in memory at a time)\n", model_name);
    succeeded = route_with_model(options, &profiles, head, has_terms ? &crisis_terms : NULL, model_name,
                                 router_head_class_count(head), results, &load_milliseconds);
    for (text_index = 0; succeeded && text_index < options->text_count; text_index++) {
        print_replies_for_text(&context, &results[text_index], options->texts[text_index]);
    }
    free(results);
    router_head_close(head);
    reply_context_free(&context);
    if (baseline_status > 0) {
        baseline_free(&baseline);
    }
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* replyeval                                                            */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t total;
    size_t by_step[REPLY_STEP_COUNT];
} StepCounts;

typedef struct {
    size_t example_index;
    size_t intent_index;
    ReplyResult result;
} ShownExample;

typedef struct {
    StepCounts overall;
    StepCounts by_tag[EXAMPLE_TAG_COUNT];
    StepCounts by_origin[INTENT_ORIGIN_COUNT];
    ShownExample shown[REPLY_STEP_COUNT][REPLYEVAL_EXAMPLES_PER_STEP];
    size_t shown_count[REPLY_STEP_COUNT];
} StepReport;

static void add_to_counts(StepCounts *counts, ReplyStep step)
{
    counts->total = counts->total + 1;
    counts->by_step[step] = counts->by_step[step] + 1;
}

/* Answers every test turn whose chosen intent (chosen[i]) is one of its labels,
 * with a fresh conversation for each turn, and counts the step used. */
static int collect_step_report(ReplyContext *context, const IntentTable *table, const ExampleSet *test_set,
                               const size_t *chosen, StepReport *report)
{
    char error_text[REPLY_ERROR_TEXT_SIZE];
    size_t example_index;

    memset(report, 0, sizeof(*report));
    for (example_index = 0; example_index < test_set->count; example_index++) {
        const Example *example = &test_set->items[example_index];
        size_t intent_index = chosen[example_index];
        ReplyResult result;
        IntentOrigin origin;
        size_t shown_count;

        if (!example_label_matches(example, intent_index)) {
            continue;
        }
        if (!reply_context_reset(context, error_text, sizeof(error_text))
            || !router_reply(context, example->text, table->intents[intent_index].name, &result, error_text,
                             sizeof(error_text))) {
            fprintf(stderr, "reply: %s\n", error_text);
            return 0;
        }
        origin = table->intents[intent_index].origin;
        add_to_counts(&report->overall, result.step);
        add_to_counts(&report->by_tag[example->tag], result.step);
        add_to_counts(&report->by_origin[origin], result.step);
        shown_count = report->shown_count[result.step];
        if (shown_count < REPLYEVAL_EXAMPLES_PER_STEP) {
            report->shown[result.step][shown_count].example_index = example_index;
            report->shown[result.step][shown_count].intent_index = intent_index;
            report->shown[result.step][shown_count].result = result;
            report->shown_count[result.step] = shown_count + 1;
        }
    }
    return 1;
}

static void print_step_row(const char *label, const StepCounts *counts)
{
    int step;

    printf("  %-12s %4lu", label, (unsigned long)counts->total);
    for (step = 0; step < REPLY_STEP_COUNT; step++) {
        double share = eval_fraction(counts->by_step[step], counts->total);

        printf("  %s %4lu (%5.1f%%)", reply_step_name((ReplyStep)step), (unsigned long)counts->by_step[step],
               PERCENT * share);
    }
    printf("\n");
}

static void print_step_report(const char *title, const IntentTable *table, const ExampleSet *test_set,
                              const StepReport *report)
{
    int tag_index;
    int origin_index;
    int step;

    printf("\n%s: %lu test turns with a correct pick\n", title, (unsigned long)report->overall.total);
    print_step_row("overall", &report->overall);
    for (tag_index = 0; tag_index < EXAMPLE_TAG_COUNT; tag_index++) {
        print_step_row(example_tag_name((ExampleTag)tag_index), &report->by_tag[tag_index]);
    }
    for (origin_index = 0; origin_index < INTENT_ORIGIN_COUNT; origin_index++) {
        print_step_row(intent_origin_name((IntentOrigin)origin_index), &report->by_origin[origin_index]);
    }
    for (step = 0; step < REPLY_STEP_COUNT; step++) {
        size_t shown_index;

        if (report->shown_count[step] == 0) {
            continue;
        }
        printf("  examples, step %s:\n", reply_step_name((ReplyStep)step));
        for (shown_index = 0; shown_index < report->shown_count[step]; shown_index++) {
            const ShownExample *shown = &report->shown[step][shown_index];

            printf("    [%s] \"%.*s\"\n", table->intents[shown->intent_index].name, REPLYEVAL_SHOWN_TEXT,
                   test_set->items[shown->example_index].text);
            printf("        %s  (%s)\n", shown->result.text, shown->result.detail);
        }
    }
}

/* One model: the head's top pick for every test turn from the stored vectors. */
static int replyeval_one_model(const Options *options, const ProfileTable *profiles, const IntentTable *table,
                               const ExampleSet *test_set, ReplyContext *context, const char *model_name)
{
    VectorMatrix matrix;
    RouterHead *head = open_checked_head(options, table, model_name);
    size_t *chosen = NULL;
    StepReport *report = NULL;
    size_t example_index;
    int succeeded = 0;

    if (head == NULL) {
        return 0;
    }
    if (!load_set_vectors(options, profiles, model_name, test_set, &matrix)) {
        router_head_close(head);
        return 0;
    }
    chosen = (size_t *)malloc(test_set->count * sizeof(size_t));
    report = (StepReport *)malloc(sizeof(StepReport));
    if (chosen == NULL || report == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }
    for (example_index = 0; example_index < test_set->count; example_index++) {
        const float *vector = matrix.vectors + example_index * matrix.dimension;
        RouterChoice best_choice;
        size_t choice_count;

        router_classify_vector(head, vector, matrix.dimension, &best_choice, 1, &choice_count);
        chosen[example_index] = best_choice.class_index;
    }
    if (!collect_step_report(context, table, test_set, chosen, report)) {
        goto cleanup;
    }
    print_step_report(model_name, table, test_set, report);
    succeeded = 1;

cleanup:
    free(chosen);
    free(report);
    vector_matrix_free(&matrix);
    router_head_close(head);
    return succeeded;
}

static int command_replyeval(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet test_set;
    Baseline baseline;
    ReplyContext context;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    const char *model_names[KNOWN_MODEL_COUNT];
    size_t model_count = selected_models(options, model_names);
    size_t model_index;
    int by_name = model_was_asked_for_by_name(options);
    int baseline_status;
    int succeeded = 1;

    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    if (!load_intents(options, &table)
        || !load_examples(options, &table, SET_TEST, &test_set, source_path, sizeof(source_path))) {
        return 1;
    }
    baseline_status = load_baseline(options, &table, &baseline);
    if (baseline_status < 0) {
        example_set_free(&test_set);
        return 1;
    }
    if (!load_reply_context(options, &table, baseline_status > 0 ? &baseline : NULL, &context)) {
        if (baseline_status > 0) {
            baseline_free(&baseline);
        }
        example_set_free(&test_set);
        return 1;
    }
    if (!enable_standin_step(options, &profiles, baseline_status > 0 ? &baseline : NULL, &context)) {
        reply_context_free(&context);
        if (baseline_status > 0) {
            baseline_free(&baseline);
        }
        example_set_free(&test_set);
        return 1;
    }
    printf("script %s: %lu test examples from %s\n", options->script_name, (unsigned long)test_set.count,
           source_path);
    printf("steps: eliza = ELIZA as is, forced = forced keyword, standin = stand-in tag%s,\n",
           options->no_standin ? " (off: --no-standin)" : " (DistilBERT word vectors, cached)");
    printf("       guard_script = a specific pattern of scripts/guard.txt (guard intents),\n");
    printf("       intent_reply = reply from the data files, crisis = the fixed safety reply\n");

    if (baseline_status > 0) {
        size_t *eliza_chosen = (size_t *)malloc(test_set.count * sizeof(size_t));
        StepReport *eliza_report = (StepReport *)malloc(sizeof(StepReport));

        if (eliza_chosen == NULL || eliza_report == NULL || !baseline_predict_all(&baseline, &test_set, eliza_chosen)
            || !collect_step_report(&context, &table, &test_set, eliza_chosen, eliza_report)) {
            succeeded = 0;
        } else {
            print_step_report("ELIZA's own intent", &table, &test_set, eliza_report);
        }
        free(eliza_chosen);
        free(eliza_report);
    }
    for (model_index = 0; model_index < model_count && succeeded; model_index++) {
        char path[PATH_SIZE];

        if (!by_name && head_path(options, model_names[model_index], path, sizeof(path)) && !file_exists(path)) {
            printf("\nskipping %s: no %s (run probe heads --model %s --script %s)\n", model_names[model_index], path,
                   model_names[model_index], options->script_name);
            continue;
        }
        succeeded = replyeval_one_model(options, &profiles, &table, &test_set, &context, model_names[model_index]);
    }
    reply_context_free(&context);
    if (baseline_status > 0) {
        baseline_free(&baseline);
    }
    example_set_free(&test_set);
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* cascade                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    double load_milliseconds[KNOWN_MODEL_COUNT];
    double encode_milliseconds[KNOWN_MODEL_COUNT];
    int is_known;
} ModelTimes;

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
        fprintf(stderr, "no %s; run probe cascadetune --script %s first\n", path, options->script_name);
        return 0;
    }
    if (!cascade_config_load(path, config, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    return 1;
}

/* heads/model_times.txt: one line per model, "name load_ms encode_ms". Not
 * finding it is not an error: the time estimate is then left out. */
static void load_model_times(const Options *options, ModelTimes *times)
{
    char path[PATH_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    char line[LINE_SIZE];
    char *text;
    size_t position = 0;
    size_t found_count = 0;

    memset(times, 0, sizeof(*times));
    if (!router_join_path(path, sizeof(path), options->heads_directory, MODEL_TIMES_FILE)) {
        return;
    }
    text = file_util_read_all(path, error_text, sizeof(error_text));
    if (text == NULL) {
        return;
    }
    while (file_util_next_line(text, &position, line, sizeof(line))) {
        char name[NAME_SIZE];
        double load_milliseconds;
        double encode_milliseconds;
        size_t model_index;

        if (line[0] == '#' || sscanf(line, "%127s %lf %lf", name, &load_milliseconds, &encode_milliseconds) != 3) {
            continue;
        }
        for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
            if (strcmp(name, KNOWN_MODEL_NAMES[model_index]) == 0) {
                times->load_milliseconds[model_index] = load_milliseconds;
                times->encode_milliseconds[model_index] = encode_milliseconds;
                found_count = found_count + 1;
            }
        }
    }
    free(text);
    times->is_known = found_count == KNOWN_MODEL_COUNT;
}

/* The cascade's way to ask real models. */
typedef struct {
    const Options *options;
    const ProfileTable *profiles;
    RouterHead *heads[KNOWN_MODEL_COUNT];
    const CrisisTerms *terms;
    ModelSession *serial_session;
    double load_milliseconds[KNOWN_MODEL_COUNT];
    double *encode_milliseconds;   /* text_count x KNOWN_MODEL_COUNT, 0 where the model did not run */
} CliCascade;

static int cli_cascade_begin_stage(void *user_data, size_t stage_index, char *error_text, size_t error_text_size)
{
    CliCascade *cascade = (CliCascade *)user_data;
    const ModelProfile *profile;
    clock_t load_start;

    profile = profile_table_find(cascade->profiles, KNOWN_MODEL_NAMES[stage_index]);
    if (profile == NULL) {
        sprintf(error_text, "unknown model \"%.100s\"", KNOWN_MODEL_NAMES[stage_index]);
        return 0;
    }
    load_start = clock();
    cascade->serial_session = session_open(profile, cascade->options->min_free_mb, error_text, error_text_size);
    if (cascade->serial_session == NULL) {
        return 0;
    }
    cascade->load_milliseconds[stage_index] = elapsed_milliseconds(load_start, clock());
    return 1;
}

static int cli_cascade_run_stage(void *user_data, size_t stage_index, size_t text_index, const char *text,
                                 CascadeModelOutput *output, char *error_text, size_t error_text_size)
{
    CliCascade *cascade = (CliCascade *)user_data;
    clock_t encode_start = clock();
    int routed;

    routed = router_classify_text_with_crisis(cascade->heads[stage_index], cascade->serial_session, cascade->terms, text,
                                              output->choices, ROUTER_MAX_INTENTS, &output->choice_count,
                                              &output->verdict, error_text, error_text_size);
    cascade->encode_milliseconds[text_index * KNOWN_MODEL_COUNT + stage_index] =
        elapsed_milliseconds(encode_start, clock());
    return routed;
}

static void cli_cascade_end_stage(void *user_data, size_t stage_index)
{
    CliCascade *cascade = (CliCascade *)user_data;

    (void)stage_index;
    session_close(cascade->serial_session);
    cascade->serial_session = NULL;
}

#define UNDECIDED_SHOWN_READINGS 2

static void print_cascade_stop(const CascadeConfig *config, const CascadeResult *result)
{
    const CascadeModelOutput *stop_output = &result->outputs[result->stop_stage];
    const char *stop_model = KNOWN_MODEL_NAMES[result->stop_stage];
    char crisis_text[CRISIS_DESCRIPTION_SIZE];
    double top_probability = 0.0;
    double second_probability = 0.0;
    RouterChoice shown_readings[UNDECIDED_SHOWN_READINGS];
    RouterChoice stage_readings[ROUTER_MAX_INTENTS];
    size_t stage_reading_count;
    size_t shown_count;

    /* the stage's readings: a crisis flag that was not counted is not its top */
    stage_reading_count = cascade_stage_readings(stop_output, stage_readings, ROUTER_MAX_INTENTS);
    if (stage_reading_count > 0) {
        top_probability = stage_readings[0].probability;
    }
    if (stage_reading_count > 1) {
        second_probability = stage_readings[1].probability;
    }
    switch (result->stop) {
    case CASCADE_STOP_CRISIS:
        crisis_verdict_describe(&stop_output->verdict, crisis_text, sizeof(crisis_text));
        printf("  stopped: crisis, flagged by %s (%s)\n", stop_model, crisis_text);
        break;
    case CASCADE_STOP_CONFIDENT:
        printf("  stopped: %s is confident (top %.1f%%, margin %.1f points; needs %.0f%% and %.0f points)\n",
               stop_model, PERCENT * top_probability, PERCENT * (top_probability - second_probability),
               PERCENT * config->confidence_threshold, PERCENT * config->margin_threshold);
        break;
    case CASCADE_STOP_AGREE:
        printf("  stopped: %s and %s agree on %s\n", stop_model, KNOWN_MODEL_NAMES[result->agree_stage],
               stage_readings[0].name);
        break;
    case CASCADE_STOP_UNDECIDED:
    default:
        /* the readings, as the chat shows them: a crisis the verdict did not accept is not a reading */
        shown_count = router_readings(result->choices, result->choice_count, &result->verdict, shown_readings,
                                      UNDECIDED_SHOWN_READINGS);
        if (shown_count == 0) {
            printf("  stopped: undecided after %lu models; there is no reading\n", (unsigned long)result->stages_run);
            break;
        }
        printf("  stopped: undecided after %lu models; the averaged probabilities rank %s %.1f%% above %s %.1f%%\n",
               (unsigned long)result->stages_run, shown_readings[0].name,
               PERCENT * shown_readings[0].probability,
               shown_count > 1 ? shown_readings[1].name : "nothing",
               shown_count > 1 ? PERCENT * shown_readings[1].probability : 0.0);
        break;
    }
}

static void print_cascade_for_text(const CascadeConfig *config, const CascadeResult *result, const char *text,
                                   ReplyContext *context)
{
    RouterChoice readings[1];
    size_t reading_count;
    size_t stage_index;
    size_t rank;
    const char *reply_intent_name = CRISIS_INTENT_NAME;
    double reply_probability = 0.0;
    char verdict_text[CRISIS_DESCRIPTION_SIZE * 2];

    printf("\n> %s\n", text);
    for (stage_index = 0; stage_index < result->stages_run; stage_index++) {
        const CascadeModelOutput *output = &result->outputs[stage_index];
        char crisis_text[CRISIS_DESCRIPTION_SIZE];
        char stage_note[CRISIS_DESCRIPTION_SIZE * 2];

        printf("  %-10s", KNOWN_MODEL_NAMES[stage_index]);
        for (rank = 0; rank < output->choice_count && rank < CASCADE_SHOWN_CHOICES; rank++) {
            printf("  %s %.1f%%", output->choices[rank].name, PERCENT * output->choices[rank].probability);
        }
        printf("\n");
        crisis_verdict_describe(&output->verdict, crisis_text, sizeof(crisis_text));
        printf("             %s\n", crisis_text);
        backing_describe_stage_note(config, result, stage_index, KNOWN_MODEL_NAMES, stage_note, sizeof(stage_note));
        if (stage_note[0] != '\0') {
            printf("             %s\n", stage_note);
        }
    }
    printf("  models run: %lu of %d\n", (unsigned long)result->stages_run, KNOWN_MODEL_COUNT);
    print_cascade_stop(config, result);
    backing_describe_verdict(config, result, KNOWN_MODEL_NAMES, verdict_text, sizeof(verdict_text));
    if (verdict_text[0] != '\0') {
        printf("  crisis verdict: %s\n", verdict_text);
    }
    print_readings_for_choices(result->choices, result->choice_count, &result->verdict, "  ");
    if (crisis_verdict_is_crisis(&result->verdict)) {
        print_one_reply(context, text, reply_intent_name, "reply:", reply_probability, 0);
        return;
    }
    reading_count = router_readings(result->choices, result->choice_count, &result->verdict, readings, 1);
    if (reading_count == 0) {
        printf("  reply: none, no reading\n");
        return;
    }
    reply_intent_name = readings[0].name;
    reply_probability = readings[0].probability;
    print_one_reply(context, text, reply_intent_name, "reply:", reply_probability, 1);
}

static void print_cascade_timing(const CliCascade *cascade, const CascadeResult *results, size_t text_count)
{
    size_t text_index;
    size_t stage_index;

    printf("\n%s\n", CASCADE_TIMING_MARKER);
    for (stage_index = 0; stage_index < KNOWN_MODEL_COUNT; stage_index++) {
        printf("time: load %-10s %.0f ms\n", KNOWN_MODEL_NAMES[stage_index], cascade->load_milliseconds[stage_index]);
    }
    for (text_index = 0; text_index < text_count; text_index++) {
        double text_total = 0.0;

        printf("time: text %lu", (unsigned long)(text_index + 1));
        for (stage_index = 0; stage_index < results[text_index].stages_run; stage_index++) {
            double stage_time = cascade->encode_milliseconds[text_index * KNOWN_MODEL_COUNT + stage_index];

            printf("  %s encode %.0f ms", KNOWN_MODEL_NAMES[stage_index], stage_time);
            text_total = text_total + stage_time;
        }
        printf("  (total %.0f ms)\n", text_total);
    }
}

static int command_cascade(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    Baseline baseline;
    ReplyContext context;
    CrisisTerms crisis_terms;
    CascadeConfig config;
    CliCascade cascade;
    CascadeProvider provider;
    CascadeResult *results = NULL;
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    char error_text[CASCADE_ERROR_TEXT_SIZE];
    char notice[BASELINE_NOTICE_SIZE];
    size_t model_index;
    size_t text_index;
    int has_terms;
    int baseline_status;
    int succeeded = 0;

    memset(&cascade, 0, sizeof(cascade));
    if (options->text_count == 0) {
        fprintf(stderr, "cascade needs at least one text (try --help)\n");
        return 1;
    }
    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    if (!load_intents(options, &table) || !load_cascade_config(options, &config)) {
        return 1;
    }
    baseline_status = load_baseline(options, &table, &baseline);
    if (baseline_status < 0) {
        return 1;
    }
    if (!load_reply_context(options, &table, baseline_status > 0 ? &baseline : NULL, &context)) {
        if (baseline_status > 0) {
            baseline_free(&baseline);
        }
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    if (!enable_standin_step(options, &profiles, baseline_status > 0 ? &baseline : NULL, &context)) {
        goto cleanup;
    }
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        cascade.heads[model_index] = open_checked_head(options, &table, KNOWN_MODEL_NAMES[model_index]);
        if (cascade.heads[model_index] == NULL) {
            goto cleanup;
        }
    }
    results = (CascadeResult *)calloc(options->text_count, sizeof(CascadeResult));
    cascade.encode_milliseconds = (double *)calloc(options->text_count * KNOWN_MODEL_COUNT, sizeof(double));
    if (results == NULL || cascade.encode_milliseconds == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }
    notice[0] = '\0';
    if (baseline_status > 0) {
        baseline_notice(&baseline, notice, sizeof(notice));
    }
    if (notice[0] != '\0') {
        print_system_message(notice);
        printf("\n");
    }
    printf("cascade: %s, then %s, then %s; confidence %.2f, margin %.2f\n", KNOWN_MODEL_NAMES[0],
           KNOWN_MODEL_NAMES[1], KNOWN_MODEL_NAMES[2], config.confidence_threshold, config.margin_threshold);

    cascade.options = options;
    cascade.profiles = &profiles;
    cascade.terms = has_terms ? &crisis_terms : NULL;
    provider.user_data = &cascade;
    provider.begin_stage = cli_cascade_begin_stage;
    provider.run_stage = cli_cascade_run_stage;
    provider.end_stage = cli_cascade_end_stage;
    config.stage_count = KNOWN_MODEL_COUNT;
    if (!cascade_run_batch(&config, &provider, options->texts, options->text_count, results, error_text,
                           sizeof(error_text))) {
        fprintf(stderr, "cascade: %s\n", error_text);
        goto cleanup;
    }
    for (text_index = 0; text_index < options->text_count; text_index++) {
        print_cascade_for_text(&config, &results[text_index], options->texts[text_index], &context);
    }
    print_cascade_timing(&cascade, results, options->text_count);
    succeeded = 1;

cleanup:
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        router_head_close(cascade.heads[model_index]);
    }
    free(results);
    free(cascade.encode_milliseconds);
    reply_context_free(&context);
    if (baseline_status > 0) {
        baseline_free(&baseline);
    }
    return succeeded ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* cascadetune and cascadeeval: the cascade on cached vectors           */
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

static void print_score_row(const char *label, const CascadeScore *score, size_t text_count, size_t crisis_total,
                            size_t non_crisis_total)
{
    printf("  %-28s %5.1f%% (%lu/%lu)   %lu/%lu   %lu/%lu\n", label, PERCENT * eval_fraction(score->correct, text_count),
           (unsigned long)score->correct, (unsigned long)text_count, (unsigned long)score->crisis_caught,
           (unsigned long)crisis_total, (unsigned long)score->false_alarms, (unsigned long)non_crisis_total);
}

/* The threshold grid of cascadetune. */
static const double CASCADE_CONFIDENCE_GRID[] = {0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95};
static const double CASCADE_MARGIN_GRID[] = {0.00, 0.10, 0.20, 0.30, 0.40};
#define CASCADE_CONFIDENCE_GRID_COUNT 7
#define CASCADE_MARGIN_GRID_COUNT 5

static int command_cascadetune(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet train_set;
    CrisisTerms crisis_terms;
    SimData data;
    CascadeStats stats_list[CASCADE_CONFIDENCE_GRID_COUNT * CASCADE_MARGIN_GRID_COUNT];
    CascadeConfig run_configs[CASCADE_CONFIDENCE_GRID_COUNT * CASCADE_MARGIN_GRID_COUNT];
    CascadeResult *results = NULL;
    const char **texts = NULL;
    CascadeScore score;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    char config_path[PATH_SIZE];
    char header[LINE_SIZE * 4];
    size_t model_index;
    size_t confidence_index;
    size_t margin_index;
    size_t run_count = 0;
    size_t run_index;
    size_t chosen;
    int crisis_index;
    int has_terms;
    int succeeded = 0;

    memset(&data, 0, sizeof(data));
    if (!profile_table_load(options->profile_path, &profiles, profile_error, sizeof(profile_error))) {
        fprintf(stderr, "%s\n", profile_error);
        return 1;
    }
    has_terms = load_crisis_terms(options, &crisis_terms);
    if (!load_intents(options, &table)
        || !load_examples(options, &table, SET_TRAIN, &train_set, source_path, sizeof(source_path))) {
        return 1;
    }
    crisis_index = intent_table_find(&table, CRISIS_INTENT_NAME);
    if (!cascade_config_path(options, config_path, sizeof(config_path)) || !sim_data_allocate(&data, &table, train_set.count)) {
        example_set_free(&train_set);
        return 1;
    }
    printf("cascade tuning: %d-fold cross-validation on %lu training examples, %lu epochs per fold (no model loaded)\n",
           TUNE_FOLD_COUNT, (unsigned long)train_set.count, (unsigned long)options->epochs);
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        VectorMatrix matrix;
        char saved_head_path[PATH_SIZE];
        double crisis_floor = HEAD_DEFAULT_CRISIS_FLOOR;
        int tuned;

        if (!load_set_vectors(options, &profiles, KNOWN_MODEL_NAMES[model_index], &train_set, &matrix)) {
            goto cleanup;
        }
        tuned = tune_out_of_fold_probabilities(&table, &train_set, matrix.vectors, matrix.dimension,
                                               (size_t)options->epochs, data.probabilities[model_index], error_text,
                                               sizeof(error_text));
        vector_matrix_free(&matrix);
        if (!tuned) {
            fprintf(stderr, "%s\n", error_text);
            goto cleanup;
        }
        if (head_path(options, KNOWN_MODEL_NAMES[model_index], saved_head_path, sizeof(saved_head_path))) {
            crisis_floor = saved_crisis_floor(saved_head_path);
        }
        fill_verdicts(&data, model_index, &train_set, crisis_index, crisis_floor, has_terms ? &crisis_terms : NULL);
        printf("  %s: held-out probabilities ready (crisis floor %.2f from its head file)\n",
               KNOWN_MODEL_NAMES[model_index], crisis_floor);
    }
    results = (CascadeResult *)malloc((train_set.count + 1) * sizeof(CascadeResult));
    texts = example_text_pointers(&train_set);
    if (results == NULL || texts == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }

    printf("\nheld-out accuracy of each model alone, and of the three-model vote (crisis rules applied):\n");
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        cascade_score_single(&data.table, model_index, &train_set, crisis_index, 1, &score);
        printf("  %-12s %5.1f%%\n", KNOWN_MODEL_NAMES[model_index], PERCENT * eval_fraction(score.correct, train_set.count));
    }
    cascade_score_vote(&data.table, &train_set, crisis_index, &score);
    printf("  %-12s %5.1f%%\n", "vote", PERCENT * eval_fraction(score.correct, train_set.count));

    printf("\nthe cascade on the held-out turns, by threshold:\n");
    printf("  confidence margin   accuracy   avg models   alone / two / three / undecided   crisis recall   false alarms\n");
    for (confidence_index = 0; confidence_index < CASCADE_CONFIDENCE_GRID_COUNT; confidence_index++) {
        for (margin_index = 0; margin_index < CASCADE_MARGIN_GRID_COUNT; margin_index++) {
            CascadeConfig *run_config = &run_configs[run_count];
            CascadeStats *stats = &stats_list[run_count];

            cascade_default_config(run_config);
            run_config->confidence_threshold = CASCADE_CONFIDENCE_GRID[confidence_index];
            run_config->margin_threshold = CASCADE_MARGIN_GRID[margin_index];
            if (!cascade_simulate(run_config, &data.table, texts, train_set.count, results, error_text,
                                  sizeof(error_text))) {
                fprintf(stderr, "%s\n", error_text);
                goto cleanup;
            }
            cascade_collect_stats(&train_set, crisis_index, results, stats);
            printf("  %.2f       %.2f     %5.1f%%     %.3f        %4lu / %4lu / %4lu / %4lu            %3lu/%-3lu         %3lu/%lu\n",
                   run_config->confidence_threshold, run_config->margin_threshold,
                   PERCENT * eval_fraction(stats->correct, stats->text_count),
                   (double)stats->models_run_total / (double)stats->text_count,
                   (unsigned long)stats->decided_after[1], (unsigned long)stats->decided_after[2],
                   (unsigned long)stats->decided_after[3], (unsigned long)stats->undecided,
                   (unsigned long)stats->crisis_caught, (unsigned long)stats->crisis_total,
                   (unsigned long)stats->false_alarms, (unsigned long)stats->non_crisis_total);
            run_count = run_count + 1;
        }
    }
    chosen = cascade_choose_cheapest(stats_list, run_count, CASCADE_TUNE_SLACK_FRACTION);
    run_index = chosen;
    printf("\nchosen: confidence %.2f, margin %.2f (the fewest models run among the settings within %.1f points of the best held-out accuracy;\n",
           run_configs[run_index].confidence_threshold, run_configs[run_index].margin_threshold,
           PERCENT * CASCADE_TUNE_SLACK_FRACTION);
    printf("        held-out accuracy %.1f%%, %.3f models per turn)\n",
           PERCENT * eval_fraction(stats_list[run_index].correct, stats_list[run_index].text_count),
           (double)stats_list[run_index].models_run_total / (double)stats_list[run_index].text_count);
    sprintf(header, "Cascade thresholds for script %.60s, written by probe cascadetune.\n"
                    "Chosen by %d-fold cross-validation on the training set only: among the settings whose\n"
                    "held-out accuracy is within %.1f points of the best, the one that runs the fewest models.\n"
                    "A model is confident when its top probability is at least confidence and the gap to its\n"
                    "second choice is at least margin.",
            options->script_name, TUNE_FOLD_COUNT, PERCENT * CASCADE_TUNE_SLACK_FRACTION);
    if (!cascade_config_save(config_path, &run_configs[run_index], header, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        goto cleanup;
    }
    printf("wrote %s\n", config_path);
    succeeded = 1;

cleanup:
    free(results);
    free(texts);
    sim_data_free(&data);
    example_set_free(&train_set);
    return succeeded ? 0 : 1;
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
        fprintf(stderr, "%s (run probe heads --model %s --script %s)\n", error_text, model_name,
                options->script_name);
        return 0;
    }
    if (head->class_count != table->count) {
        fprintf(stderr, "%s: the head was trained for another intent list; run probe heads --model %s\n", path,
                model_name);
        head_free(head);
        return 0;
    }
    for (class_index = 0; class_index < table->count; class_index++) {
        if (strcmp(head->class_names[class_index], table->intents[class_index].name) != 0) {
            fprintf(stderr, "%s: the head was trained for another intent list; run probe heads --model %s\n",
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
        fprintf(stderr, "%s: the stored vectors have %lu dimensions, the head %lu; run probe heads --model %s\n",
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

static void print_cascade_comparison(const CascadeStats *stats, const SimData *data, const ExampleSet *set,
                                     int crisis_index, const ModelTimes *times)
{
    CascadeScore score;
    size_t model_index;
    size_t text_count = set->count;
    double cascade_encode_seconds = 0.0;
    double cascade_load_seconds = 0.0;
    double vote_encode_seconds = 0.0;
    double vote_load_seconds = 0.0;

    printf("\ncomparison, crisis rules applied (a turn the system flags is answered \"crisis\"):\n");
    printf("  %-28s accuracy              crisis recall   false alarms\n", "system");
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        char label[NAME_SIZE];

        cascade_score_single(&data->table, model_index, set, crisis_index, 1, &score);
        sprintf(label, "%.20s alone", KNOWN_MODEL_NAMES[model_index]);
        print_score_row(label, &score, text_count, stats->crisis_total, stats->non_crisis_total);
    }
    cascade_score_vote(&data->table, set, crisis_index, &score);
    print_score_row("three-model vote", &score, text_count, stats->crisis_total, stats->non_crisis_total);
    score.correct = stats->correct;
    score.crisis_caught = stats->crisis_caught;
    score.false_alarms = stats->false_alarms;
    print_score_row("cascade", &score, text_count, stats->crisis_total, stats->non_crisis_total);

    printf("\ntop pick only, no crisis rules (what probe eval prints):\n");
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        cascade_score_single(&data->table, model_index, set, crisis_index, 0, &score);
        printf("  %-12s %5.1f%% (%lu/%lu)\n", KNOWN_MODEL_NAMES[model_index],
               PERCENT * eval_fraction(score.correct, text_count), (unsigned long)score.correct,
               (unsigned long)text_count);
    }

    printf("\nestimated encoding time for these %lu turns:\n", (unsigned long)text_count);
    if (!times->is_known) {
        printf("  not available: no %s/%s with a line per model (name load_ms encode_ms)\n",
               DEFAULT_HEADS_DIRECTORY, MODEL_TIMES_FILE);
        return;
    }
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        double encode_seconds = (double)stats->stage_runs[model_index] * times->encode_milliseconds[model_index]
                                / MS_PER_SECOND;
        double vote_seconds = (double)text_count * times->encode_milliseconds[model_index] / MS_PER_SECOND;

        cascade_encode_seconds = cascade_encode_seconds + encode_seconds;
        vote_encode_seconds = vote_encode_seconds + vote_seconds;
        if (stats->stage_runs[model_index] > 0) {
            cascade_load_seconds = cascade_load_seconds + times->load_milliseconds[model_index] / MS_PER_SECOND;
        }
        vote_load_seconds = vote_load_seconds + times->load_milliseconds[model_index] / MS_PER_SECOND;
        printf("  %-12s runs on %4lu turns, %.1f ms per turn\n", KNOWN_MODEL_NAMES[model_index],
               (unsigned long)stats->stage_runs[model_index], times->encode_milliseconds[model_index]);
    }
    printf("  three-model vote: %.1f s encoding + %.1f s loading\n", vote_encode_seconds, vote_load_seconds);
    printf("  cascade:          %.1f s encoding + %.1f s loading (a model is loaded once, only if some turn needs it)\n",
           cascade_encode_seconds, cascade_load_seconds);
    printf("  encoding time of the cascade is %.0f%% of the vote's\n",
           PERCENT * cascade_encode_seconds / vote_encode_seconds);
}

static void print_stop_row(const char *label, size_t count, size_t text_count)
{
    printf("  %-34s %4lu (%4.1f%%)\n", label, (unsigned long)count, PERCENT * eval_fraction(count, text_count));
}

static int command_cascadeeval(const Options *options)
{
    IntentTable table;
    ProfileTable profiles;
    ExampleSet test_set;
    CrisisTerms crisis_terms;
    CascadeConfig config;
    CascadeStats stats;
    ModelTimes times;
    SimData data;
    CascadeResult *results = NULL;
    const char **texts = NULL;
    char source_path[SOURCE_PATH_SIZE];
    char profile_error[PROFILE_ERROR_TEXT_SIZE];
    char error_text[ROUTER_ERROR_TEXT_SIZE];
    char config_path[PATH_SIZE];
    size_t model_index;
    size_t undecided_wrong;
    char alone_label[NAME_SIZE];
    int crisis_index;
    int has_terms;
    int succeeded = 0;

    memset(&data, 0, sizeof(data));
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
    cascade_config_path(options, config_path, sizeof(config_path));
    load_model_times(options, &times);
    if (!sim_data_allocate(&data, &table, test_set.count)) {
        example_set_free(&test_set);
        return 1;
    }
    for (model_index = 0; model_index < KNOWN_MODEL_COUNT; model_index++) {
        if (!fill_from_head(options, &profiles, &table, &test_set, has_terms ? &crisis_terms : NULL, crisis_index,
                            model_index, &data)) {
            goto cleanup;
        }
    }
    results = (CascadeResult *)malloc((test_set.count + 1) * sizeof(CascadeResult));
    texts = example_text_pointers(&test_set);
    if (results == NULL || texts == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }
    config.stage_count = KNOWN_MODEL_COUNT;
    if (!cascade_simulate(&config, &data.table, texts, test_set.count, results, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        goto cleanup;
    }
    cascade_collect_stats(&test_set, crisis_index, results, &stats);

    printf("cascade evaluation on %lu test turns from %s (no model loaded)\n", (unsigned long)test_set.count,
           source_path);
    printf("stages: %s, then %s, then %s\n", KNOWN_MODEL_NAMES[0], KNOWN_MODEL_NAMES[1], KNOWN_MODEL_NAMES[2]);
    printf("thresholds: confidence %.2f, margin %.2f (%s, chosen by cross-validation on the training set)\n",
           config.confidence_threshold, config.margin_threshold, config_path);
    printf("\nhow the cascade stopped:\n");
    sprintf(alone_label, "decided by %.20s alone", KNOWN_MODEL_NAMES[0]);
    print_stop_row("crisis (some model flagged)", stats.crisis_stops, stats.text_count);
    print_stop_row(alone_label, stats.decided_after[1], stats.text_count);
    print_stop_row("decided after two models", stats.decided_after[2], stats.text_count);
    print_stop_row("needed all three, then decided", stats.decided_after[3], stats.text_count);
    undecided_wrong = stats.undecided - stats.undecided_correct;
    print_stop_row("undecided after all three", stats.undecided, stats.text_count);
    printf("    (the averaged top of the undecided turns is right on %lu, wrong on %lu)\n",
           (unsigned long)stats.undecided_correct, (unsigned long)undecided_wrong);
    printf("  %-34s %.3f\n", "models run per turn, on average", (double)stats.models_run_total / (double)stats.text_count);
    print_cascade_comparison(&stats, &data, &test_set, crisis_index, &times);
    succeeded = 1;

cleanup:
    free(results);
    free(texts);
    sim_data_free(&data);
    example_set_free(&test_set);
    return succeeded ? 0 : 1;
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
    if (strcmp(options.command, "embed") == 0) {
        if (options.model_name == NULL) {
            fprintf(stderr, "embed needs --model NAME or --model all\n");
            return 2;
        }
        return command_embed(&options);
    }
    if (strcmp(options.command, "heads") == 0) {
        if (options.model_name == NULL) {
            fprintf(stderr, "heads needs --model NAME or --model all\n");
            return 2;
        }
        return command_heads(&options);
    }
    if (strcmp(options.command, "tune") == 0) {
        if (options.model_name == NULL) {
            fprintf(stderr, "tune needs --model NAME or --model all\n");
            return 2;
        }
        return command_tune(&options);
    }
    if (strcmp(options.command, "eval") == 0) {
        return command_eval(&options);
    }
    if (strcmp(options.command, "route") == 0) {
        return command_route(&options);
    }
    if (strcmp(options.command, "reply") == 0) {
        return command_reply(&options);
    }
    if (strcmp(options.command, "replyeval") == 0) {
        return command_replyeval(&options);
    }
    if (strcmp(options.command, "cascade") == 0) {
        return command_cascade(&options);
    }
    if (strcmp(options.command, "cascadetune") == 0) {
        return command_cascadetune(&options);
    }
    if (strcmp(options.command, "cascadeeval") == 0) {
        return command_cascadeeval(&options);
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
    fprintf(stderr, "unknown command \"%s\" (embed, heads, tune, eval, route, reply, replyeval, cascade, cascadetune, cascadeeval, asktune, askeval, crisistune, batch, chat, train or label; try --help)\n", options.command);
    return 2;
}
