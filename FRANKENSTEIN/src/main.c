/* Command line for FRANKENSTEIN, the chat. See README.md.
 *
 *   frankenstein         the chat (the same as `frankenstein chat`); --test saves the turns
 *   frankenstein train   the DOCTOR training mode: the chat, saving every turn with a label (:wrong fixes the last one)
 *   frankenstein label   gives labels to the unlabeled turns of a saved file
 *
 * Each model is freed before the next one is loaded, and the memory gate
 * checks free RAM before every load. */

#include <stdio.h>
#include <string.h>

#include "frank_chat.h"
#include "frank_clarify.h"
#include "frank_label.h"
#include "option_values.h"
#include "turn_engine.h"

#define MAX_MIN_FREE_MB 100000UL

typedef struct {
    const char *command;      /* NULL: chat */
    const char *file_name;    /* label: the file */
    ProbeConfig config;
    int no_standin;           /* step 3 (the stand-in tag) off */
    int test_capture;         /* chat: save the typed turns as held-out test turns */
    int scratch;              /* save under logs/scratch/ (a throwaway session) */
    int quiet;                /* only the notice, ELIZA lines, questions and a trace line */
} Options;

static void print_usage(const char *program_name)
{
    ProbeConfig defaults;

    probe_config_defaults(&defaults);
    printf("Usage: %s [chat] [--script NAME] [--no-standin] [--test] [--scratch] [--quiet] [--cascade-only]\n", program_name);
    printf("       %s train [--script NAME] [--no-standin] [--scratch] [--quiet] [--cascade-only]\n", program_name);
    printf("       %s label FILE [--script NAME]\n", program_name);
    printf("\n");
    printf("One conversation with ELIZA, matched by meaning. Run it, like every program that may load a\n");
    printf("model, as: flock ../.model.lock %s\n", program_name);
    printf("\n");
    printf("Commands:\n");
    printf("  chat    type turns, see how ELIZA 1966, minilm, e5, distilbert and the cascade read each one;\n");
    printf("          the cascade's reply ends each block as \"ELIZA: ...\". When the top reading is under\n");
    printf("          %.1f times the second it asks \"DO YOU MEAN X, OR Y?\" (answer 1 or 2); :quit, :reset, :help\n",
           CLARIFY_RATIO_THRESHOLD);
    printf("          (with --test or in train also :next, :prev, :wrong, :other)\n");
    printf("  train   the DOCTOR training mode: the chat, saving every turn with a label, the cascade's intent, unless\n"
           "          you type :wrong after it and pick the reading you meant (0: unknown); :other is the same with the\n"
           "          intent names. %d%% of the turns, by a fixed hash of the text, are held out to\n"
           "          logs/SCRIPT/user_test.txt; the rest go to logs/SCRIPT/user_train.txt; crisis-flagged turns go to\n"
           "          crisis_flags.txt. The last turn is saved when the next is typed or on :quit\n",
           CHAT_TRAIN_HELD_OUT_PERCENT);
    printf("  label   for each line \"-<TAB>tag<TAB>text\" of FILE, show the readings of the three models and ask for the\n"
           "          label (numbers such as 2 1, 0 and an intent name, or Enter to skip); the file is rewritten safely\n");
    printf("\n");
    printf("Options:\n");
    printf("  --test             chat: save each typed turn (never a crisis turn) to logs/SCRIPT/user_test.txt, held out; the\n"
           "                     whole session is also saved to logs/SCRIPT/session_DATE_TIME.txt\n");
    printf("  --scratch          chat --test, train: a throwaway session (a demo, a checklist run): everything is saved under\n"
           "                     logs/scratch/SCRIPT/ instead of the real logs, and nothing reads it\n");
    printf("  --quiet            show only the notice, the \"ELIZA:\" lines, the questions and a one-line trace\n");
    printf("  --cascade-only     run only the models the cascade asks (MiniLM first, e5 and DistilBERT only when it goes on);\n"
           "                     --test then logs crisis only from the models that ran\n");
    printf("  --no-standin       skip step 3 (the stand-in tag); DistilBERT is then not loaded for it\n");
    printf("  --script NAME      the script to talk to (default %s)\n", defaults.script_name);
    printf("  --data DIR         folder holding guard/ and one folder per script (default %s)\n", defaults.data_directory);
    printf("  --cache DIR        folder for the embedding stores (default %s)\n", defaults.cache_directory);
    printf("  --heads DIR        folder for the trained heads (default %s)\n", defaults.heads_directory);
    printf("  --models PATH      model profile file (default %s)\n", defaults.profile_path);
    printf("  --min-free-mb N    refuse to load a model below N MB of free memory (default: file size + 200)\n");
    printf("  --help             show this text\n");
}

/* Returns 1 when argument is an option that takes a value (set from value), 0
 * when it is not, -1 (with a message) when the value is missing or bad. */
static int apply_value_option(Options *options, const char *argument, const char *value)
{
    const char **target = NULL;

    if (strcmp(argument, "--script") == 0) {
        target = &options->config.script_name;
    } else if (strcmp(argument, "--data") == 0) {
        target = &options->config.data_directory;
    } else if (strcmp(argument, "--cache") == 0) {
        target = &options->config.cache_directory;
    } else if (strcmp(argument, "--heads") == 0) {
        target = &options->config.heads_directory;
    } else if (strcmp(argument, "--models") == 0) {
        target = &options->config.profile_path;
    } else if (strcmp(argument, "--min-free-mb") != 0) {
        return 0;
    }
    if (value == NULL) {
        fprintf(stderr, "%s expects a value\n", argument);
        return -1;
    }
    if (target != NULL) {
        *target = value;
        return 1;
    }
    if (!parse_whole_number(value, MAX_MIN_FREE_MB, &options->config.min_free_mb)) {
        fprintf(stderr, "--min-free-mb expects a whole number from 0 to %lu, found \"%s\"\n", MAX_MIN_FREE_MB, value);
        return -1;
    }
    return 1;
}

/* Returns 1 to go on, 0 to stop with status 0 (--help), -1 on a bad argument. */
static int parse_arguments(int argc, char **argv, Options *options)
{
    int index;

    memset(options, 0, sizeof(*options));
    probe_config_defaults(&options->config);
    for (index = 1; index < argc; index++) {
        const char *argument = argv[index];
        int value_status = apply_value_option(options, argument, index + 1 < argc ? argv[index + 1] : NULL);

        if (value_status < 0) {
            return -1;
        }
        if (value_status > 0) {
            index++;
        } else if (strcmp(argument, "--help") == 0 || strcmp(argument, "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argument, "--no-standin") == 0) {
            options->no_standin = 1;
        } else if (strcmp(argument, "--test") == 0) {
            options->test_capture = 1;
        } else if (strcmp(argument, "--scratch") == 0) {
            options->scratch = 1;
        } else if (strcmp(argument, "--quiet") == 0) {
            options->quiet = 1;
        } else if (strcmp(argument, "--cascade-only") == 0) {
            options->config.cascade_only = 1;
        } else if (argument[0] == '-' && argument[1] == '-') {
            fprintf(stderr, "unknown option %s (try --help)\n", argument);
            return -1;
        } else if (options->command == NULL) {
            options->command = argument;
        } else if (options->file_name == NULL) {
            options->file_name = argument;
        } else {
            fprintf(stderr, "unexpected argument \"%s\" (try --help)\n", argument);
            return -1;
        }
    }
    if (!script_name_is_valid(options->config.script_name)) {
        fprintf(stderr, "--script expects a folder name (letters, digits, _ and -, at most %d characters), found \"%s\"\n",
                SCRIPT_NAME_MAX_LENGTH, options->config.script_name);
        return -1;
    }
    return 1;
}

static int run_chat(const Options *options, int train_mode)
{
    ProbeConfig config = options->config;
    ProbeChatOptions chat_options;
    Probe probe;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    int succeeded;

    if (train_mode && options->test_capture) {
        fprintf(stderr, "train does not take --test: it already saves every turn (held-out turns to user_test.txt)\n");
        return 2;
    }
    if (options->file_name != NULL) {
        fprintf(stderr, "chat reads its turns from the keyboard or a pipe, not from the command line (try --help)\n");
        return 2;
    }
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

static int run_label(const Options *options)
{
    ProbeConfig config = options->config;
    Probe probe;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    int succeeded;

    if (options->file_name == NULL) {
        fprintf(stderr, "label needs exactly one FILE (try --help)\n");
        return 2;
    }
    config.progress = stderr;
    if (!probe_open(&probe, &config, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    succeeded = probe_label_run(&probe, options->file_name, stdin, stdout, probe_chat_stdin_is_terminal(), error_text,
                                sizeof(error_text));
    if (!succeeded) {
        fprintf(stderr, "label: %s\n", error_text);
    }
    probe_close(&probe);
    return succeeded ? 0 : 1;
}

int main(int argc, char **argv)
{
    Options options;
    int parse_status = parse_arguments(argc, argv, &options);

    if (parse_status <= 0) {
        return parse_status == 0 ? 0 : 2;
    }
    if (options.command == NULL || strcmp(options.command, "chat") == 0) {
        return run_chat(&options, 0);
    }
    if (strcmp(options.command, "train") == 0) {
        return run_chat(&options, 1);
    }
    if (strcmp(options.command, "label") == 0) {
        return run_label(&options);
    }
    fprintf(stderr, "unknown command \"%s\" (chat, train or label; try --help)\n", options.command);
    return 2;
}
