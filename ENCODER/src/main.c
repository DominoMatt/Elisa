/* Command line for the transformer encoder. See README.md.
 *
 * Every command loads models one at a time and frees each one before the
 * next is loaded (the memory gate refuses a load when too little RAM is free). */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "memory_gate.h"
#include "model_session.h"
#include "sensebench.h"
#include "standincal.h"
#include "tensor_ops.h"

#define DEFAULT_PROFILE_PATH "models.txt"
#define DEFAULT_MODEL_NAME "minilm"
#define DEFAULT_SHOWN_DIMENSIONS 8
#define MAX_MIN_FREE_MB 100000UL
#define DEFAULT_SENSES_PATH "data/senses.txt"
#define DEFAULT_STANDINS_PATH "data/standins.txt"
#define DEFAULT_TEMPLATES_PATH "data/templates.txt"
#define DEFAULT_TEMPLATES_EXTRA_PATH "data/templates_extra.txt"
#define DEFAULT_TRAIN_PATH "data/standins_train.txt"
#define DEFAULT_RESULTS_DIR "results"
#define DEFAULT_CACHE_DIR "build"
#define ALL_MODELS_NAME "all"
#define MS_PER_SECOND 1000.0

#define SENSE_DISTILBERT_NAME "distilbert"
#define SENSE_STATIC_MODEL_NAME "minilm"
#define SENSE_MAX_EXAMPLES 16
#define SENSE_MAX_DIMENSIONS 1024

#define BENCH_CHILD_FLAG "--bench-child"
#define BENCH_RUNS 3
#define BENCH_COMMAND_SIZE 1024
#define BENCH_SHORT_TEXT "A small cat sat on the warm mat near the door."
#define BENCH_MEDIUM_TEXT \
    "Machine learning is a branch of artificial intelligence in which computers learn patterns " \
    "from large amounts of example data instead of following hand written rules, and the " \
    "learned patterns are then used to make predictions about new data."

typedef struct {
    const char *profile_path;
    const char *model_name;
    const char *prefix_override;      /* NULL: use the profile's prefix */
    int model_given;                  /* 1 when --model was on the command line */
    const char *senses_path;
    const char *standins_path;
    const char *templates_path;
    const char *templates_extra_path;
    const char *train_path;
    const char *results_dir;
    int refresh_cache;
    unsigned long min_free_mb;        /* 0: default threshold */
    int similar_mode;
    const char *command;              /* NULL, "sense", "sensebench", "standincal" or "bench" */
    const char *bench_child_name;     /* hidden flag, set by bench */
    const char **texts;
    size_t text_count;
    const char *program_name;
} Options;

static void print_usage(const char *program_name)
{
    printf("Usage: %s --model NAME \"text\"\n", program_name);
    printf("       %s --model NAME --similar \"text A\" \"text B\" ...\n", program_name);
    printf("       %s sense\n", program_name);
    printf("       %s sensebench [--model NAME|all] [--senses PATH] [--standins PATH] [--templates PATH]\n", program_name);
    printf("       %s standincal [--model NAME|all] [--train PATH] [--standins PATH] [--templates PATH]\n", program_name);
    printf("                    [--templates-extra PATH] [--results DIR] [--refresh]\n");
    printf("       %s bench\n", program_name);
    printf("\n");
    printf("A transformer encoder run straight from safetensors files.\n");
    printf("Models are loaded one at a time; each is freed before the next.\n");
    printf("\n");
    printf("Options:\n");
    printf("  --model NAME       a profile from the profile file: minilm, e5 or distilbert (default %s)\n",
           DEFAULT_MODEL_NAME);
    printf("  --similar          cosine similarity of the first text to each of the others\n");
    printf("  --prefix TEXT      replace the profile's input prefix (e5: \"passage: \" for documents)\n");
    printf("  --models PATH      profile file (default %s)\n", DEFAULT_PROFILE_PATH);
    printf("  --min-free-mb N    refuse to load below N MB of free memory (default: file size + 200)\n");
    printf("  --help             show this text\n");
    printf("\n");
    printf("Commands:\n");
    printf("  sense              Firth's \"company it keeps\": contextual vs static vectors for \"bank\" and \"bat\"\n");
    printf("  standincal         calibrate stand-in thresholds and a small head on data/standins_train.txt, report on data/standins.txt\n");
    printf("  sensebench         word-sense and stand-in benchmark (data/senses.txt, data/standins.txt), all models or one\n");
    printf("  bench              load time, encode time and peak memory of each model\n");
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

static int option_needs_value(const char *argument)
{
    return strcmp(argument, "--model") == 0
           || strcmp(argument, "--models") == 0
           || strcmp(argument, "--prefix") == 0
           || strcmp(argument, "--senses") == 0
           || strcmp(argument, "--standins") == 0
           || strcmp(argument, "--templates") == 0
           || strcmp(argument, "--templates-extra") == 0
           || strcmp(argument, "--train") == 0
           || strcmp(argument, "--results") == 0
           || strcmp(argument, "--min-free-mb") == 0
           || strcmp(argument, BENCH_CHILD_FLAG) == 0;
}

static int apply_option_value(Options *options, const char *argument, const char *value)
{
    if (strcmp(argument, "--model") == 0) {
        options->model_name = value;
        options->model_given = 1;
    } else if (strcmp(argument, "--models") == 0) {
        options->profile_path = value;
    } else if (strcmp(argument, "--prefix") == 0) {
        options->prefix_override = value;
    } else if (strcmp(argument, "--senses") == 0) {
        options->senses_path = value;
    } else if (strcmp(argument, "--standins") == 0) {
        options->standins_path = value;
    } else if (strcmp(argument, "--templates") == 0) {
        options->templates_path = value;
    } else if (strcmp(argument, "--templates-extra") == 0) {
        options->templates_extra_path = value;
    } else if (strcmp(argument, "--train") == 0) {
        options->train_path = value;
    } else if (strcmp(argument, "--results") == 0) {
        options->results_dir = value;
    } else if (strcmp(argument, BENCH_CHILD_FLAG) == 0) {
        options->bench_child_name = value;
    } else if (!parse_whole_number(value, MAX_MIN_FREE_MB, &options->min_free_mb)) {
        fprintf(stderr, "--min-free-mb expects a whole number from 0 to %lu, found \"%s\"\n",
                MAX_MIN_FREE_MB, value);
        return 0;
    }
    return 1;
}

/* Returns 1 to go on, 0 to stop with status 0 (--help), -1 on a bad argument. */
static int parse_arguments(int argument_count, char **arguments, Options *options)
{
    int index;

    memset(options, 0, sizeof(*options));
    options->profile_path = DEFAULT_PROFILE_PATH;
    options->model_name = DEFAULT_MODEL_NAME;
    options->senses_path = DEFAULT_SENSES_PATH;
    options->standins_path = DEFAULT_STANDINS_PATH;
    options->templates_path = DEFAULT_TEMPLATES_PATH;
    options->templates_extra_path = DEFAULT_TEMPLATES_EXTRA_PATH;
    options->train_path = DEFAULT_TRAIN_PATH;
    options->results_dir = DEFAULT_RESULTS_DIR;
    options->program_name = arguments[0];
    options->texts = (const char **)calloc((size_t)argument_count + 1, sizeof(const char *));
    if (options->texts == NULL) {
        fprintf(stderr, "not enough memory\n");
        return -1;
    }

    for (index = 1; index < argument_count; index++) {
        const char *argument = arguments[index];

        if (strcmp(argument, "--help") == 0) {
            print_usage(arguments[0]);
            return 0;
        }
        if (strcmp(argument, "--similar") == 0) {
            options->similar_mode = 1;
        } else if (strcmp(argument, "--refresh") == 0) {
            options->refresh_cache = 1;
        } else if (option_needs_value(argument)) {
            if (index + 1 >= argument_count) {
                fprintf(stderr, "%s needs a value\n", argument);
                return -1;
            }
            index = index + 1;
            if (!apply_option_value(options, argument, arguments[index])) {
                return -1;
            }
        } else if (strncmp(argument, "--", 2) == 0) {
            fprintf(stderr, "unknown option: %s\n", argument);
            return -1;
        } else if (options->command == NULL && options->text_count == 0
                   && (strcmp(argument, "sense") == 0 || strcmp(argument, "sensebench") == 0 || strcmp(argument, "standincal") == 0
                       || strcmp(argument, "bench") == 0)) {
            options->command = argument;
        } else {
            options->texts[options->text_count] = argument;
            options->text_count = options->text_count + 1;
        }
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

static int load_profiles(const Options *options, ProfileTable *table)
{
    char error_text[PROFILE_ERROR_TEXT_SIZE];

    if (!profile_table_load(options->profile_path, table, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 0;
    }
    return 1;
}

static const ModelProfile *find_profile(const ProfileTable *table, const char *name)
{
    const ModelProfile *profile = profile_table_find(table, name);

    if (profile == NULL) {
        fprintf(stderr, "unknown model \"%s\"; profiles in the file:", name);
        {
            size_t index;

            for (index = 0; index < table->count; index++) {
                fprintf(stderr, " %s", table->profiles[index].name);
            }
        }
        fprintf(stderr, "\n");
    }
    return profile;
}

static ModelSession *open_session(const ModelProfile *profile, unsigned long min_free_mb)
{
    char error_text[SESSION_ERROR_TEXT_SIZE];
    ModelSession *session = session_open(profile, min_free_mb, error_text, sizeof(error_text));

    if (session == NULL) {
        fprintf(stderr, "%s: %s\n", profile->name, error_text);
    }
    return session;
}

static int encode_text(const ModelSession *session,
                       const char *prefix,
                       const char *text,
                       SentenceResult *result)
{
    char error_text[SESSION_ERROR_TEXT_SIZE];

    if (!session_encode(session, prefix, text, NULL, NULL, result, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s: %s\n", session->profile.name, error_text);
        return 0;
    }
    return 1;
}

static void print_token_pieces(const ModelSession *session, const SentenceResult *result)
{
    size_t index;

    for (index = 0; index < result->token_count; index++) {
        const char *piece = wordpiece_token_text(session->tokenizer, result->token_ids[index]);

        if (index > 0) {
            printf(" ");
        }
        printf("%s", piece);
    }
}

static double vector_length(const float *vector, size_t count)
{
    double squared_length = dot_product(vector, vector, count);

    return sqrt(squared_length);
}

/* The vector to show: the sentence vector, or the first token's vector for pooling "none". */
static const float *vector_to_show(const SentenceResult *result)
{
    if (result->sentence_vector != NULL) {
        return result->sentence_vector;
    }
    return result->hidden_states;
}

/* ------------------------------------------------------------------ */
/* Command: encode one text                                             */
/* ------------------------------------------------------------------ */

static int run_encode(const Options *options, const ModelProfile *profile)
{
    ModelSession *session;
    SentenceResult result;
    size_t hidden_size;
    const float *vector;
    size_t shown;
    size_t index;
    clock_t start;
    clock_t end;
    int encoded;

    session = open_session(profile, options->min_free_mb);
    if (session == NULL) {
        return 1;
    }
    hidden_size = encoder_config(session->encoder)->hidden_size;

    start = clock();
    encoded = encode_text(session, options->prefix_override, options->texts[0], &result);
    end = clock();
    if (!encoded) {
        session_close(session);
        return 1;
    }

    vector = vector_to_show(&result);
    shown = hidden_size < DEFAULT_SHOWN_DIMENSIONS ? hidden_size : DEFAULT_SHOWN_DIMENSIONS;
    printf("Model:    %s (%s pooling)\n", profile->name, pooling_name(profile->pooling));
    printf("Tokens:   %lu: ", (unsigned long)result.token_count);
    print_token_pieces(session, &result);
    printf("\n");
    printf("Vector:   %lu dimensions%s, first %lu:", (unsigned long)hidden_size,
           result.sentence_vector == NULL ? " (first token only, pooling none)" : "", (unsigned long)shown);
    for (index = 0; index < shown; index++) {
        printf(" %.5f", vector[index]);
    }
    printf("\n");
    printf("Norm:     %.5f\n", vector_length(vector, hidden_size));
    printf("Time:     %.1f ms (encode only, CPU time)\n", elapsed_milliseconds(start, end));

    sentence_result_free(&result);
    session_close(session);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Command: --similar                                                   */
/* ------------------------------------------------------------------ */

static int run_similar(const Options *options, const ModelProfile *profile)
{
    ModelSession *session;
    SentenceResult first;
    size_t hidden_size;
    size_t text_index;

    if (options->text_count < 2) {
        fprintf(stderr, "--similar needs at least two texts\n");
        return 1;
    }
    if (profile->pooling == POOLING_NONE) {
        fprintf(stderr, "%s has pooling none, so it has no sentence vector to compare\n", profile->name);
        return 1;
    }
    session = open_session(profile, options->min_free_mb);
    if (session == NULL) {
        return 1;
    }
    hidden_size = encoder_config(session->encoder)->hidden_size;
    if (!encode_text(session, options->prefix_override, options->texts[0], &first)) {
        session_close(session);
        return 1;
    }

    printf("Model: %s. Cosine similarity to: \"%s\"\n", profile->name, options->texts[0]);
    for (text_index = 1; text_index < options->text_count; text_index++) {
        SentenceResult other;
        double similarity;

        if (!encode_text(session, options->prefix_override, options->texts[text_index], &other)) {
            sentence_result_free(&first);
            session_close(session);
            return 1;
        }
        similarity = cosine_similarity(first.sentence_vector, other.sentence_vector, hidden_size);
        printf("  %7.4f  \"%s\"\n", similarity, options->texts[text_index]);
        sentence_result_free(&other);
    }
    sentence_result_free(&first);
    session_close(session);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Command: sense                                                       */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *word;
    const char *sense;
    const char *text;
} SenseExample;

static const SenseExample SENSE_EXAMPLES[] = {
    {"bank", "river", "I sat on the river bank."},
    {"bank", "river", "The fisherman stood on the muddy bank of the stream."},
    {"bank", "river", "Wild flowers grew along the steep bank of the river."},
    {"bank", "money", "I need a loan from the bank."},
    {"bank", "money", "She deposited her salary at the bank on Monday."},
    {"bank", "money", "The bank raised its interest rate on mortgages."},
    {"bat", "animal", "The bat flew out of the cave at dusk."},
    {"bat", "animal", "A bat hung upside down in the dark barn."},
    {"bat", "sport", "He swung the bat and hit the ball."},
    {"bat", "sport", "The batter gripped the wooden bat tightly."}
};

#define SENSE_EXAMPLE_COUNT (sizeof(SENSE_EXAMPLES) / sizeof(SENSE_EXAMPLES[0]))

typedef struct {
    float vectors[SENSE_MAX_EXAMPLES][SENSE_MAX_DIMENSIONS];
    size_t dimension;
    int found[SENSE_MAX_EXAMPLES];
} SenseVectors;

/* Position of the first token with this id, or -1. */
static long find_token_position(const SentenceResult *result, unsigned long token_id)
{
    size_t index;

    for (index = 0; index < result->token_count; index++) {
        if (result->token_ids[index] == token_id) {
            return (long)index;
        }
    }
    return -1;
}

/* DistilBERT: the vector of the word in its sentence, from the last layer. */
static int collect_contextual_vectors(const Options *options, const ModelProfile *profile, SenseVectors *vectors)
{
    ModelSession *session = open_session(profile, options->min_free_mb);
    size_t example_index;

    if (session == NULL) {
        return 0;
    }
    vectors->dimension = encoder_config(session->encoder)->hidden_size;
    if (vectors->dimension > SENSE_MAX_DIMENSIONS) {
        fprintf(stderr, "expected a hidden size of at most %d\n", SENSE_MAX_DIMENSIONS);
        session_close(session);
        return 0;
    }
    for (example_index = 0; example_index < SENSE_EXAMPLE_COUNT; example_index++) {
        const SenseExample *example = &SENSE_EXAMPLES[example_index];
        unsigned long word_id = wordpiece_token_id(session->tokenizer, example->word);
        SentenceResult result;
        long position;

        if (!encode_text(session, NULL, example->text, &result)) {
            session_close(session);
            return 0;
        }
        position = find_token_position(&result, word_id);
        if (position < 0) {
            fprintf(stderr, "the word \"%s\" is not a single token in: %s\n", example->word, example->text);
            sentence_result_free(&result);
            session_close(session);
            return 0;
        }
        memcpy(vectors->vectors[example_index], result.hidden_states + (size_t)position * vectors->dimension,
               vectors->dimension * sizeof(float));
        vectors->found[example_index] = 1;
        sentence_result_free(&result);
    }
    session_close(session);
    return 1;
}

/* MiniLM: the static input embedding of the word (a row of the embedding table). */
static int collect_static_vectors(const Options *options, const ModelProfile *profile, SenseVectors *vectors)
{
    ModelSession *session = open_session(profile, options->min_free_mb);
    size_t example_index;

    if (session == NULL) {
        return 0;
    }
    vectors->dimension = encoder_config(session->encoder)->hidden_size;
    if (vectors->dimension > SENSE_MAX_DIMENSIONS) {
        fprintf(stderr, "expected a hidden size of at most %d\n", SENSE_MAX_DIMENSIONS);
        session_close(session);
        return 0;
    }
    for (example_index = 0; example_index < SENSE_EXAMPLE_COUNT; example_index++) {
        const SenseExample *example = &SENSE_EXAMPLES[example_index];
        unsigned long word_id = wordpiece_token_id(session->tokenizer, example->word);
        const float *row = encoder_word_embedding(session->encoder, word_id);

        if (row == NULL) {
            fprintf(stderr, "the word \"%s\" is not in the vocabulary\n", example->word);
            session_close(session);
            return 0;
        }
        memcpy(vectors->vectors[example_index], row, vectors->dimension * sizeof(float));
        vectors->found[example_index] = 1;
    }
    session_close(session);
    return 1;
}

static void print_sense_table(const char *word, const SenseVectors *vectors)
{
    size_t row;
    size_t column;

    printf("      ");
    for (column = 0; column < SENSE_EXAMPLE_COUNT; column++) {
        if (strcmp(SENSE_EXAMPLES[column].word, word) == 0) {
            printf(" %5lu", (unsigned long)column + 1);
        }
    }
    printf("\n");
    for (row = 0; row < SENSE_EXAMPLE_COUNT; row++) {
        if (strcmp(SENSE_EXAMPLES[row].word, word) != 0) {
            continue;
        }
        printf("  %2lu %-6s", (unsigned long)row + 1, SENSE_EXAMPLES[row].sense);
        for (column = 0; column < SENSE_EXAMPLE_COUNT; column++) {
            double similarity;

            if (strcmp(SENSE_EXAMPLES[column].word, word) != 0) {
                continue;
            }
            similarity = cosine_similarity(vectors->vectors[row], vectors->vectors[column], vectors->dimension);
            printf(" %5.2f", similarity);
        }
        printf("\n");
    }
}

/* Average cosine over pairs of examples of one word, same sense or different sense. */
static double average_similarity(const char *word, const SenseVectors *vectors, int same_sense)
{
    double total = 0.0;
    size_t pair_count = 0;
    size_t first;
    size_t second;

    for (first = 0; first < SENSE_EXAMPLE_COUNT; first++) {
        for (second = first + 1; second < SENSE_EXAMPLE_COUNT; second++) {
            int both_match_word = strcmp(SENSE_EXAMPLES[first].word, word) == 0
                                  && strcmp(SENSE_EXAMPLES[second].word, word) == 0;
            int senses_equal = strcmp(SENSE_EXAMPLES[first].sense, SENSE_EXAMPLES[second].sense) == 0;

            if (!both_match_word || senses_equal != same_sense) {
                continue;
            }
            total = total + cosine_similarity(vectors->vectors[first], vectors->vectors[second],
                                              vectors->dimension);
            pair_count = pair_count + 1;
        }
    }
    if (pair_count == 0) {
        return 0.0;
    }
    return total / (double)pair_count;
}

static void print_sense_sentences(void)
{
    size_t index;

    for (index = 0; index < SENSE_EXAMPLE_COUNT; index++) {
        printf("  %2lu %-6s %s\n", (unsigned long)index + 1, SENSE_EXAMPLES[index].sense, SENSE_EXAMPLES[index].text);
    }
}

static void print_sense_report(const char *word, const SenseVectors *contextual, const SenseVectors *static_vectors)
{
    printf("\nThe word \"%s\" -- contextual vectors (DistilBERT, last layer), cosine similarity:\n", word);
    print_sense_table(word, contextual);
    printf("  same sense, average:      %.3f\n", average_similarity(word, contextual, 1));
    printf("  different sense, average: %.3f\n", average_similarity(word, contextual, 0));
    printf("Static input embedding of \"%s\" (MiniLM), the same table:\n", word);
    print_sense_table(word, static_vectors);
}

static int run_sense(const Options *options, const ProfileTable *table)
{
    const ModelProfile *contextual_profile = find_profile(table, SENSE_DISTILBERT_NAME);
    const ModelProfile *static_profile = find_profile(table, SENSE_STATIC_MODEL_NAME);
    SenseVectors *contextual;
    SenseVectors *static_vectors;
    int status = 1;

    if (contextual_profile == NULL || static_profile == NULL) {
        return 1;
    }
    contextual = (SenseVectors *)calloc(1, sizeof(SenseVectors));
    static_vectors = (SenseVectors *)calloc(1, sizeof(SenseVectors));
    if (contextual == NULL || static_vectors == NULL) {
        fprintf(stderr, "not enough memory\n");
        free(contextual);
        free(static_vectors);
        return 1;
    }

    printf("\"You shall know a word by the company it keeps.\" (J. R. Firth, 1957)\n\n");
    printf("Sentences:\n");
    print_sense_sentences();

    /* One model at a time: DistilBERT is freed before MiniLM is loaded. */
    if (collect_contextual_vectors(options, contextual_profile, contextual)
        && collect_static_vectors(options, static_profile, static_vectors)) {
        print_sense_report("bank", contextual, static_vectors);
        print_sense_report("bat", contextual, static_vectors);
        printf("\nThe contextual vectors cluster by sense: the river banks resemble each other\n");
        printf("and the money banks resemble each other. The static embedding is one fixed\n");
        printf("vector per word, so every sentence gets exactly the same \"bank\".\n");
        status = 0;
    }
    free(contextual);
    free(static_vectors);
    return status;
}

/* ------------------------------------------------------------------ */
/* Command: bench                                                       */
/* ------------------------------------------------------------------ */

/* Time one text, averaged over BENCH_RUNS runs. Returns milliseconds, or -1 on failure. */
static double time_encode(const ModelSession *session, const char *text, size_t *token_count)
{
    double total_ms = 0.0;
    int run;

    for (run = 0; run < BENCH_RUNS; run++) {
        SentenceResult result;
        clock_t start = clock();
        int encoded = encode_text(session, NULL, text, &result);
        clock_t end = clock();

        if (!encoded) {
            return -1.0;
        }
        *token_count = result.token_count;
        sentence_result_free(&result);
        total_ms = total_ms + elapsed_milliseconds(start, end);
    }
    return total_ms / (double)BENCH_RUNS;
}

/* The hidden child process: measures one model and prints one table row. */
static int run_bench_child(const Options *options, const ProfileTable *table)
{
    const ModelProfile *profile = find_profile(table, options->bench_child_name);
    ModelSession *session;
    clock_t load_start;
    clock_t load_end;
    double short_ms;
    double medium_ms;
    size_t short_tokens = 0;
    size_t medium_tokens = 0;

    if (profile == NULL) {
        return 1;
    }
    load_start = clock();
    session = open_session(profile, options->min_free_mb);
    load_end = clock();
    if (session == NULL) {
        return 1;
    }
    short_ms = time_encode(session, BENCH_SHORT_TEXT, &short_tokens);
    medium_ms = time_encode(session, BENCH_MEDIUM_TEXT, &medium_tokens);
    session_close(session);
    if (short_ms < 0.0 || medium_ms < 0.0) {
        return 1;
    }
    printf("%-11s %9.0f %9.1f %5lu %10.1f %5lu %9lu\n", profile->name, elapsed_milliseconds(load_start, load_end),
           short_ms, (unsigned long)short_tokens, medium_ms, (unsigned long)medium_tokens,
           memory_gate_peak_mb());
    fflush(stdout);
    return 0;
}

static int run_bench(const Options *options, const ProfileTable *table)
{
    size_t index;
    int status = 0;

    printf("Each model runs in its own process, one after the other. Times are CPU ms,\n");
    printf("encode times average %d runs. Peak memory is VmHWM of that process.\n\n", BENCH_RUNS);
    printf("%-11s %9s %9s %5s %10s %5s %9s\n", "model", "load ms", "short ms", "tok", "medium ms", "tok", "peak MB");
    fflush(stdout);
    for (index = 0; index < table->count; index++) {
        char command[BENCH_COMMAND_SIZE];
        int child_status;

        if (strlen(options->program_name) + strlen(options->profile_path) + strlen(table->profiles[index].name) + 128
            >= sizeof(command)) {
            fprintf(stderr, "expected shorter paths\n");
            return 1;
        }
        sprintf(command, "'%.300s' --models '%.300s' --min-free-mb %lu %s '%.31s'", options->program_name,
                options->profile_path, options->min_free_mb, BENCH_CHILD_FLAG, table->profiles[index].name);
        child_status = system(command);
        if (child_status != 0) {
            fprintf(stderr, "benchmark of %s failed\n", table->profiles[index].name);
            status = 1;
        }
    }
    return status;
}

/* ------------------------------------------------------------------ */
/* Main                                                                 */
/* ------------------------------------------------------------------ */

static int run_sensebench_command(const Options *options, const ProfileTable *table)
{
    SenseBenchConfig config;
    int all_models = !options->model_given || strcmp(options->model_name, ALL_MODELS_NAME) == 0;

    memset(&config, 0, sizeof(config));
    config.model_name = all_models ? NULL : options->model_name;
    config.senses_path = options->senses_path;
    config.standins_path = options->standins_path;
    config.templates_path = options->templates_path;
    config.min_free_mb = options->min_free_mb;
    return sensebench_run(&config, table);
}

static int run_standincal_command(const Options *options, const ProfileTable *table)
{
    StandinCalConfig config;
    int all_models = !options->model_given || strcmp(options->model_name, ALL_MODELS_NAME) == 0;

    memset(&config, 0, sizeof(config));
    config.model_name = all_models ? NULL : options->model_name;
    config.train_path = options->train_path;
    config.standins_path = options->standins_path;
    config.templates_path = options->templates_path;
    config.templates_extra_path = options->templates_extra_path;
    config.results_dir = options->results_dir;
    config.cache_dir = DEFAULT_CACHE_DIR;
    config.min_free_mb = options->min_free_mb;
    config.refresh_cache = options->refresh_cache;
    return standincal_run(&config, table);
}

static int run_with_options(const Options *options)
{
    ProfileTable table;
    const ModelProfile *profile;

    if (!load_profiles(options, &table)) {
        return 1;
    }
    if (options->bench_child_name != NULL) {
        return run_bench_child(options, &table);
    }
    if (options->command != NULL && strcmp(options->command, "sense") == 0) {
        return run_sense(options, &table);
    }
    if (options->command != NULL && strcmp(options->command, "sensebench") == 0) {
        return run_sensebench_command(options, &table);
    }
    if (options->command != NULL && strcmp(options->command, "standincal") == 0) {
        return run_standincal_command(options, &table);
    }
    if (options->command != NULL && strcmp(options->command, "bench") == 0) {
        return run_bench(options, &table);
    }
    if (options->text_count == 0) {
        print_usage(options->program_name);
        return 1;
    }
    profile = find_profile(&table, options->model_name);
    if (profile == NULL) {
        return 1;
    }
    if (options->similar_mode) {
        return run_similar(options, profile);
    }
    if (options->text_count != 1) {
        fprintf(stderr, "expected one text argument (put it in quotes), or use --similar\n");
        return 1;
    }
    return run_encode(options, profile);
}

int main(int argument_count, char **arguments)
{
    Options options;
    int parse_result = parse_arguments(argument_count, arguments, &options);
    int status;

    if (parse_result == 0) {
        free(options.texts);
        return 0;
    }
    if (parse_result < 0) {
        free(options.texts);
        return 2;
    }
    status = run_with_options(&options);
    free(options.texts);
    return status;
}
