/* Command line for GATE. See README.md.
 *
 *   gate heads      trains the three heads from the cached vectors (no model loaded)
 *   gate headroom   how much a perfect model choice could gain over the cascade
 *
 * Options (all optional): --data DIR, --cache DIR, --heads DIR, --results DIR,
 * --profile FILE, --cascade FILE, --epochs N. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gate_run.h"

#define MAX_EPOCHS_LIMIT 100000UL

static void print_usage(const char *program_name)
{
    printf("usage: %s heads | headroom  [options]\n", program_name);
    printf("  heads      train the three heads on the cached vectors (no model loaded)\n");
    printf("  headroom   test set and 5-fold out-of-fold report; writes results/*.txt\n");
    printf("options: --data DIR  --cache DIR  --heads DIR  --results DIR\n");
    printf("         --profile FILE  --cascade FILE  --epochs N\n");
}

static int parse_epochs(const char *value, unsigned long *epochs)
{
    char *end_of_number = NULL;
    unsigned long parsed = strtoul(value, &end_of_number, 10);

    if (*value == '\0' || *end_of_number != '\0' || parsed == 0 || parsed > MAX_EPOCHS_LIMIT) {
        return 0;
    }
    *epochs = parsed;
    return 1;
}

/* Reads the options after the command. Returns 0 (with a message) on a bad one. */
static int parse_options(int argc, char **argv, GateOptions *options)
{
    int argument_index;

    for (argument_index = 2; argument_index < argc; argument_index++) {
        const char *name = argv[argument_index];
        const char *value;

        if (argument_index + 1 >= argc) {
            fprintf(stderr, "%s needs a value\n", name);
            return 0;
        }
        value = argv[argument_index + 1];
        argument_index++;
        if (strcmp(name, "--data") == 0) {
            options->data_directory = value;
        } else if (strcmp(name, "--cache") == 0) {
            options->cache_directory = value;
        } else if (strcmp(name, "--heads") == 0) {
            options->heads_directory = value;
        } else if (strcmp(name, "--results") == 0) {
            options->results_directory = value;
        } else if (strcmp(name, "--profile") == 0) {
            options->profile_path = value;
        } else if (strcmp(name, "--cascade") == 0) {
            options->cascade_path = value;
        } else if (strcmp(name, "--epochs") == 0) {
            if (!parse_epochs(value, &options->epochs)) {
                fprintf(stderr, "--epochs expects a whole number from 1 to %lu\n", MAX_EPOCHS_LIMIT);
                return 0;
            }
        } else {
            fprintf(stderr, "unknown option %s\n", name);
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    GateOptions options;

    gate_default_options(&options);
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    if (!parse_options(argc, argv, &options)) {
        return 1;
    }
    if (strcmp(argv[1], "heads") == 0) {
        return gate_command_heads(&options);
    }
    if (strcmp(argv[1], "headroom") == 0) {
        return gate_command_headroom(&options);
    }
    print_usage(argv[0]);
    return 1;
}
