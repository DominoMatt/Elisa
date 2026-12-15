/* Command line for the WordPiece tokenizer. See README.md. */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wordpiece.h"

#define DEFAULT_VOCAB_PATH "../models/minilm-l6-v2/vocab.txt"
#define MAX_LENGTH_LIMIT 1000000UL
#define INITIAL_LINE_CAPACITY 256
#define COMPARE_WORD_SEPARATOR " | "

typedef struct {
    const char *vocab_path;
    const char *prefix;
    const char *text;           /* NULL: read lines from stdin */
    size_t max_length;          /* 0: no limit */
    int ids_only;
    int compare;
} Options;

static void print_usage(const char *program_name)
{
    printf("Usage: %s [options] [\"some text\"]\n", program_name);
    printf("Splits text into BERT WordPiece tokens. With no text, reads lines from stdin.\n");
    printf("\n");
    printf("Options:\n");
    printf("  --vocab PATH       vocabulary file (default %s)\n", DEFAULT_VOCAB_PATH);
    printf("  --max-length N     keep at most N ids, [CLS] and [SEP] included (default: no limit)\n");
    printf("  --prefix TEXT      put TEXT in front of the input, e.g. \"query: \" for e5\n");
    printf("  --ids-only         print only the ids, one line per input\n");
    printf("  --compare          show ELIZA's whole-word split next to the WordPiece pieces\n");
    printf("  --help             show this text\n");
}

/* ------------------------------------------------------------------ */
/* Arguments                                                            */
/* ------------------------------------------------------------------ */

static int parse_max_length(const char *value, size_t *max_length)
{
    char *end = NULL;
    unsigned long number;

    if (value[0] < '0' || value[0] > '9') {
        return 0;
    }
    number = strtoul(value, &end, 10);
    if (*end != '\0' || number > MAX_LENGTH_LIMIT) {
        return 0;
    }
    *max_length = (size_t)number;
    return 1;
}

/* Returns 1 to go on, 0 to stop with exit status 0 (--help), -1 on a bad argument. */
static int parse_arguments(int argument_count, char **arguments, Options *options)
{
    int index;

    options->vocab_path = DEFAULT_VOCAB_PATH;
    options->prefix = "";
    options->text = NULL;
    options->max_length = 0;
    options->ids_only = 0;
    options->compare = 0;

    for (index = 1; index < argument_count; index++) {
        const char *argument = arguments[index];
        int needs_value = strcmp(argument, "--vocab") == 0
                          || strcmp(argument, "--max-length") == 0
                          || strcmp(argument, "--prefix") == 0;

        if (strcmp(argument, "--help") == 0) {
            print_usage(arguments[0]);
            return 0;
        }
        if (strcmp(argument, "--ids-only") == 0) {
            options->ids_only = 1;
        } else if (strcmp(argument, "--compare") == 0) {
            options->compare = 1;
        } else if (needs_value) {
            const char *value;

            if (index + 1 >= argument_count) {
                fprintf(stderr, "%s needs a value\n", argument);
                return -1;
            }
            index = index + 1;
            value = arguments[index];
            if (strcmp(argument, "--vocab") == 0) {
                options->vocab_path = value;
            } else if (strcmp(argument, "--prefix") == 0) {
                options->prefix = value;
            } else if (!parse_max_length(value, &options->max_length)) {
                fprintf(stderr, "--max-length expects a whole number from 0 to %lu, found \"%s\"\n",
                        MAX_LENGTH_LIMIT, value);
                return -1;
            }
        } else if (strncmp(argument, "--", 2) == 0) {
            fprintf(stderr, "unknown option: %s\n", argument);
            return -1;
        } else if (options->text != NULL) {
            fprintf(stderr, "expected one text argument (put it in quotes), found a second: %s\n", argument);
            return -1;
        } else {
            options->text = argument;
        }
    }
    if (options->compare && options->ids_only) {
        fprintf(stderr, "--compare and --ids-only cannot be used together\n");
        return -1;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Printing                                                             */
/* ------------------------------------------------------------------ */

static void print_ids(const WordPieceEncoding *encoding)
{
    size_t index;

    for (index = 0; index < encoding->count; index++) {
        if (index > 0) {
            printf(" ");
        }
        printf("%lu", encoding->ids[index]);
    }
}

static void print_pieces(const WordPiece *tokenizer, const WordPieceEncoding *encoding)
{
    size_t index;

    for (index = 0; index < encoding->count; index++) {
        if (index > 0) {
            printf(" ");
        }
        printf("%s", wordpiece_token_text(tokenizer, encoding->ids[index]));
    }
}

static void print_count(const WordPieceEncoding *encoding)
{
    printf("Count:   %lu", (unsigned long)encoding->count);
    if (encoding->untruncated_count != encoding->count) {
        printf(" (cut from %lu)", (unsigned long)encoding->untruncated_count);
    }
    printf("\n");
}

/* ELIZA's idea of a token: an upper-cased whole word, cut on spaces. */
static size_t print_eliza_split(const char *text)
{
    size_t word_count = 0;
    size_t index = 0;

    printf("  ");
    while (text[index] != '\0') {
        size_t word_start;
        size_t word_end;
        size_t position;

        while (text[index] == ' ' || text[index] == '\t') {
            index = index + 1;
        }
        word_start = index;
        while (text[index] != '\0' && text[index] != ' ' && text[index] != '\t') {
            index = index + 1;
        }
        word_end = index;
        if (word_end == word_start) {
            continue;
        }
        if (word_count > 0) {
            printf(COMPARE_WORD_SEPARATOR);
        }
        for (position = word_start; position < word_end; position++) {
            putchar(toupper((unsigned char)text[position]));
        }
        word_count = word_count + 1;
    }
    printf("\n");
    return word_count;
}

static void print_comparison(const WordPiece *tokenizer, const char *text, const WordPieceEncoding *encoding)
{
    printf("Text:       %s\n\n", text);
    printf("ELIZA turn-izes (whole upper-case words, cut on spaces):\n");
    print_eliza_split(text);
    printf("\n");
    printf("WordPiece tokenizes (%lu pieces; ## continues the piece before it):\n",
           (unsigned long)encoding->count);
    printf("  ");
    print_pieces(tokenizer, encoding);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* Running                                                              */
/* ------------------------------------------------------------------ */

/* Returns 1 on success, 0 when memory runs out. */
static int process_text(const WordPiece *tokenizer, const Options *options, const char *text)
{
    size_t prefix_length = strlen(options->prefix);
    size_t text_length = strlen(text);
    char *full_text = (char *)malloc(prefix_length + text_length + 1);
    WordPieceEncoding encoding;
    int encoded;

    if (full_text == NULL) {
        return 0;
    }
    memcpy(full_text, options->prefix, prefix_length);
    memcpy(full_text + prefix_length, text, text_length + 1);
    encoded = wordpiece_encode(tokenizer, full_text, prefix_length + text_length, options->max_length, &encoding);
    if (!encoded) {
        free(full_text);
        return 0;
    }

    if (options->ids_only) {
        print_ids(&encoding);
        printf("\n");
    } else if (options->compare) {
        print_comparison(tokenizer, full_text, &encoding);
    } else {
        printf("Text:    %s\n", full_text);
        printf("Pieces:  ");
        print_pieces(tokenizer, &encoding);
        printf("\nIDs:     ");
        print_ids(&encoding);
        printf("\n");
        print_count(&encoding);
    }
    wordpiece_encoding_free(&encoding);
    free(full_text);
    return 1;
}

/* Reads one line of any length, without the newline. Returns NULL at the
 * end of the input. */
static char *read_line(FILE *input)
{
    size_t capacity = INITIAL_LINE_CAPACITY;
    size_t length = 0;
    char *line = (char *)malloc(capacity);
    int character = fgetc(input);

    if (line == NULL || character == EOF) {
        free(line);
        return NULL;
    }
    while (character != EOF && character != '\n') {
        if (length + 1 >= capacity) {
            char *bigger;

            capacity = capacity * 2;
            bigger = (char *)realloc(line, capacity);
            if (bigger == NULL) {
                free(line);
                return NULL;
            }
            line = bigger;
        }
        line[length] = (char)character;
        length = length + 1;
        character = fgetc(input);
    }
    if (length > 0 && line[length - 1] == '\r') {
        length = length - 1;
    }
    line[length] = '\0';
    return line;
}

static int process_stdin(const WordPiece *tokenizer, const Options *options)
{
    char *line = read_line(stdin);

    while (line != NULL) {
        int processed = process_text(tokenizer, options, line);

        free(line);
        if (!processed) {
            return 0;
        }
        if (options->compare) {
            printf("\n");
        }
        line = read_line(stdin);
    }
    return 1;
}

int main(int argument_count, char **arguments)
{
    Options options;
    char error_text[WORDPIECE_ERROR_TEXT_SIZE];
    WordPiece *tokenizer;
    int parse_result = parse_arguments(argument_count, arguments, &options);
    int succeeded;

    if (parse_result == 0) {
        return 0;
    }
    if (parse_result < 0) {
        return 2;
    }
    tokenizer = wordpiece_load(options.vocab_path, error_text, sizeof(error_text));
    if (tokenizer == NULL) {
        fprintf(stderr, "%s\n", error_text);
        fprintf(stderr, "(the models are fetched with: sh ../models/fetch_models.sh)\n");
        return 1;
    }

    if (options.text != NULL) {
        succeeded = process_text(tokenizer, &options, options.text);
    } else {
        succeeded = process_stdin(tokenizer, &options);
    }
    wordpiece_free(tokenizer);
    if (!succeeded) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    return 0;
}
