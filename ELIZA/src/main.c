/* Command line chat with ELIZA. See README.md. */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "eliza.h"

#define DEFAULT_SCRIPT_PATH "scripts/doctor.txt"
#define PROMPT_TEXT "> "
#define TRACE_PREFIX "  [trace] "
#define CLOSING_LINE "GOODBYE.  IT WAS NICE TALKING TO YOU."
#define NOTICE_PREFIX "[system] "
#define NOTICE_WRAP_WIDTH 72
#define INPUT_BUFFER_SIZE 1024
#define REPLY_BUFFER_SIZE 4096
#define QUIT_WORD_BUFFER_SIZE 16

static const char *const QUIT_WORDS[] = { "BYE", "GOODBYE", "QUIT" };
#define QUIT_WORD_COUNT 3

/* Prints the script's notice, if it has one, as a system message:
 * word-wrapped, case as written, continuation lines indented under the
 * text, then one blank line. */
static void print_notice(const char *notice_text)
{
    size_t prefix_width = strlen(NOTICE_PREFIX);
    size_t column = prefix_width;
    size_t word_start = 0;
    int line_has_word = 0;

    if (notice_text[0] == '\0') {
        return;
    }
    fputs(NOTICE_PREFIX, stdout);
    while (notice_text[word_start] != '\0') {
        size_t word_length = 0;

        while (notice_text[word_start] == ' ') {
            word_start = word_start + 1;
        }
        while (notice_text[word_start + word_length] != '\0'
               && notice_text[word_start + word_length] != ' ') {
            word_length = word_length + 1;
        }
        if (word_length == 0) {
            break;
        }
        if (line_has_word && column + 1 + word_length > NOTICE_WRAP_WIDTH) {
            size_t indent_index;

            putchar('\n');
            for (indent_index = 0; indent_index < prefix_width; indent_index++) {
                putchar(' ');
            }
            column = prefix_width;
            line_has_word = 0;
        }
        if (line_has_word) {
            putchar(' ');
            column = column + 1;
        }
        fwrite(notice_text + word_start, 1, word_length, stdout);
        column = column + word_length;
        line_has_word = 1;
        word_start = word_start + word_length;
    }
    fputs("\n\n", stdout);
}

static void print_uppercase(const char *text)
{
    size_t index;

    for (index = 0; text[index] != '\0'; index++) {
        unsigned char character = (unsigned char)text[index];
        putchar(toupper(character));
    }
}

static void print_trace_line(const char *trace_line, void *user_data)
{
    (void)user_data;
    fputs(TRACE_PREFIX, stdout);
    fputs(trace_line, stdout);
    fputc('\n', stdout);
}

static void print_usage(const char *program_name)
{
    printf("Usage: %s [-s PATH | --script PATH] [-t | --trace] [-h | --help]\n", program_name);
    printf("  -s, --script PATH  load this script (default %s)\n", DEFAULT_SCRIPT_PATH);
    printf("  -t, --trace        show how each reply was produced\n");
    printf("  -h, --help         show this text\n");
}

/* Reads one line. Returns 0 at end of file. A line longer than the
 * buffer is cut off and its remainder is thrown away. */
static int read_input_line(char *line, size_t line_size)
{
    size_t line_length;

    if (fgets(line, (int)line_size, stdin) == NULL) {
        return 0;
    }
    line_length = strlen(line);
    if (line_length > 0 && line[line_length - 1] == '\n') {
        line[line_length - 1] = '\0';
        return 1;
    }
    if (line_length + 1 == line_size) {
        int character = getc(stdin);

        while (character != '\n' && character != EOF) {
            character = getc(stdin);
        }
    }
    return 1;
}

/* True when the line holds exactly one word and it is a quit word.
 * Punctuation and case are ignored. */
static int line_is_quit_command(const char *line)
{
    char word[QUIT_WORD_BUFFER_SIZE];
    size_t word_length = 0;
    int word_count = 0;
    int word_is_too_long = 0;
    int quit_index;
    size_t index;

    for (index = 0; ; index++) {
        unsigned char character = (unsigned char)line[index];

        if (isalnum(character)) {
            if (word_length + 1 < QUIT_WORD_BUFFER_SIZE) {
                word[word_length] = (char)toupper(character);
                word_length = word_length + 1;
            } else {
                word_is_too_long = 1;
            }
            continue;
        }
        if (word_length > 0 || word_is_too_long) {
            word_count = word_count + 1;
            word[word_length] = '\0';
            word_length = 0;
        }
        if (character == '\0') {
            break;
        }
    }
    if (word_count != 1 || word_is_too_long) {
        return 0;
    }
    for (quit_index = 0; quit_index < QUIT_WORD_COUNT; quit_index++) {
        if (strcmp(word, QUIT_WORDS[quit_index]) == 0) {
            return 1;
        }
    }
    return 0;
}

static void run_conversation(ElizaEngine *engine)
{
    char input_line[INPUT_BUFFER_SIZE];
    char reply[REPLY_BUFFER_SIZE];

    print_notice(eliza_notice(engine));
    print_uppercase(eliza_opening_line(engine));
    putchar('\n');
    for (;;) {
        int got_line;

        fputs(PROMPT_TEXT, stdout);
        fflush(stdout);
        got_line = read_input_line(input_line, sizeof(input_line));
        if (!got_line) {
            putchar('\n');
            break;
        }
        if (line_is_quit_command(input_line)) {
            break;
        }
        eliza_respond(engine, input_line, reply, sizeof(reply));
        print_uppercase(reply);
        putchar('\n');
    }
    puts(CLOSING_LINE);
}

int main(int argument_count, char **arguments)
{
    const char *script_path = DEFAULT_SCRIPT_PATH;
    int trace_is_on = 0;
    int argument_index;
    char error_text[ELIZA_ERROR_TEXT_SIZE];
    ElizaEngine *engine;

    for (argument_index = 1; argument_index < argument_count; argument_index++) {
        const char *argument = arguments[argument_index];

        if (strcmp(argument, "-t") == 0 || strcmp(argument, "--trace") == 0) {
            trace_is_on = 1;
        } else if (strcmp(argument, "-h") == 0 || strcmp(argument, "--help") == 0) {
            print_usage(arguments[0]);
            return 0;
        } else if (strcmp(argument, "-s") == 0 || strcmp(argument, "--script") == 0) {
            if (argument_index + 1 >= argument_count) {
                fprintf(stderr, "%s needs a file name\n", argument);
                return 2;
            }
            argument_index = argument_index + 1;
            script_path = arguments[argument_index];
        } else {
            fprintf(stderr, "unknown option: %s\n", argument);
            print_usage(arguments[0]);
            return 2;
        }
    }

    engine = eliza_load_script(script_path, error_text, sizeof(error_text));
    if (engine == NULL) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (trace_is_on) {
        eliza_set_trace(engine, print_trace_line, NULL);
    }
    run_conversation(engine);
    eliza_free(engine);
    return 0;
}
