/* The interactive probe. See probe_chat.h. */

#include "probe_chat.h"

#include <errno.h>
#include <string.h>

#include "probe_batch.h"
#include "probe_report.h"
#include "router_data.h"

#if defined(__unix__) || defined(__APPLE__)
#define PROBE_CHAT_HAS_POSIX 1
#include <sys/stat.h>
#include <unistd.h>
#define STDIN_DESCRIPTOR 0
#define NEW_DIRECTORY_MODE 0777
#else
#define PROBE_CHAT_HAS_POSIX 0
#endif



void probe_chat_defaults(ProbeChatOptions *options)
{
    memset(options, 0, sizeof(*options));
    options->use_standin = 1;
    options->logs_directory = CHAT_DEFAULT_LOGS_DIRECTORY;
}

int probe_chat_stdin_is_terminal(void)
{
#if PROBE_CHAT_HAS_POSIX
    return isatty(STDIN_DESCRIPTOR) != 0;
#else
    return 0;
#endif
}

void probe_chat_clean_line(char *line)
{
    size_t length;
    size_t start = 0;
    size_t index;

    for (index = 0; line[index] != '\0'; index++) {
        if (line[index] == '\t') {
            line[index] = ' ';
        }
    }
    length = strlen(line);
    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r' || line[length - 1] == ' ')) {
        length--;
    }
    line[length] = '\0';
    while (line[start] == ' ') {
        start++;
    }
    if (start > 0) {
        memmove(line, line + start, length - start + 1);
    }
}

int probe_chat_turn_flags_crisis(const ProbeTurnResult *result)
{
    size_t column_index;

    for (column_index = PROBE_COLUMN_FIRST_MODEL; column_index < PROBE_COLUMN_COUNT; column_index++) {
        if (result->columns[column_index].is_crisis) {
            return 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Test capture                                                         */
/* ------------------------------------------------------------------ */

int probe_chat_test_file_path(const ProbeChatOptions *options,
                              const char *script_name,
                              char *path,
                              size_t path_size)
{
    char folder[PROBE_PATH_SIZE];

    return router_join_path(folder, sizeof(folder), options->logs_directory, script_name)
           && router_join_path(path, path_size, folder, CHAT_TEST_FILE_NAME);
}

/* Makes the folder when it is not there yet (one level). */
static int make_folder(const char *folder, char *error_text, size_t error_text_size)
{
#if PROBE_CHAT_HAS_POSIX
    int made = mkdir(folder, NEW_DIRECTORY_MODE);

    if (made == 0 || errno == EEXIST) {
        return 1;
    }
    sprintf(error_text, "cannot make the folder %.300s", folder);
    (void)error_text_size;
    return 0;
#else
    (void)folder;
    (void)error_text;
    (void)error_text_size;
    return 1;
#endif
}

/* Makes every folder of path: "a/b/c.txt" makes a and a/b. */
static int make_folders_of(const char *path, char *error_text, size_t error_text_size)
{
    char partial[PROBE_PATH_SIZE];
    size_t index;

    if (strlen(path) >= sizeof(partial)) {
        sprintf(error_text, "the path is too long: %.200s", path);
        return 0;
    }
    strcpy(partial, path);
    for (index = 1; partial[index] != '\0'; index++) {
        if (partial[index] == '/') {
            partial[index] = '\0';
            if (!make_folder(partial, error_text, error_text_size)) {
                return 0;
            }
            partial[index] = '/';
        }
    }
    return 1;
}

int probe_chat_save_test_turn(const char *path,
                              const char *text,
                              char *error_text,
                              size_t error_text_size)
{
    FILE *file;
    int written;
    int closed;

    if (!make_folders_of(path, error_text, error_text_size)) {
        return 0;
    }
    file = fopen(path, "a");
    if (file == NULL) {
        sprintf(error_text, "cannot append to %.300s", path);
        return 0;
    }
    written = fprintf(file, "%s\t%s\t%s\n", CHAT_TEST_LABEL, CHAT_TEST_TAG, text) > 0;
    closed = fclose(file) == 0;
    if (!written || !closed) {
        sprintf(error_text, "cannot write to %.300s", path);
        return 0;
    }
    (void)error_text_size;
    return 1;
}

/* ------------------------------------------------------------------ */
/* The session                                                          */
/* ------------------------------------------------------------------ */

static int open_session_conversations(const Probe *probe,
                                      ProbeConversations *conversations,
                                      char *error_text,
                                      size_t error_text_size)
{
    if (!probe_conversations_open(probe, conversations, error_text, error_text_size)) {
        return 0;
    }
    if (!probe_conversations_enable_persistent_eliza(probe, conversations, error_text, error_text_size)) {
        probe_conversations_close(conversations);
        return 0;
    }
    return 1;
}

static void print_help(FILE *output)
{
    fprintf(output, "[system] Type a turn and press Enter. Each column keeps its own conversation.\n");
    fprintf(output, "         :reset  start fresh conversations     :help  this text     :quit  leave (or end of input)\n");
}

/* Saves the turn when capture is on and no column flagged a crisis. */
static void capture_turn(const ProbeChatOptions *options,
                         const char *test_file_path,
                         const char *text,
                         const ProbeTurnResult *result,
                         FILE *output)
{
    char error_text[PROBE_ERROR_TEXT_SIZE];

    if (!options->save_test_turns) {
        return;
    }
    if (probe_chat_turn_flags_crisis(result)) {
        report_print_system_message(output, "This turn was flagged as a crisis, so it was not saved.");
        fprintf(output, "\n");
        return;
    }
    if (text[0] == '#') {
        report_print_system_message(output, "A turn starting with # would read as a comment in the file, so it was not saved.");
        fprintf(output, "\n");
        return;
    }
    if (!probe_chat_save_test_turn(test_file_path, text, error_text, sizeof(error_text))) {
        report_print_system_message(output, error_text);
        fprintf(output, "\n");
    }
}

static void answer_turn(const Probe *probe,
                        const ProbeChatOptions *options,
                        ProbeConversations *conversations,
                        const char *test_file_path,
                        char *text,
                        size_t turn_number,
                        FILE *output)
{
    const char *texts[1];
    ProbeTurnResult result;
    ProbeStats stats;
    BatchTurn turn;
    char error_text[PROBE_ERROR_TEXT_SIZE];

    texts[0] = text;
    if (!probe_analyse_turns(probe, conversations, options->use_standin, texts, 1, &result, &stats, error_text,
                             sizeof(error_text))) {
        report_print_system_message(output, error_text);
        return;
    }
    memset(&turn, 0, sizeof(turn));
    turn.text = text;
    turn.tag[0] = '\0';
    report_print_turn(output, probe, &turn, &result, turn_number);
    report_print_turn_timing(output, &stats, options->use_standin);
    capture_turn(options, test_file_path, text, &result, output);
}

int probe_chat_run(const Probe *probe,
                   const ProbeChatOptions *options,
                   FILE *input,
                   FILE *output,
                   char *error_text,
                   size_t error_text_size)
{
    ProbeConversations conversations;
    char test_file_path[PROBE_PATH_SIZE];
    char line[CHAT_LINE_SIZE];
    char message[PROBE_PATH_SIZE + 160];
    size_t turn_number = 0;

    test_file_path[0] = '\0';
    if (!open_session_conversations(probe, &conversations, error_text, error_text_size)) {
        return 0;
    }
    if (options->save_test_turns
        && !probe_chat_test_file_path(options, probe->config.script_name, test_file_path, sizeof(test_file_path))) {
        probe_conversations_close(&conversations);
        sprintf(error_text, "the test file path is too long");
        return 0;
    }
    if (probe->notice[0] != '\0') {
        report_print_system_message(output, probe->notice);
        fprintf(output, "\n");
    }
    if (options->save_test_turns) {
        sprintf(message, "Test capture is on: the turns you type are saved to %.500s as your held-out test turns "
                         "(label unknown yet; run probe label on it). A turn flagged as a crisis is never saved.",
                test_file_path);
        report_print_system_message(output, message);
        fprintf(output, "\n");
    }
    if (options->show_prompt) {
        print_help(output);
    }
    for (;;) {
        size_t length;
        int line_was_cut = 0;

        if (options->show_prompt) {
            fputs(CHAT_PROMPT, output);
            fflush(output);
        }
        if (fgets(line, sizeof(line), input) == NULL) {
            break;
        }
        length = strlen(line);
        if (length > 0 && line[length - 1] != '\n' && !feof(input)) {
            int character;

            /* the line is longer than the buffer: drop the rest of it */
            line_was_cut = 1;
            do {
                character = fgetc(input);
            } while (character != '\n' && character != EOF);
        }
        probe_chat_clean_line(line);
        if (line[0] == '\0') {
            continue;
        }
        if (strcmp(line, CHAT_COMMAND_QUIT) == 0) {
            break;
        }
        if (strcmp(line, CHAT_COMMAND_HELP) == 0) {
            print_help(output);
            continue;
        }
        if (strcmp(line, CHAT_COMMAND_RESET) == 0) {
            probe_conversations_close(&conversations);
            if (!open_session_conversations(probe, &conversations, error_text, error_text_size)) {
                return 0;
            }
            turn_number = 0;
            report_print_system_message(output, "Fresh conversations: every column starts again.");
            continue;
        }
        if (line[0] == ':') {
            report_print_system_message(output, "Unknown command (try :help). Lines starting with : are never turns.");
            continue;
        }
        if (line_was_cut) {
            report_print_system_message(output, "That line was too long; it was cut.");
        }
        turn_number++;
        answer_turn(probe, options, &conversations, test_file_path, line, turn_number, output);
    }
    probe_conversations_close(&conversations);
    return 1;
}
