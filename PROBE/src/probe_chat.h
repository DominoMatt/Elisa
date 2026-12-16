/* The interactive probe: `probe chat`.
 *
 * Reads typed turns, one per line, from any FILE (a terminal or a pipe), and
 * for each prints the same five-column block as `probe batch` (ELIZA 1966,
 * MiniLM, e5, DistilBERT, cascade: intent, probability, step, reply), then one
 * line with the time of each model and whether it had to load.
 *
 * Each column is ONE conversation that lives as long as the session, the
 * ELIZA 1966 column too (unlike a batch), so reassembly cycling and MEMORY
 * behave as in a real chat. Per turn the models run strictly one after
 * another: MiniLM is loaded, used, freed; then e5; then DistilBERT. A model
 * loads only when the store lacks the turn's vector, and the new vector goes
 * into the store, so a repeated turn loads nothing.
 *
 * Commands at the prompt: :quit (also end of input), :reset (fresh
 * conversations), :help.
 *
 * Test capture (save_test_turns): each typed turn is appended to
 * LOGS/SCRIPT/user_test.txt as a batch line "-<TAB>user<TAB>text" (label
 * unknown yet; `probe label` fills it in). It is held-out data: heads, tune
 * and cascadetune read only the training files of data/, never this file.
 * A turn that ANY column flags as crisis is never written.
 *
 * The whole session runs under `flock ../.model.lock ./probe ...`. */
#ifndef PROBE_CHAT_H
#define PROBE_CHAT_H

#include <stddef.h>
#include <stdio.h>

#include "probe_core.h"

#define CHAT_LINE_SIZE 1024
#define CHAT_DEFAULT_LOGS_DIRECTORY "logs"
#define CHAT_TEST_FILE_NAME "user_test.txt"
#define CHAT_TEST_LABEL "-"
#define CHAT_TEST_TAG "user"
#define CHAT_PROMPT "> "
#define CHAT_COMMAND_QUIT ":quit"
#define CHAT_COMMAND_RESET ":reset"
#define CHAT_COMMAND_HELP ":help"

typedef struct {
    int use_standin;              /* step 3 (the stand-in tag) */
    int show_prompt;              /* print "> " before each read (a terminal) */
    int save_test_turns;          /* --test */
    const char *logs_directory;   /* the folder of logs/SCRIPT/, default "logs" */
} ProbeChatOptions;

void probe_chat_defaults(ProbeChatOptions *options);

/* 1 when standard input is a terminal; 0 when it is a pipe or a file, and
 * always 0 where this cannot be told (only POSIX systems can). */
int probe_chat_stdin_is_terminal(void);

/* Cleans one typed line in place: no line end, tabs become spaces (the batch
 * format is tab-separated), no space at either end. */
void probe_chat_clean_line(char *line);

/* 1 when any model column or the cascade flags the turn as crisis. */
int probe_chat_turn_flags_crisis(const ProbeTurnResult *result);

/* LOGS/SCRIPT/user_test.txt */
int probe_chat_test_file_path(const ProbeChatOptions *options,
                              const char *script_name,
                              char *path,
                              size_t path_size);

/* Appends "-<TAB>user<TAB>text" to the file, making its folders first. */
int probe_chat_save_test_turn(const char *path,
                              const char *text,
                              char *error_text,
                              size_t error_text_size);

/* The session. Returns 0 only when the conversations cannot be opened (the
 * message is in error_text); a turn that fails is reported to output as a
 * [system] line and the session goes on. */
int probe_chat_run(const Probe *probe,
                   const ProbeChatOptions *options,
                   FILE *input,
                   FILE *output,
                   char *error_text,
                   size_t error_text_size);

#endif
