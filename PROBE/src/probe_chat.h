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
 * conversations), :next and :prev (walk the readings), :help.
 *
 * The answer: at the end of each block ELIZA's reply stands out on its own
 * line, "ELIZA: <reply>", the cascade column's reply. --quiet (quiet) shows
 * only the notice, a one-line trace (cascade intent, probability, step), the
 * "ELIZA:" lines, the questions below, the walk and the [system] messages.
 *
 * Ask when unsure (probe_clarify.h): when the cascade's top reading is less
 * than ask_ratio (default CLARIFY_RATIO_THRESHOLD, 1.2) times the second,
 * the end of the block is "ELIZA: DO YOU MEAN <A>, OR <B>?" instead of the
 * reply, and the next typed line is the answer: 1 or a picks A, 2 or b picks
 * B, and the reply of the picked reading is then printed ("ELIZA: ...", in
 * the cascade column's conversation). Anything else is no answer: the line is
 * a new turn (a bare yes or no repeats the question once, with the options
 * numbered). Never asked for a crisis, a pair holding crisis, or gibberish.
 * The phrases come from data/clarify.txt (loaded once; file:LINE errors).
 * The reply of the top reading was already computed for the block, so an
 * asked turn has used one reply of the cascade conversation before the
 * picked reading's reply (router_reply advances the conversation: accepted).
 *
 * Walk the readings: :next and :prev show the reply for the next or the
 * previous reading of the LAST turn: the cascade's ranked readings, crisis
 * never one of them. A crisis turn has no other readings. Each step prints
 * the reading's intent, probability and step, then "ELIZA: <reply>", and
 * calls router_reply again, so the conversation advances once per step
 * (accepted). The position starts at the reading that answered (the top
 * one, or the one picked in an ask); :next at the last reading and :prev at
 * the first say so and stay.
 *
 * Test capture (save_test_turns): each typed turn is appended to
 * LOGS/SCRIPT/user_test.txt as a batch line "-<TAB>user<TAB>text" (label
 * unknown yet; `probe label` fills it in). It is held-out data: heads, tune
 * and cascadetune read only the training files of data/, never this file.
 * A turn that ANY column flags as crisis is not written there; it goes to its
 * own file LOGS/SCRIPT/crisis_flags.txt as "-<TAB>crisis_flag<TAB>text<TAB>
 * evidence" (label unknown; the fourth field is ignored by batch and label, and
 * kept when label rewrites the file; `probe label` works on that file, crisis
 * being a possible label, or the turn's real intent), so false alarms can be
 * seen and fixed. The evidence reads like
 *   flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade crisis (e5 floor)
 * the flagging models with their layer (top pick, floor) and p(crisis), a term
 * net hit as "term kms", then the other models' p(crisis), then the cascade's
 * verdict. When the turn
 * was asked about, the line is written after the answer and its label is the
 * intent the person picked (they named it in their own words), else "-".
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
#define CHAT_CRISIS_FILE_NAME "crisis_flags.txt"
#define CHAT_CRISIS_TAG "crisis_flag"
#define CHAT_EVIDENCE_SIZE 512
#define CHAT_PROMPT "> "
#define CHAT_COMMAND_QUIT ":quit"
#define CHAT_COMMAND_RESET ":reset"
#define CHAT_COMMAND_HELP ":help"
#define CHAT_COMMAND_NEXT ":next"
#define CHAT_COMMAND_PREV ":prev"
#define CHAT_CLARIFY_FILE_NAME "clarify.txt"

typedef struct {
    int use_standin;              /* step 3 (the stand-in tag) */
    int show_prompt;              /* print "> " before each read (a terminal) */
    int save_test_turns;          /* --test */
    int quiet;                    /* --quiet: only the notice, the ELIZA lines, the questions and a trace line */
    double ask_ratio;             /* ask when top < ask_ratio * second; default CLARIFY_RATIO_THRESHOLD */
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

/* LOGS/SCRIPT/crisis_flags.txt */
int probe_chat_crisis_file_path(const ProbeChatOptions *options,
                                const char *script_name,
                                char *path,
                                size_t path_size);

/* The evidence text of a flagged turn (see above), written into out. The
 * result must hold the models' outputs, each model's verdict and the cascade. */
void probe_chat_crisis_evidence(const Probe *probe, const ProbeTurnResult *result, char *out, size_t out_size);

/* Appends "-<TAB>crisis_flag<TAB>text<TAB>evidence" to the file, making its
 * folders first. */
int probe_chat_save_crisis_flag(const char *path,
                                const char *text,
                                const char *evidence,
                                char *error_text,
                                size_t error_text_size);

/* Appends "-<TAB>user<TAB>text" to the file, making its folders first. */
int probe_chat_save_test_turn(const char *path,
                              const char *text,
                              char *error_text,
                              size_t error_text_size);

/* The same with a label: "label<TAB>user<TAB>text" (an intent name picked
 * in an ask, or "-"). */
int probe_chat_save_labeled_test_turn(const char *path,
                                      const char *label,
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
