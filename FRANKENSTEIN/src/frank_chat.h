/* The chat: `frankenstein chat` (`probe chat` until 2026-12-19).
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
 * Ask when unsure (frank_clarify.h): when the cascade's top reading is less
 * than ask_ratio (default CLARIFY_RATIO_THRESHOLD, 1.2) times the second,
 * the end of the block is "ELIZA: DO YOU MEAN <A>, OR <B>?" instead of the
 * reply, and the next typed line is the answer: 1 or a picks A, 2 or b picks
 * B, and the reply of the picked reading is then printed ("ELIZA: ...", in
 * the conversation that answered the turn, below). Anything else is no answer: the line is
 * a new turn (a bare yes or no repeats the question once, with the options
 * numbered). Never asked for a crisis, a pair holding crisis, or gibberish.
 * The phrases come from data/clarify.txt (loaded once; file:LINE errors).
 * The reply of the top reading computed for the block is only a preview: the
 * answering conversation is put back before the question, so only a reply
 * that is printed advances it (the reply rule below).
 *
 * Walk the readings (for --test and train; their value lies in a session with
 * no encoder, where the right reading is often second or third): :next and
 * :prev show the reply for the next or the previous reading of the LAST turn: the cascade's ranked readings, crisis
 * never one of them. A crisis turn has no other readings. Each step prints
 * the reading's intent, probability and step, then "ELIZA: <reply>", and
 * makes the reply again, from the state before the turn (THE REPLY RULE: the
 * conversation that answers a turn advances once per turn, for the reply shown
 * last; walking, asking and :wrong restore it before each reply, so a reading
 * always shows the same reply and no MEMORY/LIMIT/rotation is used twice).
 * A turn that fails to analyse leaves no trace (ELIZA 1966 and the
 * conversations are restored, it takes no turn number); the turn numbers go on
 * across :reset. The conversation is the one that answered the turn: the model's
 * the cascade stopped on (confident or agree), else the cascade's own; :wrong
 * picks use it too, and the full view names it ("(minilm's conversation)"). The position starts at the reading that answered (the top
 * one, or the one picked in an ask); :next at the last reading and :prev at
 * the first say so and stay.
 *
 * Test capture (save_test_turns): each typed turn is appended to
 * LOGS/SCRIPT/user_test.txt as a batch line "-<TAB>user<TAB>text" (label
 * unknown yet; `frankenstein label` fills it in). It is held-out data: heads, tune
 * and cascadetune read only the training files of data/, never this file.
 * A turn that ANY column flags as crisis is not written there; it goes to its
 * own file LOGS/SCRIPT/crisis_flags.txt as "-<TAB>crisis_flag<TAB>text<TAB>
 * evidence" (label unknown; the fourth field is ignored by batch and label, and
 * kept when label rewrites the file; `frankenstein label` works on that file, crisis
 * being a possible label, or the turn's real intent), so false alarms can be
 * seen and fixed. The evidence reads like
 *   flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade crisis (e5 floor)
 * the flagging models with their layer (top pick, floor) and p(crisis), a term
 * net hit as "term kms", then the other models' p(crisis), then the cascade's
 * verdict. When the turn
 * was asked about, the line is written after the answer and its label is the
 * intent the person picked (they named it in their own words), else "-".
 *
 * Session transcript (--test): everything the session prints and every line
 * typed (turns, :next, answers to a question), in order, is saved to
 * LOGS/SCRIPT/session_YYYY-MM-DD_HHMMSS.txt (local time of the start), one file
 * per session; the start [system] line names it. logs/ is git-ignored.
 *
 * Where the answer came from: the full view prints the cascade's path under
 * its row (the models it used and why it stopped) and marks a model column the
 * cascade did not consult "(not used by cascade)". Above the final "ELIZA:"
 * line it says which model the reading came from and where the reply stands
 * ("minilm's reply 2 of 3"). When the cascade stopped on one model its reply IS
 * that model column's reply, from that model's conversation (the cascade's own
 * conversation does not advance); only an undecided turn is answered in the
 * cascade's own conversation ("reading averaged over minilm, e5, distilbert
 * (...); reply 2 of 3 in the cascade's own conversation"). The quiet
 * trace names the models: "cascade: greeting 100.0% via minilm [intent_reply]".
 *
 * --cascade-only (ProbeConfig.cascade_only, set by the caller): only the models
 * the cascade asks are run; a column of a model that did not run prints
 * "(not run)". Crisis logging in --test then sees only the models that ran
 * (a crisis flag of a model that never ran is not logged); the full view,
 * the default, runs and logs every column. Step 3 (the stand-in tag) may
 * still load DistilBERT for word vectors afterwards.
 *
 * Training mode (`frankenstein train`, train_mode): the same screen and cascade, plus
 * training capture. Every non-crisis turn is accepted silently: its label is
 * the cascade's final intent (the intent picked in an ask, when it asked) and
 * it is written as a four-field batch line "label<TAB>user<TAB>text<TAB>note".
 * The note says how the label was got: "accepted" (the cascade's intent),
 * "asked" (the answer to DO YOU MEAN), "picked" (chosen with :wrong), "none"
 * (:wrong then 0, "no reading fits": label "-", to fix later with frankenstein label)
 * or "unanswered" (asked about and a new turn typed instead: label "-"). The file is
 * decided by a fixed hash of the text: CHAT_TRAIN_HELD_OUT_PERCENT percent of the
 * texts go to LOGS/SCRIPT/user_test.txt (held out: never trained on), the rest
 * to LOGS/SCRIPT/user_train.txt. A turn any column flags as crisis goes to
 * crisis_flags.txt as under --test (label "-", the evidence as the note).
 *
 * :wrong and :other fix the label of the LAST turn (both also work under --test,
 * where the turn is then held until the next turn, :reset or :quit, and written as a
 * plain three-field line with the label). :wrong words the list in plain language
 * (the phrases of data/clarify.txt, as DO YOU MEAN does); :other lists the intent
 * names with probabilities. The list holds the cascade's ranked
 * readings (crisis never among them) numbered, then "0  no reading fits", and
 * reads one answer: a number picks that reading (its reply is shown, the label
 * becomes that intent), 0 sets the label to "-", an intent name typed exactly
 * also works, an empty line or a number out of range cancels, and a sentence
 * prints "Not changed." and is the next turn. For a crisis-flagged turn the
 * pick only labels its crisis_flags.txt line (no casual reply). The name
 * crisis typed for an ordinary turn moves it to crisis_flags.txt with label
 * crisis, the evidence "missed: ..." and the fixed crisis reply. The last turn stays pending
 * in memory and is written when the next turn is typed, on :reset, on :quit and
 * at the end of input. Training mode keeps the session transcript like --test.
 *
 * The whole session runs under `flock ../.model.lock ./frankenstein ...`. */
#ifndef FRANK_CHAT_H
#define FRANK_CHAT_H

#include <stddef.h>
#include <stdio.h>
#include <time.h>

#include "turn_engine.h"

#define CHAT_LINE_SIZE 1024
#define CHAT_DEFAULT_LOGS_DIRECTORY "logs"
/* --scratch: a throwaway session (a demo, a checklist run). Everything it saves goes under here, apart from the
 * real logs, and nothing reads it. */
#define CHAT_SCRATCH_FOLDER_NAME "scratch"
#define CHAT_SCRATCH_LOGS_DIRECTORY CHAT_DEFAULT_LOGS_DIRECTORY "/" CHAT_SCRATCH_FOLDER_NAME
#define CHAT_TEST_FILE_NAME "user_test.txt"
#define CHAT_TEST_LABEL "-"
#define CHAT_TEST_TAG "user"
#define CHAT_CRISIS_FILE_NAME "crisis_flags.txt"
#define CHAT_CRISIS_TAG "crisis_flag"
#define CHAT_EVIDENCE_SIZE 512
/* A crisis the cascade calls is answered with the fixed crisis text alone when a crisis term matched or a model gives
 * p(crisis) at or above this. Below it the turn is shown as a flagged one: an ordinary reply with the fixed text under
 * it. Display only. Why 0.50: see PROBE/README.md, "Where the answer came from". */
#define CHAT_CRISIS_CERTAIN_BAR 0.50
#define CHAT_PROMPT "> "
#define CHAT_COMMAND_QUIT ":quit"
#define CHAT_COMMAND_RESET ":reset"
#define CHAT_COMMAND_HELP ":help"
#define CHAT_COMMAND_NEXT ":next"
#define CHAT_COMMAND_PREV ":prev"
#define CHAT_COMMAND_WRONG ":wrong"   /* which reading did you mean: plain-language list */
#define CHAT_COMMAND_OTHER ":other"   /* the same fix, listed by intent name and probability */
#define CHAT_TRAIN_FILE_NAME "user_train.txt"
#define CHAT_TRAIN_HELD_OUT_PERCENT 30
#define CHAT_WRONG_SHOWN_READINGS 5
#define CHAT_NOTE_ACCEPTED "accepted"
#define CHAT_NOTE_PICKED "picked"
#define CHAT_NOTE_ASKED "asked"
#define CHAT_NOTE_NONE "none"
#define CHAT_NOTE_UNANSWERED "unanswered"
#define CHAT_NOTE_IGNORED "ignored"   /* :wrong then i: label -, kept in the file, skipped by training and scoring */
#define CHAT_EVIDENCE_MISSED_CRISIS "missed: the person labeled it crisis with :wrong"
#define CHAT_EVIDENCE_RELABELED_CRISIS "labeled crisis with :wrong, then relabeled "
#define CHAT_CLARIFY_FILE_NAME "clarify.txt"
#define CHAT_SESSION_FILE_PREFIX "session_"
#define CHAT_SESSION_FILE_SUFFIX ".txt"
#define CHAT_SESSION_TIME_FORMAT "%Y-%m-%d_%H%M%S"
#define CHAT_SESSION_TIME_SIZE 32
#define CHAT_SESSION_TIME_UNKNOWN "unknown-time"

typedef struct {
    int use_standin;              /* step 3 (the stand-in tag) */
    int show_prompt;              /* print "> " before each read (a terminal) */
    int save_test_turns;          /* --test */
    int train_mode;               /* `frankenstein train`: capture every turn with a label (see above); implies the capture of --test */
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

/* 1 when any model column or the cascade flags the turn as crisis. A lone flag
 * of the ignored model (DistilBERT, router_crisis.h: no other model that ran
 * flags, no term hit) does not count. */
int probe_chat_turn_flags_crisis(const Probe *probe, const ProbeTurnResult *result);

/* LOGS/SCRIPT/user_test.txt */
int probe_chat_test_file_path(const ProbeChatOptions *options,
                              const char *script_name,
                              char *path,
                              size_t path_size);

/* LOGS/SCRIPT/user_train.txt */
int probe_chat_train_file_path(const ProbeChatOptions *options,
                               const char *script_name,
                               char *path,
                               size_t path_size);

/* FNV-1a, 32 bits, over the text with its ASCII letters lowercased (the value
 * is always below 2^32; the FNV-1a of "" is 2166136261, of "a" is 0xe40c292c). */
unsigned long probe_chat_text_hash(const char *text);

/* 1 when the text belongs to the held-out share: hash % 100 is below
 * CHAT_TRAIN_HELD_OUT_PERCENT. The same text always gives the same answer. */
int probe_chat_text_is_held_out(const char *text);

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

/* The same with a note as a fourth field: "label<TAB>user<TAB>text<TAB>note"
 * (training mode). */
int probe_chat_save_noted_turn(const char *path,
                               const char *label,
                               const char *text,
                               const char *note,
                               char *error_text,
                               size_t error_text_size);

/* The crisis-flag line with a label: "label<TAB>crisis_flag<TAB>text<TAB>evidence". */
int probe_chat_save_labeled_crisis_flag(const char *path,
                                        const char *label,
                                        const char *text,
                                        const char *evidence,
                                        char *error_text,
                                        size_t error_text_size);

/* LOGS/SCRIPT/session_YYYY-MM-DD_HHMMSS.txt for the local time `when`
 * (C89 localtime and strftime; "session_unknown-time.txt" when the time cannot
 * be converted). */
int probe_chat_session_file_path(const ProbeChatOptions *options,
                                 const char *script_name,
                                 time_t when,
                                 char *path,
                                 size_t path_size);

/* The transcript writer (--test). A session prints to tee->pending, a scratch
 * stream; chat_tee_flush copies what was printed since the last flush to the
 * real screen AND to the transcript file, in order. chat_tee_note_input
 * writes a line the person typed to the transcript only (the screen shows it
 * itself on a terminal). The session flushes before every read and at its end,
 * so the transcript holds exactly what the screen showed, with the typed lines
 * where they were typed. On a terminal the prompt "> " was printed before the
 * read, so the typed line follows it; from a pipe the line is written as
 * "> text". */
typedef struct {
    FILE *screen;       /* where the output really goes */
    FILE *pending;      /* what the session prints to; borrowed by nobody else */
    FILE *transcript;
    long flushed_offset;
} ChatTee;

/* Makes the transcript's folders, opens the file for writing and the scratch
 * stream. Returns 0 with a message; nothing to close then. */
int chat_tee_open(ChatTee *tee, FILE *screen, const char *transcript_path, char *error_text, size_t error_text_size);

/* The stream the session prints to. */
FILE *chat_tee_stream(ChatTee *tee);

void chat_tee_flush(ChatTee *tee);

/* prompt_was_printed: 1 when the prompt text already went through the stream. */
void chat_tee_note_input(ChatTee *tee, const char *line, int prompt_was_printed);

/* Flushes and closes the transcript and the scratch stream. */
void chat_tee_close(ChatTee *tee);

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
