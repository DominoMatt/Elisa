/* `frankenstein label FILE`: gives labels to the turns of a batch file that have
 * none (the file `frankenstein chat --test` writes).
 *
 * A line is a turn to label when it has the three fields
 * "labels<TAB>tag<TAB>text" and the labels field is "-" (or empty). Comment
 * lines, blank lines, lines that already have a label and bare-text lines are
 * kept exactly as they are. A fourth field after the text (the evidence of
 * logs/NAME/crisis_flags.txt) is not part of the text and is kept on rewrite.
 *
 * For each such turn the probe shows the text and a numbered list of
 * readings: the union of the top LABEL_TOP_PER_MODEL intents of each of the
 * three models (read from the cached vectors, no model is loaded when they
 * are cached; a missing vector is made by loading that model alone, one model
 * at a time), ordered by their mean probability over the three models. Then:
 *
 *   2 1       the readings 2 and 1: the labels "b|a", the most central first
 *             (at most ROUTER_MAX_LABELS; "crisis" may only be alone)
 *   0         "other": then type an intent name (validated against the
 *             script's intents, the guard intents included)
 *   Enter     skip the turn (it stays "-")
 *   :quit     stop here; what was labeled so far is saved
 *
 * A bad answer is explained and asked again. The file is rewritten in place
 * safely: written to FILE.tmp, then renamed over FILE. */
#ifndef FRANK_LABEL_H
#define FRANK_LABEL_H

#include <stddef.h>
#include <stdio.h>

#include "turn_engine.h"
#include "router_data.h"

#define LABEL_TOP_PER_MODEL 3
#define LABEL_MAX_CANDIDATES (LABEL_TOP_PER_MODEL * PROBE_MODEL_COUNT)
#define LABEL_OTHER_NUMBER 0
#define LABEL_ANSWER_SIZE 256
#define LABEL_MESSAGE_SIZE 160
#define LABEL_UNKNOWN "-"
#define LABEL_TEMPORARY_SUFFIX ".tmp"
#define LABEL_PROMPT "label> "
#define LABEL_QUIT_COMMAND ":quit"

/* ---- the readings offered for one turn ---- */

typedef struct {
    size_t intent_index;
    double mean_probability;                       /* over the three models */
    double model_probability[PROBE_MODEL_COUNT];
} LabelCandidate;

typedef struct {
    LabelCandidate items[LABEL_MAX_CANDIDATES];
    size_t count;
} LabelCandidateList;

/* The union of each model's top LABEL_TOP_PER_MODEL, best mean probability
 * first (ties: lower intent index). */
void label_collect_candidates(const CascadeModelOutput outputs[PROBE_MODEL_COUNT], LabelCandidateList *list);

/* ---- the answer of the person ---- */

typedef enum {
    LABEL_ANSWER_SKIP,       /* Enter */
    LABEL_ANSWER_LABELS,     /* label_indices holds the labels */
    LABEL_ANSWER_OTHER,      /* "0": the caller asks for an intent name */
    LABEL_ANSWER_INVALID     /* message says why; ask again */
} LabelAnswerKind;

typedef struct {
    LabelAnswerKind kind;
    size_t label_indices[ROUTER_MAX_LABELS];   /* the most central first */
    size_t label_count;
    char message[LABEL_MESSAGE_SIZE];
} LabelAnswer;

/* Reads "2 1", "3", "0" or "" (numbers may be separated by spaces or
 * commas). Numbers are 1..candidates->count, all different, at most
 * ROUTER_MAX_LABELS; "0" cannot be mixed with others; a crisis reading cannot
 * be combined with another. */
void label_parse_answer(const char *answer,
                        const LabelCandidateList *candidates,
                        const IntentTable *table,
                        LabelAnswer *result);

/* After "0": the typed intent name. An empty name skips; a name that is not
 * one of the table's intents is INVALID. */
void label_parse_other_name(const char *name, const IntentTable *table, LabelAnswer *result);

/* "b|a" for the labels of an answer. */
void label_join_labels(const IntentTable *table, const LabelAnswer *answer, char *out, size_t out_size);

/* ---- the file ---- */

typedef struct {
    char **lines;      /* each owned, without its line end */
    size_t count;
    int ends_with_newline;
} LabelFile;

int label_file_read(const char *path, LabelFile *file, char *error_text, size_t error_text_size);

void label_file_free(LabelFile *file);

/* Writes FILE.tmp, then renames it over the file. */
int label_file_write(const char *path, const LabelFile *file, char *error_text, size_t error_text_size);

/* 1 when the line is a turn without a label; text_start points at its text
 * (inside the line). */
int label_line_is_unlabeled(const char *line, const char **text_start);

/* A new line (owned) with the labels field replaced; NULL when out of memory
 * or the line has no three fields. */
char *label_line_with_labels(const char *line, const char *labels_text);

/* ---- the session ---- */

/* Returns 0 with a message when the file or the models fail. Prompts go to
 * output when show_prompt is 1. Under `flock ../.model.lock` like every
 * command that may load a model. */
int probe_label_run(const Probe *probe,
                    const char *file_path,
                    FILE *input,
                    FILE *output,
                    int show_prompt,
                    char *error_text,
                    size_t error_text_size);

#endif
