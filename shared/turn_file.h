/* The turns of a batch file: what `probe batch FILE` reads.
 *
 * One turn per line, in one of two forms:
 *
 *     text
 *     labels <TAB> tag <TAB> text
 *
 * The second form is ROUTER's test line, with the label and the tag
 * optional: leave a field empty (or write "-") to leave it out. So
 * "family<TAB>nokey<TAB>text", "<TAB><TAB>text" and "-<TAB>-<TAB>text" are all
 * fine. The labels are intent names of the loaded script; several labels
 * may be given as a|b|c, the most central first, and a prediction is
 * correct when it equals ANY of them. The rules are ROUTER's: at most
 * ROUTER_MAX_LABELS labels, all known, all different, and crisis is never
 * one of several. The tag is any short word (letters, digits, "_" and "-"):
 * ROUTER's plain, nokey, trap and adversarial, or your own; the summary
 * scores each tag apart.
 *
 * A fourth field may follow the text (labels <TAB> tag <TAB> text <TAB>
 * note): `frankenstein chat --test` writes it in logs/NAME/crisis_flags.txt as the
 * evidence of a crisis flag. It is ignored for scoring, and `frankenstein label`
 * keeps it when it rewrites the file.
 *
 * The text is kept exactly as written (the embedding store is keyed by the
 * exact text), so a line of ROUTER's test.txt finds its cached vector.
 * Blank lines and lines starting with # are skipped. A line with two
 * fields, or more than four, is an error "file:LINE: message". */
#ifndef TURN_FILE_H
#define TURN_FILE_H

#include <stddef.h>

#include "router_data.h"

#define BATCH_TAG_SIZE 24
#define BATCH_ERROR_TEXT_SIZE 480
#define BATCH_NO_TAG ""

typedef struct {
    char *text;                                /* owned */
    size_t label_count;                        /* 0: the turn has no label */
    size_t label_indices[ROUTER_MAX_LABELS];   /* the first one is the most central */
    char tag[BATCH_TAG_SIZE];                  /* BATCH_NO_TAG when the turn has none */
} BatchTurn;

typedef struct {
    BatchTurn *items;
    size_t count;
} BatchTurnSet;

/* Parses the text of a batch file. On failure the set is empty, nothing
 * needs freeing, and error_text holds "file:LINE: message". A file with no
 * turn is an error. Free a good set with batch_turns_free. */
int batch_turns_parse(const char *text,
                      const char *file_name,
                      const IntentTable *table,
                      BatchTurnSet *set,
                      char *error_text,
                      size_t error_text_size);

int batch_turns_load(const char *path,
                     const IntentTable *table,
                     BatchTurnSet *set,
                     char *error_text,
                     size_t error_text_size);

void batch_turns_free(BatchTurnSet *set);

/* Where a new conversation starts (`probe batch --conversations`): starts[i]
 * is 1 when turn i is the first turn or its tag differs from turn i-1's (a
 * turn with no tag counts as the tag ""). starts has set->count entries. */
void batch_turns_find_conversation_starts(const BatchTurnSet *set, int *starts);

/* How many turns carry at least one label. */
size_t batch_turns_labeled_count(const BatchTurnSet *set);

/* 1 when the turn has a label and predicted_index is any of its labels. */
int batch_turn_label_matches(const BatchTurn *turn, size_t predicted_index);

/* A text that starts with "#" would read as a comment in a text-only line, so
 * the files frankenstein chat --test writes (user_test.txt, crisis_flags.txt) store
 * it with a leading backslash. A text that itself starts with a backslash gets
 * one more, so the escape is reversible: a writer puts BATCH_TEXT_ESCAPE in
 * front of a text for which batch_text_needs_escape is 1; batch_text_unescape
 * (in place) removes one leading backslash. The batch reader and frankenstein label
 * unescape the text field. */
#define BATCH_TEXT_ESCAPE "\\"
int batch_text_needs_escape(const char *text);
void batch_text_unescape(char *text);

#endif
