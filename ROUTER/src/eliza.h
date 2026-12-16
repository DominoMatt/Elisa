/* ELIZA engine: public interface.
 *
 * The engine knows nothing about any particular personality. Everything
 * it says comes from a script file (see README.md and scripts/doctor.txt).
 */
#ifndef ELIZA_H
#define ELIZA_H

#include <stddef.h>

typedef struct ElizaEngine ElizaEngine;

/* Called once per trace line while eliza_respond() works. The line has
 * no newline and no prefix. */
typedef void (*ElizaTraceFunction)(const char *trace_line, void *user_data);

/* Recommended size for the error text passed to the load functions. */
#define ELIZA_ERROR_TEXT_SIZE 256

/* Loads and parses a script file. On failure returns NULL and writes a
 * message of the form "file:line: what was expected" into error_text. */
ElizaEngine *eliza_load_script(const char *script_path,
                               char *error_text,
                               size_t error_text_size);

/* Same, but the script is already in memory. script_name is only used
 * in error messages. */
ElizaEngine *eliza_load_script_from_string(const char *script_text,
                                           const char *script_name,
                                           char *error_text,
                                           size_t error_text_size);

/* Pass NULL to switch tracing off. */
void eliza_set_trace(ElizaEngine *engine,
                     ElizaTraceFunction trace_function,
                     void *user_data);

/* The script's first line, e.g. "HOW DO YOU DO.  PLEASE TELL ME YOUR PROBLEM". */
const char *eliza_opening_line(const ElizaEngine *engine);

/* The script's notice, declared with (NOTICE text ...) before the opening
 * line: a message the program should show first, as a system message
 * and not as ELIZA's own voice. Case and punctuation are as written in the
 * script. Returns an empty string when the script has no notice. */
const char *eliza_notice(const ElizaEngine *engine);

/* Produces one reply (uppercase, no end punctuation added) for one line
 * of user input. Over-long input is truncated, never rejected.
 * Returns 1 on success, 0 when the output buffer is unusable. */
int eliza_respond(ElizaEngine *engine,
                  const char *input,
                  char *output,
                  size_t output_size);

void eliza_free(ElizaEngine *engine);

/* ---- Hooks added in ROUTER's copy of the engine ----
 *
 * The 1966 behavior of eliza_respond() is unchanged. These hooks let a
 * caller steer one reply toward an intent. */

/* Decides whether the decomposition pattern pattern_text (printed the way
 * the trace prints it, for example "(0 YOUR 0 (/FAMILY) 0)") of the keyword
 * keyword_word may answer. Return 1 to allow it. */
typedef int (*ElizaDecompositionFilter)(const char *keyword_word,
                                        const char *pattern_text,
                                        void *user_data);

#define ELIZA_FORCED_KEYWORD_SIZE 32
#define ELIZA_FORCED_PATTERN_SIZE 128

/* Which keyword and decomposition pattern a restricted reply used. */
typedef struct ElizaForcedMatch {
    char keyword[ELIZA_FORCED_KEYWORD_SIZE];
    char pattern[ELIZA_FORCED_PATTERN_SIZE];
} ElizaForcedMatch;

/* Restricted run: the same scan as eliza_respond() (substitutions, clause
 * delimiters), but only keywords found in the input with at least one
 * decomposition that filter allows may answer, and only allowed
 * decompositions are tried. The keystack order (rank, then first found)
 * only breaks ties among the allowed keywords. No NONE reply, no memory
 * recall.
 *
 * Returns 1 when a reply was made (match is filled when not NULL), 0 when
 * nothing allowed matched (output is "", and the engine state is exactly as
 * before the call) or an argument is unusable.
 *
 * State when it replies, as for a normal reply: the used decomposition's
 * reassembly cycling and the LIMIT counter advance, and the turn tags are
 * cleared. Different from a normal reply: MEMORY is never stored. The forced
 * keyword is not ELIZA's own choice, so what it would remember is not
 * something ELIZA chose to remember. */
int eliza_respond_restricted(ElizaEngine *engine,
                             const char *input,
                             ElizaDecompositionFilter filter,
                             void *filter_data,
                             char *output,
                             size_t output_size,
                             ElizaForcedMatch *match);

/* Options for a restricted run that has no keyword of its own to find in
 * the input (the guard script: the keyword is named after the intent and is
 * not in the user's text). */
typedef struct ElizaRestrictedOptions {
    /* Uppercase keyword name, or NULL. When set, the keystack holds only this
     * keyword, whether or not the input contains it. A keyword that does not
     * exist or has no rules gives no reply. */
    const char *forced_keyword;
    /* 1: the delimiter rule is off. Commas, periods and BUT end nothing, so
     * every word of the input is kept: "hello there, are you chatgpt" still
     * reaches a pattern about CHATGPT. 0: the 1966 rule as usual. */
    int keep_whole_input;
} ElizaRestrictedOptions;

/* eliza_respond_restricted() with options (options may be NULL, then it is
 * the same call). Same state rules: nothing changes when it returns 0. */
int eliza_respond_restricted_with_options(ElizaEngine *engine,
                                          const char *input,
                                          const ElizaRestrictedOptions *options,
                                          ElizaDecompositionFilter filter,
                                          void *filter_data,
                                          char *output,
                                          size_t output_size,
                                          ElizaForcedMatch *match);

/* Turn tag: from now until the next reply, word (any case) carries the tag
 * tag_name in patterns such as (/FAMILY), as if the script had tagged it.
 * The reply keeps the user's word. Cleared by every successful reply
 * (eliza_respond or eliza_respond_restricted) and by eliza_clear_turn_tags.
 * Returns 0 when the table of tagged words is full or an argument is empty. */
int eliza_set_turn_tag(ElizaEngine *engine, const char *word, const char *tag_name);

void eliza_clear_turn_tags(ElizaEngine *engine);

/* A turn tag also fits a word set: a set element such as (* SAD UNHAPPY
 * DEPRESSED SICK) matches a word whose turn tag is one of the set's members,
 * so a word tagged SAD stands in for the set. Only sets of two or more
 * members; a single literal word in a pattern is never matched this way. */

#define ELIZA_INPUT_WORD_SIZE 32
#define ELIZA_INPUT_WORD_CAPACITY 64

/* One word of an input line as the engine sees it. */
typedef struct ElizaInputWord {
    char original[ELIZA_INPUT_WORD_SIZE];   /* uppercase, as typed */
    char matched[ELIZA_INPUT_WORD_SIZE];    /* what patterns compare: the substitution, if the word has one */
    int is_rule_keyword;                    /* 1: the word is a keyword with decomposition rules */
} ElizaInputWord;

/* Splits input into words with the engine's own tokenizer (delimiters are
 * dropped, no clause rule is applied). Fills at most capacity entries and
 * returns how many. Changes nothing in the engine. */
int eliza_input_words(const ElizaEngine *engine,
                      const char *input,
                      ElizaInputWord *words,
                      int capacity);

/* Calls visitor(keyword_word, pattern_text, user_data) for every
 * decomposition of every keyword that has rules, with the pattern printed
 * the way the trace prints it. Changes nothing in the engine. */
typedef void (*ElizaDecompositionVisitor)(const char *keyword_word,
                                          const char *pattern_text,
                                          void *user_data);

void eliza_visit_decompositions(const ElizaEngine *engine,
                                ElizaDecompositionVisitor visitor,
                                void *user_data);

/* 1 when the script tags word (uppercase, in the form patterns compare) with
 * tag_name, as (MOTHER DLIST(/NOUN FAMILY)) tags MOTHER with FAMILY. */
int eliza_word_has_tag(const ElizaEngine *engine, const char *word, const char *tag_name);

/* A copy of what changes between replies: reassembly cycling, LIMIT, the
 * MEMORY queue and the turn tags. Lets a caller try a reply and take it
 * back. NULL when memory runs out. Free with eliza_state_free. */
typedef struct ElizaState ElizaState;

ElizaState *eliza_state_save(const ElizaEngine *engine);
void eliza_state_restore(ElizaEngine *engine, const ElizaState *state);
void eliza_state_free(ElizaState *state);

#endif
