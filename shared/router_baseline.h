/* The 1966 baseline: what ELIZA's keyword match would answer, as an
 * intent.
 *
 * The copied ELIZA engine runs on the sentence with a trace callback. The
 * trace says which keyword's rules produced the reply and which
 * decomposition pattern matched. The map file data/eliza_map.txt turns
 * that (keyword, pattern) pair into an intent:
 *
 *     KEYWORD  <TAB>  pattern-or-*  <TAB>  intent
 *
 * The first line that fits wins, so write the specific patterns first and
 * "*" (any pattern of that keyword) after them. "#" starts a comment line.
 * When no keyword gave a reply (ELIZA falls back to its NONE rules or an
 * old MEMORY) the intent is "none".
 *
 * Every sentence gets a fresh engine, so MEMORY from an earlier sentence
 * can never leak into the next one. */
#ifndef ROUTER_BASELINE_H
#define ROUTER_BASELINE_H

#include <stddef.h>

#include "eliza.h"
#include "router_data.h"

#define BASELINE_MAX_RULES 160
#define BASELINE_KEYWORD_SIZE 32
#define BASELINE_PATTERN_SIZE 96
#define BASELINE_REPLY_SIZE 512
#define BASELINE_MAX_SCRIPT_KEYWORDS 160
#define BASELINE_NOTICE_SIZE 1024
#define BASELINE_NONE_INTENT "none"
#define BASELINE_ANY_PATTERN "*"

typedef struct {
    char keyword[BASELINE_KEYWORD_SIZE];
    char pattern[BASELINE_PATTERN_SIZE];   /* "*" matches any pattern */
    size_t intent_index;
} BaselineRule;

typedef struct {
    char *script_text;
    BaselineRule rules[BASELINE_MAX_RULES];
    size_t rule_count;
    size_t none_intent_index;
} Baseline;

typedef struct {
    size_t intent_index;
    char keyword[BASELINE_KEYWORD_SIZE];   /* "" when no keyword replied */
    char pattern[BASELINE_PATTERN_SIZE];
    int was_mapped;                        /* 0: no map line fit, "none" used */
    char reply[BASELINE_REPLY_SIZE];
} BaselineResult;

/* Parses the map text. Every intent named must be in table, and "none"
 * must be one of them. script_text is copied and kept. */
int baseline_create(Baseline *baseline,
                    const char *script_text,
                    const char *map_text,
                    const char *map_name,
                    const IntentTable *table,
                    char *error_text,
                    size_t error_text_size);

int baseline_load(Baseline *baseline,
                  const char *script_path,
                  const char *map_path,
                  const IntentTable *table,
                  char *error_text,
                  size_t error_text_size);

void baseline_free(Baseline *baseline);

/* Runs ELIZA on text (fresh engine) and maps the outcome. */
int baseline_classify(const Baseline *baseline,
                      const char *text,
                      BaselineResult *result,
                      char *error_text,
                      size_t error_text_size);

/* Same, but on an engine the caller owns (its MEMORY, cycling and LIMIT
 * state carry over, and advance as in a normal reply). The caller's trace
 * function is replaced during the call and switched off after it. */
int baseline_classify_with_engine(const Baseline *baseline,
                                  ElizaEngine *engine,
                                  const char *text,
                                  BaselineResult *result,
                                  char *error_text,
                                  size_t error_text_size);

/* The intent the map gives to a keyword and decomposition pattern (the first
 * line that fits, as baseline_classify applies it), or NOT_FOUND_INDEX. */
int baseline_intent_for(const Baseline *baseline, const char *keyword, const char *pattern);

/* The script's notice (a disclaimer the script declares), or "" when it has
 * none. A session must show it once, as a system message, before any turn. */
void baseline_notice(const Baseline *baseline, char *out, size_t out_size);

/* Finds the keywords in the script (the first word of each top-level
 * form except the opening line and MEMORY). names is filled with up to
 * max_names words; the number found is returned. */
size_t baseline_script_keywords(const char *script_text,
                                char names[][BASELINE_KEYWORD_SIZE],
                                size_t max_names);

/* Writes the script keywords that no map line mentions into names; returns
 * how many. */
size_t baseline_unmapped_keywords(const Baseline *baseline,
                                  char names[][BASELINE_KEYWORD_SIZE],
                                  size_t max_names);

#endif
