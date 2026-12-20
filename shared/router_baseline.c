#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "eliza.h"
#include "file_util.h"
#include "router_baseline.h"

#define TAB_CHARACTER '\t'
#define MAP_FIELD_COUNT 3
#define MESSAGE_SIZE 320
#define SHOWN_NAME_LENGTH 60
#define SKIPPED_FORM_MEMORY "MEMORY"

#define TRACE_TRYING "trying keyword "
#define TRACE_PRE_RULES "PRE: now using the rules of "
#define TRACE_MATCHED_MARKER " matched: "
#define TRACE_DECOMPOSITION "decomposition "
#define TRACE_NO_KEYWORD "no keyword gave a reply"

static char *copy_string_text(const char *text)
{
    size_t length = strlen(text);
    char *copy = (char *)malloc(length + 1);

    if (copy != NULL) {
        memcpy(copy, text, length + 1);
    }
    return copy;
}

static int starts_with(const char *text, const char *prefix)
{
    return strncmp(text, prefix, strlen(prefix)) == 0;
}

static void copy_bounded(char *destination, size_t destination_size, const char *source)
{
    size_t copy_length = strlen(source);

    if (copy_length >= destination_size) {
        copy_length = destination_size - 1;
    }
    memcpy(destination, source, copy_length);
    destination[copy_length] = '\0';
}

/* ------------------------------------------------------------------ */
/* The map file                                                         */
/* ------------------------------------------------------------------ */

static int parse_map_line(char *line,
                          const char *map_name,
                          int line_number,
                          const IntentTable *table,
                          Baseline *baseline,
                          char *error_text,
                          size_t error_text_size)
{
    char *fields[MAP_FIELD_COUNT];
    char message[MESSAGE_SIZE];
    size_t field_count = 0;
    char *scan = line;
    int intent_index;
    BaselineRule *rule;

    while (1) {
        char *tab;

        if (field_count < MAP_FIELD_COUNT) {
            fields[field_count] = scan;
        }
        field_count++;
        tab = strchr(scan, TAB_CHARACTER);
        if (tab == NULL) {
            break;
        }
        *tab = '\0';
        scan = tab + 1;
    }
    if (field_count != MAP_FIELD_COUNT) {
        sprintf(message, "expected 3 TAB-separated fields (KEYWORD pattern intent), found %lu",
                (unsigned long)field_count);
        file_util_set_error(error_text, error_text_size, map_name, line_number, message);
        return 0;
    }
    intent_index = intent_table_find(table, fields[2]);
    if (intent_index == NOT_FOUND_INDEX) {
        sprintf(message, "unknown intent \"%.*s\"", SHOWN_NAME_LENGTH, fields[2]);
        file_util_set_error(error_text, error_text_size, map_name, line_number, message);
        return 0;
    }
    if (strlen(fields[0]) >= BASELINE_KEYWORD_SIZE || strlen(fields[1]) >= BASELINE_PATTERN_SIZE
        || fields[0][0] == '\0' || fields[1][0] == '\0') {
        file_util_set_error(error_text, error_text_size, map_name, line_number,
                            "keyword or pattern is empty or too long");
        return 0;
    }
    if (baseline->rule_count >= BASELINE_MAX_RULES) {
        file_util_set_error(error_text, error_text_size, map_name, line_number, "too many map lines");
        return 0;
    }
    rule = &baseline->rules[baseline->rule_count];
    strcpy(rule->keyword, fields[0]);
    strcpy(rule->pattern, fields[1]);
    rule->intent_index = (size_t)intent_index;
    baseline->rule_count = baseline->rule_count + 1;
    return 1;
}

int baseline_create(Baseline *baseline,
                    const char *script_text,
                    const char *map_text,
                    const char *map_name,
                    const IntentTable *table,
                    char *error_text,
                    size_t error_text_size)
{
    char *map_copy;
    char *cursor;
    int line_number = 0;
    int none_index = intent_table_find(table, BASELINE_NONE_INTENT);

    memset(baseline, 0, sizeof(*baseline));
    if (none_index == NOT_FOUND_INDEX) {
        file_util_set_error(error_text, error_text_size, map_name, 0, "the intent list needs an intent called none");
        return 0;
    }
    baseline->none_intent_index = (size_t)none_index;
    baseline->script_text = copy_string_text(script_text);
    map_copy = copy_string_text(map_text);
    if (baseline->script_text == NULL || map_copy == NULL) {
        file_util_set_error(error_text, error_text_size, map_name, 0, "out of memory");
        free(map_copy);
        baseline_free(baseline);
        return 0;
    }
    cursor = map_copy;
    while (*cursor != '\0') {
        char *line = cursor;
        char *newline = strchr(cursor, '\n');
        size_t length;

        if (newline != NULL) {
            *newline = '\0';
            cursor = newline + 1;
        } else {
            cursor = cursor + strlen(cursor);
        }
        line_number++;
        length = strlen(line);
        if (length > 0 && line[length - 1] == '\r') {
            line[length - 1] = '\0';
        }
        if (line[0] == '\0' || line[0] == '#') {
            continue;
        }
        if (!parse_map_line(line, map_name, line_number, table, baseline, error_text, error_text_size)) {
            free(map_copy);
            baseline_free(baseline);
            return 0;
        }
    }
    free(map_copy);
    return 1;
}

int baseline_load(Baseline *baseline,
                  const char *script_path,
                  const char *map_path,
                  const IntentTable *table,
                  char *error_text,
                  size_t error_text_size)
{
    char *script_text = file_util_read_all(script_path, error_text, error_text_size);
    char *map_text;
    int created;

    if (script_text == NULL) {
        return 0;
    }
    map_text = file_util_read_all(map_path, error_text, error_text_size);
    if (map_text == NULL) {
        free(script_text);
        return 0;
    }
    created = baseline_create(baseline, script_text, map_text, map_path, table, error_text, error_text_size);
    free(script_text);
    free(map_text);
    return created;
}

void baseline_free(Baseline *baseline)
{
    free(baseline->script_text);
    baseline->script_text = NULL;
    baseline->rule_count = 0;
}

/* ------------------------------------------------------------------ */
/* Running ELIZA and reading its trace                                  */
/* ------------------------------------------------------------------ */

typedef struct {
    char keyword[BASELINE_KEYWORD_SIZE];
    char pattern[BASELINE_PATTERN_SIZE];
    int pattern_found;
    int no_keyword_replied;
} TraceState;

static void trace_line_received(const char *trace_line, void *user_data)
{
    TraceState *state = (TraceState *)user_data;

    if (starts_with(trace_line, TRACE_TRYING)) {
        /* A new keyword starts a new search for its pattern (NEWKEY
         * moves on to the next keyword this way). */
        copy_bounded(state->keyword, sizeof(state->keyword), trace_line + strlen(TRACE_TRYING));
        state->pattern[0] = '\0';
        state->pattern_found = 0;
    } else if (starts_with(trace_line, TRACE_PRE_RULES)) {
        /* PRE rebuilds the text and hands it to another keyword's rules;
         * that keyword and its pattern are what answered. */
        copy_bounded(state->keyword, sizeof(state->keyword), trace_line + strlen(TRACE_PRE_RULES));
        state->pattern[0] = '\0';
        state->pattern_found = 0;
    } else if (starts_with(trace_line, TRACE_DECOMPOSITION)) {
        const char *marker = strstr(trace_line, TRACE_MATCHED_MARKER);

        /* Only the first match counts: a later one belongs to a link
         * target such as WHAT or DIT. */
        if (marker != NULL && !state->pattern_found) {
            copy_bounded(state->pattern, sizeof(state->pattern), marker + strlen(TRACE_MATCHED_MARKER));
            state->pattern_found = 1;
        }
    } else if (starts_with(trace_line, TRACE_NO_KEYWORD)) {
        state->no_keyword_replied = 1;
    }
}

/* The first map line for the keyword whose pattern fits. */
static const BaselineRule *find_rule(const Baseline *baseline, const char *keyword, const char *pattern)
{
    size_t rule_index;

    for (rule_index = 0; rule_index < baseline->rule_count; rule_index++) {
        const BaselineRule *rule = &baseline->rules[rule_index];
        int same_keyword = strcmp(rule->keyword, keyword) == 0;
        int pattern_fits = strcmp(rule->pattern, BASELINE_ANY_PATTERN) == 0
                           || strcmp(rule->pattern, pattern) == 0;

        if (same_keyword && pattern_fits) {
            return rule;
        }
    }
    return NULL;
}

int baseline_intent_for(const Baseline *baseline, const char *keyword, const char *pattern)
{
    const BaselineRule *rule = find_rule(baseline, keyword, pattern);

    if (rule == NULL) {
        return NOT_FOUND_INDEX;
    }
    return (int)rule->intent_index;
}

int baseline_classify_with_engine(const Baseline *baseline,
                                  ElizaEngine *engine,
                                  const char *text,
                                  BaselineResult *result,
                                  char *error_text,
                                  size_t error_text_size)
{
    TraceState state;
    const BaselineRule *rule;
    int replied;

    memset(&state, 0, sizeof(state));
    memset(result, 0, sizeof(*result));
    eliza_set_trace(engine, trace_line_received, &state);
    replied = eliza_respond(engine, text, result->reply, sizeof(result->reply));
    eliza_set_trace(engine, NULL, NULL);
    if (!replied) {
        file_util_set_error(error_text, error_text_size, "eliza", 0, "no reply could be produced");
        return 0;
    }
    result->intent_index = baseline->none_intent_index;
    result->was_mapped = 1;
    if (state.no_keyword_replied || state.keyword[0] == '\0') {
        return 1;
    }
    copy_bounded(result->keyword, sizeof(result->keyword), state.keyword);
    copy_bounded(result->pattern, sizeof(result->pattern), state.pattern);
    rule = find_rule(baseline, state.keyword, state.pattern);
    if (rule == NULL) {
        result->was_mapped = 0;
        return 1;
    }
    result->intent_index = rule->intent_index;
    return 1;
}

int baseline_classify(const Baseline *baseline,
                      const char *text,
                      BaselineResult *result,
                      char *error_text,
                      size_t error_text_size)
{
    ElizaEngine *engine;
    int classified;

    memset(result, 0, sizeof(*result));
    engine = eliza_load_script_from_string(baseline->script_text, "doctor.txt", error_text, error_text_size);
    if (engine == NULL) {
        return 0;
    }
    classified = baseline_classify_with_engine(baseline, engine, text, result, error_text, error_text_size);
    eliza_free(engine);
    return classified;
}

/* ------------------------------------------------------------------ */
/* The keywords of the script                                           */
/* ------------------------------------------------------------------ */

static int is_word_end(char character)
{
    return character == '\0' || character == ' ' || character == '\t' || character == '\n'
           || character == '\r' || character == '(' || character == ')';
}

size_t baseline_script_keywords(const char *script_text,
                                char names[][BASELINE_KEYWORD_SIZE],
                                size_t max_names)
{
    size_t found_count = 0;
    size_t form_number = 0;
    int depth = 0;
    const char *scan = script_text;

    while (*scan != '\0') {
        if (*scan == ';') {
            while (*scan != '\0' && *scan != '\n') {
                scan++;
            }
            continue;
        }
        if (*scan == '(') {
            if (depth == 0) {
                const char *word_start = scan + 1;
                size_t word_length = 0;

                form_number++;
                while (*word_start == ' ' || *word_start == '\t' || *word_start == '\n') {
                    word_start++;
                }
                while (!is_word_end(word_start[word_length])) {
                    word_length++;
                }
                /* The first form is the opening line, not a keyword. */
                if (form_number > 1 && word_length > 0 && word_length < BASELINE_KEYWORD_SIZE
                    && found_count < max_names) {
                    memcpy(names[found_count], word_start, word_length);
                    names[found_count][word_length] = '\0';
                    if (strcmp(names[found_count], SKIPPED_FORM_MEMORY) != 0) {
                        found_count++;
                    }
                }
            }
            depth++;
        } else if (*scan == ')') {
            depth--;
        }
        scan++;
    }
    return found_count;
}

size_t baseline_unmapped_keywords(const Baseline *baseline,
                                  char names[][BASELINE_KEYWORD_SIZE],
                                  size_t max_names)
{
    char script_keywords[BASELINE_MAX_SCRIPT_KEYWORDS][BASELINE_KEYWORD_SIZE];
    size_t script_count = baseline_script_keywords(baseline->script_text, script_keywords,
                                                   BASELINE_MAX_SCRIPT_KEYWORDS);
    size_t unmapped_count = 0;
    size_t keyword_index;

    for (keyword_index = 0; keyword_index < script_count; keyword_index++) {
        size_t rule_index;
        int is_mapped = 0;

        for (rule_index = 0; rule_index < baseline->rule_count; rule_index++) {
            if (strcmp(baseline->rules[rule_index].keyword, script_keywords[keyword_index]) == 0) {
                is_mapped = 1;
                break;
            }
        }
        if (!is_mapped && unmapped_count < max_names) {
            strcpy(names[unmapped_count], script_keywords[keyword_index]);
            unmapped_count++;
        }
    }
    return unmapped_count;
}

void baseline_notice(const Baseline *baseline, char *out, size_t out_size)
{
    char error_text[BASELINE_NOTICE_SIZE];
    ElizaEngine *engine;
    const char *notice;

    if (out_size == 0) {
        return;
    }
    out[0] = '\0';
    engine = eliza_load_script_from_string(baseline->script_text, "script", error_text, sizeof(error_text));
    if (engine == NULL) {
        return;
    }
    notice = eliza_notice(engine);
    if (strlen(notice) < out_size) {
        strcpy(out, notice);
    }
    eliza_free(engine);
}
