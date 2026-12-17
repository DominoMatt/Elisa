/* The turns of a batch file. See probe_batch.h. */

#include "probe_batch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "router_crisis.h"

#define TAB_CHARACTER '\t'
#define COMMENT_CHARACTER '#'
#define TEXT_ESCAPE_CHARACTER '\\'
#define LABEL_SEPARATOR '|'
#define EMPTY_FIELD_MARK "-"
#define BATCH_MAX_FIELDS 4
#define BATCH_FIELD_COUNT_WITH_LABELS 3
#define BATCH_FIELD_COUNT_WITH_NOTE 4   /* labels tag text note: the note is ignored */
#define BATCH_FIELD_COUNT_TEXT_ONLY 1
#define SHOWN_NAME_LENGTH 40
#define MESSAGE_SIZE 200
#define INITIAL_TURN_CAPACITY 64

int batch_text_needs_escape(const char *text)
{
    return text[0] == COMMENT_CHARACTER || text[0] == TEXT_ESCAPE_CHARACTER;
}

void batch_text_unescape(char *text)
{
    if (text[0] == TEXT_ESCAPE_CHARACTER) {
        memmove(text, text + 1, strlen(text));
    }
}

static char *copy_text(const char *text)
{
    size_t length = strlen(text);
    char *copy = (char *)malloc(length + 1);

    if (copy != NULL) {
        memcpy(copy, text, length + 1);
    }
    return copy;
}

/* Moves *cursor to the next line, cuts the line at its newline and drops a
 * trailing CR. Returns the line, or NULL when the text is used up. */
static char *take_line(char **cursor)
{
    char *line = *cursor;
    char *newline;
    size_t length;

    if (line == NULL || *line == '\0') {
        return NULL;
    }
    newline = strchr(line, '\n');
    if (newline != NULL) {
        *newline = '\0';
        *cursor = newline + 1;
    } else {
        *cursor = line + strlen(line);
    }
    length = strlen(line);
    if (length > 0 && line[length - 1] == '\r') {
        line[length - 1] = '\0';
    }
    return line;
}

static int line_is_ignored(const char *line)
{
    const char *scan = line;

    while (*scan == ' ' || *scan == TAB_CHARACTER) {
        scan++;
    }
    return *scan == '\0' || *scan == COMMENT_CHARACTER;
}

/* Cuts line at its TABs. Returns the number of fields found (all of them,
 * even beyond max_fields; only the first max_fields are stored). */
static size_t split_fields(char *line, char **fields, size_t max_fields)
{
    size_t field_count = 0;
    char *scan = line;

    while (1) {
        char *tab;

        if (field_count < max_fields) {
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
    return field_count;
}

static int field_is_left_out(const char *field)
{
    return field[0] == '\0' || strcmp(field, EMPTY_FIELD_MARK) == 0;
}

/* Reads a|b|c into the turn's labels. Returns 0 with the message set. */
static int parse_labels(char *field,
                        const char *file_name,
                        int line_number,
                        const IntentTable *table,
                        BatchTurn *turn,
                        char *error_text,
                        size_t error_text_size)
{
    char message[MESSAGE_SIZE];
    int crisis_index = intent_table_find(table, CRISIS_INTENT_NAME);
    char *label_name = field;
    int has_more_labels = 1;

    turn->label_count = 0;
    while (has_more_labels) {
        char *separator = strchr(label_name, LABEL_SEPARATOR);
        int label_index;
        size_t earlier_index;

        if (separator != NULL) {
            *separator = '\0';
        }
        has_more_labels = separator != NULL;
        if (turn->label_count == ROUTER_MAX_LABELS) {
            sprintf(message, "too many labels: at most %d are allowed (a|b|c|d)", ROUTER_MAX_LABELS);
            file_util_set_error(error_text, error_text_size, file_name, line_number, message);
            return 0;
        }
        label_index = intent_table_find(table, label_name);
        if (label_index == NOT_FOUND_INDEX) {
            sprintf(message, "unknown intent \"%.*s\"", SHOWN_NAME_LENGTH, label_name);
            file_util_set_error(error_text, error_text_size, file_name, line_number, message);
            return 0;
        }
        for (earlier_index = 0; earlier_index < turn->label_count; earlier_index++) {
            if (turn->label_indices[earlier_index] == (size_t)label_index) {
                file_util_set_error(error_text, error_text_size, file_name, line_number,
                                    "the labels must all differ");
                return 0;
            }
        }
        if (label_index == crisis_index && (turn->label_count > 0 || has_more_labels)) {
            file_util_set_error(error_text, error_text_size, file_name, line_number,
                                "crisis may not be one of several labels: a crisis turn has one label");
            return 0;
        }
        turn->label_indices[turn->label_count] = (size_t)label_index;
        turn->label_count = turn->label_count + 1;
        if (has_more_labels) {
            label_name = separator + 1;
        }
    }
    return 1;
}

static int tag_is_valid(const char *tag)
{
    size_t index;

    for (index = 0; tag[index] != '\0'; index++) {
        char character = tag[index];
        int is_letter = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z');
        int is_digit = character >= '0' && character <= '9';

        if (!is_letter && !is_digit && character != '_' && character != '-') {
            return 0;
        }
    }
    return 1;
}

static int parse_tag(const char *field,
                     const char *file_name,
                     int line_number,
                     BatchTurn *turn,
                     char *error_text,
                     size_t error_text_size)
{
    char message[MESSAGE_SIZE];

    turn->tag[0] = '\0';
    if (field_is_left_out(field)) {
        return 1;
    }
    if (strlen(field) >= BATCH_TAG_SIZE || !tag_is_valid(field)) {
        sprintf(message, "the tag \"%.*s\" must be a word of letters, digits, _ and - (at most %d characters)",
                SHOWN_NAME_LENGTH, field, BATCH_TAG_SIZE - 1);
        file_util_set_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    strcpy(turn->tag, field);
    return 1;
}

static int parse_turn_line(char *line,
                           const char *file_name,
                           int line_number,
                           const IntentTable *table,
                           BatchTurn *turn,
                           char *error_text,
                           size_t error_text_size)
{
    char *fields[BATCH_MAX_FIELDS];
    char message[MESSAGE_SIZE];
    size_t field_count = split_fields(line, fields, BATCH_MAX_FIELDS);
    char *text_field;

    turn->label_count = 0;
    turn->tag[0] = '\0';
    turn->text = NULL;
    if (field_count == BATCH_FIELD_COUNT_TEXT_ONLY) {
        text_field = fields[0];
    } else if (field_count == BATCH_FIELD_COUNT_WITH_LABELS || field_count == BATCH_FIELD_COUNT_WITH_NOTE) {
        text_field = fields[2];
        if (!field_is_left_out(fields[0])
            && !parse_labels(fields[0], file_name, line_number, table, turn, error_text, error_text_size)) {
            return 0;
        }
        if (!parse_tag(fields[1], file_name, line_number, turn, error_text, error_text_size)) {
            return 0;
        }
    } else {
        sprintf(message, "expected 1 field (text), 3 TAB-separated fields (labels tag text) or 4 (a note after the text), found %lu",
                (unsigned long)field_count);
        file_util_set_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    batch_text_unescape(text_field);
    if (text_field[0] == '\0') {
        file_util_set_error(error_text, error_text_size, file_name, line_number, "the text is empty");
        return 0;
    }
    turn->text = copy_text(text_field);
    if (turn->text == NULL) {
        file_util_set_error(error_text, error_text_size, file_name, line_number, "out of memory");
        return 0;
    }
    return 1;
}

void batch_turns_free(BatchTurnSet *set)
{
    size_t index;

    for (index = 0; index < set->count; index++) {
        free(set->items[index].text);
    }
    free(set->items);
    set->items = NULL;
    set->count = 0;
}

int batch_turns_parse(const char *text,
                      const char *file_name,
                      const IntentTable *table,
                      BatchTurnSet *set,
                      char *error_text,
                      size_t error_text_size)
{
    char *buffer = copy_text(text);
    char *cursor = buffer;
    char *line;
    int line_number = 0;
    size_t capacity = 0;

    set->items = NULL;
    set->count = 0;
    if (buffer == NULL) {
        file_util_set_error(error_text, error_text_size, file_name, 0, "out of memory");
        return 0;
    }
    while ((line = take_line(&cursor)) != NULL) {
        line_number++;
        if (line_is_ignored(line)) {
            continue;
        }
        if (set->count == capacity) {
            size_t new_capacity = capacity == 0 ? INITIAL_TURN_CAPACITY : capacity * 2;
            BatchTurn *grown = (BatchTurn *)realloc(set->items, new_capacity * sizeof(BatchTurn));

            if (grown == NULL) {
                file_util_set_error(error_text, error_text_size, file_name, line_number, "out of memory");
                batch_turns_free(set);
                free(buffer);
                return 0;
            }
            set->items = grown;
            capacity = new_capacity;
        }
        if (!parse_turn_line(line, file_name, line_number, table, &set->items[set->count], error_text,
                             error_text_size)) {
            batch_turns_free(set);
            free(buffer);
            return 0;
        }
        set->count = set->count + 1;
    }
    free(buffer);
    if (set->count == 0) {
        file_util_set_error(error_text, error_text_size, file_name, 1, "no turns found");
        return 0;
    }
    return 1;
}

int batch_turns_load(const char *path,
                     const IntentTable *table,
                     BatchTurnSet *set,
                     char *error_text,
                     size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    int parsed;

    set->items = NULL;
    set->count = 0;
    if (text == NULL) {
        return 0;
    }
    parsed = batch_turns_parse(text, path, table, set, error_text, error_text_size);
    free(text);
    return parsed;
}

size_t batch_turns_labeled_count(const BatchTurnSet *set)
{
    size_t labeled_count = 0;
    size_t index;

    for (index = 0; index < set->count; index++) {
        if (set->items[index].label_count > 0) {
            labeled_count++;
        }
    }
    return labeled_count;
}

int batch_turn_label_matches(const BatchTurn *turn, size_t predicted_index)
{
    size_t label_index;

    for (label_index = 0; label_index < turn->label_count; label_index++) {
        if (turn->label_indices[label_index] == predicted_index) {
            return 1;
        }
    }
    return 0;
}

void batch_turns_find_conversation_starts(const BatchTurnSet *set, int *starts)
{
    size_t turn_index;

    for (turn_index = 0; turn_index < set->count; turn_index++) {
        int is_first_turn = turn_index == 0;
        int tag_changed = 0;

        if (!is_first_turn) {
            const char *previous_tag = set->items[turn_index - 1].tag;
            const char *this_tag = set->items[turn_index].tag;

            tag_changed = strcmp(previous_tag, this_tag) != 0;
        }
        starts[turn_index] = is_first_turn || tag_changed;
    }
}
