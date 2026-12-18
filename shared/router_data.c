#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "router_crisis.h"
#include "router_data.h"

#define TAB_CHARACTER '\t'
#define COMMENT_CHARACTER '#'
#define INTENT_FIELD_COUNT 4
#define EXAMPLE_FIELD_COUNT 3
#define LABEL_SEPARATOR '|'
#define MAX_FIELDS 8
#define MESSAGE_SIZE 320
#define SHOWN_NAME_LENGTH 60

static const char *const ORIGIN_NAMES[INTENT_ORIGIN_COUNT] = {"guard", "script"};
static const char *const TAG_NAMES[EXAMPLE_TAG_COUNT] = {"plain", "nokey", "trap", "adversarial"};

const char *intent_origin_name(IntentOrigin origin)
{
    return ORIGIN_NAMES[origin];
}

const char *example_tag_name(ExampleTag tag)
{
    return TAG_NAMES[tag];
}

int example_tag_from_name(const char *name)
{
    int index;

    for (index = 0; index < EXAMPLE_TAG_COUNT; index++) {
        if (strcmp(name, TAG_NAMES[index]) == 0) {
            return index;
        }
    }
    return NOT_FOUND_INDEX;
}

int intent_table_find(const IntentTable *table, const char *name)
{
    size_t index;

    for (index = 0; index < table->count; index++) {
        if (strcmp(table->intents[index].name, name) == 0) {
            return (int)index;
        }
    }
    return NOT_FOUND_INDEX;
}

/* Copies text into a writable buffer so lines can be cut in place. */
static char *copy_text(const char *text)
{
    size_t length = strlen(text);
    char *copy = (char *)malloc(length + 1);

    if (copy != NULL) {
        memcpy(copy, text, length + 1);
    }
    return copy;
}

/* Moves *cursor to the next line, cuts the line at its newline and drops
 * a trailing CR. Returns the line, or NULL when the text is used up. */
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

static void set_line_error(char *error_text,
                           size_t error_text_size,
                           const char *file_name,
                           int line_number,
                           const char *message)
{
    file_util_set_error(error_text, error_text_size, file_name, line_number, message);
}

static int name_is_valid(const char *name)
{
    size_t index;
    size_t length = strlen(name);

    if (length == 0 || length >= INTENT_NAME_SIZE) {
        return 0;
    }
    for (index = 0; index < length; index++) {
        char character = name[index];
        int is_lower = character >= 'a' && character <= 'z';
        int is_digit = character >= '0' && character <= '9';

        if (!is_lower && !is_digit && character != '_') {
            return 0;
        }
    }
    return 1;
}

static int copy_field(char *destination, size_t destination_size, const char *field)
{
    size_t length = strlen(field);

    if (length >= destination_size) {
        return 0;
    }
    memcpy(destination, field, length + 1);
    return 1;
}

/* Parses one intents.txt line into table->intents[table->count]. */
static int parse_intent_line(char *line,
                             const char *file_name,
                             int line_number,
                             IntentTable *table,
                             char *error_text,
                             size_t error_text_size)
{
    char *fields[MAX_FIELDS];
    char message[MESSAGE_SIZE];
    size_t field_count = split_fields(line, fields, MAX_FIELDS);
    Intent *intent = &table->intents[table->count];

    if (field_count != INTENT_FIELD_COUNT) {
        sprintf(message, "expected 4 TAB-separated fields (name origin keywords description), found %lu",
                (unsigned long)field_count);
        set_line_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    if (!name_is_valid(fields[0])) {
        sprintf(message, "intent name \"%.*s\" must be 1 to %d lowercase letters, digits or underscores",
                SHOWN_NAME_LENGTH, fields[0], INTENT_NAME_SIZE - 1);
        set_line_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    if (intent_table_find(table, fields[0]) != NOT_FOUND_INDEX) {
        sprintf(message, "intent \"%s\" is defined twice", fields[0]);
        set_line_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    if (strcmp(fields[1], ORIGIN_NAMES[INTENT_ORIGIN_GUARD]) == 0) {
        intent->origin = INTENT_ORIGIN_GUARD;
    } else if (strcmp(fields[1], ORIGIN_NAMES[INTENT_ORIGIN_SCRIPT]) == 0) {
        intent->origin = INTENT_ORIGIN_SCRIPT;
    } else {
        sprintf(message, "expected origin guard or script, found \"%.*s\"", SHOWN_NAME_LENGTH, fields[1]);
        set_line_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    if (!copy_field(intent->name, sizeof(intent->name), fields[0])
        || !copy_field(intent->keywords, sizeof(intent->keywords), fields[2])
        || !copy_field(intent->description, sizeof(intent->description), fields[3])) {
        set_line_error(error_text, error_text_size, file_name, line_number, "a field is too long");
        return 0;
    }
    table->count = table->count + 1;
    return 1;
}

int intent_table_parse(const char *text,
                       const char *file_name,
                       IntentTable *table,
                       char *error_text,
                       size_t error_text_size)
{
    char *buffer = copy_text(text);
    char *cursor = buffer;
    char *line;
    int line_number = 0;

    table->count = 0;
    if (buffer == NULL) {
        file_util_set_error(error_text, error_text_size, file_name, 0, "out of memory");
        return 0;
    }
    while ((line = take_line(&cursor)) != NULL) {
        line_number++;
        if (line_is_ignored(line)) {
            continue;
        }
        if (table->count >= ROUTER_MAX_INTENTS) {
            set_line_error(error_text, error_text_size, file_name, line_number, "too many intents");
            free(buffer);
            return 0;
        }
        if (!parse_intent_line(line, file_name, line_number, table, error_text, error_text_size)) {
            free(buffer);
            return 0;
        }
    }
    free(buffer);
    if (table->count == 0) {
        set_line_error(error_text, error_text_size, file_name, 1, "no intents found");
        return 0;
    }
    return 1;
}

int intent_table_load(const char *path, IntentTable *table, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    int parsed;

    if (text == NULL) {
        return 0;
    }
    parsed = intent_table_parse(text, path, table, error_text, error_text_size);
    free(text);
    return parsed;
}

void example_set_free(ExampleSet *set)
{
    size_t index;

    for (index = 0; index < set->count; index++) {
        free(set->items[index].text);
    }
    free(set->items);
    set->items = NULL;
    set->count = 0;
}

int example_label_matches(const Example *example, size_t predicted_index)
{
    size_t label_index;

    for (label_index = 0; label_index < example->label_count; label_index++) {
        if (example->intent_indices[label_index] == predicted_index) {
            return 1;
        }
    }
    return 0;
}

/* Reads the intent field: one label, or a|b|c when allowed. Fills example's
 * intent_index, intent_indices and label_count. Returns 0 with an error
 * message set. */
static int parse_intent_labels(char *field,
                               const char *file_name,
                               int line_number,
                               const IntentTable *table,
                               int allow_several_labels,
                               Example *example,
                               char *error_text,
                               size_t error_text_size)
{
    char message[MESSAGE_SIZE];
    int crisis_index = intent_table_find(table, CRISIS_INTENT_NAME);
    char *label_name = field;
    int has_more_labels = 1;

    example->label_count = 0;
    if (!allow_several_labels && strchr(field, LABEL_SEPARATOR) != NULL) {
        set_line_error(error_text, error_text_size, file_name, line_number,
                       "several labels (a|b) are only allowed in a test set; a training line has one label");
        return 0;
    }
    while (has_more_labels) {
        char *separator = strchr(label_name, LABEL_SEPARATOR);
        int label_index;
        size_t earlier_index;

        if (separator != NULL) {
            *separator = '\0';
        }
        has_more_labels = separator != NULL;
        if (example->label_count == ROUTER_MAX_LABELS) {
            sprintf(message, "too many labels: at most %d are allowed (a|b|c|d)", ROUTER_MAX_LABELS);
            set_line_error(error_text, error_text_size, file_name, line_number, message);
            return 0;
        }
        label_index = intent_table_find(table, label_name);
        if (label_index == NOT_FOUND_INDEX) {
            sprintf(message, "unknown intent \"%.*s\"", SHOWN_NAME_LENGTH, label_name);
            set_line_error(error_text, error_text_size, file_name, line_number, message);
            return 0;
        }
        for (earlier_index = 0; earlier_index < example->label_count; earlier_index++) {
            if (example->intent_indices[earlier_index] == (size_t)label_index) {
                set_line_error(error_text, error_text_size, file_name, line_number,
                               "the labels must all differ");
                return 0;
            }
        }
        if (label_index == crisis_index && (example->label_count > 0 || has_more_labels)) {
            set_line_error(error_text, error_text_size, file_name, line_number,
                           "crisis may not be one of several labels: a crisis turn has one label");
            return 0;
        }
        example->intent_indices[example->label_count] = (size_t)label_index;
        example->label_count = example->label_count + 1;
        if (has_more_labels) {
            label_name = separator + 1;
        }
    }
    example->intent_index = example->intent_indices[0];
    return 1;
}

static int parse_example_line(char *line,
                              const char *file_name,
                              int line_number,
                              const IntentTable *table,
                              int allow_several_labels,
                              Example *example,
                              char *error_text,
                              size_t error_text_size)
{
    char *fields[MAX_FIELDS];
    char message[MESSAGE_SIZE];
    size_t field_count = split_fields(line, fields, MAX_FIELDS);
    int tag_index;

    if (field_count != EXAMPLE_FIELD_COUNT) {
        sprintf(message, "expected 3 TAB-separated fields (intent tag text), found %lu",
                (unsigned long)field_count);
        set_line_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    if (!parse_intent_labels(fields[0], file_name, line_number, table, allow_several_labels, example,
                             error_text, error_text_size)) {
        return 0;
    }
    tag_index = example_tag_from_name(fields[1]);
    if (tag_index == NOT_FOUND_INDEX) {
        sprintf(message, "unknown tag \"%.*s\" (expected plain, nokey, trap or adversarial)",
                SHOWN_NAME_LENGTH, fields[1]);
        set_line_error(error_text, error_text_size, file_name, line_number, message);
        return 0;
    }
    if (fields[2][0] == '\0') {
        set_line_error(error_text, error_text_size, file_name, line_number, "the text is empty");
        return 0;
    }
    example->tag = (ExampleTag)tag_index;
    example->text = copy_text(fields[2]);
    if (example->text == NULL) {
        set_line_error(error_text, error_text_size, file_name, line_number, "out of memory");
        return 0;
    }
    return 1;
}

int example_set_parse(const char *text,
                      const char *file_name,
                      const IntentTable *table,
                      int allow_several_labels,
                      ExampleSet *set,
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
            size_t new_capacity = capacity == 0 ? 64 : capacity * 2;
            Example *grown = (Example *)realloc(set->items, new_capacity * sizeof(Example));

            if (grown == NULL) {
                set_line_error(error_text, error_text_size, file_name, line_number, "out of memory");
                example_set_free(set);
                free(buffer);
                return 0;
            }
            set->items = grown;
            capacity = new_capacity;
        }
        if (!parse_example_line(line, file_name, line_number, table, allow_several_labels, &set->items[set->count],
                                error_text, error_text_size)) {
            example_set_free(set);
            free(buffer);
            return 0;
        }
        set->count = set->count + 1;
    }
    free(buffer);
    if (set->count == 0) {
        set_line_error(error_text, error_text_size, file_name, 1, "no examples found");
        return 0;
    }
    return 1;
}

int example_set_load(const char *path,
                     const IntentTable *table,
                     int allow_several_labels,
                     ExampleSet *set,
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
    parsed = example_set_parse(text, path, table, allow_several_labels, set, error_text, error_text_size);
    free(text);
    return parsed;
}

int router_join_path(char *out, size_t out_size, const char *directory, const char *file_name)
{
    size_t directory_length = strlen(directory);
    size_t file_length = strlen(file_name);
    size_t needed = directory_length + 1 + file_length + 1;

    if (needed > out_size) {
        return 0;
    }
    memcpy(out, directory, directory_length);
    out[directory_length] = '/';
    memcpy(out + directory_length + 1, file_name, file_length + 1);
    return 1;
}

static void copy_message(char *error_text, size_t error_text_size, const char *message)
{
    size_t copy_length = strlen(message);

    if (copy_length >= error_text_size) {
        copy_length = error_text_size - 1;
    }
    memcpy(error_text, message, copy_length);
    error_text[copy_length] = '\0';
}

static int tier_has_only_origin(const IntentTable *table,
                                IntentOrigin origin,
                                const char *path,
                                char *error_text,
                                size_t error_text_size)
{
    size_t index;

    for (index = 0; index < table->count; index++) {
        if (table->intents[index].origin != origin) {
            char message[MESSAGE_SIZE];

            sprintf(message, "%.200s: intent \"%s\" must have origin %s in this folder", path,
                    table->intents[index].name, intent_origin_name(origin));
            copy_message(error_text, error_text_size, message);
            return 0;
        }
    }
    return 1;
}

int intent_table_load_tiers(const char *guard_path,
                            const char *script_path,
                            IntentTable *table,
                            char *error_text,
                            size_t error_text_size)
{
    IntentTable *guard_table = (IntentTable *)malloc(sizeof(IntentTable));
    IntentTable *script_table = (IntentTable *)malloc(sizeof(IntentTable));
    size_t index;
    int succeeded = 0;

    table->count = 0;
    if (guard_table == NULL || script_table == NULL) {
        file_util_set_error(error_text, error_text_size, guard_path, 0, "out of memory");
        goto cleanup;
    }
    if (!intent_table_load(guard_path, guard_table, error_text, error_text_size)
        || !intent_table_load(script_path, script_table, error_text, error_text_size)) {
        goto cleanup;
    }
    if (!tier_has_only_origin(guard_table, INTENT_ORIGIN_GUARD, guard_path, error_text, error_text_size)
        || !tier_has_only_origin(script_table, INTENT_ORIGIN_SCRIPT, script_path, error_text, error_text_size)) {
        goto cleanup;
    }
    if (guard_table->count + script_table->count > ROUTER_MAX_INTENTS) {
        file_util_set_error(error_text, error_text_size, script_path, 0, "too many intents in both folders together");
        goto cleanup;
    }
    for (index = 0; index < script_table->count; index++) {
        if (intent_table_find(guard_table, script_table->intents[index].name) != NOT_FOUND_INDEX) {
            char message[MESSAGE_SIZE];

            sprintf(message, "intent \"%s\" is defined in both %.100s and %.100s",
                    script_table->intents[index].name, guard_path, script_path);
            file_util_set_error(error_text, error_text_size, script_path, 0, message);
            goto cleanup;
        }
    }
    for (index = 0; index < guard_table->count; index++) {
        table->intents[table->count] = guard_table->intents[index];
        table->count = table->count + 1;
    }
    for (index = 0; index < script_table->count; index++) {
        table->intents[table->count] = script_table->intents[index];
        table->count = table->count + 1;
    }
    succeeded = 1;

cleanup:
    free(guard_table);
    free(script_table);
    return succeeded;
}

int example_set_load_tiers(const char *guard_path,
                           const char *script_path,
                           const IntentTable *table,
                           int allow_several_labels,
                           ExampleSet *set,
                           char *error_text,
                           size_t error_text_size)
{
    ExampleSet guard_set;
    ExampleSet script_set;
    Example *items;

    set->items = NULL;
    set->count = 0;
    if (!example_set_load(guard_path, table, allow_several_labels, &guard_set, error_text, error_text_size)) {
        return 0;
    }
    if (!example_set_load(script_path, table, allow_several_labels, &script_set, error_text, error_text_size)) {
        example_set_free(&guard_set);
        return 0;
    }
    items = (Example *)malloc((guard_set.count + script_set.count) * sizeof(Example));
    if (items == NULL) {
        file_util_set_error(error_text, error_text_size, guard_path, 0, "out of memory");
        example_set_free(&guard_set);
        example_set_free(&script_set);
        return 0;
    }
    /* The example structs (and the text they own) move to the new array. */
    memcpy(items, guard_set.items, guard_set.count * sizeof(Example));
    memcpy(items + guard_set.count, script_set.items, script_set.count * sizeof(Example));
    set->items = items;
    set->count = guard_set.count + script_set.count;
    free(guard_set.items);
    free(script_set.items);
    return 1;
}
