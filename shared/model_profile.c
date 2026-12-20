/* Reads models.txt. See model_profile.h. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_profile.h"

#define MAX_PROFILE_FILE_BYTES (64UL * 1024UL)

typedef struct {
    ModelProfile *current;
    int saw_directory;
    int saw_pooling;
    int saw_max_length;
    size_t current_line;
} SectionState;

static void fail(char *error_text, size_t error_text_size, const char *name, size_t line, const char *message)
{
    char text[PROFILE_ERROR_TEXT_SIZE];

    sprintf(text, "%.100s:%lu: expected %.160s", name, (unsigned long)line, message);
    strncpy(error_text, text, error_text_size - 1);
    error_text[error_text_size - 1] = '\0';
}

const char *pooling_name(PoolingMode mode)
{
    if (mode == POOLING_MEAN_NORMALIZE) {
        return "mean_normalize";
    }
    if (mode == POOLING_MEAN) {
        return "mean";
    }
    return "none";
}

static int is_space(char character)
{
    return character == ' ' || character == '\t' || character == '\r';
}

/* Trims white space at both ends of text[0..length) in place; returns the new start. */
static char *trim(char *text, size_t *length)
{
    while (*length > 0 && is_space(text[*length - 1])) {
        *length = *length - 1;
    }
    while (*length > 0 && is_space(text[0])) {
        text = text + 1;
        *length = *length - 1;
    }
    text[*length] = '\0';
    return text;
}

static int copy_text(char *destination, const char *source, size_t source_length)
{
    if (source_length >= PROFILE_TEXT_SIZE) {
        return 0;
    }
    memcpy(destination, source, source_length);
    destination[source_length] = '\0';
    return 1;
}

static int set_prefix(ModelProfile *profile, const char *value, size_t length)
{
    if (length < 2 || value[0] != '"' || value[length - 1] != '"') {
        return 0;
    }
    return copy_text(profile->prefix, value + 1, length - 2);
}

static int set_pooling(ModelProfile *profile, const char *value)
{
    if (strcmp(value, "mean_normalize") == 0) {
        profile->pooling = POOLING_MEAN_NORMALIZE;
        return 1;
    }
    if (strcmp(value, "mean") == 0) {
        profile->pooling = POOLING_MEAN;
        return 1;
    }
    if (strcmp(value, "none") == 0) {
        profile->pooling = POOLING_NONE;
        return 1;
    }
    return 0;
}

static int set_max_length(ModelProfile *profile, const char *value)
{
    char *end = NULL;
    unsigned long number;

    if (value[0] < '0' || value[0] > '9') {
        return 0;
    }
    number = strtoul(value, &end, 10);
    if (*end != '\0' || number < 3 || number > PROFILE_MAX_LENGTH_LIMIT) {
        return 0;
    }
    profile->max_length = number;
    return 1;
}

static int apply_key(SectionState *state,
                     const char *key,
                     char *value,
                     size_t value_length,
                     const char *name,
                     char *error_text,
                     size_t error_text_size)
{
    ModelProfile *profile = state->current;
    size_t line = state->current_line;

    if (profile == NULL) {
        fail(error_text, error_text_size, name, line, "a [name] section before the first setting");
        return 0;
    }
    if (strcmp(key, "directory") == 0) {
        state->saw_directory = copy_text(profile->directory, value, value_length) && value_length > 0;
        if (!state->saw_directory) {
            fail(error_text, error_text_size, name, line, "a directory path of 1 to 255 characters");
            return 0;
        }
        return 1;
    }
    if (strcmp(key, "prefix") == 0) {
        if (!set_prefix(profile, value, value_length)) {
            fail(error_text, error_text_size, name, line, "the prefix in double quotes, e.g. \"query: \"");
            return 0;
        }
        return 1;
    }
    if (strcmp(key, "pooling") == 0) {
        state->saw_pooling = set_pooling(profile, value);
        if (!state->saw_pooling) {
            fail(error_text, error_text_size, name, line, "pooling to be mean_normalize, mean or none");
            return 0;
        }
        return 1;
    }
    if (strcmp(key, "max_length") == 0) {
        state->saw_max_length = set_max_length(profile, value);
        if (!state->saw_max_length) {
            fail(error_text, error_text_size, name, line, "max_length to be a whole number from 3 to 4096");
            return 0;
        }
        return 1;
    }
    fail(error_text, error_text_size, name, line, "a known key (directory, prefix, pooling or max_length)");
    return 0;
}

static int section_is_complete(const SectionState *state)
{
    return state->saw_directory && state->saw_pooling && state->saw_max_length;
}

static int start_section(ProfileTable *table,
                         SectionState *state,
                         const char *section_name,
                         const char *name,
                         char *error_text,
                         size_t error_text_size)
{
    ModelProfile *profile;

    if (state->current != NULL && !section_is_complete(state)) {
        fail(error_text, error_text_size, name, state->current_line,
             "directory, pooling and max_length in the section before this one");
        return 0;
    }
    if (section_name[0] == '\0' || strlen(section_name) >= PROFILE_NAME_SIZE) {
        fail(error_text, error_text_size, name, state->current_line, "a section name of 1 to 31 characters");
        return 0;
    }
    if (profile_table_find(table, section_name) != NULL) {
        fail(error_text, error_text_size, name, state->current_line, "a new section name, not a repeat");
        return 0;
    }
    if (table->count >= PROFILE_MAX_COUNT) {
        fail(error_text, error_text_size, name, state->current_line, "at most 16 sections");
        return 0;
    }
    profile = &table->profiles[table->count];
    memset(profile, 0, sizeof(*profile));
    strcpy(profile->name, section_name);
    table->count = table->count + 1;
    state->current = profile;
    state->saw_directory = 0;
    state->saw_pooling = 0;
    state->saw_max_length = 0;
    return 1;
}

static int handle_line(ProfileTable *table,
                       SectionState *state,
                       char *line_text,
                       const char *name,
                       char *error_text,
                       size_t error_text_size)
{
    size_t length = strlen(line_text);
    char *trimmed = trim(line_text, &length);
    char *equals;
    char *key;
    char *value;
    size_t key_length;
    size_t value_length;

    if (length == 0 || trimmed[0] == ';') {
        return 1;
    }
    if (trimmed[0] == '[') {
        if (trimmed[length - 1] != ']') {
            fail(error_text, error_text_size, name, state->current_line, "a closing ] on the section line");
            return 0;
        }
        trimmed[length - 1] = '\0';
        return start_section(table, state, trimmed + 1, name, error_text, error_text_size);
    }
    equals = strchr(trimmed, '=');
    if (equals == NULL) {
        fail(error_text, error_text_size, name, state->current_line, "key = value, [section] or a ; comment");
        return 0;
    }
    key_length = (size_t)(equals - trimmed);
    key = trim(trimmed, &key_length);
    value_length = strlen(equals + 1);
    value = trim(equals + 1, &value_length);
    return apply_key(state, key, value, value_length, name, error_text, error_text_size);
}

int profile_table_parse(const char *text,
                        size_t length,
                        const char *name,
                        ProfileTable *table,
                        char *error_text,
                        size_t error_text_size)
{
    SectionState state;
    size_t position = 0;
    char line_text[PROFILE_TEXT_SIZE * 2];

    memset(&state, 0, sizeof(state));
    memset(table, 0, sizeof(*table));
    while (position < length) {
        size_t line_length = 0;

        state.current_line = state.current_line + 1;
        while (position < length && text[position] != '\n') {
            if (line_length + 1 >= sizeof(line_text)) {
                fail(error_text, error_text_size, name, state.current_line, "a line shorter than 512 characters");
                return 0;
            }
            line_text[line_length] = text[position];
            line_length = line_length + 1;
            position = position + 1;
        }
        position = position + 1;
        line_text[line_length] = '\0';
        if (!handle_line(table, &state, line_text, name, error_text, error_text_size)) {
            return 0;
        }
    }
    if (state.current != NULL && !section_is_complete(&state)) {
        fail(error_text, error_text_size, name, state.current_line + 1,
             "directory, pooling and max_length in the last section");
        return 0;
    }
    if (table->count == 0) {
        fail(error_text, error_text_size, name, 1, "at least one [name] section");
        return 0;
    }
    return 1;
}

int profile_table_load(const char *path, ProfileTable *table, char *error_text, size_t error_text_size)
{
    FILE *stream = fopen(path, "rb");
    char *text;
    size_t got;
    int parsed;

    if (stream == NULL) {
        sprintf(error_text, "cannot open %.200s (run from the ENCODER folder)", path);
        return 0;
    }
    text = (char *)malloc(MAX_PROFILE_FILE_BYTES + 1);
    if (text == NULL) {
        fclose(stream);
        fail(error_text, error_text_size, path, 1, "enough memory");
        return 0;
    }
    got = fread(text, 1, MAX_PROFILE_FILE_BYTES + 1, stream);
    fclose(stream);
    if (got > MAX_PROFILE_FILE_BYTES) {
        free(text);
        fail(error_text, error_text_size, path, 1, "a profile file under 64 KB");
        return 0;
    }
    parsed = profile_table_parse(text, got, path, table, error_text, error_text_size);
    free(text);
    return parsed;
}

const ModelProfile *profile_table_find(const ProfileTable *table, const char *name)
{
    size_t index;

    for (index = 0; index < table->count; index++) {
        if (strcmp(table->profiles[index].name, name) == 0) {
            return &table->profiles[index];
        }
    }
    return NULL;
}
