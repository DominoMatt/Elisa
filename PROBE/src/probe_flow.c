/* See probe_flow.h. */
#include "probe_flow.h"

#include <stdio.h>
#include <string.h>

#include "router_data.h"

#define FLOW_CUES_FILE "farewell_cues.txt"
#define FLOW_REPLIES_FILE "flow_replies.txt"
#define GUARD_FOLDER_NAME "guard"
#define FLOW_LINE_SIZE 512
#define FLOW_PATH_SIZE 512
#define FLOW_COMMENT_START '#'
#define FLOW_FIELD_SEPARATOR '\t'
#define FLOW_KEY_WELCOME_BACK "welcome_back"
#define FLOW_KEY_WELCOME_BACK_PREFIX "welcome_back_prefix"
#define FLOW_KEY_HELLO_AGAIN "hello_again"
#define FLOW_LOWER_TEXT_SIZE 1024
#define FLOW_DETAIL_SEPARATOR "; "

static void strip_line_end(char *line)
{
    size_t length = strlen(line);

    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r')) {
        length--;
    }
    line[length] = '\0';
}

static char lowercase_letter(char letter)
{
    if (letter >= 'A' && letter <= 'Z') {
        return (char)(letter - 'A' + 'a');
    }
    return letter;
}

static int is_word_character(char letter)
{
    int is_letter = letter >= 'a' && letter <= 'z';
    int is_digit = letter >= '0' && letter <= '9';
    int is_apostrophe = letter == '\'';

    return is_letter || is_digit || is_apostrophe;
}

/* Lowercase; every other character becomes a space; one space at each end. */
static void normalise_text(const char *text, char *out, size_t out_size)
{
    size_t index = 0;

    out[index] = ' ';
    index++;
    while (*text != '\0' && index + 2 < out_size) {
        char letter = lowercase_letter(*text);

        if (!is_word_character(letter)) {
            letter = ' ';
        }
        out[index] = letter;
        index++;
        text++;
    }
    out[index] = ' ';
    index++;
    out[index] = '\0';
}

static void load_cues(const char *data_directory, ProbeFlowData *data)
{
    char folder[FLOW_PATH_SIZE];
    char path[FLOW_PATH_SIZE];
    char line[FLOW_LINE_SIZE];
    FILE *file;

    if (!router_join_path(folder, sizeof(folder), data_directory, GUARD_FOLDER_NAME)
        || !router_join_path(path, sizeof(path), folder, FLOW_CUES_FILE)) {
        return;
    }
    file = fopen(path, "r");
    if (file == NULL) {
        return;
    }
    while (data->cue_count < FLOW_MAX_CUES && fgets(line, sizeof(line), file) != NULL) {
        char cue_text[FLOW_CUE_SIZE];

        strip_line_end(line);
        if (line[0] == '\0' || line[0] == FLOW_COMMENT_START) {
            continue;
        }
        /* the same normalisation as the turn text, so "I'm off" and "i'm  off" are one cue */
        normalise_text(line, cue_text, sizeof(cue_text));
        strcpy(data->cues[data->cue_count], cue_text);
        data->cue_count++;
    }
    fclose(file);
}

static void store_text(char *target, const char *value)
{
    strncpy(target, value, FLOW_TEXT_SIZE - 1);
    target[FLOW_TEXT_SIZE - 1] = '\0';
}

static void load_reply_texts(const char *data_directory, const char *script_name, ProbeFlowData *data)
{
    char folder[FLOW_PATH_SIZE];
    char path[FLOW_PATH_SIZE];
    char line[FLOW_LINE_SIZE];
    FILE *file;

    if (!router_join_path(folder, sizeof(folder), data_directory, script_name)
        || !router_join_path(path, sizeof(path), folder, FLOW_REPLIES_FILE)) {
        return;
    }
    file = fopen(path, "r");
    if (file == NULL) {
        return;
    }
    while (fgets(line, sizeof(line), file) != NULL) {
        char *separator;
        const char *value;

        strip_line_end(line);
        if (line[0] == '\0' || line[0] == FLOW_COMMENT_START) {
            continue;
        }
        separator = strchr(line, FLOW_FIELD_SEPARATOR);
        if (separator == NULL) {
            continue;
        }
        *separator = '\0';
        value = separator + 1;
        if (strcmp(line, FLOW_KEY_WELCOME_BACK) == 0) {
            store_text(data->welcome_back, value);
            data->has_welcome_back = 1;
        } else if (strcmp(line, FLOW_KEY_WELCOME_BACK_PREFIX) == 0) {
            store_text(data->welcome_back_prefix, value);
            data->has_welcome_back_prefix = 1;
        } else if (strcmp(line, FLOW_KEY_HELLO_AGAIN) == 0) {
            store_text(data->hello_again, value);
            data->has_hello_again = 1;
        }
    }
    fclose(file);
}

void probe_flow_load(const char *data_directory, const char *script_name, ProbeFlowData *data)
{
    memset(data, 0, sizeof(*data));
    load_cues(data_directory, data);
    load_reply_texts(data_directory, script_name, data);
}

int probe_flow_has_farewell_cue(const ProbeFlowData *data, const char *text)
{
    char normalised[FLOW_LOWER_TEXT_SIZE];
    size_t cue_index;

    normalise_text(text, normalised, sizeof(normalised));
    for (cue_index = 0; cue_index < data->cue_count; cue_index++) {
        if (strstr(normalised, data->cues[cue_index]) != NULL) {
            return 1;
        }
    }
    return 0;
}

int probe_flow_reply_was_recent(const ProbeFlowState *state, const char *reply_text)
{
    size_t recent_index;

    for (recent_index = 0; recent_index < state->recent_count; recent_index++) {
        if (strcmp(state->recent_replies[recent_index], reply_text) == 0) {
            return 1;
        }
    }
    return 0;
}

void probe_flow_remember_reply(ProbeFlowState *state, const char *reply_text)
{
    size_t shift_index;

    if (state->recent_count >= FLOW_REPEAT_WINDOW) {
        for (shift_index = 1; shift_index < state->recent_count; shift_index++) {
            strcpy(state->recent_replies[shift_index - 1], state->recent_replies[shift_index]);
        }
        state->recent_count--;
    }
    strncpy(state->recent_replies[state->recent_count], reply_text, REPLY_TEXT_SIZE - 1);
    state->recent_replies[state->recent_count][REPLY_TEXT_SIZE - 1] = '\0';
    state->recent_count++;
}

void probe_flow_append_detail(ReplyResult *reply, const char *note)
{
    size_t detail_length = strlen(reply->detail);
    size_t separator_length = 0;
    size_t room;

    if (detail_length > 0) {
        separator_length = strlen(FLOW_DETAIL_SEPARATOR);
    }
    if (detail_length + separator_length + 1 >= REPLY_DETAIL_SIZE) {
        return;
    }
    room = REPLY_DETAIL_SIZE - detail_length - separator_length - 1;
    if (separator_length > 0) {
        strcat(reply->detail, FLOW_DETAIL_SEPARATOR);
    }
    strncat(reply->detail, note, room);
}

int probe_flow_prefix_reply(ReplyResult *reply, const char *prefix)
{
    size_t prefix_length = strlen(prefix);
    size_t text_length = strlen(reply->text);

    if (prefix_length + text_length + 1 > REPLY_TEXT_SIZE) {
        return 0;
    }
    memmove(reply->text + prefix_length, reply->text, text_length + 1);
    memcpy(reply->text, prefix, prefix_length);
    return 1;
}
