#include "text_util.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NUMBER_TEXT_SIZE 32

void text_buffer_init(TextBuffer *buffer, char *storage, size_t capacity)
{
    buffer->data = storage;
    buffer->capacity = capacity;
    buffer->length = 0;
    buffer->was_truncated = 0;
    if (capacity > 0) {
        storage[0] = '\0';
    }
}

void text_buffer_append_char(TextBuffer *buffer, char character)
{
    /* One byte for the character and one for the terminator. */
    size_t room_needed = buffer->length + 2;

    if (room_needed > buffer->capacity) {
        buffer->was_truncated = 1;
        return;
    }
    buffer->data[buffer->length] = character;
    buffer->length = buffer->length + 1;
    buffer->data[buffer->length] = '\0';
}

void text_buffer_append(TextBuffer *buffer, const char *text)
{
    size_t index;
    size_t text_length = strlen(text);

    for (index = 0; index < text_length; index++) {
        text_buffer_append_char(buffer, text[index]);
    }
}

void text_buffer_append_number(TextBuffer *buffer, int number)
{
    char number_text[NUMBER_TEXT_SIZE];

    sprintf(number_text, "%d", number);
    text_buffer_append(buffer, number_text);
}

char *copy_string(const char *text)
{
    size_t byte_count = strlen(text) + 1;
    char *copy = (char *)malloc(byte_count);

    if (copy == NULL) {
        return NULL;
    }
    memcpy(copy, text, byte_count);
    return copy;
}

void uppercase_in_place(char *text)
{
    size_t index;

    for (index = 0; text[index] != '\0'; index++) {
        unsigned char character = (unsigned char)text[index];
        text[index] = (char)toupper(character);
    }
}

int text_is_all_digits(const char *text)
{
    size_t index;

    if (text[0] == '\0') {
        return 0;
    }
    for (index = 0; text[index] != '\0'; index++) {
        unsigned char character = (unsigned char)text[index];
        if (!isdigit(character)) {
            return 0;
        }
    }
    return 1;
}
