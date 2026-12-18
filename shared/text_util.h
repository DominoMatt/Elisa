/* Small text helpers shared by the engine: a bounded string builder and
 * a C89 replacement for strdup(). */
#ifndef TEXT_UTIL_H
#define TEXT_UTIL_H

#include <stddef.h>

/* Appends never write past the capacity; text that does not fit is cut
 * off and was_truncated is set. The buffer is always NUL-terminated. */
typedef struct TextBuffer {
    char *data;
    size_t capacity;
    size_t length;
    int was_truncated;
} TextBuffer;

void text_buffer_init(TextBuffer *buffer, char *storage, size_t capacity);
void text_buffer_append(TextBuffer *buffer, const char *text);
void text_buffer_append_char(TextBuffer *buffer, char character);
void text_buffer_append_number(TextBuffer *buffer, int number);

/* Returns a malloc'd copy, or NULL when memory runs out. */
char *copy_string(const char *text);

void uppercase_in_place(char *text);

/* Returns 1 when text is a non-empty run of decimal digits. */
int text_is_all_digits(const char *text);

#endif
