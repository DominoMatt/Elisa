/* Small helpers shared by the weights loader and the dataset loader:
 * reading a file, walking its lines, parsing numbers, building
 * "file:line: expected ..." messages. */
#ifndef FILE_UTIL_H
#define FILE_UTIL_H

#include <stddef.h>

#define FILE_UTIL_LINE_SIZE 1024

/* Reads a whole file into a new NUL-terminated buffer (free() it).
 * On failure returns NULL and writes "cannot open PATH" to error_text. */
char *file_util_read_all(const char *path, char *error_text, size_t error_text_size);

/* Copies the line starting at *position into line (without the newline
 * and any trailing CR; longer lines are cut off) and moves *position to
 * the next line. Returns 0 when no lines are left. */
int file_util_next_line(const char *text, size_t *position, char *line, size_t line_size);

/* Cuts the line at the first ';' (comment start). */
void file_util_strip_comment(char *line);

/* Removes trailing white space in place and returns the first
 * non-white-space character. */
char *file_util_trim(char *line);

/* Parses one whole token as a finite number. Returns 1 on success. */
int file_util_parse_double(const char *token, double *value);

/* Writes "name:line: message" (cut to fit) into error_text. */
void file_util_set_error(char *error_text,
                         size_t error_text_size,
                         const char *name,
                         int line_number,
                         const char *message);

#endif
