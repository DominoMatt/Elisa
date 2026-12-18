#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"

#define READ_CHUNK_SIZE 4096
#define ERROR_WORK_BUFFER_SIZE 1024
#define ERROR_NAME_MAX_LENGTH 200
#define ERROR_MESSAGE_MAX_LENGTH 600

static void copy_text_bounded(char *destination, size_t destination_size, const char *source)
{
    size_t source_length;
    size_t copy_length;

    if (destination_size == 0) {
        return;
    }
    source_length = strlen(source);
    copy_length = source_length;
    if (copy_length > destination_size - 1) {
        copy_length = destination_size - 1;
    }
    memcpy(destination, source, copy_length);
    destination[copy_length] = '\0';
}

char *file_util_read_all(const char *path, char *error_text, size_t error_text_size)
{
    FILE *file = fopen(path, "rb");
    char *buffer;
    size_t buffer_size = READ_CHUNK_SIZE;
    size_t used_size = 0;
    char message[ERROR_WORK_BUFFER_SIZE];

    if (file == NULL) {
        sprintf(message, "cannot open %.200s", path);
        copy_text_bounded(error_text, error_text_size, message);
        return NULL;
    }
    buffer = (char *)malloc(buffer_size);
    if (buffer == NULL) {
        fclose(file);
        copy_text_bounded(error_text, error_text_size, "out of memory");
        return NULL;
    }
    for (;;) {
        size_t bytes_read;
        size_t free_size = buffer_size - used_size - 1;

        bytes_read = fread(buffer + used_size, 1, free_size, file);
        used_size = used_size + bytes_read;
        if (bytes_read < free_size) {
            break;
        }
        buffer_size = buffer_size * 2;
        {
            char *bigger_buffer = (char *)realloc(buffer, buffer_size);

            if (bigger_buffer == NULL) {
                free(buffer);
                fclose(file);
                copy_text_bounded(error_text, error_text_size, "out of memory");
                return NULL;
            }
            buffer = bigger_buffer;
        }
    }
    buffer[used_size] = '\0';
    fclose(file);
    return buffer;
}

int file_util_next_line(const char *text, size_t *position, char *line, size_t line_size)
{
    size_t read_index = *position;
    size_t write_index = 0;

    if (text[read_index] == '\0') {
        return 0;
    }
    while (text[read_index] != '\0' && text[read_index] != '\n') {
        if (write_index + 1 < line_size) {
            line[write_index] = text[read_index];
            write_index = write_index + 1;
        }
        read_index = read_index + 1;
    }
    if (text[read_index] == '\n') {
        read_index = read_index + 1;
    }
    if (write_index > 0 && line[write_index - 1] == '\r') {
        write_index = write_index - 1;
    }
    line[write_index] = '\0';
    *position = read_index;
    return 1;
}

void file_util_strip_comment(char *line)
{
    char *comment_start = strchr(line, ';');

    if (comment_start != NULL) {
        *comment_start = '\0';
    }
}

char *file_util_trim(char *line)
{
    size_t length = strlen(line);
    char *first_character = line;

    while (length > 0 && isspace((unsigned char)line[length - 1])) {
        line[length - 1] = '\0';
        length = length - 1;
    }
    while (*first_character != '\0' && isspace((unsigned char)*first_character)) {
        first_character = first_character + 1;
    }
    return first_character;
}

int file_util_parse_double(const char *token, double *value)
{
    char *end_of_number;
    double parsed_value;
    double difference_with_itself;

    if (token[0] == '\0') {
        return 0;
    }
    errno = 0;
    parsed_value = strtod(token, &end_of_number);
    if (*end_of_number != '\0') {
        return 0;
    }
    if (errno != 0) {
        return 0;
    }
    /* inf and nan give nan here; every finite number gives 0. */
    difference_with_itself = parsed_value - parsed_value;
    if (difference_with_itself != 0.0) {
        return 0;
    }
    *value = parsed_value;
    return 1;
}

void file_util_set_error(char *error_text,
                         size_t error_text_size,
                         const char *name,
                         int line_number,
                         const char *message)
{
    char work_buffer[ERROR_WORK_BUFFER_SIZE];

    sprintf(work_buffer, "%.*s:%d: %.*s",
            ERROR_NAME_MAX_LENGTH, name, line_number,
            ERROR_MESSAGE_MAX_LENGTH, message);
    copy_text_bounded(error_text, error_text_size, work_buffer);
}
