/* See option_values.h. */
#include "option_values.h"

#include <stdlib.h>
#include <string.h>

int parse_whole_number(const char *value, unsigned long limit, unsigned long *number)
{
    char *end = NULL;
    unsigned long parsed;

    if (value[0] < '0' || value[0] > '9') {
        return 0;
    }
    parsed = strtoul(value, &end, 10);
    if (*end != '\0' || parsed > limit) {
        return 0;
    }
    *number = parsed;
    return 1;
}

/* A script name is a folder name: letters, digits, underscore, hyphen. */
int script_name_is_valid(const char *name)
{
    size_t index;
    size_t length = strlen(name);

    if (length == 0 || length > SCRIPT_NAME_MAX_LENGTH) {
        return 0;
    }
    for (index = 0; index < length; index++) {
        char character = name[index];
        int is_letter = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z');
        int is_digit = character >= '0' && character <= '9';

        if (!is_letter && !is_digit && character != '_' && character != '-') {
            return 0;
        }
    }
    return 1;
}
