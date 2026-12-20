/* Two checks of command-line values that every program of layers 7 and up
 * needs. */
#ifndef OPTION_VALUES_H
#define OPTION_VALUES_H

#define SCRIPT_NAME_MAX_LENGTH 60

/* Reads a whole number from 0 to limit. Returns 0 when value is not one. */
int parse_whole_number(const char *value, unsigned long limit, unsigned long *number);

/* A script name is a folder name: letters, digits, underscore, hyphen. */
int script_name_is_valid(const char *name);

#endif
