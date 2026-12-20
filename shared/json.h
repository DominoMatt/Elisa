/* A small JSON parser: enough for the safetensors header and the
 * config.json files. It reads the whole text into a tree of values.
 *
 * Supported: objects, arrays, strings (with \" \\ \/ \b \f \n \r \t and
 * \uXXXX escapes, surrogate pairs included, stored as UTF-8), numbers,
 * true, false and null. Nesting deeper than JSON_MAX_DEPTH is refused so
 * a hostile file cannot overflow the stack. Anything after the one top
 * value (other than white space) is an error.
 *
 * Errors read "name:line:column: expected ..." like the rest of Elisa
 * (the name is whatever the caller passes, usually the file name).
 *
 * Numbers are stored as double. Integers up to 2^53 are exact, which is
 * far more than the offsets in a safetensors file need here. */
#ifndef JSON_H
#define JSON_H

#include <stddef.h>

#define JSON_MAX_DEPTH 64
#define JSON_ERROR_TEXT_SIZE 256

typedef enum {
    JSON_NULL,
    JSON_BOOLEAN,
    JSON_NUMBER,
    JSON_STRING,
    JSON_ARRAY,
    JSON_OBJECT
} JsonType;

typedef struct JsonValue JsonValue;

struct JsonValue {
    JsonType type;
    int boolean;          /* JSON_BOOLEAN: 0 or 1 */
    double number;        /* JSON_NUMBER */
    char *string;         /* JSON_STRING: NUL-terminated UTF-8 */
    size_t count;         /* JSON_ARRAY and JSON_OBJECT: number of items */
    JsonValue *items;     /* the array elements, or the object values */
    char **keys;          /* JSON_OBJECT only: keys[i] names items[i] */
};

/* Parses text (length bytes, no NUL needed). Returns NULL on failure and
 * writes the message to error_text. Free the result with json_free. */
JsonValue *json_parse(const char *text,
                      size_t length,
                      const char *name,
                      char *error_text,
                      size_t error_text_size);

void json_free(JsonValue *value);

/* The value stored under key in an object, or NULL (also when value is
 * not an object). With duplicate keys the first one wins. */
const JsonValue *json_object_get(const JsonValue *object, const char *key);

#endif
