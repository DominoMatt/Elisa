/* A small JSON parser. See json.h. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "utf8.h"

#define HEX_DIGITS_IN_UNICODE_ESCAPE 4
#define HIGH_SURROGATE_FIRST 0xD800UL
#define HIGH_SURROGATE_LAST 0xDBFFUL
#define LOW_SURROGATE_FIRST 0xDC00UL
#define LOW_SURROGATE_LAST 0xDFFFUL
#define SURROGATE_PAIR_BASE 0x10000UL
#define SURROGATE_BITS 10
#define INITIAL_STRING_CAPACITY 32
#define INITIAL_CONTAINER_CAPACITY 4
#define NUMBER_TEXT_SIZE 64

typedef struct {
    const char *text;
    size_t length;
    size_t position;
    const char *name;
    char *error_text;
    size_t error_text_size;
    int failed;
} Parser;

/* ------------------------------------------------------------------ */
/* Errors                                                               */
/* ------------------------------------------------------------------ */

static void fail(Parser *parser, const char *expectation)
{
    size_t line = 1;
    size_t column = 1;
    size_t index;
    char message[JSON_ERROR_TEXT_SIZE];

    if (parser->failed) {
        return;
    }
    parser->failed = 1;

    for (index = 0; index < parser->position && index < parser->length; index++) {
        if (parser->text[index] == '\n') {
            line = line + 1;
            column = 1;
        } else {
            column = column + 1;
        }
    }
    sprintf(message, "%.100s:%lu:%lu: expected %.100s",
            parser->name, (unsigned long)line, (unsigned long)column, expectation);
    if (parser->error_text_size > 0) {
        strncpy(parser->error_text, message, parser->error_text_size - 1);
        parser->error_text[parser->error_text_size - 1] = '\0';
    }
}

/* ------------------------------------------------------------------ */
/* Character helpers                                                    */
/* ------------------------------------------------------------------ */

static int at_end(const Parser *parser)
{
    return parser->position >= parser->length;
}

static char current_char(const Parser *parser)
{
    return parser->text[parser->position];
}

static void skip_white_space(Parser *parser)
{
    while (!at_end(parser)) {
        char character = current_char(parser);
        int is_white_space = character == ' ' || character == '\t' || character == '\n' || character == '\r';

        if (!is_white_space) {
            return;
        }
        parser->position = parser->position + 1;
    }
}

static int is_digit(char character)
{
    return character >= '0' && character <= '9';
}

static int hex_digit_value(char character)
{
    if (character >= '0' && character <= '9') {
        return character - '0';
    }
    if (character >= 'a' && character <= 'f') {
        return character - 'a' + 10;
    }
    if (character >= 'A' && character <= 'F') {
        return character - 'A' + 10;
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* Growing string buffer                                                */
/* ------------------------------------------------------------------ */

typedef struct {
    char *bytes;
    size_t length;
    size_t capacity;
} StringBuffer;

static int buffer_append(StringBuffer *buffer, char byte)
{
    if (buffer->length + 1 >= buffer->capacity) {
        size_t new_capacity = buffer->capacity * 2;
        char *new_bytes = (char *)realloc(buffer->bytes, new_capacity);

        if (new_bytes == NULL) {
            return 0;
        }
        buffer->bytes = new_bytes;
        buffer->capacity = new_capacity;
    }
    buffer->bytes[buffer->length] = byte;
    buffer->length = buffer->length + 1;
    buffer->bytes[buffer->length] = '\0';
    return 1;
}

static int buffer_append_code_point(StringBuffer *buffer, unsigned long code_point)
{
    char encoded[UTF8_MAX_ENCODED_LENGTH];
    size_t encoded_length = utf8_encode(code_point, encoded);
    size_t index;

    for (index = 0; index < encoded_length; index++) {
        if (!buffer_append(buffer, encoded[index])) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Strings                                                              */
/* ------------------------------------------------------------------ */

/* Reads the four hex digits after \u. Returns 1 and the value, or 0. */
static int read_unicode_escape(Parser *parser, unsigned long *value)
{
    int digit_index;

    *value = 0;
    for (digit_index = 0; digit_index < HEX_DIGITS_IN_UNICODE_ESCAPE; digit_index++) {
        int digit;

        if (at_end(parser)) {
            return 0;
        }
        digit = hex_digit_value(current_char(parser));
        if (digit < 0) {
            return 0;
        }
        *value = *value * 16UL + (unsigned long)digit;
        parser->position = parser->position + 1;
    }
    return 1;
}

/* After "\u" and its first four digits: joins a high surrogate with the
 * low surrogate that must follow, or rejects a lone surrogate. */
static int read_code_point_after_u(Parser *parser, unsigned long *code_point)
{
    unsigned long first_unit;
    unsigned long second_unit;

    if (!read_unicode_escape(parser, &first_unit)) {
        fail(parser, "four hex digits after \\u");
        return 0;
    }
    if (first_unit >= LOW_SURROGATE_FIRST && first_unit <= LOW_SURROGATE_LAST) {
        fail(parser, "a high surrogate before a low surrogate");
        return 0;
    }
    if (first_unit < HIGH_SURROGATE_FIRST || first_unit > HIGH_SURROGATE_LAST) {
        *code_point = first_unit;
        return 1;
    }

    if (parser->position + 1 >= parser->length
        || parser->text[parser->position] != '\\'
        || parser->text[parser->position + 1] != 'u') {
        fail(parser, "\\u low surrogate after a high surrogate");
        return 0;
    }
    parser->position = parser->position + 2;
    if (!read_unicode_escape(parser, &second_unit)
        || second_unit < LOW_SURROGATE_FIRST || second_unit > LOW_SURROGATE_LAST) {
        fail(parser, "a low surrogate (DC00 to DFFF) after a high surrogate");
        return 0;
    }
    *code_point = SURROGATE_PAIR_BASE
                  + ((first_unit - HIGH_SURROGATE_FIRST) << SURROGATE_BITS)
                  + (second_unit - LOW_SURROGATE_FIRST);
    return 1;
}

static int read_escape(Parser *parser, StringBuffer *buffer)
{
    char escape_letter;
    char decoded = '\0';
    unsigned long code_point;

    if (at_end(parser)) {
        fail(parser, "an escape letter after the backslash");
        return 0;
    }
    escape_letter = current_char(parser);
    parser->position = parser->position + 1;

    switch (escape_letter) {
    case '"':
        decoded = '"';
        break;
    case '\\':
        decoded = '\\';
        break;
    case '/':
        decoded = '/';
        break;
    case 'b':
        decoded = '\b';
        break;
    case 'f':
        decoded = '\f';
        break;
    case 'n':
        decoded = '\n';
        break;
    case 'r':
        decoded = '\r';
        break;
    case 't':
        decoded = '\t';
        break;
    case 'u':
        if (!read_code_point_after_u(parser, &code_point)) {
            return 0;
        }
        if (!buffer_append_code_point(buffer, code_point)) {
            fail(parser, "enough memory");
            return 0;
        }
        return 1;
    default:
        parser->position = parser->position - 1;
        fail(parser, "a valid escape (\\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX)");
        return 0;
    }
    if (!buffer_append(buffer, decoded)) {
        fail(parser, "enough memory");
        return 0;
    }
    return 1;
}

/* Parses a string starting at the opening quote. Returns a new C string or NULL. */
static char *parse_string_text(Parser *parser)
{
    StringBuffer buffer;

    parser->position = parser->position + 1;
    buffer.capacity = INITIAL_STRING_CAPACITY;
    buffer.length = 0;
    buffer.bytes = (char *)malloc(buffer.capacity);
    if (buffer.bytes == NULL) {
        fail(parser, "enough memory");
        return NULL;
    }
    buffer.bytes[0] = '\0';

    while (1) {
        char character;

        if (at_end(parser)) {
            fail(parser, "a closing quote");
            free(buffer.bytes);
            return NULL;
        }
        character = current_char(parser);
        parser->position = parser->position + 1;

        if (character == '"') {
            return buffer.bytes;
        }
        if ((unsigned char)character < 0x20) {
            parser->position = parser->position - 1;
            fail(parser, "an escaped control character inside the string");
            free(buffer.bytes);
            return NULL;
        }
        if (character == '\\') {
            if (!read_escape(parser, &buffer)) {
                free(buffer.bytes);
                return NULL;
            }
        } else if (!buffer_append(&buffer, character)) {
            fail(parser, "enough memory");
            free(buffer.bytes);
            return NULL;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Numbers and words                                                    */
/* ------------------------------------------------------------------ */

static void skip_digits(Parser *parser)
{
    while (!at_end(parser) && is_digit(current_char(parser))) {
        parser->position = parser->position + 1;
    }
}

/* Checks the JSON number grammar: -? (0 | 1-9 digits) (. digits)? ([eE] [+-]? digits)? */
static int parse_number(Parser *parser, JsonValue *value)
{
    size_t start = parser->position;
    size_t number_length;
    char number_text[NUMBER_TEXT_SIZE];

    if (!at_end(parser) && current_char(parser) == '-') {
        parser->position = parser->position + 1;
    }
    if (at_end(parser) || !is_digit(current_char(parser))) {
        fail(parser, "a digit");
        return 0;
    }
    if (current_char(parser) == '0') {
        parser->position = parser->position + 1;
    } else {
        skip_digits(parser);
    }
    if (!at_end(parser) && current_char(parser) == '.') {
        parser->position = parser->position + 1;
        if (at_end(parser) || !is_digit(current_char(parser))) {
            fail(parser, "a digit after the decimal point");
            return 0;
        }
        skip_digits(parser);
    }
    if (!at_end(parser) && (current_char(parser) == 'e' || current_char(parser) == 'E')) {
        parser->position = parser->position + 1;
        if (!at_end(parser) && (current_char(parser) == '+' || current_char(parser) == '-')) {
            parser->position = parser->position + 1;
        }
        if (at_end(parser) || !is_digit(current_char(parser))) {
            fail(parser, "a digit in the exponent");
            return 0;
        }
        skip_digits(parser);
    }

    number_length = parser->position - start;
    if (number_length >= NUMBER_TEXT_SIZE) {
        parser->position = start;
        fail(parser, "a shorter number");
        return 0;
    }
    memcpy(number_text, parser->text + start, number_length);
    number_text[number_length] = '\0';
    value->type = JSON_NUMBER;
    value->number = strtod(number_text, NULL);
    return 1;
}

static int parse_word(Parser *parser, JsonValue *value)
{
    static const char *const TRUE_WORD = "true";
    static const char *const FALSE_WORD = "false";
    static const char *const NULL_WORD = "null";
    size_t remaining = parser->length - parser->position;
    const char *here = parser->text + parser->position;

    if (remaining >= 4 && memcmp(here, TRUE_WORD, 4) == 0) {
        value->type = JSON_BOOLEAN;
        value->boolean = 1;
        parser->position = parser->position + 4;
        return 1;
    }
    if (remaining >= 5 && memcmp(here, FALSE_WORD, 5) == 0) {
        value->type = JSON_BOOLEAN;
        value->boolean = 0;
        parser->position = parser->position + 5;
        return 1;
    }
    if (remaining >= 4 && memcmp(here, NULL_WORD, 4) == 0) {
        value->type = JSON_NULL;
        parser->position = parser->position + 4;
        return 1;
    }
    fail(parser, "a JSON value (object, array, string, number, true, false or null)");
    return 0;
}

/* ------------------------------------------------------------------ */
/* Arrays and objects                                                   */
/* ------------------------------------------------------------------ */

static int parse_value(Parser *parser, JsonValue *value, int depth);

/* Makes room for one more item (and key, for an object). */
static int container_reserve(JsonValue *container, size_t *capacity)
{
    if (container->count < *capacity) {
        return 1;
    }
    {
        size_t new_capacity = *capacity * 2;
        JsonValue *new_items = (JsonValue *)realloc(container->items, new_capacity * sizeof(JsonValue));

        if (new_items == NULL) {
            return 0;
        }
        container->items = new_items;
        if (container->type == JSON_OBJECT) {
            char **new_keys = (char **)realloc(container->keys, new_capacity * sizeof(char *));

            if (new_keys == NULL) {
                return 0;
            }
            container->keys = new_keys;
        }
        *capacity = new_capacity;
    }
    return 1;
}

static int container_start(JsonValue *container, JsonType type, size_t *capacity)
{
    container->type = type;
    container->count = 0;
    container->keys = NULL;
    *capacity = INITIAL_CONTAINER_CAPACITY;
    container->items = (JsonValue *)malloc(*capacity * sizeof(JsonValue));
    if (container->items == NULL) {
        return 0;
    }
    if (type == JSON_OBJECT) {
        container->keys = (char **)malloc(*capacity * sizeof(char *));
        if (container->keys == NULL) {
            return 0;
        }
    }
    return 1;
}

static int parse_array(Parser *parser, JsonValue *value, int depth)
{
    size_t capacity;

    parser->position = parser->position + 1;
    if (!container_start(value, JSON_ARRAY, &capacity)) {
        fail(parser, "enough memory");
        return 0;
    }
    skip_white_space(parser);
    if (!at_end(parser) && current_char(parser) == ']') {
        parser->position = parser->position + 1;
        return 1;
    }

    while (1) {
        if (!container_reserve(value, &capacity)) {
            fail(parser, "enough memory");
            return 0;
        }
        skip_white_space(parser);
        /* Count the slot first so that json_free also cleans up a half-parsed item. */
        value->count = value->count + 1;
        if (!parse_value(parser, &value->items[value->count - 1], depth + 1)) {
            return 0;
        }

        skip_white_space(parser);
        if (at_end(parser)) {
            fail(parser, "a comma or a closing ]");
            return 0;
        }
        if (current_char(parser) == ']') {
            parser->position = parser->position + 1;
            return 1;
        }
        if (current_char(parser) != ',') {
            fail(parser, "a comma or a closing ]");
            return 0;
        }
        parser->position = parser->position + 1;
    }
}

static int parse_object(Parser *parser, JsonValue *value, int depth)
{
    size_t capacity;

    parser->position = parser->position + 1;
    if (!container_start(value, JSON_OBJECT, &capacity)) {
        fail(parser, "enough memory");
        return 0;
    }
    skip_white_space(parser);
    if (!at_end(parser) && current_char(parser) == '}') {
        parser->position = parser->position + 1;
        return 1;
    }

    while (1) {
        char *key;

        if (!container_reserve(value, &capacity)) {
            fail(parser, "enough memory");
            return 0;
        }
        skip_white_space(parser);
        if (at_end(parser) || current_char(parser) != '"') {
            fail(parser, "a quoted key");
            return 0;
        }
        key = parse_string_text(parser);
        if (key == NULL) {
            return 0;
        }
        value->keys[value->count] = key;
        value->items[value->count].type = JSON_NULL;
        value->count = value->count + 1;

        skip_white_space(parser);
        if (at_end(parser) || current_char(parser) != ':') {
            fail(parser, "a colon after the key");
            return 0;
        }
        parser->position = parser->position + 1;
        skip_white_space(parser);
        if (!parse_value(parser, &value->items[value->count - 1], depth + 1)) {
            return 0;
        }

        skip_white_space(parser);
        if (at_end(parser)) {
            fail(parser, "a comma or a closing }");
            return 0;
        }
        if (current_char(parser) == '}') {
            parser->position = parser->position + 1;
            return 1;
        }
        if (current_char(parser) != ',') {
            fail(parser, "a comma or a closing }");
            return 0;
        }
        parser->position = parser->position + 1;
    }
}

/* ------------------------------------------------------------------ */
/* Values                                                               */
/* ------------------------------------------------------------------ */

static int parse_value(Parser *parser, JsonValue *value, int depth)
{
    char character;

    value->type = JSON_NULL;
    value->count = 0;
    value->items = NULL;
    value->keys = NULL;
    value->string = NULL;

    if (depth > JSON_MAX_DEPTH) {
        fail(parser, "less nesting");
        return 0;
    }
    if (at_end(parser)) {
        fail(parser, "a JSON value");
        return 0;
    }
    character = current_char(parser);
    if (character == '{') {
        return parse_object(parser, value, depth);
    }
    if (character == '[') {
        return parse_array(parser, value, depth);
    }
    if (character == '"') {
        value->type = JSON_STRING;
        value->string = parse_string_text(parser);
        return value->string != NULL;
    }
    if (character == '-' || is_digit(character)) {
        return parse_number(parser, value);
    }
    return parse_word(parser, value);
}

static void free_contents(JsonValue *value)
{
    size_t index;

    if (value->type == JSON_STRING) {
        free(value->string);
    }
    if (value->type == JSON_ARRAY || value->type == JSON_OBJECT) {
        for (index = 0; index < value->count; index++) {
            free_contents(&value->items[index]);
            if (value->keys != NULL) {
                free(value->keys[index]);
            }
        }
        free(value->items);
        free(value->keys);
    }
}

void json_free(JsonValue *value)
{
    if (value == NULL) {
        return;
    }
    free_contents(value);
    free(value);
}

JsonValue *json_parse(const char *text,
                      size_t length,
                      const char *name,
                      char *error_text,
                      size_t error_text_size)
{
    Parser parser;
    JsonValue *root;

    parser.text = text;
    parser.length = length;
    parser.position = 0;
    parser.name = name;
    parser.error_text = error_text;
    parser.error_text_size = error_text_size;
    parser.failed = 0;

    root = (JsonValue *)malloc(sizeof(JsonValue));
    if (root == NULL) {
        fail(&parser, "enough memory");
        return NULL;
    }
    skip_white_space(&parser);
    if (!parse_value(&parser, root, 0)) {
        free_contents(root);
        free(root);
        return NULL;
    }
    skip_white_space(&parser);
    if (!at_end(&parser)) {
        fail(&parser, "the end of the text after the top value");
        free_contents(root);
        free(root);
        return NULL;
    }
    return root;
}

const JsonValue *json_object_get(const JsonValue *object, const char *key)
{
    size_t index;

    if (object == NULL || object->type != JSON_OBJECT) {
        return NULL;
    }
    for (index = 0; index < object->count; index++) {
        if (strcmp(object->keys[index], key) == 0) {
            return &object->items[index];
        }
    }
    return NULL;
}
