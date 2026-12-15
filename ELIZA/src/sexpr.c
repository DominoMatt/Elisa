#include "sexpr.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "text_util.h"

#define INITIAL_CHILD_CAPACITY 4

typedef struct Parser {
    const char *cursor;
    int line_number;
    SExprError *error;
} Parser;

static void set_error(Parser *parser, int line_number, const char *message)
{
    TextBuffer buffer;

    parser->error->line_number = line_number;
    text_buffer_init(&buffer, parser->error->message, SEXPR_ERROR_SIZE);
    text_buffer_append(&buffer, message);
}

static SExpr *create_node(int is_list, int line_number)
{
    SExpr *node = (SExpr *)calloc(1, sizeof(SExpr));

    if (node == NULL) {
        return NULL;
    }
    node->is_list = is_list;
    node->line_number = line_number;
    return node;
}

static int add_child(SExpr *list, SExpr *child)
{
    SExpr **grown_children;
    int new_capacity;

    if (list->child_count == list->child_capacity) {
        if (list->child_capacity == 0) {
            new_capacity = INITIAL_CHILD_CAPACITY;
        } else {
            new_capacity = list->child_capacity * 2;
        }
        grown_children = (SExpr **)realloc(list->children, (size_t)new_capacity * sizeof(SExpr *));
        if (grown_children == NULL) {
            return 0;
        }
        list->children = grown_children;
        list->child_capacity = new_capacity;
    }
    list->children[list->child_count] = child;
    list->child_count = list->child_count + 1;
    return 1;
}

static void skip_blank_and_comments(Parser *parser)
{
    while (*parser->cursor != '\0') {
        char current = *parser->cursor;

        if (current == '\n') {
            parser->line_number = parser->line_number + 1;
            parser->cursor = parser->cursor + 1;
        } else if (isspace((unsigned char)current)) {
            parser->cursor = parser->cursor + 1;
        } else if (current == ';') {
            while (*parser->cursor != '\0' && *parser->cursor != '\n') {
                parser->cursor = parser->cursor + 1;
            }
        } else {
            return;
        }
    }
}

static int is_atom_character(char character)
{
    if (character == '\0' || character == '(' || character == ')' || character == ';') {
        return 0;
    }
    if (isspace((unsigned char)character)) {
        return 0;
    }
    return 1;
}

static SExpr *parse_atom(Parser *parser)
{
    char atom_buffer[SEXPR_MAX_ATOM_LENGTH + 1];
    size_t atom_length = 0;
    SExpr *node;

    while (is_atom_character(*parser->cursor)) {
        if (atom_length >= SEXPR_MAX_ATOM_LENGTH) {
            set_error(parser, parser->line_number, "word is too long (limit is 31 characters)");
            return NULL;
        }
        atom_buffer[atom_length] = *parser->cursor;
        atom_length = atom_length + 1;
        parser->cursor = parser->cursor + 1;
    }
    atom_buffer[atom_length] = '\0';
    uppercase_in_place(atom_buffer);

    node = create_node(0, parser->line_number);
    if (node == NULL) {
        set_error(parser, parser->line_number, "out of memory");
        return NULL;
    }
    node->atom_text = copy_string(atom_buffer);
    if (node->atom_text == NULL) {
        sexpr_free(node);
        set_error(parser, parser->line_number, "out of memory");
        return NULL;
    }
    return node;
}

/* Reads children into list until the closing parenthesis (when
 * expect_close is set) or the end of the text (when it is not). */
static int parse_children(Parser *parser, SExpr *list, int depth, int expect_close);

static SExpr *parse_list(Parser *parser, int depth)
{
    SExpr *list;
    int opening_line = parser->line_number;

    if (depth >= SEXPR_MAX_NESTING) {
        set_error(parser, parser->line_number, "lists are nested too deeply");
        return NULL;
    }
    list = create_node(1, opening_line);
    if (list == NULL) {
        set_error(parser, parser->line_number, "out of memory");
        return NULL;
    }
    parser->cursor = parser->cursor + 1; /* skip '(' */
    list->source_begin = parser->cursor;
    if (!parse_children(parser, list, depth + 1, 1)) {
        sexpr_free(list);
        return NULL;
    }
    return list;
}

static int parse_children(Parser *parser, SExpr *list, int depth, int expect_close)
{
    for (;;) {
        char current;
        SExpr *child;

        skip_blank_and_comments(parser);
        current = *parser->cursor;

        if (current == '\0') {
            if (expect_close) {
                set_error(parser, list->line_number, "expected ')' to close the list opened here");
                return 0;
            }
            return 1;
        }
        if (current == ')') {
            if (!expect_close) {
                set_error(parser, parser->line_number, "unexpected ')' with no matching '('");
                return 0;
            }
            list->source_end = parser->cursor;
            parser->cursor = parser->cursor + 1;
            return 1;
        }
        if (current == '(') {
            child = parse_list(parser, depth);
        } else {
            child = parse_atom(parser);
        }
        if (child == NULL) {
            return 0;
        }
        if (!add_child(list, child)) {
            sexpr_free(child);
            set_error(parser, parser->line_number, "out of memory");
            return 0;
        }
    }
}

SExpr *sexpr_parse(const char *source, SExprError *error)
{
    Parser parser;
    SExpr *root;

    parser.cursor = source;
    parser.line_number = 1;
    parser.error = error;
    error->line_number = 0;
    error->message[0] = '\0';

    root = create_node(1, 1);
    if (root == NULL) {
        set_error(&parser, 1, "out of memory");
        return NULL;
    }
    root->source_begin = source;
    if (!parse_children(&parser, root, 0, 0)) {
        sexpr_free(root);
        return NULL;
    }
    root->source_end = parser.cursor;
    return root;
}

void sexpr_free(SExpr *expression)
{
    int child_index;

    if (expression == NULL) {
        return;
    }
    for (child_index = 0; child_index < expression->child_count; child_index++) {
        sexpr_free(expression->children[child_index]);
    }
    free(expression->children);
    free(expression->atom_text);
    free(expression);
}
