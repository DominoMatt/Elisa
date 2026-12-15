/* Reader for the parenthesized script syntax.
 *
 * A script is a sequence of atoms (words) and lists. Atoms end at
 * whitespace, a parenthesis or a semicolon; a semicolon starts a comment
 * that runs to the end of the line. Atoms are converted to uppercase. */
#ifndef SEXPR_H
#define SEXPR_H

#include <stddef.h>

#define SEXPR_MAX_NESTING 16
#define SEXPR_MAX_ATOM_LENGTH 31
#define SEXPR_ERROR_SIZE 160

typedef struct SExpr SExpr;

struct SExpr {
    int is_list;
    int line_number;
    char *atom_text;        /* atoms only */
    SExpr **children;       /* lists only */
    int child_count;
    int child_capacity;
    const char *source_begin; /* lists only: first byte after '(' */
    const char *source_end;   /* lists only: the closing ')' */
};

typedef struct SExprError {
    int line_number;
    char message[SEXPR_ERROR_SIZE];
} SExprError;

/* Parses the whole source. The result is a list whose children are the
 * top-level items. Returns NULL and fills error on failure. The source
 * text must stay alive while source_begin/source_end are used. */
SExpr *sexpr_parse(const char *source, SExprError *error);

void sexpr_free(SExpr *expression);

#endif
