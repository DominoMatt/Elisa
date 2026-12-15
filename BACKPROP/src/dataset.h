/* Training data for the neural-network demos (backpropagation), loaded
 * from plain-text files. The same loader as the perceptron's and
 * ADALINE's, extended to several outputs: every older single-target file
 * still loads unchanged.
 *
 * ';' starts a comment that runs to the end of the line; empty lines are
 * ignored. Two formats exist. The first meaningful line tells them apart.
 *
 * 1. Numeric rows: each row is the inputs and then the target (0 or 1),
 *    separated by white space. Every row has the same length.
 *
 *      ; AND
 *      0 0 0
 *      1 1 1
 *
 *    To have several outputs, put a line "outputs N" before the first
 *    row. Each row is then the inputs followed by N output values, each
 *    a number from 0 to 1. The number of inputs is the row length minus N.
 *
 *      outputs 2
 *      0 0  1 0
 *      1 1  0 1
 *
 * 2. ASCII-grid images: the first line is "image WIDTH HEIGHT". Each
 *    example is a line "example NAME TARGET" followed by HEIGHT rows of
 *    exactly WIDTH characters, '#' (ink, input 1) or '.' (blank, input 0).
 *    Rows are read left to right, top to bottom, to make the inputs.
 *
 *      image 3 3
 *      example L 0
 *      #..
 *      #..
 *      ###
 *
 *    To classify into N classes, put a line "outputs N" right after the
 *    image line. TARGET is then the class number from 0 to N-1, and the
 *    example's outputs are "one-hot": 1 for that class, 0 for the others.
 *
 * Without an "outputs" line there is exactly one output, whose target is
 * 0 or 1.
 *
 * Errors read "file:line: expected ...".
 */
#ifndef DATASET_H
#define DATASET_H

#include <stddef.h>

#define DATASET_ERROR_TEXT_SIZE 256
#define DATASET_NAME_SIZE 32
#define DATASET_MAX_EXAMPLES 1024
#define DATASET_MAX_IMAGE_SIDE 64
#define DATASET_MAX_OUTPUTS 64

#define DATASET_INK_CHARACTER '#'
#define DATASET_BLANK_CHARACTER '.'

typedef struct {
    size_t input_count;
    size_t output_count;               /* 1 unless the file says "outputs N" */
    size_t example_count;
    double *inputs;                    /* example_count rows of input_count numbers */
    double *outputs;                   /* example_count rows of output_count numbers */
    int *targets;                      /* the class: 0 or 1 for one output, else the
                                        * index of the largest output */
    char (*names)[DATASET_NAME_SIZE];  /* example names; "" for numeric rows */
    size_t image_width;                /* 0 for numeric data */
    size_t image_height;               /* 0 for numeric data */
} Dataset;

/* On failure returns NULL and writes "file:line: what was expected". */
Dataset *dataset_load(const char *path, char *error_text, size_t error_text_size);

/* Same, but the file content is already in memory. name is only used
 * in error messages. */
Dataset *dataset_load_from_string(const char *text,
                                  const char *name,
                                  char *error_text,
                                  size_t error_text_size);

void dataset_free(Dataset *dataset);

/* 1 when the data came from an image file. */
int dataset_is_image(const Dataset *dataset);

/* The inputs of one example (input_count numbers), or NULL if out of range. */
const double *dataset_example_inputs(const Dataset *dataset, size_t example_index);

/* The outputs of one example (output_count numbers), or NULL if out of range. */
const double *dataset_example_outputs(const Dataset *dataset, size_t example_index);

/* The name of the first example with this target, or NULL if none. */
const char *dataset_name_for_target(const Dataset *dataset, int target);

#endif
