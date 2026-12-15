/* Training data for the single-neuron demos (perceptron, ADALINE), loaded from plain-text files.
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
 * Errors read "file:line: expected ...".
 */
#ifndef DATASET_H
#define DATASET_H

#include <stddef.h>

#define DATASET_ERROR_TEXT_SIZE 256
#define DATASET_NAME_SIZE 32
#define DATASET_MAX_EXAMPLES 1024
#define DATASET_MAX_IMAGE_SIDE 64

#define DATASET_INK_CHARACTER '#'
#define DATASET_BLANK_CHARACTER '.'

typedef struct {
    size_t input_count;
    size_t example_count;
    double *inputs;                    /* example_count rows of input_count numbers */
    int *targets;                      /* 0 or 1 per example */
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

/* The name of the first example with this target, or NULL if none. */
const char *dataset_name_for_target(const Dataset *dataset, int target);

#endif
