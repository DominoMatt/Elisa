/* Text reports for the command line demos: the error chart, the
 * input-space plot, pictures of weights, truth tables, the confusion
 * table. Everything prints plain ASCII to stdout. */
#ifndef REPORT_H
#define REPORT_H

#include <stddef.h>

#include "dataset.h"
#include "network.h"

/* The MSE after each epoch; entry 0 is the MSE before training. */
typedef struct {
    double *values;
    size_t count;
    size_t capacity;
} MseHistory;

/* Returns 1 on success, 0 when memory runs out. */
int report_history_create(MseHistory *history, size_t capacity);
void report_history_free(MseHistory *history);
void report_history_add(MseHistory *history, double mean_squared_error);

/* The first epochs, then every 50th, then the last. */
void report_print_epoch_lines(const MseHistory *history);

/* The MSE against the epoch number, as an ASCII chart. */
void report_print_mse_chart(const MseHistory *history);

/* Every unit's bias and weights, one line per unit. */
void report_print_network_weights(const Network *network);

/* How many examples the network classifies right (single output: the
 * answer against the target; several outputs: the largest output
 * against the class). */
size_t report_count_correct(Network *network, const Dataset *dataset);

/* One line per example: expected, output, answer, right or WRONG. For
 * images the example's name is shown instead of its pixels. */
void report_print_example_listing(Network *network, const Dataset *dataset);

/* Draws the input space of a 2-input, 1-output problem: the region where
 * the answer is 1 (a band, for XOR), the line of every first-layer unit,
 * and the examples. */
void report_print_input_space_plot(Network *network, const Dataset *dataset);

/* For a 2-input network with hidden layers: what each hidden unit of the
 * first hidden layer computes (OR, NAND, ...), and how the output unit
 * combines two of them. */
void report_print_hidden_unit_explanation(Network *network);

/* For each example: the hidden unit outputs, the 0/1 code they round to,
 * and the output the network answers. Says whether the codes differ. */
void report_print_hidden_codes(Network *network, const Dataset *dataset);

/* The first hidden layer's weights as pictures of the image's shape. */
void report_print_hidden_pictures(const Network *network, const Dataset *dataset);

/* Rows are the true classes, columns the answers. */
void report_print_confusion_table(Network *network, const Dataset *dataset);

/* The images that were answered wrong, drawn with the answer. */
void report_print_wrong_images(Network *network, const Dataset *dataset);

/* "hidden 1 unit 2", "output unit 1" (buffer of at least 64 characters). */
void report_describe_unit(const Network *network, size_t layer, size_t unit, char *name);

#endif
