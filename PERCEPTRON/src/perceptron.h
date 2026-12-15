/* Rosenblatt's perceptron (1958): public interface.
 *
 * A perceptron has one weight per input and a bias. It adds up
 * bias + sum(weight * input) and answers 1 if the sum is zero or more,
 * otherwise 0 (a step activation). It learns by the perceptron rule:
 * after each wrong answer, weight += rate * (target - output) * input.
 *
 * The engine knows nothing about letters or logic gates; the training
 * examples are plain arrays (see dataset.h for loading them from files).
 */
#ifndef PERCEPTRON_H
#define PERCEPTRON_H

#include <stddef.h>

#include "rng.h"

typedef struct Perceptron Perceptron;

/* Recommended size for the error text passed to the load/save functions. */
#define PERCEPTRON_ERROR_TEXT_SIZE 256

/* Largest number of inputs a perceptron may have. */
#define PERCEPTRON_MAX_INPUTS 4096

/* Called once per trace line while a mistake is being corrected. The
 * line has no newline and no prefix. */
typedef void (*PerceptronTraceFunction)(const char *trace_line, void *user_data);

/* Called after each training epoch with the number of mistakes (updates)
 * made during it. epoch_number starts at 1. */
typedef void (*PerceptronEpochFunction)(size_t epoch_number, size_t error_count, void *user_data);

typedef struct {
    double learning_rate;            /* must be greater than 0 */
    size_t max_epochs;               /* must be at least 1 */
    Rng *shuffle_rng;                /* NULL: examples keep their order */
    PerceptronEpochFunction epoch_function;   /* may be NULL */
    void *epoch_user_data;
} PerceptronTrainSettings;

typedef struct {
    size_t epochs_run;               /* includes the final error-free epoch */
    size_t errors_in_last_epoch;
    int converged;                   /* 1: an epoch passed with no errors */
} PerceptronTrainResult;

/* New perceptron with all weights and the bias at 0. Returns NULL if
 * input_count is 0, above PERCEPTRON_MAX_INPUTS, or memory runs out. */
Perceptron *perceptron_create(size_t input_count);

void perceptron_free(Perceptron *perceptron);

/* Sets every weight and the bias to a random value in [-range, range). */
void perceptron_randomize(Perceptron *perceptron, Rng *rng, double range);

size_t perceptron_input_count(const Perceptron *perceptron);
double perceptron_bias(const Perceptron *perceptron);
void perceptron_set_bias(Perceptron *perceptron, double bias);

/* Returns 0 when index is out of range. */
double perceptron_weight(const Perceptron *perceptron, size_t index);

/* Returns 1 on success, 0 when index is out of range. */
int perceptron_set_weight(Perceptron *perceptron, size_t index, double weight);

/* The step activation: 1 when weighted_sum >= 0, else 0. */
int perceptron_step(double weighted_sum);

/* bias + sum(weight * input). Returns 1 on success, 0 when input_count
 * is not the perceptron's input count. */
int perceptron_weighted_sum(const Perceptron *perceptron,
                            const double *inputs,
                            size_t input_count,
                            double *weighted_sum);

/* Returns 0 or 1, or -1 when input_count is wrong. */
int perceptron_predict(const Perceptron *perceptron, const double *inputs, size_t input_count);

/* Pass NULL to switch tracing off. */
void perceptron_set_trace(Perceptron *perceptron,
                          PerceptronTraceFunction trace_function,
                          void *user_data);

/* Shows one example (target 0 or 1). If the answer is wrong, applies the
 * perceptron rule. Returns 1 when weights were changed, 0 when the answer
 * was already right, -1 for a bad input count, target or rate. */
int perceptron_train_example(Perceptron *perceptron,
                             const double *inputs,
                             size_t input_count,
                             int target,
                             double learning_rate);

/* Trains for epochs (one pass over all examples each) until an epoch
 * has no errors or settings->max_epochs is reached. inputs holds
 * example_count rows of input_count numbers. Returns 1 on success, 0 on
 * bad arguments (nothing is changed then). */
int perceptron_train(Perceptron *perceptron,
                     const double *inputs,
                     const int *targets,
                     size_t example_count,
                     size_t input_count,
                     const PerceptronTrainSettings *settings,
                     PerceptronTrainResult *result);

/* Weights file format (plain text, ';' starts a comment):
 *
 *   perceptron-weights 1
 *   inputs 2
 *   bias -0.30000000000000004
 *   weight 0.5
 *   weight 0.25
 *
 * Numbers are written with 17 significant digits, so a save followed by
 * a load gives back exactly the same weights. */

/* Returns 1 on success; on failure 0 and a message in error_text. */
int perceptron_save_weights(const Perceptron *perceptron,
                            const char *path,
                            char *error_text,
                            size_t error_text_size);

/* On failure returns NULL and writes "file:line: what was expected". */
Perceptron *perceptron_load_weights(const char *path,
                                    char *error_text,
                                    size_t error_text_size);

/* Same, but the file content is already in memory. */
Perceptron *perceptron_load_weights_from_string(const char *text,
                                                const char *name,
                                                char *error_text,
                                                size_t error_text_size);

#endif
