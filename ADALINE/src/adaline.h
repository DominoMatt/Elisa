/* Widrow and Hoff's ADALINE (1960): public interface.
 *
 * ADALINE (ADAptive LInear NEuron) has one weight per input and a bias.
 * Its output is LINEAR: net = bias + sum(weight * input). The class
 * answer is the sign of net (+1 when net >= 0, otherwise -1).
 *
 * It learns by the Widrow-Hoff rule (also called LMS or the delta rule),
 * on EVERY example, right or wrong:
 *
 *     error   = target - net
 *     weight += rate * error * input
 *     bias   += rate * error
 *
 * Targets are bipolar: -1 or +1, as in the original. Data files use 0
 * and 1; adaline_labels_to_targets() maps 0 -> -1 and 1 -> +1.
 *
 * The engine knows nothing about letters, logic gates or filters; the
 * training examples are plain arrays (see dataset.h for loading them).
 */
#ifndef ADALINE_H
#define ADALINE_H

#include <stddef.h>

#include "rng.h"

typedef struct Adaline Adaline;

/* Recommended size for the error text passed to the load/save functions. */
#define ADALINE_ERROR_TEXT_SIZE 256

/* Largest number of inputs an ADALINE may have. */
#define ADALINE_MAX_INPUTS 4096

#define ADALINE_TARGET_POSITIVE 1.0
#define ADALINE_TARGET_NEGATIVE (-1.0)

/* Defaults for adaline_default_train_settings(). */
#define ADALINE_DEFAULT_LEARNING_RATE 0.1
#define ADALINE_DEFAULT_MAX_EPOCHS 500
/* Stop when the mean squared error is at or below this. */
#define ADALINE_DEFAULT_MSE_TOLERANCE 0.001
/* Stop when the MSE has not beaten its best value so far by at least
 * this many... */
#define ADALINE_DEFAULT_MIN_IMPROVEMENT 0.00001
/* ...for this many epochs in a row. Learning one example at a time with
 * a fixed rate makes the MSE jitter a little around the minimum, so a
 * single quiet epoch is not enough to call it settled. */
#define ADALINE_DEFAULT_PATIENCE_EPOCHS 10
/* Divergence: the MSE grew by more than ADALINE_DIVERGENCE_GROWTH_RATIO
 * (2 percent) this many epochs in a row... */
#define ADALINE_DEFAULT_DIVERGENCE_EPOCHS 5
/* ...or a weight (or the bias) became larger than this, or not finite. */
#define ADALINE_DEFAULT_WEIGHT_LIMIT 1000000.0

#define ADALINE_DIVERGENCE_GROWTH_RATIO 1.02

/* Called once per trace line while an example is learned. The line has
 * no newline and no prefix. */
typedef void (*AdalineTraceFunction)(const char *trace_line, void *user_data);

/* Called after each training epoch with the mean squared error over all
 * examples at the end of the epoch. epoch_number starts at 1. */
typedef void (*AdalineEpochFunction)(size_t epoch_number, double mean_squared_error, void *user_data);

typedef struct {
    double learning_rate;            /* must be greater than 0 */
    size_t max_epochs;               /* must be at least 1 */
    double mse_tolerance;            /* 0 or more */
    double min_improvement;          /* 0 or more */
    size_t patience_epochs;          /* at least 1 */
    size_t divergence_epochs;        /* at least 1 */
    double weight_limit;             /* greater than 0 */
    Rng *shuffle_rng;                /* NULL: examples keep their order */
    AdalineEpochFunction epoch_function;   /* may be NULL */
    void *epoch_user_data;
} AdalineTrainSettings;

typedef enum {
    ADALINE_STOPPED_BY_TOLERANCE,       /* MSE at or below mse_tolerance */
    ADALINE_STOPPED_BY_NO_IMPROVEMENT,  /* no real improvement for patience_epochs */
    ADALINE_STOPPED_BY_EPOCH_LIMIT,     /* max_epochs reached */
    ADALINE_STOPPED_BY_DIVERGENCE       /* learning rate too high */
} AdalineStopReason;

typedef struct {
    size_t epochs_run;
    double initial_mse;              /* before the first epoch */
    double final_mse;                /* after the last epoch run */
    AdalineStopReason stop_reason;
} AdalineTrainResult;

/* Fills settings with the ADALINE_DEFAULT_* values (no shuffling, no
 * epoch function). */
void adaline_default_train_settings(AdalineTrainSettings *settings);

/* New ADALINE with all weights and the bias at 0. Returns NULL if
 * input_count is 0, above ADALINE_MAX_INPUTS, or memory runs out. */
Adaline *adaline_create(size_t input_count);

void adaline_free(Adaline *adaline);

/* Sets every weight and the bias to a random value in [-range, range). */
void adaline_randomize(Adaline *adaline, Rng *rng, double range);

size_t adaline_input_count(const Adaline *adaline);
double adaline_bias(const Adaline *adaline);
void adaline_set_bias(Adaline *adaline, double bias);

/* Returns 0 when index is out of range. */
double adaline_weight(const Adaline *adaline, size_t index);

/* Returns 1 on success, 0 when index is out of range. */
int adaline_set_weight(Adaline *adaline, size_t index, double weight);

/* The linear output: bias + sum(weight * input). Returns 1 on success,
 * 0 when input_count is not the ADALINE's input count. */
int adaline_net(const Adaline *adaline,
                const double *inputs,
                size_t input_count,
                double *net);

/* The class: +1 when net >= 0, otherwise -1. Returns 0 when input_count
 * is wrong. */
int adaline_classify(const Adaline *adaline, const double *inputs, size_t input_count);

/* Maps data-file labels 0 and 1 to targets -1 and +1. Returns 1 on
 * success, 0 when a label is neither 0 nor 1 (targets are then
 * unspecified). */
int adaline_labels_to_targets(const int *labels, double *targets, size_t count);

/* Maps a class answer back to a label: +1 -> 1, anything else -> 0. */
int adaline_label_from_answer(int answer);

/* Pass NULL to switch tracing off. */
void adaline_set_trace(Adaline *adaline, AdalineTraceFunction trace_function, void *user_data);

/* Shows one example and applies the delta rule, right or wrong. The
 * error (target - net, measured before the update) is stored in
 * *error_before_update when that pointer is not NULL. Returns 1 on
 * success, 0 for a bad input count or a learning rate of 0 or less. */
int adaline_train_example(Adaline *adaline,
                          const double *inputs,
                          size_t input_count,
                          double target,
                          double learning_rate,
                          double *error_before_update);

/* Mean squared error: the average of (target - net) squared. Returns 1
 * on success, 0 on bad arguments. */
int adaline_mean_squared_error(const Adaline *adaline,
                               const double *inputs,
                               const double *targets,
                               size_t example_count,
                               size_t input_count,
                               double *mean_squared_error);

/* Trains for epochs (one pass over all examples each) until a stopping
 * rule fires; see AdalineStopReason. inputs holds example_count rows of
 * input_count numbers; targets are bipolar numbers.
 *
 * After divergence the weights are put back to the best epoch seen
 * (lowest MSE), so they are always finite.
 *
 * Returns 1 on success, 0 on bad arguments (nothing is changed then). */
int adaline_train(Adaline *adaline,
                  const double *inputs,
                  const double *targets,
                  size_t example_count,
                  size_t input_count,
                  const AdalineTrainSettings *settings,
                  AdalineTrainResult *result);

/* Weights file format (plain text, ';' starts a comment):
 *
 *   adaline-weights 1
 *   inputs 2
 *   bias -0.30000000000000004
 *   weight 0.5
 *   weight 0.25
 *
 * Numbers are written with 17 significant digits, so a save followed by
 * a load gives back exactly the same weights. */

/* Returns 1 on success; on failure 0 and a message in error_text. */
int adaline_save_weights(const Adaline *adaline,
                         const char *path,
                         char *error_text,
                         size_t error_text_size);

/* On failure returns NULL and writes "file:line: what was expected". */
Adaline *adaline_load_weights(const char *path,
                              char *error_text,
                              size_t error_text_size);

/* Same, but the file content is already in memory. */
Adaline *adaline_load_weights_from_string(const char *text,
                                          const char *name,
                                          char *error_text,
                                          size_t error_text_size);

#endif
