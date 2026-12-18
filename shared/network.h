/* Multi-layer neural network trained by backpropagation (Rumelhart,
 * Hinton and Williams, 1986): public interface.
 *
 * A network is a stack of layers. Layer 0 is the input layer: it only
 * holds the input numbers and has no weights. Every layer after it
 * (layer 1, 2, ...) has units; each unit has one weight per unit of the
 * layer before it, plus a bias. The last layer is the output layer, the
 * layers between are "hidden". Layer sizes are given as a list, for
 * example {2, 2, 1} is 2 inputs, 2 hidden units, 1 output unit.
 *
 * A unit computes   net = bias + sum(weight * previous layer's output)
 * and then squashes it:   output = f(net)
 * with f the sigmoid 1 / (1 + e^-net) (as in the 1986 paper), or tanh.
 *
 * Learning, for one example (online gradient descent):
 *   1. forward pass: compute every unit's net and output;
 *   2. backward pass: every unit gets a "delta", how much its net input
 *      should change to reduce the error (blame passed backward by the
 *      chain rule):
 *         output unit:  delta = (target - output) * f'(net)
 *         hidden unit:  delta = f'(net) * sum(next delta * weight to it)
 *   3. update: change = rate * delta * input + momentum * previous change
 *      weight = weight + change   (a bias is a weight whose input is 1).
 * With no hidden layer this is exactly ADALINE's delta rule, squashed.
 *
 * The error that is minimized for one example is
 *      loss = 1/2 * sum over outputs of (target - output)^2.
 * The error that is reported is the mean squared error (MSE): the
 * average of (target - output)^2 over all examples and all outputs.
 *
 * Optional (a later refinement, NOT in the 1986 paper): a SOFTMAX output
 * layer with cross-entropy loss. The outputs then are positive and add up
 * to 1, like probabilities, and the targets must add up to 1 too (a
 * one-hot class row). The loss is  -sum(target * log(output)), and the
 * output delta is simply (target - output). Hidden layers are unchanged.
 * With no hidden layer it is multinomial logistic regression.
 *
 * The engine knows nothing about XOR, digits or files of examples; the
 * examples are plain arrays (see dataset.h for loading them).
 */
#ifndef NETWORK_H
#define NETWORK_H

#include <stddef.h>

#include "rng.h"

typedef struct Network Network;

#define NETWORK_ERROR_TEXT_SIZE 256

#define NETWORK_MAX_LAYERS 16
#define NETWORK_MAX_UNITS_PER_LAYER 4096
/* Largest total number of weights (biases not counted). */
#define NETWORK_MAX_WEIGHTS 2000000

/* Used by the demos and tests when --seed is not given. The year of the
 * paper. */
#define NETWORK_DEFAULT_SEED 1986UL
/* Initial weights and biases are random in [-range, range). */
#define NETWORK_DEFAULT_INIT_RANGE 0.5
/* Random numbers skipped by network_seed_rng(). */
#define NETWORK_RNG_WARMUP_DRAWS 20

/* Defaults for network_default_train_settings(). */
#define NETWORK_DEFAULT_LEARNING_RATE 0.3
#define NETWORK_DEFAULT_MOMENTUM 0.9
#define NETWORK_DEFAULT_MAX_EPOCHS 5000
/* Stop when the mean squared error is at or below this. */
#define NETWORK_DEFAULT_MSE_TOLERANCE 0.001
/* Stop when the MSE has not beaten its best value so far by at least
 * this many... */
#define NETWORK_DEFAULT_MIN_IMPROVEMENT 0.000001
/* ...for this many epochs in a row. Backpropagation often sits on a long
 * flat stretch before it starts to learn, so this is generous. */
#define NETWORK_DEFAULT_PATIENCE_EPOCHS 200
/* Divergence: the MSE grew by more than NETWORK_DIVERGENCE_GROWTH_RATIO
 * (2 percent) this many epochs in a row... */
#define NETWORK_DEFAULT_DIVERGENCE_EPOCHS 5
/* ...or a weight (or bias) became larger than this, or not finite. */
#define NETWORK_DEFAULT_WEIGHT_LIMIT 1000000.0

#define NETWORK_DIVERGENCE_GROWTH_RATIO 1.02

typedef enum {
    NETWORK_ACTIVATION_SIGMOID,   /* outputs between 0 and 1 */
    NETWORK_ACTIVATION_TANH       /* outputs between -1 and +1 */
} NetworkActivation;

typedef enum {
    NETWORK_OUTPUT_SQUARED_ERROR, /* output units use the activation; squared error (1986) */
    NETWORK_OUTPUT_SOFTMAX        /* softmax outputs; cross-entropy loss */
} NetworkOutputKind;

/* Called once per trace line while an example is learned. The line has
 * no newline and no prefix. */
typedef void (*NetworkTraceFunction)(const char *trace_line, void *user_data);

/* Called after each training epoch with the mean squared error over all
 * examples at the end of the epoch. epoch_number starts at 1. */
typedef void (*NetworkEpochFunction)(size_t epoch_number, double mean_squared_error, void *user_data);

typedef struct {
    double learning_rate;            /* must be greater than 0 */
    double momentum;                 /* from 0 up to (not including) 1 */
    size_t max_epochs;               /* must be at least 1 */
    double mse_tolerance;            /* 0 or more */
    double min_improvement;          /* 0 or more */
    size_t patience_epochs;          /* at least 1 */
    size_t divergence_epochs;        /* at least 1 */
    double weight_limit;             /* greater than 0 */
    Rng *shuffle_rng;                /* NULL: examples keep their order */
    NetworkEpochFunction epoch_function;   /* may be NULL */
    void *epoch_user_data;
} NetworkTrainSettings;

typedef enum {
    NETWORK_STOPPED_BY_TOLERANCE,       /* MSE at or below mse_tolerance */
    NETWORK_STOPPED_BY_NO_IMPROVEMENT,  /* no real improvement for patience_epochs */
    NETWORK_STOPPED_BY_EPOCH_LIMIT,     /* max_epochs reached */
    NETWORK_STOPPED_BY_DIVERGENCE       /* learning rate too high */
} NetworkStopReason;

typedef struct {
    size_t epochs_run;
    double initial_mse;              /* before the first epoch */
    double final_mse;                /* after the last epoch run */
    NetworkStopReason stop_reason;
} NetworkTrainResult;

/* Fills settings with the NETWORK_DEFAULT_* values (no shuffling, no
 * epoch function). */
void network_default_train_settings(NetworkTrainSettings *settings);

/* New network with all weights and biases at 0. layer_sizes lists the
 * units per layer, input layer first; layer_count is at least 2 (inputs
 * and outputs) and at most NETWORK_MAX_LAYERS. Returns NULL for a bad
 * shape (a size of 0 or above NETWORK_MAX_UNITS_PER_LAYER, too many
 * weights, softmax with a single output) or when memory runs out. */
Network *network_create(const size_t *layer_sizes,
                        size_t layer_count,
                        NetworkActivation activation,
                        NetworkOutputKind output_kind);

void network_free(Network *network);

/* Seeds rng for a network and throws away the first few numbers. The
 * xorshift generator gives nearly the same first numbers for seeds that
 * are close together (1986 and 1987, say); skipping a few makes
 * neighbouring seeds give unrelated networks. */
void network_seed_rng(Rng *rng, unsigned long seed);

/* Sets every weight and bias to a random value in [-range, range). */
void network_randomize(Network *network, Rng *rng, double range);

size_t network_layer_count(const Network *network);
size_t network_layer_size(const Network *network, size_t layer);
size_t network_input_count(const Network *network);
size_t network_output_count(const Network *network);
NetworkActivation network_activation(const Network *network);
NetworkOutputKind network_output_kind(const Network *network);

/* Number of weights (without biases) and of weights plus biases. */
size_t network_weight_count(const Network *network);
size_t network_parameter_count(const Network *network);

/* Weight of the connection from unit `input` of layer-1 to unit `unit`
 * of `layer` (layer 1 or more). Returns 0 when out of range. */
double network_weight(const Network *network, size_t layer, size_t unit, size_t input);

/* Returns 1 on success, 0 when out of range. */
int network_set_weight(Network *network, size_t layer, size_t unit, size_t input, double weight);

double network_bias(const Network *network, size_t layer, size_t unit);
int network_set_bias(Network *network, size_t layer, size_t unit, double bias);

/* The value at the middle of the output range, used to turn a single
 * output into a 0/1 answer: 0.5 for sigmoid, 0 for tanh. */
double network_output_threshold(const Network *network);

/* Data files use targets 0 and 1. Sigmoid and softmax outputs use them
 * as they are; for tanh outputs this maps 0 -> -1 and 1 -> +1 (like
 * ADALINE's bipolar targets). Changes values in place. */
void network_scale_targets(const Network *network, double *values, size_t value_count);

/* Runs the forward pass. outputs receives output_count numbers. Returns
 * 1 on success, 0 when a count does not match the network. The values of
 * every unit stay available through network_unit_net/output until the
 * next forward pass. */
int network_forward(Network *network,
                    const double *inputs,
                    size_t input_count,
                    double *outputs,
                    size_t output_count);

/* net input and output of a unit after the last forward pass
 * (layer 0 is the inputs, whose "net" is the same as their output).
 * Returns 0 when out of range. */
double network_unit_net(const Network *network, size_t layer, size_t unit);
double network_unit_output(const Network *network, size_t layer, size_t unit);

/* The class answer: for a single output, 1 when it is at or above
 * network_output_threshold, else 0; for several outputs, the index of
 * the largest. Returns -1 when input_count is wrong. */
int network_classify(Network *network, const double *inputs, size_t input_count);

/* Pass NULL to switch tracing off. */
void network_set_trace(Network *network, NetworkTraceFunction trace_function, void *user_data);

/* Forward pass, backward pass, and the weight update with momentum, for
 * one example. targets must be in the range of the output (see
 * network_scale_targets). The loss before the update is stored in
 * *loss_before_update when that pointer is not NULL. Returns 1 on
 * success, 0 for bad counts or a learning rate of 0 or less or a
 * momentum outside [0, 1). */
int network_train_example(Network *network,
                          const double *inputs,
                          size_t input_count,
                          const double *targets,
                          size_t target_count,
                          double learning_rate,
                          double momentum,
                          double *loss_before_update);

/* Sets the remembered previous weight changes (the momentum) to 0. */
void network_reset_momentum(Network *network);

/* The loss of one example (1/2 sum of squares, or cross-entropy for
 * softmax). Returns 1 on success, 0 on bad counts. */
int network_example_loss(Network *network,
                         const double *inputs,
                         size_t input_count,
                         const double *targets,
                         size_t target_count,
                         double *loss);

/* Forward and backward pass only: fills in the deltas and changes no
 * weight. The gradient functions then give d(loss)/d(parameter), which
 * is minus delta times the input of the weight. Used by the tests to
 * check backpropagation against finite differences. */
int network_compute_gradients(Network *network,
                              const double *inputs,
                              size_t input_count,
                              const double *targets,
                              size_t target_count);
double network_weight_gradient(const Network *network, size_t layer, size_t unit, size_t input);
double network_bias_gradient(const Network *network, size_t layer, size_t unit);

/* The delta of a unit from the last backward pass. */
double network_unit_delta(const Network *network, size_t layer, size_t unit);

/* Mean squared error: the average of (target - output) squared over all
 * examples and outputs. inputs holds example_count rows of input_count
 * numbers, targets rows of output_count numbers. Returns 1 on success,
 * 0 on bad arguments. */
int network_mean_squared_error(Network *network,
                               const double *inputs,
                               const double *targets,
                               size_t example_count,
                               double *mean_squared_error);

/* Trains for epochs (one pass over all examples each) until a stopping
 * rule fires; see NetworkStopReason. The remembered momentum starts at 0.
 *
 * After divergence the weights are put back to the best epoch seen
 * (lowest MSE), so they are always finite.
 *
 * Returns 1 on success, 0 on bad arguments (nothing is changed then). */
int network_train(Network *network,
                  const double *inputs,
                  const double *targets,
                  size_t example_count,
                  const NetworkTrainSettings *settings,
                  NetworkTrainResult *result);

/* Network file format (plain text, ';' starts a comment):
 *
 *   backprop-network 1
 *   activation sigmoid            (or tanh)
 *   output squared-error          (or softmax)
 *   layers 2 2 1
 *   unit 1 1                      (layer 1, unit 1)
 *   bias -0.30000000000000004
 *   weight 0.5                    (one line per unit of the layer before)
 *   weight 0.25
 *   unit 1 2
 *   ...
 *
 * Layers and units come in order. Numbers are written with 17
 * significant digits, so a save followed by a load gives back exactly
 * the same network. */

/* Returns 1 on success; on failure 0 and a message in error_text. */
int network_save(const Network *network,
                 const char *path,
                 char *error_text,
                 size_t error_text_size);

/* On failure returns NULL and writes "file:line: what was expected". */
Network *network_load(const char *path, char *error_text, size_t error_text_size);

/* Same, but the file content is already in memory. */
Network *network_load_from_string(const char *text,
                                  const char *name,
                                  char *error_text,
                                  size_t error_text_size);

#endif
