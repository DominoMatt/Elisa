#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "network.h"

#define TRACE_LINE_SIZE 256
#define UNIT_NAME_SIZE 64
/* Stuck at more than this times the starting MSE counts as divergence. */
#define STUCK_WORSE_RATIO 2.0
/* log() of anything smaller than this is replaced, so the loss stays finite. */
#define LOG_FLOOR 1e-300
#define NETWORK_FILE_MAGIC "backprop-network"
#define NETWORK_FILE_VERSION 1
#define NUMBER_FORMAT_EXACT "%.17g"
#define SIGMOID_SPLIT_POINT 0.0

struct Network {
    size_t layer_count;                         /* including the input layer */
    size_t layer_sizes[NETWORK_MAX_LAYERS];
    NetworkActivation activation;
    NetworkOutputKind output_kind;
    /* The arrays below are indexed by layer. Entry 0 (the input layer)
     * has no weights, biases or deltas. weights[layer] holds
     * size(layer) rows of size(layer - 1) numbers. */
    double *weights[NETWORK_MAX_LAYERS];
    double *biases[NETWORK_MAX_LAYERS];
    double *weight_velocity[NETWORK_MAX_LAYERS];   /* previous weight changes */
    double *bias_velocity[NETWORK_MAX_LAYERS];
    double *net_inputs[NETWORK_MAX_LAYERS];
    double *outputs[NETWORK_MAX_LAYERS];           /* layer 0: the inputs */
    double *deltas[NETWORK_MAX_LAYERS];
    NetworkTraceFunction trace_function;
    void *trace_user_data;
};

/* ------------------------------------------------------------------ */
/* Number helpers                                                       */
/* ------------------------------------------------------------------ */

/* A number is finite when it is not NaN (NaN is never equal to itself)
 * and not infinite (infinity minus itself is NaN, not 0). C89 has no
 * isfinite(). */
static int number_is_finite(double value)
{
    double difference_with_itself = value - value;

    if (value != value) {
        return 0;
    }
    if (difference_with_itself != 0.0) {
        return 0;
    }
    return 1;
}

static int number_is_within_limit(double value, double limit)
{
    if (!number_is_finite(value)) {
        return 0;
    }
    if (value > limit || value < -limit) {
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Creation and access                                                  */
/* ------------------------------------------------------------------ */

void network_default_train_settings(NetworkTrainSettings *settings)
{
    settings->learning_rate = NETWORK_DEFAULT_LEARNING_RATE;
    settings->momentum = NETWORK_DEFAULT_MOMENTUM;
    settings->max_epochs = NETWORK_DEFAULT_MAX_EPOCHS;
    settings->mse_tolerance = NETWORK_DEFAULT_MSE_TOLERANCE;
    settings->min_improvement = NETWORK_DEFAULT_MIN_IMPROVEMENT;
    settings->patience_epochs = NETWORK_DEFAULT_PATIENCE_EPOCHS;
    settings->divergence_epochs = NETWORK_DEFAULT_DIVERGENCE_EPOCHS;
    settings->weight_limit = NETWORK_DEFAULT_WEIGHT_LIMIT;
    settings->shuffle_rng = NULL;
    settings->epoch_function = NULL;
    settings->epoch_user_data = NULL;
}

static int shape_is_valid(const size_t *layer_sizes,
                          size_t layer_count,
                          NetworkOutputKind output_kind)
{
    size_t layer;
    size_t weight_total = 0;

    if (layer_sizes == NULL || layer_count < 2 || layer_count > NETWORK_MAX_LAYERS) {
        return 0;
    }
    for (layer = 0; layer < layer_count; layer++) {
        if (layer_sizes[layer] == 0 || layer_sizes[layer] > NETWORK_MAX_UNITS_PER_LAYER) {
            return 0;
        }
    }
    for (layer = 1; layer < layer_count; layer++) {
        weight_total = weight_total + layer_sizes[layer] * layer_sizes[layer - 1];
        if (weight_total > NETWORK_MAX_WEIGHTS) {
            return 0;
        }
    }
    if (output_kind == NETWORK_OUTPUT_SOFTMAX && layer_sizes[layer_count - 1] < 2) {
        return 0;
    }
    return 1;
}

static double *allocate_zeroed(size_t number_count)
{
    return (double *)calloc(number_count, sizeof(double));
}

/* Allocates every array of one layer. Returns 0 when memory runs out. */
static int allocate_layer(Network *network, size_t layer)
{
    size_t unit_count = network->layer_sizes[layer];

    network->outputs[layer] = allocate_zeroed(unit_count);
    if (network->outputs[layer] == NULL) {
        return 0;
    }
    if (layer == 0) {
        return 1;
    }
    network->weights[layer] = allocate_zeroed(unit_count * network->layer_sizes[layer - 1]);
    network->weight_velocity[layer] = allocate_zeroed(unit_count * network->layer_sizes[layer - 1]);
    network->biases[layer] = allocate_zeroed(unit_count);
    network->bias_velocity[layer] = allocate_zeroed(unit_count);
    network->net_inputs[layer] = allocate_zeroed(unit_count);
    network->deltas[layer] = allocate_zeroed(unit_count);
    if (network->weights[layer] == NULL || network->weight_velocity[layer] == NULL
        || network->biases[layer] == NULL || network->bias_velocity[layer] == NULL
        || network->net_inputs[layer] == NULL || network->deltas[layer] == NULL) {
        return 0;
    }
    return 1;
}

Network *network_create(const size_t *layer_sizes,
                        size_t layer_count,
                        NetworkActivation activation,
                        NetworkOutputKind output_kind)
{
    Network *network;
    size_t layer;

    if (!shape_is_valid(layer_sizes, layer_count, output_kind)) {
        return NULL;
    }
    network = (Network *)calloc(1, sizeof(Network));
    if (network == NULL) {
        return NULL;
    }
    network->layer_count = layer_count;
    network->activation = activation;
    network->output_kind = output_kind;
    for (layer = 0; layer < layer_count; layer++) {
        network->layer_sizes[layer] = layer_sizes[layer];
    }
    for (layer = 0; layer < layer_count; layer++) {
        if (!allocate_layer(network, layer)) {
            network_free(network);
            return NULL;
        }
    }
    return network;
}

void network_free(Network *network)
{
    size_t layer;

    if (network == NULL) {
        return;
    }
    for (layer = 0; layer < NETWORK_MAX_LAYERS; layer++) {
        free(network->weights[layer]);
        free(network->weight_velocity[layer]);
        free(network->biases[layer]);
        free(network->bias_velocity[layer]);
        free(network->net_inputs[layer]);
        free(network->outputs[layer]);
        free(network->deltas[layer]);
    }
    free(network);
}

void network_seed_rng(Rng *rng, unsigned long seed)
{
    int draw_index;

    rng_seed(rng, seed);
    for (draw_index = 0; draw_index < NETWORK_RNG_WARMUP_DRAWS; draw_index++) {
        rng_next(rng);
    }
}

void network_randomize(Network *network, Rng *rng, double range)
{
    size_t layer;
    size_t index;

    for (layer = 1; layer < network->layer_count; layer++) {
        size_t unit_count = network->layer_sizes[layer];
        size_t weight_total = unit_count * network->layer_sizes[layer - 1];

        for (index = 0; index < weight_total; index++) {
            network->weights[layer][index] = rng_next_range(rng, -range, range);
        }
        for (index = 0; index < unit_count; index++) {
            network->biases[layer][index] = rng_next_range(rng, -range, range);
        }
    }
    network_reset_momentum(network);
}

size_t network_layer_count(const Network *network)
{
    return network->layer_count;
}

size_t network_layer_size(const Network *network, size_t layer)
{
    if (layer >= network->layer_count) {
        return 0;
    }
    return network->layer_sizes[layer];
}

size_t network_input_count(const Network *network)
{
    return network->layer_sizes[0];
}

size_t network_output_count(const Network *network)
{
    return network->layer_sizes[network->layer_count - 1];
}

NetworkActivation network_activation(const Network *network)
{
    return network->activation;
}

NetworkOutputKind network_output_kind(const Network *network)
{
    return network->output_kind;
}

size_t network_weight_count(const Network *network)
{
    size_t layer;
    size_t weight_total = 0;

    for (layer = 1; layer < network->layer_count; layer++) {
        weight_total = weight_total + network->layer_sizes[layer] * network->layer_sizes[layer - 1];
    }
    return weight_total;
}

size_t network_parameter_count(const Network *network)
{
    size_t layer;
    size_t parameter_total = network_weight_count(network);

    for (layer = 1; layer < network->layer_count; layer++) {
        parameter_total = parameter_total + network->layer_sizes[layer];
    }
    return parameter_total;
}

static int weight_position_is_valid(const Network *network, size_t layer, size_t unit, size_t input)
{
    if (layer < 1 || layer >= network->layer_count) {
        return 0;
    }
    if (unit >= network->layer_sizes[layer] || input >= network->layer_sizes[layer - 1]) {
        return 0;
    }
    return 1;
}

static int unit_position_is_valid(const Network *network, size_t layer, size_t unit)
{
    if (layer < 1 || layer >= network->layer_count) {
        return 0;
    }
    return unit < network->layer_sizes[layer];
}

double network_weight(const Network *network, size_t layer, size_t unit, size_t input)
{
    size_t index;

    if (!weight_position_is_valid(network, layer, unit, input)) {
        return 0.0;
    }
    index = unit * network->layer_sizes[layer - 1] + input;
    return network->weights[layer][index];
}

int network_set_weight(Network *network, size_t layer, size_t unit, size_t input, double weight)
{
    size_t index;

    if (!weight_position_is_valid(network, layer, unit, input)) {
        return 0;
    }
    index = unit * network->layer_sizes[layer - 1] + input;
    network->weights[layer][index] = weight;
    return 1;
}

double network_bias(const Network *network, size_t layer, size_t unit)
{
    if (!unit_position_is_valid(network, layer, unit)) {
        return 0.0;
    }
    return network->biases[layer][unit];
}

int network_set_bias(Network *network, size_t layer, size_t unit, double bias)
{
    if (!unit_position_is_valid(network, layer, unit)) {
        return 0;
    }
    network->biases[layer][unit] = bias;
    return 1;
}

double network_output_threshold(const Network *network)
{
    if (network->activation == NETWORK_ACTIVATION_TANH) {
        return 0.0;
    }
    return 0.5;
}

void network_scale_targets(const Network *network, double *values, size_t value_count)
{
    size_t value_index;

    if (network->activation != NETWORK_ACTIVATION_TANH) {
        return;
    }
    if (network->output_kind == NETWORK_OUTPUT_SOFTMAX) {
        return;
    }
    for (value_index = 0; value_index < value_count; value_index++) {
        values[value_index] = values[value_index] * 2.0 - 1.0;
    }
}

void network_reset_momentum(Network *network)
{
    size_t layer;

    for (layer = 1; layer < network->layer_count; layer++) {
        size_t unit_count = network->layer_sizes[layer];
        size_t weight_total = unit_count * network->layer_sizes[layer - 1];

        memset(network->weight_velocity[layer], 0, weight_total * sizeof(double));
        memset(network->bias_velocity[layer], 0, unit_count * sizeof(double));
    }
}

void network_set_trace(Network *network, NetworkTraceFunction trace_function, void *user_data)
{
    network->trace_function = trace_function;
    network->trace_user_data = user_data;
}

double network_unit_net(const Network *network, size_t layer, size_t unit)
{
    if (layer == 0 && unit < network->layer_sizes[0]) {
        return network->outputs[0][unit];
    }
    if (!unit_position_is_valid(network, layer, unit)) {
        return 0.0;
    }
    return network->net_inputs[layer][unit];
}

double network_unit_output(const Network *network, size_t layer, size_t unit)
{
    if (layer >= network->layer_count || unit >= network->layer_sizes[layer]) {
        return 0.0;
    }
    return network->outputs[layer][unit];
}

double network_unit_delta(const Network *network, size_t layer, size_t unit)
{
    if (!unit_position_is_valid(network, layer, unit)) {
        return 0.0;
    }
    return network->deltas[layer][unit];
}

/* ------------------------------------------------------------------ */
/* Forward pass                                                         */
/* ------------------------------------------------------------------ */

static double sigmoid(double net)
{
    double exponential;

    /* Two forms, so that exp() never gets a large positive number. */
    if (net >= SIGMOID_SPLIT_POINT) {
        exponential = exp(-net);
        return 1.0 / (1.0 + exponential);
    }
    exponential = exp(net);
    return exponential / (1.0 + exponential);
}

static double squash(NetworkActivation activation, double net)
{
    if (activation == NETWORK_ACTIVATION_TANH) {
        return tanh(net);
    }
    return sigmoid(net);
}

/* The slope of the squashing function, written in terms of its own
 * output (which is how backpropagation has it at hand). */
static double squash_slope(NetworkActivation activation, double output)
{
    if (activation == NETWORK_ACTIVATION_TANH) {
        return 1.0 - output * output;
    }
    return output * (1.0 - output);
}

/* Net input of every unit of one layer, from the layer before it. */
static void compute_layer_nets(Network *network, size_t layer)
{
    size_t unit_count = network->layer_sizes[layer];
    size_t input_count = network->layer_sizes[layer - 1];
    size_t unit;
    size_t input;

    for (unit = 0; unit < unit_count; unit++) {
        const double *unit_weights = network->weights[layer] + unit * input_count;
        double net = network->biases[layer][unit];

        for (input = 0; input < input_count; input++) {
            double weighted_input = unit_weights[input] * network->outputs[layer - 1][input];

            net = net + weighted_input;
        }
        network->net_inputs[layer][unit] = net;
    }
}

static void apply_activation_to_layer(Network *network, size_t layer)
{
    size_t unit_count = network->layer_sizes[layer];
    size_t unit;

    for (unit = 0; unit < unit_count; unit++) {
        double net = network->net_inputs[layer][unit];

        network->outputs[layer][unit] = squash(network->activation, net);
    }
}

/* Softmax: output = exp(net) / sum of exp(net). The largest net is
 * subtracted first, which changes nothing in the result but keeps exp()
 * from overflowing. */
static void apply_softmax_to_layer(Network *network, size_t layer)
{
    size_t unit_count = network->layer_sizes[layer];
    size_t unit;
    double largest_net = network->net_inputs[layer][0];
    double exponential_sum = 0.0;

    for (unit = 1; unit < unit_count; unit++) {
        if (network->net_inputs[layer][unit] > largest_net) {
            largest_net = network->net_inputs[layer][unit];
        }
    }
    for (unit = 0; unit < unit_count; unit++) {
        double shifted_net = network->net_inputs[layer][unit] - largest_net;
        double exponential = exp(shifted_net);

        network->outputs[layer][unit] = exponential;
        exponential_sum = exponential_sum + exponential;
    }
    for (unit = 0; unit < unit_count; unit++) {
        network->outputs[layer][unit] = network->outputs[layer][unit] / exponential_sum;
    }
}

static void run_forward_pass(Network *network, const double *inputs)
{
    size_t layer;
    size_t last_layer = network->layer_count - 1;

    memcpy(network->outputs[0], inputs, network->layer_sizes[0] * sizeof(double));
    for (layer = 1; layer < network->layer_count; layer++) {
        compute_layer_nets(network, layer);
        if (layer == last_layer && network->output_kind == NETWORK_OUTPUT_SOFTMAX) {
            apply_softmax_to_layer(network, layer);
        } else {
            apply_activation_to_layer(network, layer);
        }
    }
}

int network_forward(Network *network,
                    const double *inputs,
                    size_t input_count,
                    double *outputs,
                    size_t output_count)
{
    size_t last_layer = network->layer_count - 1;

    if (input_count != network->layer_sizes[0] || output_count != network->layer_sizes[last_layer]) {
        return 0;
    }
    run_forward_pass(network, inputs);
    memcpy(outputs, network->outputs[last_layer], output_count * sizeof(double));
    return 1;
}

int network_classify(Network *network, const double *inputs, size_t input_count)
{
    size_t last_layer = network->layer_count - 1;
    size_t output_total = network->layer_sizes[last_layer];
    size_t unit;
    size_t largest_unit = 0;

    if (input_count != network->layer_sizes[0]) {
        return -1;
    }
    run_forward_pass(network, inputs);
    if (output_total == 1) {
        if (network->outputs[last_layer][0] >= network_output_threshold(network)) {
            return 1;
        }
        return 0;
    }
    for (unit = 1; unit < output_total; unit++) {
        if (network->outputs[last_layer][unit] > network->outputs[last_layer][largest_unit]) {
            largest_unit = unit;
        }
    }
    return (int)largest_unit;
}

/* ------------------------------------------------------------------ */
/* Loss                                                                 */
/* ------------------------------------------------------------------ */

/* The loss of the last forward pass for one example. */
static double loss_of_last_pass(const Network *network, const double *targets)
{
    size_t last_layer = network->layer_count - 1;
    size_t unit;
    double loss = 0.0;

    for (unit = 0; unit < network->layer_sizes[last_layer]; unit++) {
        double output = network->outputs[last_layer][unit];

        if (network->output_kind == NETWORK_OUTPUT_SOFTMAX) {
            double safe_output = output;

            if (safe_output < LOG_FLOOR) {
                safe_output = LOG_FLOOR;
            }
            loss = loss - targets[unit] * log(safe_output);
        } else {
            double error = targets[unit] - output;

            loss = loss + 0.5 * error * error;
        }
    }
    return loss;
}

static int example_counts_match(const Network *network, size_t input_count, size_t target_count)
{
    size_t last_layer = network->layer_count - 1;

    return input_count == network->layer_sizes[0] && target_count == network->layer_sizes[last_layer];
}

int network_example_loss(Network *network,
                         const double *inputs,
                         size_t input_count,
                         const double *targets,
                         size_t target_count,
                         double *loss)
{
    if (!example_counts_match(network, input_count, target_count)) {
        return 0;
    }
    run_forward_pass(network, inputs);
    *loss = loss_of_last_pass(network, targets);
    return 1;
}

int network_mean_squared_error(Network *network,
                               const double *inputs,
                               const double *targets,
                               size_t example_count,
                               double *mean_squared_error)
{
    size_t input_count = network->layer_sizes[0];
    size_t output_total = network->layer_sizes[network->layer_count - 1];
    size_t last_layer = network->layer_count - 1;
    size_t example_index;
    size_t unit;
    double squared_error_sum = 0.0;

    if (inputs == NULL || targets == NULL || example_count == 0) {
        return 0;
    }
    for (example_index = 0; example_index < example_count; example_index++) {
        const double *example_targets = targets + example_index * output_total;

        run_forward_pass(network, inputs + example_index * input_count);
        for (unit = 0; unit < output_total; unit++) {
            double error = example_targets[unit] - network->outputs[last_layer][unit];

            squared_error_sum = squared_error_sum + error * error;
        }
    }
    *mean_squared_error = squared_error_sum / (double)(example_count * output_total);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Backward pass                                                        */
/* ------------------------------------------------------------------ */

/* The blame of each output unit. For squared error it is
 * (target - output) times the slope; for softmax with cross-entropy the
 * slope cancels and it is just target - output. */
static void compute_output_deltas(Network *network, const double *targets)
{
    size_t last_layer = network->layer_count - 1;
    size_t unit;

    for (unit = 0; unit < network->layer_sizes[last_layer]; unit++) {
        double output = network->outputs[last_layer][unit];
        double error = targets[unit] - output;

        if (network->output_kind == NETWORK_OUTPUT_SOFTMAX) {
            network->deltas[last_layer][unit] = error;
        } else {
            double slope = squash_slope(network->activation, output);

            network->deltas[last_layer][unit] = error * slope;
        }
    }
}

/* The blame of a hidden unit: the blame of the units it feeds, carried
 * back along the weights, times its own slope. */
static void compute_hidden_deltas(Network *network, size_t layer)
{
    size_t unit_count = network->layer_sizes[layer];
    size_t next_unit_count = network->layer_sizes[layer + 1];
    size_t unit;
    size_t next_unit;

    for (unit = 0; unit < unit_count; unit++) {
        double blame_from_above = 0.0;
        double slope = squash_slope(network->activation, network->outputs[layer][unit]);

        for (next_unit = 0; next_unit < next_unit_count; next_unit++) {
            double next_delta = network->deltas[layer + 1][next_unit];
            double connecting_weight = network->weights[layer + 1][next_unit * unit_count + unit];

            blame_from_above = blame_from_above + next_delta * connecting_weight;
        }
        network->deltas[layer][unit] = blame_from_above * slope;
    }
}

static void run_backward_pass(Network *network, const double *targets)
{
    size_t layer;
    size_t last_layer = network->layer_count - 1;

    compute_output_deltas(network, targets);
    for (layer = last_layer; layer > 1; layer--) {
        compute_hidden_deltas(network, layer - 1);
    }
}

int network_compute_gradients(Network *network,
                              const double *inputs,
                              size_t input_count,
                              const double *targets,
                              size_t target_count)
{
    if (!example_counts_match(network, input_count, target_count)) {
        return 0;
    }
    run_forward_pass(network, inputs);
    run_backward_pass(network, targets);
    return 1;
}

double network_weight_gradient(const Network *network, size_t layer, size_t unit, size_t input)
{
    double delta;
    double input_value;

    if (!weight_position_is_valid(network, layer, unit, input)) {
        return 0.0;
    }
    delta = network->deltas[layer][unit];
    input_value = network->outputs[layer - 1][input];
    return -delta * input_value;
}

double network_bias_gradient(const Network *network, size_t layer, size_t unit)
{
    if (!unit_position_is_valid(network, layer, unit)) {
        return 0.0;
    }
    return -network->deltas[layer][unit];
}

/* ------------------------------------------------------------------ */
/* Tracing                                                              */
/* ------------------------------------------------------------------ */

static void emit_trace(const Network *network, const char *line)
{
    if (network->trace_function != NULL) {
        network->trace_function(line, network->trace_user_data);
    }
}

/* "input 2", "hidden 1 unit 2" or "output unit 1". */
static void describe_unit(const Network *network, size_t layer, size_t unit, char *name)
{
    size_t last_layer = network->layer_count - 1;

    if (layer == 0) {
        sprintf(name, "input %lu", (unsigned long)(unit + 1));
    } else if (layer == last_layer) {
        sprintf(name, "output unit %lu", (unsigned long)(unit + 1));
    } else {
        sprintf(name, "hidden %lu unit %lu", (unsigned long)layer, (unsigned long)(unit + 1));
    }
}

static void trace_number_list(const Network *network, const char *label, const double *values, size_t value_count)
{
    char line[TRACE_LINE_SIZE];
    size_t value_index;
    size_t used = (size_t)sprintf(line, "%s [", label);

    for (value_index = 0; value_index < value_count && used + 16 < TRACE_LINE_SIZE; value_index++) {
        const char *number_format = " %g";
        int added;

        if (value_index == 0) {
            number_format = "%g";
        }
        added = sprintf(line + used, number_format, values[value_index]);
        used = used + (size_t)added;
    }
    sprintf(line + used, "]");
    emit_trace(network, line);
}

static void trace_forward_pass(const Network *network, const double *inputs, const double *targets)
{
    char line[TRACE_LINE_SIZE];
    char name[UNIT_NAME_SIZE];
    size_t layer;
    size_t unit;

    if (network->trace_function == NULL) {
        return;
    }
    trace_number_list(network, "example: inputs", inputs, network->layer_sizes[0]);
    trace_number_list(network, "         target", targets, network->layer_sizes[network->layer_count - 1]);
    emit_trace(network, "forward pass (net = bias + sum of weight * input; output = squashed net):");
    for (layer = 1; layer < network->layer_count; layer++) {
        for (unit = 0; unit < network->layer_sizes[layer]; unit++) {
            describe_unit(network, layer, unit, name);
            sprintf(line, "  %s: net %+.4f, output %.4f", name,
                    network->net_inputs[layer][unit], network->outputs[layer][unit]);
            emit_trace(network, line);
        }
    }
}

static void trace_backward_pass(const Network *network)
{
    char line[TRACE_LINE_SIZE];
    char name[UNIT_NAME_SIZE];
    size_t layer;
    size_t unit;
    size_t last_layer = network->layer_count - 1;

    if (network->trace_function == NULL) {
        return;
    }
    emit_trace(network, "backward pass (delta = how much to change the unit's net input; blame flows backward):");
    for (layer = last_layer; layer >= 1; layer--) {
        for (unit = 0; unit < network->layer_sizes[layer]; unit++) {
            describe_unit(network, layer, unit, name);
            sprintf(line, "  %s: delta %+.6f", name, network->deltas[layer][unit]);
            emit_trace(network, line);
        }
    }
}

static void trace_change(const Network *network, size_t layer, size_t unit, const char *source_name,
                         double change, double old_value, double new_value)
{
    char line[TRACE_LINE_SIZE];
    char name[UNIT_NAME_SIZE];

    if (network->trace_function == NULL) {
        return;
    }
    describe_unit(network, layer, unit, name);
    sprintf(line, "  %s, %s: change %+.6f (%.6f -> %.6f)", name, source_name, change, old_value, new_value);
    emit_trace(network, line);
}

/* ------------------------------------------------------------------ */
/* Update                                                               */
/* ------------------------------------------------------------------ */

static void update_one_layer(Network *network, size_t layer, double learning_rate, double momentum)
{
    size_t unit_count = network->layer_sizes[layer];
    size_t input_count = network->layer_sizes[layer - 1];
    size_t unit;
    size_t input;

    for (unit = 0; unit < unit_count; unit++) {
        double delta = network->deltas[layer][unit];
        double old_bias = network->biases[layer][unit];
        double bias_change = learning_rate * delta + momentum * network->bias_velocity[layer][unit];

        network->biases[layer][unit] = old_bias + bias_change;
        network->bias_velocity[layer][unit] = bias_change;
        trace_change(network, layer, unit, "bias", bias_change, old_bias, network->biases[layer][unit]);
        for (input = 0; input < input_count; input++) {
            size_t index = unit * input_count + input;
            double input_value = network->outputs[layer - 1][input];
            double old_weight = network->weights[layer][index];
            double weight_change = learning_rate * delta * input_value
                                   + momentum * network->weight_velocity[layer][index];
            char source_name[UNIT_NAME_SIZE + 8];
            char input_name[UNIT_NAME_SIZE];

            network->weights[layer][index] = old_weight + weight_change;
            network->weight_velocity[layer][index] = weight_change;
            if (network->trace_function != NULL) {
                describe_unit(network, layer - 1, input, input_name);
                sprintf(source_name, "from %s", input_name);
                trace_change(network, layer, unit, source_name, weight_change, old_weight,
                             network->weights[layer][index]);
            }
        }
    }
}

int network_train_example(Network *network,
                          const double *inputs,
                          size_t input_count,
                          const double *targets,
                          size_t target_count,
                          double learning_rate,
                          double momentum,
                          double *loss_before_update)
{
    size_t layer;

    if (!example_counts_match(network, input_count, target_count)) {
        return 0;
    }
    if (!(learning_rate > 0.0) || !(momentum >= 0.0 && momentum < 1.0)) {
        return 0;
    }
    run_forward_pass(network, inputs);
    if (loss_before_update != NULL) {
        *loss_before_update = loss_of_last_pass(network, targets);
    }
    run_backward_pass(network, targets);
    trace_forward_pass(network, inputs, targets);
    trace_backward_pass(network);
    if (network->trace_function != NULL) {
        emit_trace(network, "weight changes (rate * delta * input + momentum * previous change):");
    }
    for (layer = 1; layer < network->layer_count; layer++) {
        update_one_layer(network, layer, learning_rate, momentum);
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Training                                                             */
/* ------------------------------------------------------------------ */

static void shuffle_order(size_t *order, size_t example_count, Rng *rng)
{
    size_t position;

    for (position = example_count; position > 1; position--) {
        size_t swap_with = rng_next_below(rng, position);
        size_t last_position = position - 1;
        size_t held_value = order[last_position];

        order[last_position] = order[swap_with];
        order[swap_with] = held_value;
    }
}

static int training_arguments_are_valid(const Network *network,
                                        const double *inputs,
                                        const double *targets,
                                        size_t example_count,
                                        const NetworkTrainSettings *settings)
{
    if (inputs == NULL || targets == NULL || settings == NULL) {
        return 0;
    }
    if (example_count == 0) {
        return 0;
    }
    if (!(settings->learning_rate > 0.0) || !number_is_finite(settings->learning_rate)) {
        return 0;
    }
    if (!(settings->momentum >= 0.0 && settings->momentum < 1.0)) {
        return 0;
    }
    if (settings->max_epochs == 0 || settings->patience_epochs == 0 || settings->divergence_epochs == 0) {
        return 0;
    }
    if (!(settings->mse_tolerance >= 0.0) || !(settings->min_improvement >= 0.0)) {
        return 0;
    }
    if (!(settings->weight_limit > 0.0)) {
        return 0;
    }
    return network != NULL;
}

static int all_parameters_are_within_limit(const Network *network, double limit)
{
    size_t layer;
    size_t index;

    for (layer = 1; layer < network->layer_count; layer++) {
        size_t unit_count = network->layer_sizes[layer];
        size_t weight_total = unit_count * network->layer_sizes[layer - 1];

        for (index = 0; index < weight_total; index++) {
            if (!number_is_within_limit(network->weights[layer][index], limit)) {
                return 0;
            }
        }
        for (index = 0; index < unit_count; index++) {
            if (!number_is_within_limit(network->biases[layer][index], limit)) {
                return 0;
            }
        }
    }
    return 1;
}

/* A copy of all weights and biases, layer by layer. */
static void save_snapshot(const Network *network, double *snapshot)
{
    size_t layer;
    size_t used = 0;

    for (layer = 1; layer < network->layer_count; layer++) {
        size_t unit_count = network->layer_sizes[layer];
        size_t weight_total = unit_count * network->layer_sizes[layer - 1];

        memcpy(snapshot + used, network->weights[layer], weight_total * sizeof(double));
        used = used + weight_total;
        memcpy(snapshot + used, network->biases[layer], unit_count * sizeof(double));
        used = used + unit_count;
    }
}

static void restore_snapshot(Network *network, const double *snapshot)
{
    size_t layer;
    size_t used = 0;

    for (layer = 1; layer < network->layer_count; layer++) {
        size_t unit_count = network->layer_sizes[layer];
        size_t weight_total = unit_count * network->layer_sizes[layer - 1];

        memcpy(network->weights[layer], snapshot + used, weight_total * sizeof(double));
        used = used + weight_total;
        memcpy(network->biases[layer], snapshot + used, unit_count * sizeof(double));
        used = used + unit_count;
    }
    network_reset_momentum(network);
}

/* What the stopping rules remember between epochs. */
typedef struct {
    double previous_mse;
    size_t growth_streak;
    double best_mse;
    double initial_mse;
    size_t epochs_without_improvement;
} StopTracker;

/* Counts epochs where the MSE grew clearly (more than 2 percent). */
static void update_growth_streak(StopTracker *tracker, double mse)
{
    double growth_limit = tracker->previous_mse * NETWORK_DIVERGENCE_GROWTH_RATIO;

    if (mse > growth_limit) {
        tracker->growth_streak = tracker->growth_streak + 1;
    } else {
        tracker->growth_streak = 0;
    }
    tracker->previous_mse = mse;
}

/* Counts epochs that did not beat the best MSE by min_improvement. */
static void update_improvement_count(StopTracker *tracker, double mse, double min_improvement)
{
    double improvement_needed = tracker->best_mse - min_improvement;

    if (mse < improvement_needed) {
        tracker->best_mse = mse;
        tracker->epochs_without_improvement = 0;
    } else {
        tracker->epochs_without_improvement = tracker->epochs_without_improvement + 1;
    }
}

/* Applies the stopping rules to the MSE of the epoch that just ended.
 * Returns 1 and sets *reason when training should stop. The order
 * matters: divergence first, then tolerance, then no improvement. */
static int should_stop(const Network *network,
                       const NetworkTrainSettings *settings,
                       StopTracker *tracker,
                       double mse,
                       NetworkStopReason *reason)
{
    if (!number_is_finite(mse) || !all_parameters_are_within_limit(network, settings->weight_limit)) {
        *reason = NETWORK_STOPPED_BY_DIVERGENCE;
        return 1;
    }
    update_growth_streak(tracker, mse);
    update_improvement_count(tracker, mse, settings->min_improvement);
    if (tracker->growth_streak >= settings->divergence_epochs) {
        *reason = NETWORK_STOPPED_BY_DIVERGENCE;
        return 1;
    }
    if (mse <= settings->mse_tolerance) {
        *reason = NETWORK_STOPPED_BY_TOLERANCE;
        return 1;
    }
    if (tracker->epochs_without_improvement >= settings->patience_epochs) {
        /* Stuck far above the starting error is not "settled": learning
         * made things worse, which is what a too-high rate does. */
        if (mse > tracker->initial_mse * STUCK_WORSE_RATIO) {
            *reason = NETWORK_STOPPED_BY_DIVERGENCE;
        } else {
            *reason = NETWORK_STOPPED_BY_NO_IMPROVEMENT;
        }
        return 1;
    }
    return 0;
}

static void run_one_epoch(Network *network,
                          const double *inputs,
                          const double *targets,
                          const size_t *order,
                          size_t example_count,
                          const NetworkTrainSettings *settings)
{
    size_t input_count = network->layer_sizes[0];
    size_t output_total = network->layer_sizes[network->layer_count - 1];
    size_t order_index;

    for (order_index = 0; order_index < example_count; order_index++) {
        size_t example_index = order[order_index];
        const double *example_inputs = inputs + example_index * input_count;
        const double *example_targets = targets + example_index * output_total;

        network_train_example(network, example_inputs, input_count, example_targets, output_total,
                              settings->learning_rate, settings->momentum, NULL);
    }
}

static void start_tracker(StopTracker *tracker, double first_mse)
{
    tracker->previous_mse = first_mse;
    tracker->growth_streak = 0;
    tracker->best_mse = first_mse;
    tracker->initial_mse = first_mse;
    tracker->epochs_without_improvement = 0;
}

int network_train(Network *network,
                  const double *inputs,
                  const double *targets,
                  size_t example_count,
                  const NetworkTrainSettings *settings,
                  NetworkTrainResult *result)
{
    size_t *order;
    double *best_snapshot;
    size_t order_index;
    size_t epoch_number;
    double best_mse;
    StopTracker tracker;

    if (!training_arguments_are_valid(network, inputs, targets, example_count, settings) || result == NULL) {
        return 0;
    }
    order = (size_t *)malloc(example_count * sizeof(size_t));
    best_snapshot = (double *)malloc(network_parameter_count(network) * sizeof(double));
    if (order == NULL || best_snapshot == NULL) {
        free(order);
        free(best_snapshot);
        return 0;
    }
    for (order_index = 0; order_index < example_count; order_index++) {
        order[order_index] = order_index;
    }
    network_reset_momentum(network);
    network_mean_squared_error(network, inputs, targets, example_count, &best_mse);
    save_snapshot(network, best_snapshot);
    start_tracker(&tracker, best_mse);
    result->epochs_run = 0;
    result->initial_mse = best_mse;
    result->final_mse = best_mse;
    result->stop_reason = NETWORK_STOPPED_BY_EPOCH_LIMIT;
    for (epoch_number = 1; epoch_number <= settings->max_epochs; epoch_number++) {
        double mse;
        int stop_now;

        if (settings->shuffle_rng != NULL) {
            shuffle_order(order, example_count, settings->shuffle_rng);
        }
        run_one_epoch(network, inputs, targets, order, example_count, settings);
        network_mean_squared_error(network, inputs, targets, example_count, &mse);
        result->epochs_run = epoch_number;
        result->final_mse = mse;
        if (settings->epoch_function != NULL) {
            settings->epoch_function(epoch_number, mse, settings->epoch_user_data);
        }
        if (number_is_finite(mse) && mse < best_mse) {
            best_mse = mse;
            save_snapshot(network, best_snapshot);
        }
        stop_now = should_stop(network, settings, &tracker, mse, &result->stop_reason);
        if (stop_now) {
            break;
        }
    }
    if (result->stop_reason == NETWORK_STOPPED_BY_DIVERGENCE) {
        restore_snapshot(network, best_snapshot);
    }
    free(order);
    free(best_snapshot);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Saving                                                               */
/* ------------------------------------------------------------------ */

static void set_plain_error(char *error_text, size_t error_text_size, const char *message)
{
    size_t message_length = strlen(message);

    if (error_text_size == 0) {
        return;
    }
    if (message_length > error_text_size - 1) {
        message_length = error_text_size - 1;
    }
    memcpy(error_text, message, message_length);
    error_text[message_length] = '\0';
}

static const char *activation_word(NetworkActivation activation)
{
    if (activation == NETWORK_ACTIVATION_TANH) {
        return "tanh";
    }
    return "sigmoid";
}

static const char *output_kind_word(NetworkOutputKind output_kind)
{
    if (output_kind == NETWORK_OUTPUT_SOFTMAX) {
        return "softmax";
    }
    return "squared-error";
}

static void write_unit(FILE *file, const Network *network, size_t layer, size_t unit)
{
    size_t input_count = network->layer_sizes[layer - 1];
    size_t input;

    fprintf(file, "unit %lu %lu\n", (unsigned long)layer, (unsigned long)(unit + 1));
    fprintf(file, "bias " NUMBER_FORMAT_EXACT "\n", network->biases[layer][unit]);
    for (input = 0; input < input_count; input++) {
        fprintf(file, "weight " NUMBER_FORMAT_EXACT "\n", network->weights[layer][unit * input_count + input]);
    }
}

int network_save(const Network *network,
                 const char *path,
                 char *error_text,
                 size_t error_text_size)
{
    FILE *file = fopen(path, "w");
    size_t layer;
    size_t unit;
    int close_result;
    char message[NETWORK_ERROR_TEXT_SIZE];

    if (file == NULL) {
        sprintf(message, "cannot write %.200s", path);
        set_plain_error(error_text, error_text_size, message);
        return 0;
    }
    fprintf(file, "; Backprop network. See README.md for the format.\n");
    fprintf(file, "%s %d\n", NETWORK_FILE_MAGIC, NETWORK_FILE_VERSION);
    fprintf(file, "activation %s\n", activation_word(network->activation));
    fprintf(file, "output %s\n", output_kind_word(network->output_kind));
    fprintf(file, "layers");
    for (layer = 0; layer < network->layer_count; layer++) {
        fprintf(file, " %lu", (unsigned long)network->layer_sizes[layer]);
    }
    fprintf(file, "\n");
    for (layer = 1; layer < network->layer_count; layer++) {
        for (unit = 0; unit < network->layer_sizes[layer]; unit++) {
            write_unit(file, network, layer, unit);
        }
    }
    close_result = fclose(file);
    if (close_result != 0) {
        sprintf(message, "cannot write %.200s", path);
        set_plain_error(error_text, error_text_size, message);
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Loading                                                              */
/* ------------------------------------------------------------------ */

#define MAX_WORDS_PER_LINE (NETWORK_MAX_LAYERS + 1)

/* Splits a line into at most MAX_WORDS_PER_LINE words (in place).
 * Returns the word count, or MAX_WORDS_PER_LINE + 1 when there are more. */
static int split_words(char *line, char **words)
{
    int word_count = 0;
    char *scan = line;

    for (;;) {
        while (*scan == ' ' || *scan == '\t') {
            scan = scan + 1;
        }
        if (*scan == '\0') {
            break;
        }
        if (word_count == MAX_WORDS_PER_LINE) {
            return MAX_WORDS_PER_LINE + 1;
        }
        words[word_count] = scan;
        word_count = word_count + 1;
        while (*scan != '\0' && *scan != ' ' && *scan != '\t') {
            scan = scan + 1;
        }
        if (*scan == '\0') {
            break;
        }
        *scan = '\0';
        scan = scan + 1;
    }
    return word_count;
}

typedef struct {
    const char *name;
    char *error_text;
    size_t error_text_size;
    int line_number;
    const char *text;
    size_t position;
} LoadContext;

static void fail_expected(const LoadContext *context, const char *message)
{
    file_util_set_error(context->error_text, context->error_text_size,
                        context->name, context->line_number, message);
}

/* Reads the next non-empty, non-comment line, split into words.
 * Returns the word count, or -1 at the end of the text. */
static int read_words_line(LoadContext *context, char *line_storage, char **words)
{
    for (;;) {
        char *trimmed_line;
        int has_line = file_util_next_line(context->text, &context->position,
                                           line_storage, FILE_UTIL_LINE_SIZE);

        if (!has_line) {
            /* Errors about a missing line point just past the last line. */
            context->line_number = context->line_number + 1;
            return -1;
        }
        context->line_number = context->line_number + 1;
        file_util_strip_comment(line_storage);
        trimmed_line = file_util_trim(line_storage);
        if (trimmed_line[0] != '\0') {
            return split_words(trimmed_line, words);
        }
    }
}

static int parse_whole_number(const char *token, size_t maximum, size_t *whole_number)
{
    double parsed_value;
    int is_number = file_util_parse_double(token, &parsed_value);
    unsigned long whole_value;

    if (!is_number) {
        return 0;
    }
    if (parsed_value < 1.0 || parsed_value > (double)maximum) {
        return 0;
    }
    whole_value = (unsigned long)parsed_value;
    if ((double)whole_value != parsed_value) {
        return 0;
    }
    *whole_number = (size_t)whole_value;
    return 1;
}

static int read_header(LoadContext *context)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(context, line_storage, words);
    char message[NETWORK_ERROR_TEXT_SIZE];

    if (word_count < 0) {
        sprintf(message, "expected '%s %d' but the file has no content",
                NETWORK_FILE_MAGIC, NETWORK_FILE_VERSION);
        fail_expected(context, message);
        return 0;
    }
    if (word_count != 2 || strcmp(words[0], NETWORK_FILE_MAGIC) != 0) {
        sprintf(message, "expected '%s %d'", NETWORK_FILE_MAGIC, NETWORK_FILE_VERSION);
        fail_expected(context, message);
        return 0;
    }
    if (strcmp(words[1], "1") != 0) {
        sprintf(message, "expected version %d, found '%.40s'", NETWORK_FILE_VERSION, words[1]);
        fail_expected(context, message);
        return 0;
    }
    return 1;
}

static int read_activation_line(LoadContext *context, NetworkActivation *activation)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(context, line_storage, words);

    if (word_count != 2 || strcmp(words[0], "activation") != 0) {
        fail_expected(context, "expected 'activation sigmoid' or 'activation tanh'");
        return 0;
    }
    if (strcmp(words[1], "sigmoid") == 0) {
        *activation = NETWORK_ACTIVATION_SIGMOID;
        return 1;
    }
    if (strcmp(words[1], "tanh") == 0) {
        *activation = NETWORK_ACTIVATION_TANH;
        return 1;
    }
    fail_expected(context, "expected 'sigmoid' or 'tanh' after 'activation'");
    return 0;
}

static int read_output_kind_line(LoadContext *context, NetworkOutputKind *output_kind)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(context, line_storage, words);

    if (word_count != 2 || strcmp(words[0], "output") != 0) {
        fail_expected(context, "expected 'output squared-error' or 'output softmax'");
        return 0;
    }
    if (strcmp(words[1], "squared-error") == 0) {
        *output_kind = NETWORK_OUTPUT_SQUARED_ERROR;
        return 1;
    }
    if (strcmp(words[1], "softmax") == 0) {
        *output_kind = NETWORK_OUTPUT_SOFTMAX;
        return 1;
    }
    fail_expected(context, "expected 'squared-error' or 'softmax' after 'output'");
    return 0;
}

static int read_layers_line(LoadContext *context, size_t *layer_sizes, size_t *layer_count)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(context, line_storage, words);
    int word_index;
    char message[NETWORK_ERROR_TEXT_SIZE];

    if (word_count < 3 || word_count > MAX_WORDS_PER_LINE || strcmp(words[0], "layers") != 0) {
        sprintf(message, "expected 'layers' followed by 2 to %d unit counts", NETWORK_MAX_LAYERS);
        fail_expected(context, message);
        return 0;
    }
    for (word_index = 1; word_index < word_count; word_index++) {
        size_t size;

        if (!parse_whole_number(words[word_index], NETWORK_MAX_UNITS_PER_LAYER, &size)) {
            sprintf(message, "expected a whole number from 1 to %d as a layer size, found '%.40s'",
                    NETWORK_MAX_UNITS_PER_LAYER, words[word_index]);
            fail_expected(context, message);
            return 0;
        }
        layer_sizes[word_index - 1] = size;
    }
    *layer_count = (size_t)(word_count - 1);
    return 1;
}

static int read_unit_line(LoadContext *context, size_t layer, size_t unit)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(context, line_storage, words);
    char message[NETWORK_ERROR_TEXT_SIZE];
    size_t found_layer;
    size_t found_unit;
    int is_expected_unit;

    sprintf(message, "expected 'unit %lu %lu'", (unsigned long)layer, (unsigned long)(unit + 1));
    if (word_count != 3 || strcmp(words[0], "unit") != 0) {
        fail_expected(context, message);
        return 0;
    }
    is_expected_unit = parse_whole_number(words[1], NETWORK_MAX_LAYERS, &found_layer)
                       && parse_whole_number(words[2], NETWORK_MAX_UNITS_PER_LAYER, &found_unit)
                       && found_layer == layer && found_unit == unit + 1;
    if (!is_expected_unit) {
        fail_expected(context, message);
        return 0;
    }
    return 1;
}

static int read_number_line(LoadContext *context, const char *keyword, double *value)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(context, line_storage, words);
    char message[NETWORK_ERROR_TEXT_SIZE];

    if (word_count != 2 || strcmp(words[0], keyword) != 0) {
        sprintf(message, "expected '%s NUMBER'", keyword);
        fail_expected(context, message);
        return 0;
    }
    if (!file_util_parse_double(words[1], value)) {
        sprintf(message, "expected a number after '%s', found '%.40s'", keyword, words[1]);
        fail_expected(context, message);
        return 0;
    }
    return 1;
}

static int read_unit_numbers(LoadContext *context, Network *network, size_t layer, size_t unit)
{
    size_t input_count = network->layer_sizes[layer - 1];
    size_t input;
    double bias;

    if (!read_unit_line(context, layer, unit)) {
        return 0;
    }
    if (!read_number_line(context, "bias", &bias)) {
        return 0;
    }
    network->biases[layer][unit] = bias;
    for (input = 0; input < input_count; input++) {
        double weight;

        if (!read_number_line(context, "weight", &weight)) {
            return 0;
        }
        network->weights[layer][unit * input_count + input] = weight;
    }
    return 1;
}

static int has_extra_content(LoadContext *context)
{
    char line_storage[FILE_UTIL_LINE_SIZE];
    char *words[MAX_WORDS_PER_LINE + 1];
    int word_count = read_words_line(context, line_storage, words);

    if (word_count < 0) {
        return 0;
    }
    fail_expected(context, "expected the end of the file after the last weight");
    return 1;
}

/* Reads every unit of every layer into the network. */
static int read_all_units(LoadContext *context, Network *network)
{
    size_t layer;
    size_t unit;

    for (layer = 1; layer < network->layer_count; layer++) {
        for (unit = 0; unit < network->layer_sizes[layer]; unit++) {
            if (!read_unit_numbers(context, network, layer, unit)) {
                return 0;
            }
        }
    }
    return 1;
}

static int read_shape(LoadContext *context,
                      NetworkActivation *activation,
                      NetworkOutputKind *output_kind,
                      size_t *layer_sizes,
                      size_t *layer_count)
{
    if (!read_header(context)) {
        return 0;
    }
    if (!read_activation_line(context, activation)) {
        return 0;
    }
    if (!read_output_kind_line(context, output_kind)) {
        return 0;
    }
    return read_layers_line(context, layer_sizes, layer_count);
}

Network *network_load_from_string(const char *text,
                                  const char *name,
                                  char *error_text,
                                  size_t error_text_size)
{
    LoadContext context;
    NetworkActivation activation;
    NetworkOutputKind output_kind;
    size_t layer_sizes[NETWORK_MAX_LAYERS];
    size_t layer_count;
    Network *network;
    char message[NETWORK_ERROR_TEXT_SIZE];

    context.name = name;
    context.error_text = error_text;
    context.error_text_size = error_text_size;
    context.line_number = 0;
    context.text = text;
    context.position = 0;
    if (!read_shape(&context, &activation, &output_kind, layer_sizes, &layer_count)) {
        return NULL;
    }
    network = network_create(layer_sizes, layer_count, activation, output_kind);
    if (network == NULL) {
        sprintf(message, "expected a network of at most %d weights (and 2 or more outputs for softmax)",
                NETWORK_MAX_WEIGHTS);
        fail_expected(&context, message);
        return NULL;
    }
    if (!read_all_units(&context, network) || has_extra_content(&context)) {
        network_free(network);
        return NULL;
    }
    return network;
}

Network *network_load(const char *path, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    Network *network;

    if (text == NULL) {
        return NULL;
    }
    network = network_load_from_string(text, path, error_text, error_text_size);
    free(text);
    return network;
}
