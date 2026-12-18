/* The transformer encoder. See encoder.h. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "memory_gate.h"
#include "safetensors.h"
#include "tensor_ops.h"

#define WEIGHT_BASE_NAME_SIZE 256
#define WEIGHT_NAME_SIZE (WEIGHT_BASE_NAME_SIZE + 16)
#define PATH_SIZE 1024
#define BERT_TOKEN_TYPE_ROWS 2

/* ------------------------------------------------------------------ */
/* Weight names per family                                              */
/* ------------------------------------------------------------------ */

/* Layer patterns have one %lu for the layer number; the loader adds
 * ".weight" and ".bias" (a LayerNorm's weight is its gain). */
typedef struct {
    const char *word_embeddings;
    const char *position_embeddings;
    const char *token_type_embeddings;   /* NULL: the family has none */
    const char *embeddings_norm;
    const char *query;
    const char *key;
    const char *value;
    const char *attention_output;
    const char *attention_norm;
    const char *feed_forward_in;
    const char *feed_forward_out;
    const char *output_norm;
} WeightNames;

static const WeightNames BERT_NAMES = {
    "embeddings.word_embeddings.weight",
    "embeddings.position_embeddings.weight",
    "embeddings.token_type_embeddings.weight",
    "embeddings.LayerNorm",
    "encoder.layer.%lu.attention.self.query",
    "encoder.layer.%lu.attention.self.key",
    "encoder.layer.%lu.attention.self.value",
    "encoder.layer.%lu.attention.output.dense",
    "encoder.layer.%lu.attention.output.LayerNorm",
    "encoder.layer.%lu.intermediate.dense",
    "encoder.layer.%lu.output.dense",
    "encoder.layer.%lu.output.LayerNorm"
};

static const WeightNames DISTILBERT_NAMES = {
    "distilbert.embeddings.word_embeddings.weight",
    "distilbert.embeddings.position_embeddings.weight",
    NULL,
    "distilbert.embeddings.LayerNorm",
    "distilbert.transformer.layer.%lu.attention.q_lin",
    "distilbert.transformer.layer.%lu.attention.k_lin",
    "distilbert.transformer.layer.%lu.attention.v_lin",
    "distilbert.transformer.layer.%lu.attention.out_lin",
    "distilbert.transformer.layer.%lu.sa_layer_norm",
    "distilbert.transformer.layer.%lu.ffn.lin1",
    "distilbert.transformer.layer.%lu.ffn.lin2",
    "distilbert.transformer.layer.%lu.output_layer_norm"
};

/* ------------------------------------------------------------------ */
/* Data                                                                 */
/* ------------------------------------------------------------------ */

typedef struct {
    float *weight;   /* out_dim x in_dim */
    float *bias;     /* out_dim */
} LinearWeights;

typedef struct {
    float *gain;
    float *bias;
} NormWeights;

typedef struct {
    LinearWeights query;
    LinearWeights key;
    LinearWeights value;
    LinearWeights attention_output;
    NormWeights attention_norm;
    LinearWeights feed_forward_in;
    LinearWeights feed_forward_out;
    NormWeights output_norm;
} LayerWeights;

struct Encoder {
    ModelConfig config;
    unsigned long vocab_size;
    float *word_embeddings;        /* vocab_size x hidden_size */
    float *position_embeddings;    /* max_positions x hidden_size */
    float *token_type_row_zero;    /* hidden_size, or NULL for DistilBERT */
    NormWeights embeddings_norm;
    LayerWeights *layers;
    unsigned long layers_loaded;
};

/* ------------------------------------------------------------------ */
/* Loading                                                              */
/* ------------------------------------------------------------------ */

static void set_error(char *error_text, size_t error_text_size, const char *message)
{
    strncpy(error_text, message, error_text_size - 1);
    error_text[error_text_size - 1] = '\0';
}

/* Reads one F32 tensor of exactly the given shape (dimension_count 1 or 2). */
static float *load_tensor(Safetensors *file,
                          const char *name,
                          unsigned long dimension_count,
                          unsigned long rows,
                          unsigned long columns,
                          char *error_text,
                          size_t error_text_size)
{
    const SafetensorsTensor *tensor = safetensors_find(file, name);
    float *values;
    char message[ENCODER_ERROR_TEXT_SIZE];
    int shape_ok;

    if (tensor == NULL) {
        sprintf(message, "expected a tensor named \"%.200s\" in the weights file", name);
        set_error(error_text, error_text_size, message);
        return NULL;
    }
    shape_ok = tensor->dimension_count == dimension_count && tensor->dimensions[0] == rows;
    if (dimension_count == 2) {
        shape_ok = shape_ok && tensor->dimensions[1] == columns;
    }
    if (!shape_ok) {
        sprintf(message, "expected tensor \"%.200s\" to have shape [%lu%s]; the file has %lu dimension(s), first %lu",
                name, rows, dimension_count == 2 ? ", cols" : "", tensor->dimension_count, tensor->dimensions[0]);
        set_error(error_text, error_text_size, message);
        return NULL;
    }
    values = (float *)malloc((size_t)tensor->element_count * sizeof(float));
    if (values == NULL) {
        sprintf(message, "not enough memory for tensor \"%.200s\"", name);
        set_error(error_text, error_text_size, message);
        return NULL;
    }
    if (!safetensors_read_f32(file, tensor, values, error_text, error_text_size)) {
        free(values);
        return NULL;
    }
    return values;
}

static int load_linear(Safetensors *file,
                       const char *pattern,
                       unsigned long layer_index,
                       unsigned long out_dim,
                       unsigned long in_dim,
                       LinearWeights *linear,
                       char *error_text,
                       size_t error_text_size)
{
    char base[WEIGHT_BASE_NAME_SIZE];
    char name[WEIGHT_NAME_SIZE];

    sprintf(base, pattern, layer_index);
    sprintf(name, "%s.weight", base);
    linear->weight = load_tensor(file, name, 2, out_dim, in_dim, error_text, error_text_size);
    if (linear->weight == NULL) {
        return 0;
    }
    sprintf(name, "%s.bias", base);
    linear->bias = load_tensor(file, name, 1, out_dim, 0, error_text, error_text_size);
    return linear->bias != NULL;
}

static int load_norm(Safetensors *file,
                     const char *pattern,
                     unsigned long layer_index,
                     unsigned long dim,
                     NormWeights *norm,
                     char *error_text,
                     size_t error_text_size)
{
    char base[WEIGHT_BASE_NAME_SIZE];
    char name[WEIGHT_NAME_SIZE];

    sprintf(base, pattern, layer_index);
    sprintf(name, "%s.weight", base);
    norm->gain = load_tensor(file, name, 1, dim, 0, error_text, error_text_size);
    if (norm->gain == NULL) {
        return 0;
    }
    sprintf(name, "%s.bias", base);
    norm->bias = load_tensor(file, name, 1, dim, 0, error_text, error_text_size);
    return norm->bias != NULL;
}

static void free_layer(LayerWeights *layer)
{
    free(layer->query.weight);
    free(layer->query.bias);
    free(layer->key.weight);
    free(layer->key.bias);
    free(layer->value.weight);
    free(layer->value.bias);
    free(layer->attention_output.weight);
    free(layer->attention_output.bias);
    free(layer->attention_norm.gain);
    free(layer->attention_norm.bias);
    free(layer->feed_forward_in.weight);
    free(layer->feed_forward_in.bias);
    free(layer->feed_forward_out.weight);
    free(layer->feed_forward_out.bias);
    free(layer->output_norm.gain);
    free(layer->output_norm.bias);
}

void encoder_free(Encoder *encoder)
{
    unsigned long index;

    if (encoder == NULL) {
        return;
    }
    for (index = 0; index < encoder->layers_loaded; index++) {
        free_layer(&encoder->layers[index]);
    }
    free(encoder->layers);
    free(encoder->word_embeddings);
    free(encoder->position_embeddings);
    free(encoder->token_type_row_zero);
    free(encoder->embeddings_norm.gain);
    free(encoder->embeddings_norm.bias);
    free(encoder);
}

static int load_layer(Safetensors *file,
                      const WeightNames *names,
                      const ModelConfig *config,
                      unsigned long layer_index,
                      LayerWeights *layer,
                      char *error_text,
                      size_t error_text_size)
{
    unsigned long hidden = config->hidden_size;
    unsigned long inner = config->intermediate_size;

    return load_linear(file, names->query, layer_index, hidden, hidden, &layer->query, error_text, error_text_size)
           && load_linear(file, names->key, layer_index, hidden, hidden, &layer->key, error_text, error_text_size)
           && load_linear(file, names->value, layer_index, hidden, hidden, &layer->value, error_text, error_text_size)
           && load_linear(file, names->attention_output, layer_index, hidden, hidden,
                          &layer->attention_output, error_text, error_text_size)
           && load_norm(file, names->attention_norm, layer_index, hidden, &layer->attention_norm,
                        error_text, error_text_size)
           && load_linear(file, names->feed_forward_in, layer_index, inner, hidden,
                          &layer->feed_forward_in, error_text, error_text_size)
           && load_linear(file, names->feed_forward_out, layer_index, hidden, inner,
                          &layer->feed_forward_out, error_text, error_text_size)
           && load_norm(file, names->output_norm, layer_index, hidden, &layer->output_norm,
                        error_text, error_text_size);
}

static int load_embeddings(Encoder *encoder,
                           Safetensors *file,
                           const WeightNames *names,
                           char *error_text,
                           size_t error_text_size)
{
    const ModelConfig *config = &encoder->config;
    const SafetensorsTensor *word_tensor = safetensors_find(file, names->word_embeddings);
    float *token_types;

    if (word_tensor == NULL || word_tensor->dimension_count != 2) {
        set_error(error_text, error_text_size, "expected a 2-D word embedding table in the weights file");
        return 0;
    }
    encoder->vocab_size = word_tensor->dimensions[0];
    encoder->word_embeddings = load_tensor(file, names->word_embeddings, 2, encoder->vocab_size,
                                           config->hidden_size, error_text, error_text_size);
    if (encoder->word_embeddings == NULL) {
        return 0;
    }
    encoder->position_embeddings = load_tensor(file, names->position_embeddings, 2, config->max_positions,
                                               config->hidden_size, error_text, error_text_size);
    if (encoder->position_embeddings == NULL) {
        return 0;
    }
    if (names->token_type_embeddings != NULL) {
        token_types = load_tensor(file, names->token_type_embeddings, 2, BERT_TOKEN_TYPE_ROWS,
                                  config->hidden_size, error_text, error_text_size);
        if (token_types == NULL) {
            return 0;
        }
        /* Every sentence is a single segment, so only row 0 is ever used. */
        encoder->token_type_row_zero = (float *)malloc(config->hidden_size * sizeof(float));
        if (encoder->token_type_row_zero == NULL) {
            free(token_types);
            set_error(error_text, error_text_size, "not enough memory for the token type row");
            return 0;
        }
        memcpy(encoder->token_type_row_zero, token_types, config->hidden_size * sizeof(float));
        free(token_types);
    }
    return load_norm(file, names->embeddings_norm, 0, config->hidden_size, &encoder->embeddings_norm,
                     error_text, error_text_size);
}

static int load_all_weights(Encoder *encoder,
                            Safetensors *file,
                            const WeightNames *names,
                            char *error_text,
                            size_t error_text_size)
{
    unsigned long layer_index;

    if (!load_embeddings(encoder, file, names, error_text, error_text_size)) {
        return 0;
    }
    encoder->layers = (LayerWeights *)calloc(encoder->config.layer_count, sizeof(LayerWeights));
    if (encoder->layers == NULL) {
        set_error(error_text, error_text_size, "not enough memory for the layer table");
        return 0;
    }
    for (layer_index = 0; layer_index < encoder->config.layer_count; layer_index++) {
        int layer_ok;

        /* Counted before loading, so a half-loaded layer is freed too. */
        encoder->layers_loaded = layer_index + 1;
        layer_ok = load_layer(file, names, &encoder->config, layer_index, &encoder->layers[layer_index],
                              error_text, error_text_size);
        if (!layer_ok) {
            return 0;
        }
    }
    return 1;
}

static int check_memory(const char *weights_path, unsigned long min_free_mb, char *error_text, size_t error_text_size)
{
    FILE *stream = fopen(weights_path, "rb");
    long size = 0;
    char message[MEMORY_GATE_MESSAGE_SIZE];
    MemoryGateDecision decision;

    if (stream != NULL) {
        fseek(stream, 0L, SEEK_END);
        size = ftell(stream);
        fclose(stream);
    }
    if (size < 0) {
        size = 0;
    }
    decision = memory_gate_check((unsigned long)size, min_free_mb, message, sizeof(message));
    if (decision == MEMORY_GATE_REFUSE) {
        set_error(error_text, error_text_size, message);
        return 0;
    }
    if (decision == MEMORY_GATE_ALLOW_UNKNOWN) {
        fprintf(stderr, "%s\n", message);
    }
    return 1;
}

Encoder *encoder_load(const char *directory,
                      unsigned long min_free_mb,
                      char *error_text,
                      size_t error_text_size)
{
    char config_path[PATH_SIZE];
    char weights_path[PATH_SIZE];
    Encoder *encoder;
    Safetensors *file;
    const WeightNames *names;
    int loaded;

    if (strlen(directory) + 32 >= PATH_SIZE) {
        set_error(error_text, error_text_size, "expected a shorter model directory path");
        return NULL;
    }
    sprintf(config_path, "%s/%s", directory, ENCODER_CONFIG_FILE);
    sprintf(weights_path, "%s/%s", directory, ENCODER_WEIGHTS_FILE);

    encoder = (Encoder *)calloc(1, sizeof(Encoder));
    if (encoder == NULL) {
        set_error(error_text, error_text_size, "not enough memory for the encoder");
        return NULL;
    }
    if (!model_config_load(config_path, &encoder->config, error_text, error_text_size)) {
        free(encoder);
        return NULL;
    }
    if (!check_memory(weights_path, min_free_mb, error_text, error_text_size)) {
        free(encoder);
        return NULL;
    }
    file = safetensors_open(weights_path, error_text, error_text_size);
    if (file == NULL) {
        free(encoder);
        return NULL;
    }
    if (encoder->config.family == MODEL_FAMILY_BERT) {
        names = &BERT_NAMES;
    } else {
        names = &DISTILBERT_NAMES;
    }
    loaded = load_all_weights(encoder, file, names, error_text, error_text_size);
    safetensors_close(file);
    if (!loaded) {
        encoder_free(encoder);
        return NULL;
    }
    return encoder;
}

const ModelConfig *encoder_config(const Encoder *encoder)
{
    return &encoder->config;
}

unsigned long encoder_vocab_size(const Encoder *encoder)
{
    return encoder->vocab_size;
}

const float *encoder_word_embedding(const Encoder *encoder, unsigned long token_id)
{
    if (token_id >= encoder->vocab_size) {
        return NULL;
    }
    return encoder->word_embeddings + token_id * encoder->config.hidden_size;
}

/* ------------------------------------------------------------------ */
/* Forward pass                                                         */
/* ------------------------------------------------------------------ */

typedef struct {
    float *query;
    float *key;
    float *value;
    float *context;
    float *projected;
    float *inner;
    float *scores;
} Workspace;

static void workspace_free(Workspace *workspace)
{
    free(workspace->query);
    free(workspace->key);
    free(workspace->value);
    free(workspace->context);
    free(workspace->projected);
    free(workspace->inner);
    free(workspace->scores);
}

static int workspace_allocate(Workspace *workspace, size_t token_count, const ModelConfig *config)
{
    size_t hidden_floats = token_count * config->hidden_size;
    size_t inner_floats = token_count * config->intermediate_size;

    memset(workspace, 0, sizeof(*workspace));
    workspace->query = (float *)malloc(hidden_floats * sizeof(float));
    workspace->key = (float *)malloc(hidden_floats * sizeof(float));
    workspace->value = (float *)malloc(hidden_floats * sizeof(float));
    workspace->context = (float *)malloc(hidden_floats * sizeof(float));
    workspace->projected = (float *)malloc(hidden_floats * sizeof(float));
    workspace->inner = (float *)malloc(inner_floats * sizeof(float));
    workspace->scores = (float *)malloc(token_count * sizeof(float));
    if (workspace->query == NULL || workspace->key == NULL || workspace->value == NULL
        || workspace->context == NULL || workspace->projected == NULL || workspace->inner == NULL
        || workspace->scores == NULL) {
        workspace_free(workspace);
        return 0;
    }
    return 1;
}

/* word vector + position vector (+ token type row 0), then LayerNorm. */
static void compute_embeddings(const Encoder *encoder,
                               const unsigned long *token_ids,
                               size_t token_count,
                               float *hidden)
{
    size_t hidden_size = encoder->config.hidden_size;
    size_t position;

    for (position = 0; position < token_count; position++) {
        const float *word_vector = encoder->word_embeddings + token_ids[position] * hidden_size;
        const float *position_vector = encoder->position_embeddings + position * hidden_size;
        float *row = hidden + position * hidden_size;
        size_t dimension;

        for (dimension = 0; dimension < hidden_size; dimension++) {
            double total = (double)word_vector[dimension] + (double)position_vector[dimension];

            if (encoder->token_type_row_zero != NULL) {
                total = total + (double)encoder->token_type_row_zero[dimension];
            }
            row[dimension] = (float)total;
        }
        layer_norm(row, row, hidden_size, encoder->embeddings_norm.gain, encoder->embeddings_norm.bias,
                   encoder->config.layer_norm_epsilon);
    }
}

/* Multi-head self-attention, writing the mixed values into workspace->context.
 * Each head looks at its own slice of head_dim columns of query, key, value. */
static void compute_attention(const ModelConfig *config, size_t token_count, Workspace *workspace)
{
    size_t hidden_size = config->hidden_size;
    size_t head_count = config->head_count;
    size_t head_dim = hidden_size / head_count;
    double scale = 1.0 / sqrt((double)head_dim);
    size_t head;

    for (head = 0; head < head_count; head++) {
        size_t column_start = head * head_dim;
        size_t query_position;

        for (query_position = 0; query_position < token_count; query_position++) {
            const float *query_vector = workspace->query + query_position * hidden_size + column_start;
            float *context_vector = workspace->context + query_position * hidden_size + column_start;
            size_t key_position;
            size_t dimension;

            for (key_position = 0; key_position < token_count; key_position++) {
                const float *key_vector = workspace->key + key_position * hidden_size + column_start;
                double attention_score = dot_product(query_vector, key_vector, head_dim) * scale;

                workspace->scores[key_position] = (float)attention_score;
            }
            softmax_in_place(workspace->scores, token_count);

            for (dimension = 0; dimension < head_dim; dimension++) {
                double weighted_sum = 0.0;

                for (key_position = 0; key_position < token_count; key_position++) {
                    const float *value_vector = workspace->value + key_position * hidden_size + column_start;

                    weighted_sum = weighted_sum + (double)workspace->scores[key_position] * (double)value_vector[dimension];
                }
                context_vector[dimension] = (float)weighted_sum;
            }
        }
    }
}

/* hidden = LayerNorm(hidden + sublayer_output), row by row. */
static void residual_and_norm(float *hidden,
                              const float *sublayer_output,
                              size_t token_count,
                              size_t hidden_size,
                              const NormWeights *norm,
                              double epsilon)
{
    size_t position;

    for (position = 0; position < token_count; position++) {
        float *row = hidden + position * hidden_size;
        const float *sublayer_row = sublayer_output + position * hidden_size;

        add_in_place(row, sublayer_row, hidden_size);
        layer_norm(row, row, hidden_size, norm->gain, norm->bias, epsilon);
    }
}

static void run_layer(const ModelConfig *config,
                      const LayerWeights *layer,
                      size_t token_count,
                      float *hidden,
                      Workspace *workspace)
{
    size_t hidden_size = config->hidden_size;
    size_t inner_size = config->intermediate_size;

    linear_layer(hidden, token_count, hidden_size, layer->query.weight, layer->query.bias, hidden_size,
                 workspace->query);
    linear_layer(hidden, token_count, hidden_size, layer->key.weight, layer->key.bias, hidden_size,
                 workspace->key);
    linear_layer(hidden, token_count, hidden_size, layer->value.weight, layer->value.bias, hidden_size,
                 workspace->value);

    compute_attention(config, token_count, workspace);

    linear_layer(workspace->context, token_count, hidden_size, layer->attention_output.weight,
                 layer->attention_output.bias, hidden_size, workspace->projected);
    residual_and_norm(hidden, workspace->projected, token_count, hidden_size, &layer->attention_norm,
                      config->layer_norm_epsilon);

    linear_layer(hidden, token_count, hidden_size, layer->feed_forward_in.weight, layer->feed_forward_in.bias,
                 inner_size, workspace->inner);
    gelu_in_place(workspace->inner, token_count * inner_size);
    linear_layer(workspace->inner, token_count, inner_size, layer->feed_forward_out.weight,
                 layer->feed_forward_out.bias, hidden_size, workspace->projected);
    residual_and_norm(hidden, workspace->projected, token_count, hidden_size, &layer->output_norm,
                      config->layer_norm_epsilon);
}

int encoder_forward(const Encoder *encoder,
                    const unsigned long *token_ids,
                    size_t token_count,
                    float *hidden_out,
                    EncoderLayerHook hook,
                    void *hook_user_data,
                    char *error_text,
                    size_t error_text_size)
{
    const ModelConfig *config = &encoder->config;
    Workspace workspace;
    size_t position;
    unsigned long layer_index;

    if (token_count == 0) {
        set_error(error_text, error_text_size, "expected at least one token");
        return 0;
    }
    if (token_count > config->max_positions) {
        set_error(error_text, error_text_size, "expected no more tokens than the model has positions");
        return 0;
    }
    for (position = 0; position < token_count; position++) {
        if (token_ids[position] >= encoder->vocab_size) {
            set_error(error_text, error_text_size, "expected every token id to be inside the vocabulary");
            return 0;
        }
    }
    if (!workspace_allocate(&workspace, token_count, config)) {
        set_error(error_text, error_text_size, "not enough memory for the activations");
        return 0;
    }

    compute_embeddings(encoder, token_ids, token_count, hidden_out);
    if (hook != NULL) {
        hook(hook_user_data, 0, hidden_out, token_count, config->hidden_size);
    }
    for (layer_index = 0; layer_index < config->layer_count; layer_index++) {
        run_layer(config, &encoder->layers[layer_index], token_count, hidden_out, &workspace);
        if (hook != NULL) {
            hook(hook_user_data, layer_index + 1, hidden_out, token_count, config->hidden_size);
        }
    }
    workspace_free(&workspace);
    return 1;
}
