/* Reads a model's config.json. Two families are understood:
 *   BERT (MiniLM, e5):  hidden_size, num_hidden_layers, num_attention_heads,
 *                       intermediate_size, layer_norm_eps, max_position_embeddings
 *   DistilBERT:         dim, n_layers, n_heads, hidden_dim,
 *                       max_position_embeddings; its LayerNorm epsilon is
 *                       not in the file: it is 1e-12, as in the reference. */
#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#include <stddef.h>

#define MODEL_CONFIG_ERROR_TEXT_SIZE 320
#define DISTILBERT_LAYER_NORM_EPSILON 1e-12

typedef enum {
    MODEL_FAMILY_BERT,
    MODEL_FAMILY_DISTILBERT
} ModelFamily;

typedef struct {
    ModelFamily family;
    unsigned long hidden_size;
    unsigned long layer_count;
    unsigned long head_count;
    unsigned long intermediate_size;
    unsigned long max_positions;
    double layer_norm_epsilon;
} ModelConfig;

/* Returns 1, or 0 with "path:line:column: expected ..." / "path: expected ..." in error_text. */
int model_config_load(const char *path, ModelConfig *config, char *error_text, size_t error_text_size);

/* The same from text in memory (for tests). */
int model_config_parse(const char *text,
                       size_t length,
                       const char *name,
                       ModelConfig *config,
                       char *error_text,
                       size_t error_text_size);

#endif
