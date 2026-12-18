/* A transformer encoder (BERT and DistilBERT), run straight from a
 * safetensors file. The same engine runs MiniLM, e5 and DistilBERT; only
 * the table of weight names differs between the two families.
 *
 * What one forward pass does, for a list of token ids:
 *   1. Embeddings: for each token, word vector + position vector (+ the
 *      token-type vector, row 0, for BERT), then LayerNorm.
 *   2. For each layer (post-LN, as in BERT):
 *        query, key, value = three linear projections of the hidden states
 *        for every head: attention_scores = query . key / sqrt(head_dim)
 *                        weights = softmax(scores); context = weights . value
 *        attention_output = linear(context)
 *        hidden = LayerNorm(hidden + attention_output)        (residual)
 *        feed_forward = linear2(GELU(linear1(hidden)))
 *        hidden = LayerNorm(hidden + feed_forward)            (residual)
 *   3. The final hidden states are one vector per token.
 *
 * Loading reads only the tensors the encoder needs, so the pooler, the
 * integer position_ids and DistilBERT's masked-language-model head never
 * enter memory. Loading goes through the memory gate (memory_gate.h). */
#ifndef ENCODER_H
#define ENCODER_H

#include <stddef.h>

#include "model_config.h"

#define ENCODER_ERROR_TEXT_SIZE 480
#define ENCODER_WEIGHTS_FILE "model.safetensors"
#define ENCODER_CONFIG_FILE "config.json"

typedef struct Encoder Encoder;

/* Called after the embeddings (layer_index 0) and after each transformer
 * layer (1, 2, ...) with the hidden states as token_count x hidden_size. */
typedef void (*EncoderLayerHook)(void *user_data,
                                 unsigned long layer_index,
                                 const float *hidden_states,
                                 size_t token_count,
                                 size_t hidden_size);

/* Loads directory/config.json and directory/model.safetensors after
 * checking free memory. min_free_mb 0 means the default threshold (file
 * size + 200 MB). Returns NULL with a message in error_text on failure. */
Encoder *encoder_load(const char *directory,
                      unsigned long min_free_mb,
                      char *error_text,
                      size_t error_text_size);

void encoder_free(Encoder *encoder);

const ModelConfig *encoder_config(const Encoder *encoder);
unsigned long encoder_vocab_size(const Encoder *encoder);

/* The input (static) embedding of one token: the row of the word
 * embedding table, before position and context are added. NULL if the id
 * is out of range. Valid while the encoder lives. */
const float *encoder_word_embedding(const Encoder *encoder, unsigned long token_id);

/* Runs the encoder. hidden_out has room for token_count * hidden_size
 * floats and receives the last layer's hidden states. hook may be NULL.
 * Returns 1, or 0 with a message (empty input, too many tokens, a token id
 * outside the vocabulary, or out of memory). */
int encoder_forward(const Encoder *encoder,
                    const unsigned long *token_ids,
                    size_t token_count,
                    float *hidden_out,
                    EncoderLayerHook hook,
                    void *hook_user_data,
                    char *error_text,
                    size_t error_text_size);

#endif
