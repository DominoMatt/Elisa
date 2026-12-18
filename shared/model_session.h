/* A model ready to use: its WordPiece tokenizer, its encoder and its
 * profile (prefix, pooling, maximum length) together. Only one session
 * should be open at a time; close it before opening the next (the memory
 * gate inside encoder_load checks free memory on every open). */
#ifndef MODEL_SESSION_H
#define MODEL_SESSION_H

#include <stddef.h>

#include "encoder.h"
#include "model_profile.h"
#include "wordpiece.h"

#define SESSION_ERROR_TEXT_SIZE 480
#define SESSION_VOCAB_FILE "vocab.txt"

typedef struct {
    ModelProfile profile;
    WordPiece *tokenizer;
    Encoder *encoder;
} ModelSession;

typedef struct {
    unsigned long *token_ids;
    size_t token_count;
    float *hidden_states;      /* token_count x hidden_size, last layer */
    float *sentence_vector;    /* hidden_size floats, or NULL for pooling "none" */
} SentenceResult;

ModelSession *session_open(const ModelProfile *profile,
                           unsigned long min_free_mb,
                           char *error_text,
                           size_t error_text_size);

void session_close(ModelSession *session);

/* Tokenizes prefix + text (prefix NULL: the profile's prefix), runs the
 * encoder and pools. Free the result with sentence_result_free. */
int session_encode(const ModelSession *session,
                   const char *prefix,
                   const char *text,
                   EncoderLayerHook hook,
                   void *hook_user_data,
                   SentenceResult *result,
                   char *error_text,
                   size_t error_text_size);

void sentence_result_free(SentenceResult *result);

#endif
