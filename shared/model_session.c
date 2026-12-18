/* A model ready to use. See model_session.h. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_session.h"
#include "tensor_ops.h"

#define SESSION_PATH_SIZE 1024

static void set_error(char *error_text, size_t error_text_size, const char *message)
{
    strncpy(error_text, message, error_text_size - 1);
    error_text[error_text_size - 1] = '\0';
}

void session_close(ModelSession *session)
{
    if (session == NULL) {
        return;
    }
    encoder_free(session->encoder);
    wordpiece_free(session->tokenizer);
    free(session);
}

ModelSession *session_open(const ModelProfile *profile,
                           unsigned long min_free_mb,
                           char *error_text,
                           size_t error_text_size)
{
    ModelSession *session;
    char vocab_path[SESSION_PATH_SIZE];

    if (strlen(profile->directory) + strlen(SESSION_VOCAB_FILE) + 2 >= SESSION_PATH_SIZE) {
        set_error(error_text, error_text_size, "expected a shorter model directory path");
        return NULL;
    }
    session = (ModelSession *)calloc(1, sizeof(ModelSession));
    if (session == NULL) {
        set_error(error_text, error_text_size, "not enough memory for the session");
        return NULL;
    }
    session->profile = *profile;

    sprintf(vocab_path, "%s/%s", profile->directory, SESSION_VOCAB_FILE);
    session->tokenizer = wordpiece_load(vocab_path, error_text, error_text_size);
    if (session->tokenizer == NULL) {
        session_close(session);
        return NULL;
    }
    session->encoder = encoder_load(profile->directory, min_free_mb, error_text, error_text_size);
    if (session->encoder == NULL) {
        session_close(session);
        return NULL;
    }
    return session;
}

void sentence_result_free(SentenceResult *result)
{
    free(result->token_ids);
    free(result->hidden_states);
    free(result->sentence_vector);
    memset(result, 0, sizeof(*result));
}

/* Joins prefix and text into one new string. */
static char *join_text(const char *prefix, const char *text)
{
    size_t prefix_length = strlen(prefix);
    size_t text_length = strlen(text);
    char *joined = (char *)malloc(prefix_length + text_length + 1);

    if (joined == NULL) {
        return NULL;
    }
    memcpy(joined, prefix, prefix_length);
    memcpy(joined + prefix_length, text, text_length + 1);
    return joined;
}

static int copy_token_ids(const WordPieceEncoding *encoding, SentenceResult *result)
{
    size_t index;

    result->token_count = encoding->count;
    result->token_ids = (unsigned long *)malloc(encoding->count * sizeof(unsigned long));
    if (result->token_ids == NULL) {
        return 0;
    }
    for (index = 0; index < encoding->count; index++) {
        result->token_ids[index] = encoding->ids[index];
    }
    return 1;
}

static int pool_sentence_vector(const ModelSession *session, SentenceResult *result)
{
    size_t hidden_size = encoder_config(session->encoder)->hidden_size;

    if (session->profile.pooling == POOLING_NONE) {
        return 1;
    }
    result->sentence_vector = (float *)malloc(hidden_size * sizeof(float));
    if (result->sentence_vector == NULL) {
        return 0;
    }
    mean_over_rows(result->hidden_states, result->token_count, hidden_size, result->sentence_vector);
    if (session->profile.pooling == POOLING_MEAN_NORMALIZE) {
        l2_normalize(result->sentence_vector, hidden_size);
    }
    return 1;
}

int session_encode(const ModelSession *session,
                   const char *prefix,
                   const char *text,
                   EncoderLayerHook hook,
                   void *hook_user_data,
                   SentenceResult *result,
                   char *error_text,
                   size_t error_text_size)
{
    WordPieceEncoding encoding;
    char *full_text;
    size_t hidden_size = encoder_config(session->encoder)->hidden_size;
    int tokenized;
    int copied;
    int encoded;

    memset(result, 0, sizeof(*result));
    if (prefix == NULL) {
        prefix = session->profile.prefix;
    }
    full_text = join_text(prefix, text);
    if (full_text == NULL) {
        set_error(error_text, error_text_size, "not enough memory for the text");
        return 0;
    }
    tokenized = wordpiece_encode(session->tokenizer, full_text, strlen(full_text),
                                 session->profile.max_length, &encoding);
    free(full_text);
    if (!tokenized) {
        set_error(error_text, error_text_size, "not enough memory for the tokens");
        return 0;
    }
    copied = copy_token_ids(&encoding, result);
    wordpiece_encoding_free(&encoding);
    if (!copied) {
        set_error(error_text, error_text_size, "not enough memory for the tokens");
        return 0;
    }

    result->hidden_states = (float *)malloc(result->token_count * hidden_size * sizeof(float));
    if (result->hidden_states == NULL) {
        sentence_result_free(result);
        set_error(error_text, error_text_size, "not enough memory for the hidden states");
        return 0;
    }
    encoded = encoder_forward(session->encoder, result->token_ids, result->token_count,
                              result->hidden_states, hook, hook_user_data, error_text, error_text_size);
    if (!encoded || !pool_sentence_vector(session, result)) {
        if (encoded) {
            set_error(error_text, error_text_size, "not enough memory for the sentence vector");
        }
        sentence_result_free(result);
        return 0;
    }
    return 1;
}
