/* Reads config.json. See model_config.h. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "model_config.h"

#define MAX_HIDDEN_SIZE 16384UL
#define MAX_LAYER_COUNT 128UL
#define MAX_POSITIONS 65536UL
#define MAX_CONFIG_BYTES (1024UL * 1024UL)

static void set_error(char *error_text, size_t error_text_size, const char *name, const char *message)
{
    char text[MODEL_CONFIG_ERROR_TEXT_SIZE];

    sprintf(text, "%.120s: expected %.160s", name, message);
    strncpy(error_text, text, error_text_size - 1);
    error_text[error_text_size - 1] = '\0';
}

/* A positive whole number under limit, stored under key. */
static int read_count(const JsonValue *root,
                      const char *key,
                      unsigned long limit,
                      unsigned long *value,
                      const char *name,
                      char *error_text,
                      size_t error_text_size)
{
    const JsonValue *entry = json_object_get(root, key);
    char message[160];

    if (entry == NULL || entry->type != JSON_NUMBER) {
        sprintf(message, "a number for \"%.60s\"", key);
        set_error(error_text, error_text_size, name, message);
        return 0;
    }
    if (entry->number < 1.0 || entry->number > (double)limit
        || entry->number != (double)(unsigned long)entry->number) {
        sprintf(message, "\"%.60s\" to be a whole number from 1 to %lu", key, limit);
        set_error(error_text, error_text_size, name, message);
        return 0;
    }
    *value = (unsigned long)entry->number;
    return 1;
}

static int read_family(const JsonValue *root,
                       ModelConfig *config,
                       const char *name,
                       char *error_text,
                       size_t error_text_size)
{
    const JsonValue *type = json_object_get(root, "model_type");

    if (type == NULL || type->type != JSON_STRING) {
        set_error(error_text, error_text_size, name, "a string for \"model_type\"");
        return 0;
    }
    if (strcmp(type->string, "bert") == 0) {
        config->family = MODEL_FAMILY_BERT;
        return 1;
    }
    if (strcmp(type->string, "distilbert") == 0) {
        config->family = MODEL_FAMILY_DISTILBERT;
        return 1;
    }
    set_error(error_text, error_text_size, name, "\"model_type\" to be \"bert\" or \"distilbert\"");
    return 0;
}

static int read_bert_fields(const JsonValue *root,
                            ModelConfig *config,
                            const char *name,
                            char *error_text,
                            size_t error_text_size)
{
    const JsonValue *epsilon = json_object_get(root, "layer_norm_eps");

    if (!read_count(root, "hidden_size", MAX_HIDDEN_SIZE, &config->hidden_size, name, error_text, error_text_size)
        || !read_count(root, "num_hidden_layers", MAX_LAYER_COUNT, &config->layer_count, name, error_text, error_text_size)
        || !read_count(root, "num_attention_heads", MAX_HIDDEN_SIZE, &config->head_count, name, error_text, error_text_size)
        || !read_count(root, "intermediate_size", MAX_HIDDEN_SIZE * 8UL, &config->intermediate_size, name, error_text, error_text_size)) {
        return 0;
    }
    if (epsilon == NULL || epsilon->type != JSON_NUMBER || epsilon->number <= 0.0) {
        set_error(error_text, error_text_size, name, "a positive number for \"layer_norm_eps\"");
        return 0;
    }
    config->layer_norm_epsilon = epsilon->number;
    return 1;
}

static int read_distilbert_fields(const JsonValue *root,
                                  ModelConfig *config,
                                  const char *name,
                                  char *error_text,
                                  size_t error_text_size)
{
    if (!read_count(root, "dim", MAX_HIDDEN_SIZE, &config->hidden_size, name, error_text, error_text_size)
        || !read_count(root, "n_layers", MAX_LAYER_COUNT, &config->layer_count, name, error_text, error_text_size)
        || !read_count(root, "n_heads", MAX_HIDDEN_SIZE, &config->head_count, name, error_text, error_text_size)
        || !read_count(root, "hidden_dim", MAX_HIDDEN_SIZE * 8UL, &config->intermediate_size, name, error_text, error_text_size)) {
        return 0;
    }
    config->layer_norm_epsilon = DISTILBERT_LAYER_NORM_EPSILON;
    return 1;
}

int model_config_parse(const char *text,
                       size_t length,
                       const char *name,
                       ModelConfig *config,
                       char *error_text,
                       size_t error_text_size)
{
    JsonValue *root = json_parse(text, length, name, error_text, error_text_size);
    int fields_ok;

    if (root == NULL) {
        return 0;
    }
    if (root->type != JSON_OBJECT) {
        set_error(error_text, error_text_size, name, "a JSON object");
        json_free(root);
        return 0;
    }
    memset(config, 0, sizeof(*config));
    fields_ok = read_family(root, config, name, error_text, error_text_size);
    if (fields_ok && config->family == MODEL_FAMILY_BERT) {
        fields_ok = read_bert_fields(root, config, name, error_text, error_text_size);
    } else if (fields_ok) {
        fields_ok = read_distilbert_fields(root, config, name, error_text, error_text_size);
    }
    if (fields_ok) {
        fields_ok = read_count(root, "max_position_embeddings", MAX_POSITIONS, &config->max_positions,
                               name, error_text, error_text_size);
    }
    json_free(root);
    if (!fields_ok) {
        return 0;
    }
    if (config->hidden_size % config->head_count != 0) {
        set_error(error_text, error_text_size, name, "the hidden size to be a multiple of the head count");
        return 0;
    }
    return 1;
}

int model_config_load(const char *path, ModelConfig *config, char *error_text, size_t error_text_size)
{
    FILE *stream = fopen(path, "rb");
    char *text;
    size_t got;
    int parsed;

    if (stream == NULL) {
        set_error(error_text, error_text_size, path, "a readable file (cannot open it)");
        return 0;
    }
    text = (char *)malloc(MAX_CONFIG_BYTES + 1);
    if (text == NULL) {
        fclose(stream);
        set_error(error_text, error_text_size, path, "enough memory");
        return 0;
    }
    got = fread(text, 1, MAX_CONFIG_BYTES + 1, stream);
    fclose(stream);
    if (got > MAX_CONFIG_BYTES) {
        free(text);
        set_error(error_text, error_text_size, path, "a config file under 1 MB");
        return 0;
    }
    parsed = model_config_parse(text, got, path, config, error_text, error_text_size);
    free(text);
    return parsed;
}
