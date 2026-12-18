/* Model profiles: models.txt maps a short name to a directory, an input
 * prefix, a pooling mode and a maximum length.
 *
 *   ; a comment is a whole line starting with ;
 *   [e5]
 *   directory  = ../models/e5-small-v2
 *   prefix     = "query: "
 *   pooling    = mean_normalize
 *   max_length = 512
 *
 * pooling is one of:
 *   mean_normalize  mean over all tokens, then length 1 (MiniLM, e5)
 *   mean            mean over all tokens, not normalized (DistilBERT)
 *   none            no sentence vector, only per-token vectors
 * The prefix is in double quotes so trailing spaces can be kept. Errors
 * read "models.txt:LINE: expected ...". */
#ifndef MODEL_PROFILE_H
#define MODEL_PROFILE_H

#include <stddef.h>

#define PROFILE_ERROR_TEXT_SIZE 320
#define PROFILE_NAME_SIZE 32
#define PROFILE_TEXT_SIZE 256
#define PROFILE_MAX_COUNT 16
#define PROFILE_MAX_LENGTH_LIMIT 4096UL

typedef enum {
    POOLING_MEAN_NORMALIZE,
    POOLING_MEAN,
    POOLING_NONE
} PoolingMode;

typedef struct {
    char name[PROFILE_NAME_SIZE];
    char directory[PROFILE_TEXT_SIZE];
    char prefix[PROFILE_TEXT_SIZE];
    PoolingMode pooling;
    unsigned long max_length;
} ModelProfile;

typedef struct {
    ModelProfile profiles[PROFILE_MAX_COUNT];
    size_t count;
} ProfileTable;

int profile_table_parse(const char *text,
                        size_t length,
                        const char *name,
                        ProfileTable *table,
                        char *error_text,
                        size_t error_text_size);

int profile_table_load(const char *path, ProfileTable *table, char *error_text, size_t error_text_size);

/* The profile called name, or NULL. */
const ModelProfile *profile_table_find(const ProfileTable *table, const char *name);

const char *pooling_name(PoolingMode mode);

#endif
