/* The embedding store: one text file per model that keeps the encoder's
 * sentence vector for every distinct text it has ever embedded, so a model
 * runs on a sentence once and training, evaluation and later days reuse it.
 *
 * A vector depends only on the model, its profile settings and the exact
 * text. It does not depend on the label, the tag, or the data file the text
 * came from, so the store is keyed by the text alone and is shared by every
 * script and set. Relabeling data, retagging, reordering lines or moving a
 * line between train and test never needs a new embedding.
 *
 * Plain text. The first line is the header, fields separated by TABs:
 *     router-store 1  model=minilm  weights_bytes=90868376  prefix=""
 *                     pooling=mean_normalize  max_length=256  dimension=384
 * then one line per distinct text:
 *     text  v1 v2 v3 ...        (TAB between the text and the numbers,
 *                                spaces between the numbers)
 * Numbers are written with %.9g, which gives back the exact float.
 *
 * Opening a store checks the header against the current profile and weights
 * file. If the model name, the weights size, the prefix, the pooling or the
 * maximum length differs, the store is refused: vectors from different
 * settings are never mixed. Appending writes and flushes one line at a
 * time, so a run that is interrupted keeps what it embedded. A last line
 * that is cut off (no newline) is dropped with a warning when the store is
 * opened. */
#ifndef ROUTER_CACHE_H
#define ROUTER_CACHE_H

#include <stddef.h>

#include "model_profile.h"
#include "router_data.h"

#define STORE_MODEL_NAME_SIZE 32
#define STORE_POOLING_NAME_SIZE 24
#define STORE_PATH_SIZE 512
#define STORE_WARNING_TEXT_SIZE 320
#define STORE_FORMAT_NAME "router-store"
#define STORE_FORMAT_VERSION 1
#define LEGACY_CACHE_FORMAT_NAME "router-cache"
#define LEGACY_CACHE_FORMAT_VERSION 1

/* Everything a vector depends on besides the text. */
typedef struct {
    char model_name[STORE_MODEL_NAME_SIZE];
    unsigned long weights_bytes;
    char prefix[PROFILE_TEXT_SIZE];
    char pooling[STORE_POOLING_NAME_SIZE];
    unsigned long max_length;
    size_t dimension;   /* 0 while not known yet (before a model has run) */
} StoreIdentity;

typedef struct {
    StoreIdentity identity;
    char path[STORE_PATH_SIZE];
    int header_is_written;
    size_t count;
    size_t capacity;
    char **texts;       /* count texts, owned by the store */
    float *vectors;     /* count x identity.dimension */
    size_t *slots;      /* hash table: entry index + 1, 0 means empty */
    size_t slot_count;
} EmbeddingStore;

/* A block of vectors, one row per example of a set. */
typedef struct {
    size_t count;
    size_t dimension;
    float *vectors;
} VectorMatrix;

/* Builds the identity of a profile: its name, prefix, pooling and maximum
 * length, and the size of its weights file. The dimension stays 0. Does not
 * load the model. */
int store_identity_from_profile(const ModelProfile *profile,
                                StoreIdentity *identity,
                                char *error_text,
                                size_t error_text_size);

/* Opens the store at path, or starts an empty one when the file does not
 * exist (the file is only created by the first append). warning_text is ""
 * or says what was dropped. A header that differs from identity is refused
 * with a message that says what differs and how to rebuild. */
int store_open(EmbeddingStore *store,
               const char *path,
               const StoreIdentity *identity,
               char *warning_text,
               size_t warning_text_size,
               char *error_text,
               size_t error_text_size);

void store_close(EmbeddingStore *store);

/* The vector of text, or NULL when the text is not stored. The pointer is
 * valid until the next store_append or store_close. */
const float *store_find(const EmbeddingStore *store, const char *text);

/* Fixes the vector size when the store does not know it yet; refuses a size
 * that differs from the one the store has. */
int store_set_dimension(EmbeddingStore *store,
                        size_t dimension,
                        char *error_text,
                        size_t error_text_size);

/* Adds text and its vector to the store and appends one line to the file,
 * flushed. The text must not be stored yet and must not contain a TAB or a
 * line break. The dimension must be known. */
int store_append(EmbeddingStore *store,
                 const char *text,
                 const float *vector,
                 char *error_text,
                 size_t error_text_size);

/* Looks up the text of every example of set. On success fills matrix (free
 * it with vector_matrix_free) and returns 1. When some texts have no vector
 * it returns 0 with *missing_count above 0, and the first up to capacity
 * missing texts in first_missing (pointers into set). Any other failure
 * returns 0 with *missing_count 0 and a message. */
int store_gather(const EmbeddingStore *store,
                 const ExampleSet *set,
                 VectorMatrix *matrix,
                 const char **first_missing,
                 size_t first_missing_capacity,
                 size_t *missing_count,
                 char *error_text,
                 size_t error_text_size);

void vector_matrix_free(VectorMatrix *matrix);

/* Collects the distinct texts of the sets (pointers into the sets), sorted.
 * Free *texts with free(). */
int store_collect_distinct_texts(const ExampleSet *const *sets,
                                 size_t set_count,
                                 const char ***texts,
                                 size_t *text_count,
                                 char *error_text,
                                 size_t error_text_size);

/* One-time import of a cache file written by the older per-script format
 * (router-cache 1: a header, then intent, tag, text and vector per line).
 * Every text that is not stored yet is added. The model name and the
 * dimension must match the store; the import trusts that the file was made
 * with the current profile settings, because the old format did not record
 * them. A last line without a newline is dropped (warning_text says so). */
int store_import_legacy(EmbeddingStore *store,
                        const char *legacy_path,
                        size_t *imported_count,
                        size_t *already_stored_count,
                        char *warning_text,
                        size_t warning_text_size,
                        char *error_text,
                        size_t error_text_size);

#endif
