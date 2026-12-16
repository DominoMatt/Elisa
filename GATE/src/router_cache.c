#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "file_util.h"
#include "router_cache.h"

#define MESSAGE_SIZE 480
#define LONG_MESSAGE_SIZE 640
#define DETAIL_SIZE 240
#define STORE_HEADER_FIELD_COUNT 7
#define LEGACY_HEADER_FIELD_COUNT 5
#define SHOWN_PREFIX_LENGTH 40
#define SHOWN_PATH_LENGTH 200
#define FIRST_SLOT_COUNT 64
#define FIRST_CAPACITY 64
#define HASH_OFFSET_BASIS 2166136261UL
#define HASH_PRIME 16777619UL
#define HASH_MASK 0xFFFFFFFFUL
#define TEMPORARY_SUFFIX ".tmp"

static void copy_bounded(char *destination, size_t destination_size, const char *source)
{
    size_t copy_length = strlen(source);

    if (copy_length >= destination_size) {
        copy_length = destination_size - 1;
    }
    memcpy(destination, source, copy_length);
    destination[copy_length] = '\0';
}

/* ------------------------------------------------------------------ */
/* The identity of a store                                              */
/* ------------------------------------------------------------------ */

static int measure_file_size(const char *path, unsigned long *size)
{
    FILE *file = fopen(path, "rb");
    long end_position;

    if (file == NULL) {
        return 0;
    }
    fseek(file, 0L, SEEK_END);
    end_position = ftell(file);
    fclose(file);
    if (end_position < 0) {
        return 0;
    }
    *size = (unsigned long)end_position;
    return 1;
}

static int text_has_forbidden_character(const char *text)
{
    return strchr(text, '\t') != NULL || strchr(text, '\n') != NULL || strchr(text, '\r') != NULL;
}

int store_identity_from_profile(const ModelProfile *profile,
                                StoreIdentity *identity,
                                char *error_text,
                                size_t error_text_size)
{
    char weights_path[PROFILE_TEXT_SIZE + 40];
    char message[MESSAGE_SIZE];

    memset(identity, 0, sizeof(*identity));
    if (text_has_forbidden_character(profile->prefix)) {
        file_util_set_error(error_text, error_text_size, profile->name, 0,
                            "the prefix must not contain a TAB or a line break");
        return 0;
    }
    sprintf(weights_path, "%s/%s", profile->directory, ENCODER_WEIGHTS_FILE);
    if (!measure_file_size(weights_path, &identity->weights_bytes)) {
        sprintf(message, "cannot read the weights file %.200s", weights_path);
        file_util_set_error(error_text, error_text_size, profile->name, 0, message);
        return 0;
    }
    copy_bounded(identity->model_name, sizeof(identity->model_name), profile->name);
    copy_bounded(identity->prefix, sizeof(identity->prefix), profile->prefix);
    copy_bounded(identity->pooling, sizeof(identity->pooling), pooling_name(profile->pooling));
    identity->max_length = profile->max_length;
    identity->dimension = 0;
    return 1;
}

/* Returns 1 when the two identities agree. Otherwise writes the first
 * difference into detail. A dimension of 0 on either side is "not known"
 * and is not compared. */
static int identities_agree(const StoreIdentity *stored, const StoreIdentity *current, char *detail)
{
    if (strcmp(stored->model_name, current->model_name) != 0) {
        sprintf(detail, "the store holds model %.40s, this is model %.40s", stored->model_name, current->model_name);
        return 0;
    }
    if (stored->weights_bytes != current->weights_bytes) {
        sprintf(detail, "the weights file is now %lu bytes, the store was built with %lu bytes",
                current->weights_bytes, stored->weights_bytes);
        return 0;
    }
    if (strcmp(stored->prefix, current->prefix) != 0) {
        sprintf(detail, "the prefix is now \"%.*s\", the store was built with \"%.*s\"", SHOWN_PREFIX_LENGTH,
                current->prefix, SHOWN_PREFIX_LENGTH, stored->prefix);
        return 0;
    }
    if (strcmp(stored->pooling, current->pooling) != 0) {
        sprintf(detail, "the pooling is now %.20s, the store was built with %.20s", current->pooling, stored->pooling);
        return 0;
    }
    if (stored->max_length != current->max_length) {
        sprintf(detail, "max_length is now %lu, the store was built with %lu", current->max_length,
                stored->max_length);
        return 0;
    }
    if (stored->dimension != 0 && current->dimension != 0 && stored->dimension != current->dimension) {
        sprintf(detail, "the vectors have %lu dimensions now, the store has %lu", (unsigned long)current->dimension,
                (unsigned long)stored->dimension);
        return 0;
    }
    return 1;
}

static void report_identity_mismatch(const char *path,
                                     const char *model_name,
                                     const char *detail,
                                     char *error_text,
                                     size_t error_text_size)
{
    char message[LONG_MESSAGE_SIZE];

    sprintf(message,
            "%.*s: the model or its settings changed (%.200s). Vectors made with different settings are never "
            "mixed. Delete the store, or run router embed --model %.30s --rebuild, to embed again from scratch",
            SHOWN_PATH_LENGTH, path, detail, model_name);
    copy_bounded(error_text, error_text_size, message);
}

/* ------------------------------------------------------------------ */
/* The header line                                                      */
/* ------------------------------------------------------------------ */

static void write_header(FILE *file, const StoreIdentity *identity)
{
    fprintf(file, "%s %d\tmodel=%s\tweights_bytes=%lu\tprefix=\"%s\"\tpooling=%s\tmax_length=%lu\tdimension=%lu\n",
            STORE_FORMAT_NAME, STORE_FORMAT_VERSION, identity->model_name, identity->weights_bytes,
            identity->prefix, identity->pooling, identity->max_length, (unsigned long)identity->dimension);
}

/* Reads "key=value" from a header field; returns the value or NULL. */
static const char *header_value(const char *field, const char *key)
{
    size_t key_length = strlen(key);

    if (strncmp(field, key, key_length) == 0 && field[key_length] == '=') {
        return field + key_length + 1;
    }
    return NULL;
}

/* Cuts header_line at its TABs. Returns how many fields there are. */
static size_t split_header(char *header_line, char **fields, size_t field_capacity)
{
    char *scan = header_line;
    size_t field_count = 0;

    while (field_count < field_capacity) {
        char *tab;

        fields[field_count] = scan;
        field_count++;
        tab = strchr(scan, '\t');
        if (tab == NULL) {
            break;
        }
        *tab = '\0';
        scan = tab + 1;
    }
    return field_count;
}

static int parse_whole_field(const char *field, const char *key, unsigned long *number)
{
    const char *value = header_value(field, key);
    char *end = NULL;

    if (value == NULL || value[0] < '0' || value[0] > '9') {
        return 0;
    }
    *number = strtoul(value, &end, 10);
    return *end == '\0';
}

static int parse_store_header(char *header_line,
                              const char *path,
                              StoreIdentity *identity,
                              char *error_text,
                              size_t error_text_size)
{
    char *fields[STORE_HEADER_FIELD_COUNT];
    size_t field_count = split_header(header_line, fields, STORE_HEADER_FIELD_COUNT);
    char expected_magic[48];
    const char *value;
    size_t prefix_length;
    unsigned long dimension = 0;

    memset(identity, 0, sizeof(*identity));
    sprintf(expected_magic, "%s %d", STORE_FORMAT_NAME, STORE_FORMAT_VERSION);
    if (field_count != STORE_HEADER_FIELD_COUNT || strcmp(fields[0], expected_magic) != 0) {
        file_util_set_error(error_text, error_text_size, path, 1,
                            "expected the header: router-store 1, model=, weights_bytes=, prefix=, pooling=, "
                            "max_length=, dimension=");
        return 0;
    }
    value = header_value(fields[1], "model");
    if (value == NULL || value[0] == '\0' || strlen(value) >= sizeof(identity->model_name)) {
        file_util_set_error(error_text, error_text_size, path, 1, "expected model=NAME");
        return 0;
    }
    strcpy(identity->model_name, value);
    if (!parse_whole_field(fields[2], "weights_bytes", &identity->weights_bytes)) {
        file_util_set_error(error_text, error_text_size, path, 1, "expected weights_bytes=N");
        return 0;
    }
    value = header_value(fields[3], "prefix");
    prefix_length = value == NULL ? 0 : strlen(value);
    if (value == NULL || prefix_length < 2 || value[0] != '"' || value[prefix_length - 1] != '"'
        || prefix_length - 2 >= sizeof(identity->prefix)) {
        file_util_set_error(error_text, error_text_size, path, 1, "expected prefix=\"TEXT\" (in double quotes)");
        return 0;
    }
    memcpy(identity->prefix, value + 1, prefix_length - 2);
    identity->prefix[prefix_length - 2] = '\0';
    value = header_value(fields[4], "pooling");
    if (value == NULL || value[0] == '\0' || strlen(value) >= sizeof(identity->pooling)) {
        file_util_set_error(error_text, error_text_size, path, 1, "expected pooling=NAME");
        return 0;
    }
    strcpy(identity->pooling, value);
    if (!parse_whole_field(fields[5], "max_length", &identity->max_length)) {
        file_util_set_error(error_text, error_text_size, path, 1, "expected max_length=N");
        return 0;
    }
    if (!parse_whole_field(fields[6], "dimension", &dimension) || dimension == 0) {
        file_util_set_error(error_text, error_text_size, path, 1, "expected dimension=N (a positive whole number)");
        return 0;
    }
    identity->dimension = (size_t)dimension;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Numbers                                                              */
/* ------------------------------------------------------------------ */

/* Reads dimension numbers from text into vector; nothing may follow them. */
static int parse_vector(const char *text, size_t dimension, float *vector)
{
    const char *scan = text;
    size_t component;

    for (component = 0; component < dimension; component++) {
        char *end = NULL;
        double value;

        errno = 0;
        value = strtod(scan, &end);
        if (end == scan || errno != 0) {
            return 0;
        }
        vector[component] = (float)value;
        scan = end;
    }
    while (*scan == ' ') {
        scan++;
    }
    return *scan == '\0';
}

static int write_entry(FILE *file, const char *text, const float *vector, size_t dimension)
{
    size_t component;

    fputs(text, file);
    fputc('\t', file);
    for (component = 0; component < dimension; component++) {
        if (component > 0) {
            fputc(' ', file);
        }
        fprintf(file, "%.9g", (double)vector[component]);
    }
    fputc('\n', file);
    return ferror(file) == 0;
}

/* ------------------------------------------------------------------ */
/* The hash table                                                       */
/* ------------------------------------------------------------------ */

/* FNV-1a over the bytes of the text, kept to 32 bits. */
static unsigned long hash_text(const char *text)
{
    unsigned long hash = HASH_OFFSET_BASIS;
    const unsigned char *scan = (const unsigned char *)text;

    while (*scan != '\0') {
        hash = hash ^ (unsigned long)*scan;
        hash = (hash * HASH_PRIME) & HASH_MASK;
        scan++;
    }
    return hash;
}

/* The slot that holds text, or the empty slot where it would go.
 * slot_count must be a power of two and larger than the entry count. */
static size_t find_slot(const EmbeddingStore *store, const char *text)
{
    size_t slot_mask = store->slot_count - 1;
    size_t slot = (size_t)hash_text(text) & slot_mask;

    while (store->slots[slot] != 0) {
        size_t entry_index = store->slots[slot] - 1;

        if (strcmp(store->texts[entry_index], text) == 0) {
            return slot;
        }
        slot = (slot + 1) & slot_mask;
    }
    return slot;
}

static int rebuild_slots(EmbeddingStore *store, size_t new_slot_count)
{
    size_t *new_slots = (size_t *)calloc(new_slot_count, sizeof(size_t));
    size_t *old_slots = store->slots;
    size_t entry_index;

    if (new_slots == NULL) {
        return 0;
    }
    store->slots = new_slots;
    store->slot_count = new_slot_count;
    for (entry_index = 0; entry_index < store->count; entry_index++) {
        size_t slot = find_slot(store, store->texts[entry_index]);

        store->slots[slot] = entry_index + 1;
    }
    free(old_slots);
    return 1;
}

static int reserve_entries(EmbeddingStore *store)
{
    size_t new_capacity;
    char **new_texts;
    float *new_vectors;
    size_t dimension = store->identity.dimension;

    if (store->count < store->capacity) {
        return 1;
    }
    new_capacity = store->capacity == 0 ? FIRST_CAPACITY : store->capacity * 2;
    new_texts = (char **)realloc(store->texts, new_capacity * sizeof(char *));
    if (new_texts == NULL) {
        return 0;
    }
    store->texts = new_texts;
    new_vectors = (float *)realloc(store->vectors, new_capacity * dimension * sizeof(float));
    if (new_vectors == NULL) {
        return 0;
    }
    store->vectors = new_vectors;
    store->capacity = new_capacity;
    return 1;
}

/* Adds an entry to memory only. The text must not be stored yet. */
static int add_in_memory(EmbeddingStore *store, const char *text, const float *vector)
{
    size_t dimension = store->identity.dimension;
    size_t text_length = strlen(text);
    char *text_copy;
    size_t slot;

    if (!reserve_entries(store)) {
        return 0;
    }
    if (store->slot_count == 0 || (store->count + 1) * 2 > store->slot_count) {
        size_t new_slot_count = store->slot_count == 0 ? FIRST_SLOT_COUNT : store->slot_count * 2;

        if (!rebuild_slots(store, new_slot_count)) {
            return 0;
        }
    }
    text_copy = (char *)malloc(text_length + 1);
    if (text_copy == NULL) {
        return 0;
    }
    memcpy(text_copy, text, text_length + 1);
    store->texts[store->count] = text_copy;
    memcpy(store->vectors + store->count * dimension, vector, dimension * sizeof(float));
    store->count++;
    slot = find_slot(store, text_copy);
    store->slots[slot] = store->count;
    return 1;
}

const float *store_find(const EmbeddingStore *store, const char *text)
{
    size_t slot;

    if (store->slot_count == 0) {
        return NULL;
    }
    slot = find_slot(store, text);
    if (store->slots[slot] == 0) {
        return NULL;
    }
    return store->vectors + (store->slots[slot] - 1) * store->identity.dimension;
}

void store_close(EmbeddingStore *store)
{
    size_t entry_index;

    for (entry_index = 0; entry_index < store->count; entry_index++) {
        free(store->texts[entry_index]);
    }
    free(store->texts);
    free(store->vectors);
    free(store->slots);
    memset(store, 0, sizeof(*store));
}

/* ------------------------------------------------------------------ */
/* Opening and writing                                                  */
/* ------------------------------------------------------------------ */

/* Replaces the file by header plus the entries in memory, through a
 * temporary file, so a crash never leaves a half-written store. */
static int rewrite_file(const EmbeddingStore *store, char *error_text, size_t error_text_size)
{
    char temporary_path[STORE_PATH_SIZE + 8];
    FILE *file;
    size_t entry_index;
    int written = 1;

    sprintf(temporary_path, "%s%s", store->path, TEMPORARY_SUFFIX);
    file = fopen(temporary_path, "wb");
    if (file == NULL) {
        file_util_set_error(error_text, error_text_size, temporary_path, 0, "cannot write the store");
        return 0;
    }
    write_header(file, &store->identity);
    for (entry_index = 0; entry_index < store->count; entry_index++) {
        written = written && write_entry(file, store->texts[entry_index],
                                         store->vectors + entry_index * store->identity.dimension,
                                         store->identity.dimension);
    }
    if (fclose(file) != 0 || !written) {
        file_util_set_error(error_text, error_text_size, temporary_path, 0, "write failed");
        return 0;
    }
    if (rename(temporary_path, store->path) != 0) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "cannot replace the store file");
        return 0;
    }
    return 1;
}

static int file_exists(const char *path)
{
    FILE *file = fopen(path, "rb");

    if (file == NULL) {
        return 0;
    }
    fclose(file);
    return 1;
}

/* Reads the entry lines of a loaded file into the store. cursor starts
 * after the header. Sets *last_line_was_cut when the file ends without a
 * newline (that line is not read). */
static int read_entries(EmbeddingStore *store,
                        char *cursor,
                        const char *path,
                        int *last_line_was_cut,
                        char *error_text,
                        size_t error_text_size)
{
    size_t dimension = store->identity.dimension;
    float *scratch = (float *)malloc(dimension * sizeof(float));
    size_t line_number = 2;

    *last_line_was_cut = 0;
    if (scratch == NULL) {
        file_util_set_error(error_text, error_text_size, path, 0, "out of memory");
        return 0;
    }
    while (*cursor != '\0') {
        char *newline = strchr(cursor, '\n');
        char *tab;

        if (newline == NULL) {
            *last_line_was_cut = 1;
            break;
        }
        *newline = '\0';
        tab = strchr(cursor, '\t');
        if (tab == NULL) {
            file_util_set_error(error_text, error_text_size, path, (int)line_number,
                                "expected the text, a TAB, then the vector numbers");
            free(scratch);
            return 0;
        }
        *tab = '\0';
        if (cursor[0] == '\0' || !parse_vector(tab + 1, dimension, scratch)) {
            file_util_set_error(error_text, error_text_size, path, (int)line_number,
                                "expected a text and as many vector numbers as the header's dimension");
            free(scratch);
            return 0;
        }
        if (store_find(store, cursor) != NULL) {
            file_util_set_error(error_text, error_text_size, path, (int)line_number, "this text is stored twice");
            free(scratch);
            return 0;
        }
        if (!add_in_memory(store, cursor, scratch)) {
            file_util_set_error(error_text, error_text_size, path, 0, "out of memory");
            free(scratch);
            return 0;
        }
        cursor = newline + 1;
        line_number++;
    }
    free(scratch);
    return 1;
}

static int load_existing_file(EmbeddingStore *store,
                              char *warning_text,
                              size_t warning_text_size,
                              char *error_text,
                              size_t error_text_size)
{
    char *text = file_util_read_all(store->path, error_text, error_text_size);
    char *header_end;
    StoreIdentity stored;
    char detail[DETAIL_SIZE];
    int last_line_was_cut = 0;
    int loaded;
    char message[MESSAGE_SIZE];

    if (text == NULL) {
        return 0;
    }
    if (text[0] == '\0') {
        free(text);
        return 1;
    }
    header_end = strchr(text, '\n');
    if (header_end == NULL) {
        sprintf(message, "%.*s: the header line was cut off; the file was dropped", SHOWN_PATH_LENGTH, store->path);
        copy_bounded(warning_text, warning_text_size, message);
        free(text);
        remove(store->path);
        return 1;
    }
    *header_end = '\0';
    if (!parse_store_header(text, store->path, &stored, error_text, error_text_size)) {
        free(text);
        return 0;
    }
    if (!identities_agree(&stored, &store->identity, detail)) {
        report_identity_mismatch(store->path, store->identity.model_name, detail, error_text, error_text_size);
        free(text);
        return 0;
    }
    store->identity.dimension = stored.dimension;
    store->header_is_written = 1;
    loaded = read_entries(store, header_end + 1, store->path, &last_line_was_cut, error_text, error_text_size);
    free(text);
    if (!loaded) {
        return 0;
    }
    if (last_line_was_cut) {
        sprintf(message, "%.*s: the last line was cut off (an interrupted run); it was dropped, %lu texts kept",
                SHOWN_PATH_LENGTH, store->path, (unsigned long)store->count);
        copy_bounded(warning_text, warning_text_size, message);
        return rewrite_file(store, error_text, error_text_size);
    }
    return 1;
}

int store_open(EmbeddingStore *store,
               const char *path,
               const StoreIdentity *identity,
               char *warning_text,
               size_t warning_text_size,
               char *error_text,
               size_t error_text_size)
{
    memset(store, 0, sizeof(*store));
    store->identity = *identity;
    warning_text[0] = '\0';
    if (strlen(path) >= STORE_PATH_SIZE) {
        file_util_set_error(error_text, error_text_size, path, 0, "the store path is too long");
        return 0;
    }
    strcpy(store->path, path);
    if (!file_exists(path)) {
        return 1;
    }
    if (!load_existing_file(store, warning_text, warning_text_size, error_text, error_text_size)) {
        store_close(store);
        return 0;
    }
    return 1;
}

int store_set_dimension(EmbeddingStore *store, size_t dimension, char *error_text, size_t error_text_size)
{
    char message[MESSAGE_SIZE];

    if (dimension == 0) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "the dimension must be positive");
        return 0;
    }
    if (store->identity.dimension == 0) {
        store->identity.dimension = dimension;
        return 1;
    }
    if (store->identity.dimension != dimension) {
        sprintf(message,
                "the vectors have %lu dimensions but the store has %lu; delete the store, or run router embed "
                "--model %.30s --rebuild",
                (unsigned long)dimension, (unsigned long)store->identity.dimension, store->identity.model_name);
        file_util_set_error(error_text, error_text_size, store->path, 0, message);
        return 0;
    }
    return 1;
}

int store_append(EmbeddingStore *store,
                 const char *text,
                 const float *vector,
                 char *error_text,
                 size_t error_text_size)
{
    FILE *file;
    int written;

    if (store->identity.dimension == 0) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "the dimension is not known yet");
        return 0;
    }
    if (text[0] == '\0' || text_has_forbidden_character(text)) {
        file_util_set_error(error_text, error_text_size, store->path, 0,
                            "a text must not be empty or contain a TAB or a line break");
        return 0;
    }
    if (store_find(store, text) != NULL) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "this text is already stored");
        return 0;
    }
    file = fopen(store->path, "ab");
    if (file == NULL) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "cannot write (does the folder exist?)");
        return 0;
    }
    if (!store->header_is_written) {
        write_header(file, &store->identity);
    }
    written = write_entry(file, text, vector, store->identity.dimension);
    written = (fflush(file) == 0) && written;
    if (fclose(file) != 0 || !written) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "write failed");
        return 0;
    }
    store->header_is_written = 1;
    if (!add_in_memory(store, text, vector)) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "out of memory");
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Looking up whole sets                                                */
/* ------------------------------------------------------------------ */

void vector_matrix_free(VectorMatrix *matrix)
{
    free(matrix->vectors);
    matrix->vectors = NULL;
    matrix->count = 0;
    matrix->dimension = 0;
}

int store_gather(const EmbeddingStore *store,
                 const ExampleSet *set,
                 VectorMatrix *matrix,
                 const char **first_missing,
                 size_t first_missing_capacity,
                 size_t *missing_count,
                 char *error_text,
                 size_t error_text_size)
{
    size_t dimension = store->identity.dimension;
    size_t example_index;

    matrix->count = 0;
    matrix->dimension = 0;
    matrix->vectors = NULL;
    *missing_count = 0;
    for (example_index = 0; example_index < set->count; example_index++) {
        const char *text = set->items[example_index].text;

        if (store_find(store, text) == NULL) {
            if (*missing_count < first_missing_capacity) {
                first_missing[*missing_count] = text;
            }
            *missing_count = *missing_count + 1;
        }
    }
    if (*missing_count > 0) {
        return 0;
    }
    matrix->vectors = (float *)malloc((set->count * dimension + 1) * sizeof(float));
    if (matrix->vectors == NULL) {
        file_util_set_error(error_text, error_text_size, store->path, 0, "out of memory");
        return 0;
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        const float *vector = store_find(store, set->items[example_index].text);

        memcpy(matrix->vectors + example_index * dimension, vector, dimension * sizeof(float));
    }
    matrix->count = set->count;
    matrix->dimension = dimension;
    return 1;
}

static int compare_text_pointers(const void *left, const void *right)
{
    const char *const *left_text = (const char *const *)left;
    const char *const *right_text = (const char *const *)right;

    return strcmp(*left_text, *right_text);
}

int store_collect_distinct_texts(const ExampleSet *const *sets,
                                 size_t set_count,
                                 const char ***texts,
                                 size_t *text_count,
                                 char *error_text,
                                 size_t error_text_size)
{
    size_t total = 0;
    size_t fill = 0;
    size_t distinct = 0;
    size_t set_index;
    size_t read_index;
    const char **all_texts;

    for (set_index = 0; set_index < set_count; set_index++) {
        total += sets[set_index]->count;
    }
    all_texts = (const char **)malloc((total + 1) * sizeof(const char *));
    if (all_texts == NULL) {
        file_util_set_error(error_text, error_text_size, "texts", 0, "out of memory");
        return 0;
    }
    for (set_index = 0; set_index < set_count; set_index++) {
        size_t example_index;

        for (example_index = 0; example_index < sets[set_index]->count; example_index++) {
            all_texts[fill] = sets[set_index]->items[example_index].text;
            fill++;
        }
    }
    qsort(all_texts, total, sizeof(const char *), compare_text_pointers);
    for (read_index = 0; read_index < total; read_index++) {
        int repeats_previous = distinct > 0 && strcmp(all_texts[distinct - 1], all_texts[read_index]) == 0;

        if (!repeats_previous) {
            all_texts[distinct] = all_texts[read_index];
            distinct++;
        }
    }
    *texts = all_texts;
    *text_count = distinct;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Import of the older per-script cache files                            */
/* ------------------------------------------------------------------ */

static int parse_legacy_header(char *header_line,
                               const char *path,
                               const EmbeddingStore *store,
                               size_t *dimension,
                               char *error_text,
                               size_t error_text_size)
{
    char *fields[LEGACY_HEADER_FIELD_COUNT];
    size_t field_count = split_header(header_line, fields, LEGACY_HEADER_FIELD_COUNT);
    char expected_magic[48];
    const char *model_value;
    unsigned long parsed_dimension = 0;
    char message[MESSAGE_SIZE];

    sprintf(expected_magic, "%s %d", LEGACY_CACHE_FORMAT_NAME, LEGACY_CACHE_FORMAT_VERSION);
    if (field_count != LEGACY_HEADER_FIELD_COUNT || strcmp(fields[0], expected_magic) != 0) {
        file_util_set_error(error_text, error_text_size, path, 1, "this is not an old router-cache 1 file");
        return 0;
    }
    model_value = header_value(fields[1], "model");
    if (model_value == NULL || !parse_whole_field(fields[2], "dimension", &parsed_dimension)
        || parsed_dimension == 0) {
        file_util_set_error(error_text, error_text_size, path, 1, "expected model=NAME and dimension=N");
        return 0;
    }
    if (strcmp(model_value, store->identity.model_name) != 0) {
        sprintf(message, "the file belongs to model %.40s, the store to %.40s", model_value,
                store->identity.model_name);
        file_util_set_error(error_text, error_text_size, path, 1, message);
        return 0;
    }
    *dimension = (size_t)parsed_dimension;
    return 1;
}

int store_import_legacy(EmbeddingStore *store,
                        const char *legacy_path,
                        size_t *imported_count,
                        size_t *already_stored_count,
                        char *warning_text,
                        size_t warning_text_size,
                        char *error_text,
                        size_t error_text_size)
{
    char *text = file_util_read_all(legacy_path, error_text, error_text_size);
    char *header_end;
    char *cursor;
    size_t dimension = 0;
    float *scratch;
    size_t line_number = 2;
    char message[MESSAGE_SIZE];

    *imported_count = 0;
    *already_stored_count = 0;
    warning_text[0] = '\0';
    if (text == NULL) {
        return 0;
    }
    header_end = strchr(text, '\n');
    if (header_end == NULL) {
        file_util_set_error(error_text, error_text_size, legacy_path, 1, "the file has only a header");
        free(text);
        return 0;
    }
    *header_end = '\0';
    if (!parse_legacy_header(text, legacy_path, store, &dimension, error_text, error_text_size)
        || !store_set_dimension(store, dimension, error_text, error_text_size)) {
        free(text);
        return 0;
    }
    scratch = (float *)malloc(dimension * sizeof(float));
    if (scratch == NULL) {
        file_util_set_error(error_text, error_text_size, legacy_path, 0, "out of memory");
        free(text);
        return 0;
    }
    cursor = header_end + 1;
    while (*cursor != '\0') {
        char *newline = strchr(cursor, '\n');
        char *intent_end;
        char *tag_end;
        char *text_end;
        char *entry_text;

        if (newline == NULL) {
            sprintf(message, "%.*s: the last line was cut off and was not imported", SHOWN_PATH_LENGTH, legacy_path);
            copy_bounded(warning_text, warning_text_size, message);
            break;
        }
        *newline = '\0';
        intent_end = strchr(cursor, '\t');
        tag_end = intent_end == NULL ? NULL : strchr(intent_end + 1, '\t');
        text_end = tag_end == NULL ? NULL : strchr(tag_end + 1, '\t');
        if (text_end == NULL) {
            file_util_set_error(error_text, error_text_size, legacy_path, (int)line_number,
                                "expected intent, tag, text and vector separated by TABs");
            free(scratch);
            free(text);
            return 0;
        }
        *text_end = '\0';
        entry_text = tag_end + 1;
        if (entry_text[0] == '\0' || !parse_vector(text_end + 1, dimension, scratch)) {
            file_util_set_error(error_text, error_text_size, legacy_path, (int)line_number,
                                "expected a text and as many vector numbers as the header's dimension");
            free(scratch);
            free(text);
            return 0;
        }
        if (store_find(store, entry_text) != NULL) {
            *already_stored_count = *already_stored_count + 1;
        } else if (store_append(store, entry_text, scratch, error_text, error_text_size)) {
            *imported_count = *imported_count + 1;
        } else {
            free(scratch);
            free(text);
            return 0;
        }
        cursor = newline + 1;
        line_number++;
    }
    free(scratch);
    free(text);
    return 1;
}
