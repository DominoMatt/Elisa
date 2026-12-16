/* Stand-in calibration. See standincal.h. */

#include "standincal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model_session.h"
#include "network.h"
#include "rng.h"
#include "sensebench.h"
#include "standin_calibration.h"
#include "standin_stats.h"

#define FOLD_COUNT 5
#define CALIBRATION_SEED 1966UL
#define ERROR_TEXT_SIZE 480
#define WORD_BUFFER_SIZE 64
#define PATH_SIZE 512
#define DATE_SIZE 32
#define SHOWN_ERROR_COUNT 10
#define MIN_FEATURE_STD 1e-6
#define SOURCE_TEXT_SIZE CALIBRATION_SOURCE_SIZE

/* The candidates tried by cross-validation. */
static const double PRIOR_LINES_GRID[] = {0.0, 4.0, 9.0, 18.0, 36.0};
#define PRIOR_LINES_GRID_COUNT 5
static const size_t HIDDEN_GRID[] = {0, 8};
#define HIDDEN_GRID_COUNT 2
static const size_t EPOCHS_GRID[] = {20, 60, 150, 400};
#define EPOCHS_GRID_COUNT 4
#define HEAD_CONFIG_COUNT (HIDDEN_GRID_COUNT * EPOCHS_GRID_COUNT)
/* A hidden layer must beat the logistic head's cross-validated AUC by this much. */
#define HIDDEN_LAYER_MIN_AUC_GAIN 0.01
#define HEAD_LEARNING_RATE 0.01
#define HEAD_MOMENTUM 0.5
#define HEAD_INIT_RANGE 0.1

/* Tags: keywords that stand for several DOCTOR keywords (see sensebench). */
static const char *const TAG_NAMES[] = {"/FAMILY", "/BELIEF"};
#define TAG_COUNT 2

typedef enum {
    METHOD_A = 0,
    METHOD_B = 1,
    METHOD_C = 2,
    METHOD_CX = 3,
    METHOD_COUNT = 4
} Method;

static const char *const METHOD_NAMES[METHOD_COUNT] = {"A", "B", "C", "Cx"};
static const char *const METHOD_TITLES[METHOD_COUNT] = {
    "A global threshold", "B per-keyword threshold", "C learned head", "Cx head + exemplars"
};

/* ------------------------------------------------------------------ */
/* Small helpers                                                        */
/* ------------------------------------------------------------------ */

static void copy_text(char *destination, size_t destination_size, const char *source)
{
    size_t length = strlen(source);

    if (length >= destination_size) {
        length = destination_size - 1;
    }
    memcpy(destination, source, length);
    destination[length] = '\0';
}

static void lowercase_into(const char *text, char *out, size_t out_size)
{
    size_t index = 0;

    while (text[index] != '\0' && index + 1 < out_size) {
        out[index] = (char)tolower((unsigned char)text[index]);
        index = index + 1;
    }
    out[index] = '\0';
}

static double *allocate_doubles(size_t count)
{
    return (double *)calloc(count > 0 ? count : 1, sizeof(double));
}

static int *allocate_ints(size_t count)
{
    return (int *)calloc(count > 0 ? count : 1, sizeof(int));
}

static size_t *allocate_sizes(size_t count)
{
    return (size_t *)calloc(count > 0 ? count : 1, sizeof(size_t));
}

static double cosine_of(const float *first, const float *second, size_t dimension)
{
    double dot = 0.0;
    double first_squares = 0.0;
    double second_squares = 0.0;
    size_t index;

    for (index = 0; index < dimension; index++) {
        double first_value = (double)first[index];
        double second_value = (double)second[index];

        dot = dot + first_value * second_value;
        first_squares = first_squares + first_value * first_value;
        second_squares = second_squares + second_value * second_value;
    }
    if (first_squares <= 0.0 || second_squares <= 0.0) {
        return 0.0;
    }
    return dot / (sqrt(first_squares) * sqrt(second_squares));
}

/* ------------------------------------------------------------------ */
/* The word vectors of one model, and their cache                       */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t count;
    const char **keywords;
    const char **sentences;
    const char **file_names;
    unsigned long *line_numbers;
} TemplateList;

typedef struct {
    size_t dimension;
    float *train_vectors;
    float *heldout_vectors;
    float *template_vectors;
} WordVectors;

static void word_vectors_free(WordVectors *vectors)
{
    free(vectors->train_vectors);
    free(vectors->heldout_vectors);
    free(vectors->template_vectors);
    memset(vectors, 0, sizeof(*vectors));
}

static void template_list_free(TemplateList *list)
{
    free(list->keywords);
    free(list->sentences);
    free(list->file_names);
    free(list->line_numbers);
    memset(list, 0, sizeof(*list));
}

static int template_list_build(const DataTable *first, const DataTable *second, TemplateList *list)
{
    size_t total = first->count + second->count;
    size_t index;
    size_t out_index = 0;
    const DataTable *tables[2];
    size_t table_index;

    memset(list, 0, sizeof(*list));
    list->keywords = (const char **)calloc(total + 1, sizeof(char *));
    list->sentences = (const char **)calloc(total + 1, sizeof(char *));
    list->file_names = (const char **)calloc(total + 1, sizeof(char *));
    list->line_numbers = (unsigned long *)calloc(total + 1, sizeof(unsigned long));
    if (list->keywords == NULL || list->sentences == NULL || list->file_names == NULL
        || list->line_numbers == NULL) {
        template_list_free(list);
        return 0;
    }
    tables[0] = first;
    tables[1] = second;
    for (table_index = 0; table_index < 2; table_index++) {
        for (index = 0; index < tables[table_index]->count; index++) {
            const TableRow *row = &tables[table_index]->rows[index];

            list->keywords[out_index] = row->fields[TEMPLATES_FIELD_KEYWORD];
            list->sentences[out_index] = row->fields[TEMPLATES_FIELD_SENTENCE];
            list->file_names[out_index] = tables[table_index]->name;
            list->line_numbers[out_index] = row->line_number;
            out_index = out_index + 1;
        }
    }
    list->count = total;
    return 1;
}

#define FNV_OFFSET 2166136261UL
#define FNV_PRIME 16777619UL
#define MASK_32_BITS 0xFFFFFFFFUL

static unsigned long hash_text(unsigned long hash, const char *text)
{
    const unsigned char *position = (const unsigned char *)text;

    while (*position != '\0') {
        hash = ((hash ^ (unsigned long)*position) * FNV_PRIME) & MASK_32_BITS;
        position = position + 1;
    }
    hash = ((hash ^ 0x1FUL) * FNV_PRIME) & MASK_32_BITS;
    return hash;
}

/* A fingerprint of everything the word vectors depend on besides the model files. */
static unsigned long input_fingerprint(const ModelProfile *profile, const DataTable *train,
                                       const DataTable *heldout, const TemplateList *templates)
{
    unsigned long hash = FNV_OFFSET;
    size_t index;
    size_t field_index;

    hash = hash_text(hash, profile->name);
    hash = hash_text(hash, profile->prefix);
    for (index = 0; index < train->count; index++) {
        for (field_index = 0; field_index < STANDINS_FIELD_COUNT; field_index++) {
            hash = hash_text(hash, train->rows[index].fields[field_index]);
        }
    }
    for (index = 0; index < heldout->count; index++) {
        for (field_index = 0; field_index < STANDINS_FIELD_COUNT; field_index++) {
            hash = hash_text(hash, heldout->rows[index].fields[field_index]);
        }
    }
    for (index = 0; index < templates->count; index++) {
        hash = hash_text(hash, templates->keywords[index]);
        hash = hash_text(hash, templates->sentences[index]);
    }
    return hash;
}

typedef struct {
    unsigned long fingerprint;
    unsigned long dimension;
    unsigned long train_count;
    unsigned long heldout_count;
    unsigned long template_count;
} CacheHeader;

static int cache_save(const char *path, const CacheHeader *header, const WordVectors *vectors)
{
    FILE *file = fopen(path, "wb");
    size_t dimension = vectors->dimension;
    int ok = 1;

    if (file == NULL) {
        return 0;
    }
    ok = ok && fwrite(header, sizeof(*header), 1, file) == 1;
    ok = ok && fwrite(vectors->train_vectors, sizeof(float), header->train_count * dimension, file)
                   == header->train_count * dimension;
    ok = ok && fwrite(vectors->heldout_vectors, sizeof(float), header->heldout_count * dimension, file)
                   == header->heldout_count * dimension;
    ok = ok && fwrite(vectors->template_vectors, sizeof(float), header->template_count * dimension, file)
                   == header->template_count * dimension;
    if (fclose(file) != 0) {
        ok = 0;
    }
    return ok;
}

/* Returns 1 when the cache exists and matches expected; vectors are then allocated and filled. */
static int cache_load(const char *path, const CacheHeader *expected, WordVectors *vectors)
{
    FILE *file = fopen(path, "rb");
    CacheHeader header;
    size_t dimension;
    int ok = 1;

    if (file == NULL) {
        return 0;
    }
    if (fread(&header, sizeof(header), 1, file) != 1 || memcmp(&header, expected, sizeof(header)) != 0) {
        fclose(file);
        return 0;
    }
    dimension = (size_t)header.dimension;
    vectors->dimension = dimension;
    vectors->train_vectors = (float *)calloc(header.train_count * dimension + 1, sizeof(float));
    vectors->heldout_vectors = (float *)calloc(header.heldout_count * dimension + 1, sizeof(float));
    vectors->template_vectors = (float *)calloc(header.template_count * dimension + 1, sizeof(float));
    if (vectors->train_vectors == NULL || vectors->heldout_vectors == NULL || vectors->template_vectors == NULL) {
        ok = 0;
    }
    ok = ok && fread(vectors->train_vectors, sizeof(float), header.train_count * dimension, file)
                   == header.train_count * dimension;
    ok = ok && fread(vectors->heldout_vectors, sizeof(float), header.heldout_count * dimension, file)
                   == header.heldout_count * dimension;
    ok = ok && fread(vectors->template_vectors, sizeof(float), header.template_count * dimension, file)
                   == header.template_count * dimension;
    fclose(file);
    if (!ok) {
        word_vectors_free(vectors);
    }
    return ok;
}

static int embed_standin_table(const ModelSession *session, const DataTable *table, float *out,
                               size_t dimension, char *error_text, size_t error_text_size)
{
    size_t row_index;

    for (row_index = 0; row_index < table->count; row_index++) {
        const TableRow *row = &table->rows[row_index];

        if (!sensebench_embed_word(session, table->name, row->line_number,
                                   row->fields[STANDINS_FIELD_WORD], row->fields[STANDINS_FIELD_SENTENCE],
                                   out + row_index * dimension, error_text, error_text_size)) {
            return 0;
        }
    }
    return 1;
}

static int embed_templates(const ModelSession *session, const TemplateList *templates, float *out,
                           size_t dimension, char *error_text, size_t error_text_size)
{
    size_t index;

    for (index = 0; index < templates->count; index++) {
        char word[WORD_BUFFER_SIZE];

        lowercase_into(templates->keywords[index], word, sizeof(word));
        if (!sensebench_embed_word(session, templates->file_names[index], templates->line_numbers[index],
                                   word, templates->sentences[index], out + index * dimension,
                                   error_text, error_text_size)) {
            return 0;
        }
    }
    return 1;
}

/* Loads the model, collects every word vector, frees the model. */
static int collect_word_vectors(const StandinCalConfig *config, const ModelProfile *profile,
                                const DataTable *train, const DataTable *heldout,
                                const TemplateList *templates, WordVectors *vectors,
                                char *error_text, size_t error_text_size)
{
    ModelSession *session = session_open(profile, config->min_free_mb, error_text, error_text_size);
    size_t dimension;
    int ok;

    if (session == NULL) {
        return 0;
    }
    dimension = encoder_config(session->encoder)->hidden_size;
    vectors->dimension = dimension;
    vectors->train_vectors = (float *)calloc(train->count * dimension + 1, sizeof(float));
    vectors->heldout_vectors = (float *)calloc(heldout->count * dimension + 1, sizeof(float));
    vectors->template_vectors = (float *)calloc(templates->count * dimension + 1, sizeof(float));
    if (vectors->train_vectors == NULL || vectors->heldout_vectors == NULL || vectors->template_vectors == NULL) {
        session_close(session);
        word_vectors_free(vectors);
        sprintf(error_text, "not enough memory for the word vectors");
        return 0;
    }
    ok = embed_standin_table(session, train, vectors->train_vectors, dimension, error_text, error_text_size)
         && embed_standin_table(session, heldout, vectors->heldout_vectors, dimension, error_text, error_text_size)
         && embed_templates(session, templates, vectors->template_vectors, dimension, error_text, error_text_size);
    session_close(session);
    if (!ok) {
        word_vectors_free(vectors);
    }
    return ok;
}

/* ------------------------------------------------------------------ */
/* References                                                           */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t count;
    char names[CALIBRATION_MAX_REFERENCES][CALIBRATION_NAME_SIZE];
    char sources[CALIBRATION_MAX_REFERENCES][SOURCE_TEXT_SIZE];
    float *vectors;                   /* count x dimension */
} ReferenceSet;

static int reference_index_of(const ReferenceSet *set, const char *name)
{
    size_t index;

    for (index = 0; index < set->count; index++) {
        if (strcmp(set->names[index], name) == 0) {
            return (int)index;
        }
    }
    return -1;
}

static void reference_set_free(ReferenceSet *set)
{
    free(set->vectors);
    memset(set, 0, sizeof(*set));
}

/* Adds the reference of one keyword or tag: the mean of the template vectors of its members. */
static int reference_set_add(ReferenceSet *set, const char *name, const TemplateList *templates,
                             const float *template_vectors, size_t dimension, char *error_text)
{
    const char *members[SENSEBENCH_MAX_GROUP_MEMBERS];
    size_t member_count = sensebench_keyword_members(name, members);
    double *sum = allocate_doubles(dimension);
    size_t sentence_count = 0;
    size_t member_index;
    size_t dimension_index;
    char source[SOURCE_TEXT_SIZE];

    if (sum == NULL || member_count == 0 || set->count >= CALIBRATION_MAX_REFERENCES) {
        free(sum);
        sprintf(error_text, "cannot build a reference for %s (unknown tag or too many keywords)", name);
        return 0;
    }
    strcpy(source, "templates:");
    for (member_index = 0; member_index < member_count; member_index++) {
        size_t template_index;
        size_t used_by_member = 0;

        for (template_index = 0; template_index < templates->count; template_index++) {
            const float *vector = template_vectors + template_index * dimension;

            if (strcmp(templates->keywords[template_index], members[member_index]) != 0) {
                continue;
            }
            for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
                sum[dimension_index] = sum[dimension_index] + (double)vector[dimension_index];
            }
            used_by_member = used_by_member + 1;
        }
        if (used_by_member == 0) {
            free(sum);
            sprintf(error_text, "no template sentences for keyword %s (needed by %s)", members[member_index], name);
            return 0;
        }
        if (member_index > 0) {
            strcat(source, "+");
        }
        if (strlen(source) + strlen(members[member_index]) + 16 < sizeof(source)) {
            strcat(source, members[member_index]);
        }
        sentence_count = sentence_count + used_by_member;
    }
    sprintf(source + strlen(source), ":%lu-sentences", (unsigned long)sentence_count);
    for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
        set->vectors[set->count * dimension + dimension_index] = (float)(sum[dimension_index] / (double)sentence_count);
    }
    copy_text(set->names[set->count], CALIBRATION_NAME_SIZE, name);
    copy_text(set->sources[set->count], SOURCE_TEXT_SIZE, source);
    set->count = set->count + 1;
    free(sum);
    return 1;
}

static void add_name_once(const char **names, size_t *count, size_t max, const char *name)
{
    size_t index;

    for (index = 0; index < *count; index++) {
        if (strcmp(names[index], name) == 0) {
            return;
        }
    }
    if (*count < max) {
        names[*count] = name;
        *count = *count + 1;
    }
}

/* One reference for every keyword in the templates, in the data files, and every tag. */
static int reference_set_build(ReferenceSet *set, const DataTable *train, const DataTable *heldout,
                               const TemplateList *templates, const float *template_vectors,
                               size_t dimension, char *error_text)
{
    const char *names[CALIBRATION_MAX_REFERENCES];
    size_t name_count = 0;
    size_t index;

    memset(set, 0, sizeof(*set));
    set->vectors = (float *)calloc(CALIBRATION_MAX_REFERENCES * dimension, sizeof(float));
    if (set->vectors == NULL) {
        sprintf(error_text, "not enough memory for the references");
        return 0;
    }
    for (index = 0; index < templates->count; index++) {
        add_name_once(names, &name_count, CALIBRATION_MAX_REFERENCES, templates->keywords[index]);
    }
    for (index = 0; index < TAG_COUNT; index++) {
        add_name_once(names, &name_count, CALIBRATION_MAX_REFERENCES, TAG_NAMES[index]);
    }
    for (index = 0; index < train->count; index++) {
        add_name_once(names, &name_count, CALIBRATION_MAX_REFERENCES, train->rows[index].fields[STANDINS_FIELD_KEYWORD]);
    }
    for (index = 0; index < heldout->count; index++) {
        add_name_once(names, &name_count, CALIBRATION_MAX_REFERENCES, heldout->rows[index].fields[STANDINS_FIELD_KEYWORD]);
    }
    for (index = 0; index < name_count; index++) {
        if (!reference_set_add(set, names[index], templates, template_vectors, dimension, error_text)) {
            reference_set_free(set);
            return 0;
        }
    }
    return 1;
}

/* The unit mean of the unit-length references of single keywords (not tags). */
static void compute_centroid(const ReferenceSet *set, size_t dimension, float *centroid)
{
    double *sum = allocate_doubles(dimension);
    size_t reference_index;
    size_t dimension_index;
    double squares = 0.0;

    if (sum == NULL) {
        memset(centroid, 0, dimension * sizeof(float));
        return;
    }
    for (reference_index = 0; reference_index < set->count; reference_index++) {
        const float *vector = set->vectors + reference_index * dimension;
        double length = 0.0;

        if (set->names[reference_index][0] == '/') {
            continue;
        }
        for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
            length = length + (double)vector[dimension_index] * (double)vector[dimension_index];
        }
        length = sqrt(length);
        for (dimension_index = 0; dimension_index < dimension && length > 0.0; dimension_index++) {
            sum[dimension_index] = sum[dimension_index] + (double)vector[dimension_index] / length;
        }
    }
    for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
        squares = squares + sum[dimension_index] * sum[dimension_index];
    }
    squares = sqrt(squares);
    for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
        centroid[dimension_index] = squares > 0.0 ? (float)(sum[dimension_index] / squares) : 0.0f;
    }
    free(sum);
}

/* ------------------------------------------------------------------ */
/* One model's data, ready to analyse                                   */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t dimension;
    size_t train_count;
    size_t heldout_count;
    const DataTable *train;
    const DataTable *heldout;
    const float *train_vectors;
    const float *heldout_vectors;
    float *train_units;               /* train vectors scaled to length 1 */
    int *train_labels;
    int *heldout_labels;
    const char **train_keywords;
    const char **heldout_keywords;
    int *train_reference;
    int *heldout_reference;
    double *train_cosines;
    double *heldout_cosines;
    ReferenceSet references;
    float *centroid;
    size_t *fold_of;                  /* fold of each train line */
} Analysis;

static void analysis_free(Analysis *analysis)
{
    free(analysis->train_units);
    free(analysis->train_labels);
    free(analysis->heldout_labels);
    free(analysis->train_keywords);
    free(analysis->heldout_keywords);
    free(analysis->train_reference);
    free(analysis->heldout_reference);
    free(analysis->train_cosines);
    free(analysis->heldout_cosines);
    free(analysis->centroid);
    free(analysis->fold_of);
    reference_set_free(&analysis->references);
    memset(analysis, 0, sizeof(*analysis));
}

static int fill_line_set(const DataTable *table, const float *vectors, const ReferenceSet *references,
                         size_t dimension, const char **keywords, int *labels, int *reference_indexes,
                         double *cosines, char *error_text)
{
    size_t line_index;

    for (line_index = 0; line_index < table->count; line_index++) {
        const TableRow *row = &table->rows[line_index];
        int reference_index;

        keywords[line_index] = row->fields[STANDINS_FIELD_KEYWORD];
        labels[line_index] = strcmp(row->fields[STANDINS_FIELD_ROLE], STANDINS_ROLE_STANDIN) == 0;
        reference_index = reference_index_of(references, keywords[line_index]);
        if (reference_index < 0) {
            sprintf(error_text, "%.100s:%lu: no reference for keyword %.40s", table->name, row->line_number,
                    keywords[line_index]);
            return 0;
        }
        reference_indexes[line_index] = reference_index;
        cosines[line_index] = cosine_of(vectors + line_index * dimension,
                                        references->vectors + (size_t)reference_index * dimension, dimension);
    }
    return 1;
}

static int analysis_build(Analysis *analysis, const DataTable *train, const DataTable *heldout,
                          const TemplateList *templates, const WordVectors *vectors, char *error_text)
{
    size_t dimension = vectors->dimension;
    size_t line_index;
    size_t dimension_index;
    size_t *order;

    memset(analysis, 0, sizeof(*analysis));
    analysis->dimension = dimension;
    analysis->train_count = train->count;
    analysis->heldout_count = heldout->count;
    analysis->train = train;
    analysis->heldout = heldout;
    analysis->train_vectors = vectors->train_vectors;
    analysis->heldout_vectors = vectors->heldout_vectors;
    analysis->train_units = (float *)calloc(train->count * dimension + 1, sizeof(float));
    analysis->train_labels = allocate_ints(train->count);
    analysis->heldout_labels = allocate_ints(heldout->count);
    analysis->train_keywords = (const char **)calloc(train->count + 1, sizeof(char *));
    analysis->heldout_keywords = (const char **)calloc(heldout->count + 1, sizeof(char *));
    analysis->train_reference = allocate_ints(train->count);
    analysis->heldout_reference = allocate_ints(heldout->count);
    analysis->train_cosines = allocate_doubles(train->count);
    analysis->heldout_cosines = allocate_doubles(heldout->count);
    analysis->centroid = (float *)calloc(dimension, sizeof(float));
    analysis->fold_of = allocate_sizes(train->count);
    if (analysis->train_units == NULL || analysis->train_labels == NULL || analysis->heldout_labels == NULL
        || analysis->train_keywords == NULL || analysis->heldout_keywords == NULL
        || analysis->train_reference == NULL || analysis->heldout_reference == NULL
        || analysis->train_cosines == NULL || analysis->heldout_cosines == NULL
        || analysis->centroid == NULL || analysis->fold_of == NULL) {
        sprintf(error_text, "not enough memory");
        analysis_free(analysis);
        return 0;
    }
    if (!reference_set_build(&analysis->references, train, heldout, templates, vectors->template_vectors,
                             dimension, error_text)) {
        analysis_free(analysis);
        return 0;
    }
    compute_centroid(&analysis->references, dimension, analysis->centroid);
    if (!fill_line_set(train, vectors->train_vectors, &analysis->references, dimension,
                       analysis->train_keywords, analysis->train_labels, analysis->train_reference,
                       analysis->train_cosines, error_text)
        || !fill_line_set(heldout, vectors->heldout_vectors, &analysis->references, dimension,
                          analysis->heldout_keywords, analysis->heldout_labels, analysis->heldout_reference,
                          analysis->heldout_cosines, error_text)) {
        analysis_free(analysis);
        return 0;
    }
    for (line_index = 0; line_index < train->count; line_index++) {
        const float *vector = vectors->train_vectors + line_index * dimension;
        double length = 0.0;

        for (dimension_index = 0; dimension_index < dimension; dimension_index++) {
            length = length + (double)vector[dimension_index] * (double)vector[dimension_index];
        }
        length = sqrt(length);
        for (dimension_index = 0; dimension_index < dimension && length > 0.0; dimension_index++) {
            analysis->train_units[line_index * dimension + dimension_index] = (float)((double)vector[dimension_index] / length);
        }
    }
    /* Folds: a fixed shuffle (seed 1966), line at shuffled position p goes to fold p % 5. */
    order = allocate_sizes(train->count);
    if (order == NULL) {
        sprintf(error_text, "not enough memory");
        analysis_free(analysis);
        return 0;
    }
    sensebench_shuffled_indices(train->count, CALIBRATION_SEED, order);
    for (line_index = 0; line_index < train->count; line_index++) {
        analysis->fold_of[order[line_index]] = line_index % FOLD_COUNT;
    }
    free(order);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Features of the learned head                                         */
/* ------------------------------------------------------------------ */

/* Highest cosine of the (unit) word to a pooled train line of the same keyword that is a
 * stand-in, and to one that is not. The line itself (self_index) is skipped. 0 when none. */
static void exemplar_similarities(const Analysis *analysis, const float *word_unit, const char *keyword,
                                  const int *pool_mask, long self_index,
                                  double *standin_similarity, double *not_similarity)
{
    size_t line_index;
    size_t dimension = analysis->dimension;
    double best_standin = -2.0;
    double best_not = -2.0;

    for (line_index = 0; line_index < analysis->train_count; line_index++) {
        double similarity;

        if (!pool_mask[line_index] || (long)line_index == self_index
            || strcmp(analysis->train_keywords[line_index], keyword) != 0) {
            continue;
        }
        similarity = cosine_of(word_unit, analysis->train_units + line_index * dimension, dimension);
        if (analysis->train_labels[line_index]) {
            if (similarity > best_standin) {
                best_standin = similarity;
            }
        } else if (similarity > best_not) {
            best_not = similarity;
        }
    }
    *standin_similarity = best_standin > -2.0 ? best_standin : 0.0;
    *not_similarity = best_not > -2.0 ? best_not : 0.0;
}

/* Features of every line of one set, with exemplars drawn from pool_mask (train lines). */
static void compute_feature_matrix(const Analysis *analysis, int heldout_set, const int *pool_mask,
                                   int use_exemplars, double *matrix)
{
    size_t count = heldout_set ? analysis->heldout_count : analysis->train_count;
    const float *vectors = heldout_set ? analysis->heldout_vectors : analysis->train_vectors;
    const char **keywords = heldout_set ? analysis->heldout_keywords : analysis->train_keywords;
    const int *reference_indexes = heldout_set ? analysis->heldout_reference : analysis->train_reference;
    size_t feature_count = standin_feature_count(use_exemplars);
    size_t dimension = analysis->dimension;
    size_t line_index;

    for (line_index = 0; line_index < count; line_index++) {
        const float *word = vectors + line_index * dimension;
        const float *reference = analysis->references.vectors + (size_t)reference_indexes[line_index] * dimension;
        double standin_similarity = 0.0;
        double not_similarity = 0.0;

        if (use_exemplars) {
            long self_index = heldout_set ? -1L : (long)line_index;
            const float *word_unit = heldout_set ? NULL : analysis->train_units + line_index * dimension;
            float *temporary = NULL;

            if (heldout_set) {
                size_t index;
                double length = 0.0;

                temporary = (float *)calloc(dimension, sizeof(float));
                for (index = 0; temporary != NULL && index < dimension; index++) {
                    length = length + (double)word[index] * (double)word[index];
                }
                length = sqrt(length);
                for (index = 0; temporary != NULL && index < dimension && length > 0.0; index++) {
                    temporary[index] = (float)((double)word[index] / length);
                }
                word_unit = temporary;
            }
            if (word_unit != NULL) {
                exemplar_similarities(analysis, word_unit, keywords[line_index], pool_mask, self_index,
                                      &standin_similarity, &not_similarity);
            }
            free(temporary);
        }
        standin_compute_features(word, reference, analysis->centroid, dimension, use_exemplars,
                                 standin_similarity, not_similarity, matrix + line_index * feature_count);
    }
}

/* ------------------------------------------------------------------ */
/* The learned head: training with BACKPROP's network                   */
/* ------------------------------------------------------------------ */

/* Trains a head on the rows listed in train_rows of the raw feature matrix. Returns 1, or 0 when
 * out of memory. The head's probability_threshold is left at 0.5 (the caller sets it). */
static int train_head(const double *raw_features, const int *labels, const size_t *train_rows,
                      size_t train_row_count, size_t feature_count, size_t hidden_count, size_t epochs,
                      int use_exemplars, size_t dimension, const float *centroid, StandinHead *head)
{
    double *standardized = allocate_doubles(train_row_count * feature_count);
    double *targets = allocate_doubles(train_row_count * 2);
    size_t layer_sizes[3];
    size_t layer_count;
    Network *network;
    NetworkTrainSettings settings;
    NetworkTrainResult result;
    Rng rng;
    size_t feature_index;
    size_t row_index;
    size_t unit_index;

    if (standardized == NULL || targets == NULL || !head_allocate(head, feature_count, hidden_count, dimension)) {
        free(standardized);
        free(targets);
        return 0;
    }
    head->use_exemplars = use_exemplars;
    head->probability_threshold = 0.5;
    memcpy(head->centroid, centroid, dimension * sizeof(float));
    for (feature_index = 0; feature_index < feature_count; feature_index++) {
        double sum = 0.0;
        double squares = 0.0;
        double mean;
        double variance;
        double standard_deviation;

        for (row_index = 0; row_index < train_row_count; row_index++) {
            sum = sum + raw_features[train_rows[row_index] * feature_count + feature_index];
        }
        mean = sum / (double)train_row_count;
        for (row_index = 0; row_index < train_row_count; row_index++) {
            double deviation = raw_features[train_rows[row_index] * feature_count + feature_index] - mean;

            squares = squares + deviation * deviation;
        }
        variance = squares / (double)train_row_count;
        standard_deviation = sqrt(variance);
        if (standard_deviation < MIN_FEATURE_STD) {
            standard_deviation = 1.0;
        }
        head->feature_mean[feature_index] = mean;
        head->feature_std[feature_index] = standard_deviation;
    }
    for (row_index = 0; row_index < train_row_count; row_index++) {
        size_t source_row = train_rows[row_index];

        for (feature_index = 0; feature_index < feature_count; feature_index++) {
            standardized[row_index * feature_count + feature_index] =
                (raw_features[source_row * feature_count + feature_index] - head->feature_mean[feature_index])
                / head->feature_std[feature_index];
        }
        targets[row_index * 2] = labels[source_row] ? 0.0 : 1.0;
        targets[row_index * 2 + 1] = labels[source_row] ? 1.0 : 0.0;
    }
    layer_sizes[0] = feature_count;
    if (hidden_count > 0) {
        layer_sizes[1] = hidden_count;
        layer_sizes[2] = 2;
        layer_count = 3;
    } else {
        layer_sizes[1] = 2;
        layer_count = 2;
    }
    network = network_create(layer_sizes, layer_count, NETWORK_ACTIVATION_TANH, NETWORK_OUTPUT_SOFTMAX);
    if (network == NULL) {
        free(standardized);
        free(targets);
        return 0;
    }
    network_seed_rng(&rng, CALIBRATION_SEED);
    network_randomize(network, &rng, HEAD_INIT_RANGE);
    network_default_train_settings(&settings);
    settings.learning_rate = HEAD_LEARNING_RATE;
    settings.momentum = HEAD_MOMENTUM;
    settings.max_epochs = epochs;
    settings.mse_tolerance = 0.0;
    settings.min_improvement = 0.0;
    settings.patience_epochs = epochs + 1;
    settings.divergence_epochs = epochs + 1;
    settings.shuffle_rng = &rng;
    network_train(network, standardized, targets, train_row_count, &settings, &result);

    /* Two softmax outputs [not, stand-in] are one logistic output: the difference of their rows. */
    if (hidden_count > 0) {
        for (unit_index = 0; unit_index < hidden_count; unit_index++) {
            head->hidden_biases[unit_index] = network_bias(network, 1, unit_index);
            for (feature_index = 0; feature_index < feature_count; feature_index++) {
                head->hidden_weights[unit_index * feature_count + feature_index] =
                    network_weight(network, 1, unit_index, feature_index);
            }
            head->output_weights[unit_index] = network_weight(network, 2, 1, unit_index)
                                               - network_weight(network, 2, 0, unit_index);
        }
        head->output_bias = network_bias(network, 2, 1) - network_bias(network, 2, 0);
    } else {
        for (feature_index = 0; feature_index < feature_count; feature_index++) {
            head->output_weights[feature_index] = network_weight(network, 1, 1, feature_index)
                                                  - network_weight(network, 1, 0, feature_index);
        }
        head->output_bias = network_bias(network, 1, 1) - network_bias(network, 1, 0);
    }
    network_free(network);
    free(standardized);
    free(targets);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Results                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    double auc;                       /* -1 when a class is empty */
    Confusion confusion;
} Metrics;

typedef struct {
    char model_name[PROFILE_NAME_SIZE];
    size_t heldout_count;
    size_t train_count;
    double *train_score[METHOD_COUNT];       /* out-of-fold scores on train */
    double *train_margin[METHOD_COUNT];      /* out-of-fold, > 0 means stand-in */
    double *heldout_score[METHOD_COUNT];
    double *heldout_margin[METHOD_COUNT];
    Metrics train_metrics[METHOD_COUNT];
    Metrics heldout_metrics[METHOD_COUNT];
    char operating_point[METHOD_COUNT][SOURCE_TEXT_SIZE];
    Method recommended;
} ModelResult;

static void model_result_free(ModelResult *result)
{
    int method_index;

    for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
        free(result->train_score[method_index]);
        free(result->train_margin[method_index]);
        free(result->heldout_score[method_index]);
        free(result->heldout_margin[method_index]);
    }
    memset(result, 0, sizeof(*result));
}

static int model_result_allocate(ModelResult *result, size_t train_count, size_t heldout_count)
{
    int method_index;

    result->train_count = train_count;
    result->heldout_count = heldout_count;
    for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
        result->train_score[method_index] = allocate_doubles(train_count);
        result->train_margin[method_index] = allocate_doubles(train_count);
        result->heldout_score[method_index] = allocate_doubles(heldout_count);
        result->heldout_margin[method_index] = allocate_doubles(heldout_count);
        if (result->train_score[method_index] == NULL || result->train_margin[method_index] == NULL
            || result->heldout_score[method_index] == NULL || result->heldout_margin[method_index] == NULL) {
            return 0;
        }
    }
    return 1;
}

static Metrics compute_metrics(const double *scores, const double *margins, const int *labels, size_t count)
{
    Metrics metrics;
    size_t index;

    confusion_reset(&metrics.confusion);
    for (index = 0; index < count; index++) {
        confusion_add(&metrics.confusion, margins[index] > 0.0, labels[index]);
    }
    metrics.auc = sensebench_auc(scores, labels, count);
    return metrics;
}

/* ------------------------------------------------------------------ */
/* Methods A and B                                                      */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t count;
    double *scores;
    int *labels;
    const char **keywords;
} FoldLines;

static void fold_lines_free(FoldLines *lines)
{
    free(lines->scores);
    free(lines->labels);
    free(lines->keywords);
    memset(lines, 0, sizeof(*lines));
}

static int fold_lines_allocate(FoldLines *lines, size_t capacity)
{
    lines->scores = allocate_doubles(capacity);
    lines->labels = allocate_ints(capacity);
    lines->keywords = (const char **)calloc(capacity + 1, sizeof(char *));
    lines->count = 0;
    return lines->scores != NULL && lines->labels != NULL && lines->keywords != NULL;
}

/* The train lines outside fold `skipped_fold` (all lines when skipped_fold is FOLD_COUNT). */
static void fold_lines_collect(FoldLines *lines, const Analysis *analysis, size_t skipped_fold)
{
    size_t line_index;

    lines->count = 0;
    for (line_index = 0; line_index < analysis->train_count; line_index++) {
        if (analysis->fold_of[line_index] == skipped_fold) {
            continue;
        }
        lines->scores[lines->count] = analysis->train_cosines[line_index];
        lines->labels[lines->count] = analysis->train_labels[line_index];
        lines->keywords[lines->count] = analysis->train_keywords[line_index];
        lines->count = lines->count + 1;
    }
}

/* Out-of-fold margins of method B for one prior; method A is the same with no keyword entries. */
static void cross_validate_thresholds(const Analysis *analysis, FoldLines *lines, double prior_lines,
                                      int per_keyword, double *score_out, double *margin_out)
{
    size_t fold_index;
    size_t line_index;

    for (fold_index = 0; fold_index < FOLD_COUNT; fold_index++) {
        KeywordThreshold entries[STANDIN_MAX_KEYWORDS];
        size_t entry_count = 0;
        double global_threshold;

        fold_lines_collect(lines, analysis, fold_index);
        global_threshold = standin_choose_threshold(lines->scores, lines->labels, lines->count, STANDIN_F_BETA, NULL);
        if (per_keyword) {
            entry_count = standin_build_keyword_thresholds(lines->keywords, lines->scores, lines->labels,
                                                           lines->count, global_threshold, prior_lines,
                                                           STANDIN_F_BETA, entries, STANDIN_MAX_KEYWORDS);
        }
        for (line_index = 0; line_index < analysis->train_count; line_index++) {
            double threshold;
            double margin;

            if (analysis->fold_of[line_index] != fold_index) {
                continue;
            }
            threshold = standin_threshold_for(entries, entry_count, analysis->train_keywords[line_index], global_threshold);
            margin = analysis->train_cosines[line_index] - threshold;
            margin_out[line_index] = margin;
            score_out[line_index] = per_keyword ? margin : analysis->train_cosines[line_index];
        }
    }
}

typedef struct {
    double global_threshold;
    double prior_lines;
    size_t entry_count;
    KeywordThreshold entries[STANDIN_MAX_KEYWORDS];
} ThresholdFit;

static void run_methods_a_and_b(const Analysis *analysis, ModelResult *result, ThresholdFit *fit)
{
    FoldLines lines;
    double *candidate_score = allocate_doubles(analysis->train_count);
    double *candidate_margin = allocate_doubles(analysis->train_count);
    double best_fbeta = -1.0;
    size_t prior_index;
    size_t line_index;
    char text[SOURCE_TEXT_SIZE];

    memset(&lines, 0, sizeof(lines));
    if (candidate_score == NULL || candidate_margin == NULL || !fold_lines_allocate(&lines, analysis->train_count)) {
        free(candidate_score);
        free(candidate_margin);
        fold_lines_free(&lines);
        return;
    }
    cross_validate_thresholds(analysis, &lines, 0.0, 0, result->train_score[METHOD_A], result->train_margin[METHOD_A]);
    result->train_metrics[METHOD_A] = compute_metrics(result->train_score[METHOD_A], result->train_margin[METHOD_A],
                                                      analysis->train_labels, analysis->train_count);

    /* Method B: choose the prior (how strongly a keyword's threshold is pulled to the global one) by CV. */
    fit->prior_lines = PRIOR_LINES_GRID[0];
    for (prior_index = 0; prior_index < PRIOR_LINES_GRID_COUNT; prior_index++) {
        Metrics metrics;
        double fbeta;

        cross_validate_thresholds(analysis, &lines, PRIOR_LINES_GRID[prior_index], 1, candidate_score, candidate_margin);
        metrics = compute_metrics(candidate_score, candidate_margin, analysis->train_labels, analysis->train_count);
        fbeta = confusion_fbeta(&metrics.confusion, STANDIN_F_BETA);
        if (fbeta >= best_fbeta) {
            best_fbeta = fbeta;
            fit->prior_lines = PRIOR_LINES_GRID[prior_index];
            memcpy(result->train_score[METHOD_B], candidate_score, analysis->train_count * sizeof(double));
            memcpy(result->train_margin[METHOD_B], candidate_margin, analysis->train_count * sizeof(double));
            result->train_metrics[METHOD_B] = metrics;
        }
    }

    /* Final fit on all train lines, applied to the held-out lines. */
    fold_lines_collect(&lines, analysis, FOLD_COUNT);
    fit->global_threshold = standin_choose_threshold(lines.scores, lines.labels, lines.count, STANDIN_F_BETA, NULL);
    fit->entry_count = standin_build_keyword_thresholds(lines.keywords, lines.scores, lines.labels, lines.count,
                                                        fit->global_threshold, fit->prior_lines, STANDIN_F_BETA,
                                                        fit->entries, STANDIN_MAX_KEYWORDS);
    for (line_index = 0; line_index < analysis->heldout_count; line_index++) {
        double cosine = analysis->heldout_cosines[line_index];
        double own_threshold = standin_threshold_for(fit->entries, fit->entry_count,
                                                     analysis->heldout_keywords[line_index], fit->global_threshold);

        result->heldout_score[METHOD_A][line_index] = cosine;
        result->heldout_margin[METHOD_A][line_index] = cosine - fit->global_threshold;
        result->heldout_score[METHOD_B][line_index] = cosine - own_threshold;
        result->heldout_margin[METHOD_B][line_index] = cosine - own_threshold;
    }
    sprintf(text, "global threshold %.4f", fit->global_threshold);
    strcpy(result->operating_point[METHOD_A], text);
    sprintf(text, "per keyword, prior %.0f lines", fit->prior_lines);
    strcpy(result->operating_point[METHOD_B], text);
    free(candidate_score);
    free(candidate_margin);
    fold_lines_free(&lines);
}

/* ------------------------------------------------------------------ */
/* Method C: cross-validation of the head, then the final head          */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t hidden_count;
    size_t epochs;
    double probability_threshold;
    int use_exemplars;
    StandinHead head;
} HeadFit;

static double head_probability_of_row(const StandinHead *head, const double *matrix, size_t row, size_t feature_count)
{
    return head_probability(head, matrix + row * feature_count);
}

/* Returns 1 on success. Chooses the head settings by 5-fold CV (AUC), fills the out-of-fold
 * columns of result for `method`, trains the final head and applies it to the held-out lines. */
static int run_method_c(const Analysis *analysis, ModelResult *result, Method method, HeadFit *fit)
{
    int use_exemplars = method == METHOD_CX;
    size_t feature_count = standin_feature_count(use_exemplars);
    size_t train_count = analysis->train_count;
    double *oof_probability[HEAD_CONFIG_COUNT];
    double config_auc[HEAD_CONFIG_COUNT];
    double *matrix = allocate_doubles(train_count * feature_count);
    double *heldout_matrix = allocate_doubles(analysis->heldout_count * feature_count);
    int *pool_mask = allocate_ints(train_count);
    size_t *fold_rows = allocate_sizes(train_count);
    size_t fold_index;
    size_t config_index;
    size_t best_config = 0;
    double best_auc = -1.0;
    double best_logistic_auc = -1.0;
    size_t best_logistic_config = 0;
    size_t line_index;
    double best_fbeta = 0.0;
    int ok = 1;

    memset(oof_probability, 0, sizeof(oof_probability));
    for (config_index = 0; config_index < HEAD_CONFIG_COUNT; config_index++) {
        oof_probability[config_index] = allocate_doubles(train_count);
        if (oof_probability[config_index] == NULL) {
            ok = 0;
        }
    }
    if (matrix == NULL || heldout_matrix == NULL || pool_mask == NULL || fold_rows == NULL || !ok) {
        ok = 0;
    }
    for (fold_index = 0; ok && fold_index < FOLD_COUNT; fold_index++) {
        size_t fold_row_count = 0;

        for (line_index = 0; line_index < train_count; line_index++) {
            pool_mask[line_index] = analysis->fold_of[line_index] != fold_index;
            if (pool_mask[line_index]) {
                fold_rows[fold_row_count] = line_index;
                fold_row_count = fold_row_count + 1;
            }
        }
        compute_feature_matrix(analysis, 0, pool_mask, use_exemplars, matrix);
        for (config_index = 0; config_index < HEAD_CONFIG_COUNT; config_index++) {
            size_t hidden_count = HIDDEN_GRID[config_index / EPOCHS_GRID_COUNT];
            size_t epochs = EPOCHS_GRID[config_index % EPOCHS_GRID_COUNT];
            StandinHead head;

            memset(&head, 0, sizeof(head));
            if (!train_head(matrix, analysis->train_labels, fold_rows, fold_row_count, feature_count,
                            hidden_count, epochs, use_exemplars, analysis->dimension, analysis->centroid, &head)) {
                ok = 0;
                break;
            }
            for (line_index = 0; line_index < train_count; line_index++) {
                if (analysis->fold_of[line_index] == fold_index) {
                    oof_probability[config_index][line_index] =
                        head_probability_of_row(&head, matrix, line_index, feature_count);
                }
            }
            head_free(&head);
        }
    }
    if (ok) {
        /* Pick the setting with the best out-of-fold AUC; a hidden layer only if it is clearly better. */
        for (config_index = 0; config_index < HEAD_CONFIG_COUNT; config_index++) {
            config_auc[config_index] = sensebench_auc(oof_probability[config_index], analysis->train_labels, train_count);
            if (config_index / EPOCHS_GRID_COUNT == 0 && config_auc[config_index] > best_logistic_auc) {
                best_logistic_auc = config_auc[config_index];
                best_logistic_config = config_index;
            }
        }
        best_config = best_logistic_config;
        best_auc = best_logistic_auc;
        for (config_index = 0; config_index < HEAD_CONFIG_COUNT; config_index++) {
            int has_hidden = config_index / EPOCHS_GRID_COUNT > 0;

            if (has_hidden && config_auc[config_index] > best_auc
                && config_auc[config_index] >= best_logistic_auc + HIDDEN_LAYER_MIN_AUC_GAIN) {
                best_auc = config_auc[config_index];
                best_config = config_index;
            }
        }
        fit->hidden_count = HIDDEN_GRID[best_config / EPOCHS_GRID_COUNT];
        fit->epochs = EPOCHS_GRID[best_config % EPOCHS_GRID_COUNT];
        fit->use_exemplars = use_exemplars;
        fit->probability_threshold = standin_choose_threshold(oof_probability[best_config], analysis->train_labels,
                                                              train_count, STANDIN_F_BETA, &best_fbeta);
        for (line_index = 0; line_index < train_count; line_index++) {
            double probability = oof_probability[best_config][line_index];

            result->train_score[method][line_index] = probability;
            result->train_margin[method][line_index] = probability - fit->probability_threshold;
        }
        result->train_metrics[method] = compute_metrics(result->train_score[method], result->train_margin[method],
                                                        analysis->train_labels, train_count);

        /* Final head on all train lines (each one's exemplars exclude itself), applied to held-out lines. */
        for (line_index = 0; line_index < train_count; line_index++) {
            pool_mask[line_index] = 1;
            fold_rows[line_index] = line_index;
        }
        compute_feature_matrix(analysis, 0, pool_mask, use_exemplars, matrix);
        compute_feature_matrix(analysis, 1, pool_mask, use_exemplars, heldout_matrix);
        ok = train_head(matrix, analysis->train_labels, fold_rows, train_count, feature_count, fit->hidden_count,
                        fit->epochs, use_exemplars, analysis->dimension, analysis->centroid, &fit->head);
    }
    if (ok) {
        fit->head.probability_threshold = fit->probability_threshold;
        for (line_index = 0; line_index < analysis->heldout_count; line_index++) {
            double probability = head_probability_of_row(&fit->head, heldout_matrix, line_index, feature_count);

            result->heldout_score[method][line_index] = probability;
            result->heldout_margin[method][line_index] = probability - fit->probability_threshold;
        }
        sprintf(result->operating_point[method], "%s, %lu hidden, %lu epochs, p > %.3f",
                use_exemplars ? "head+exemplars" : "head", (unsigned long)fit->hidden_count,
                (unsigned long)fit->epochs, fit->probability_threshold);
    }
    for (config_index = 0; config_index < HEAD_CONFIG_COUNT; config_index++) {
        free(oof_probability[config_index]);
    }
    free(matrix);
    free(heldout_matrix);
    free(pool_mask);
    free(fold_rows);
    return ok;
}

/* ------------------------------------------------------------------ */
/* Reports                                                              */
/* ------------------------------------------------------------------ */

static void print_metrics_row(const char *title, const Metrics *metrics, const char *note)
{
    printf("  %-24s %6.3f %9.1f%% %7.1f%% %7.3f %9.1f%%   %s\n", title, metrics->auc,
           100.0 * confusion_precision(&metrics->confusion), 100.0 * confusion_recall(&metrics->confusion),
           confusion_fbeta(&metrics->confusion, STANDIN_F_BETA), 100.0 * confusion_accuracy(&metrics->confusion), note);
}

static void print_metrics_header(void)
{
    printf("  %-24s %6s %10s %8s %7s %10s\n", "method", "AUC", "precision", "recall", "F0.5", "accuracy");
}

static size_t distinct_keywords(const char **keywords, size_t count, const char **out, size_t max)
{
    size_t out_count = 0;
    size_t index;

    for (index = 0; index < count; index++) {
        add_name_once(out, &out_count, max, keywords[index]);
    }
    return out_count;
}

/* One row per keyword: lines, then accuracy and false-positive count of each method. */
static void print_keyword_table(const char *title, const char **keywords, const int *labels,
                                const double *const *margins, size_t count, const char *only_keywords_note)
{
    const char *names[STANDIN_MAX_KEYWORDS];
    size_t name_count = distinct_keywords(keywords, count, names, STANDIN_MAX_KEYWORDS);
    size_t name_index;

    printf("\n  %s\n", title);
    printf("  %-10s %5s %4s | %-12s %-12s %-12s %-12s   (accuracy, wrong tags = false positives)\n", "keyword",
           "lines", "pos", "A", "B", "C", "Cx");
    for (name_index = 0; name_index < name_count; name_index++) {
        Confusion confusions[METHOD_COUNT];
        size_t line_index;
        int method_index;
        size_t line_total = 0;
        size_t positive_total = 0;

        if (only_keywords_note != NULL && strstr(only_keywords_note, names[name_index]) == NULL) {
            continue;
        }
        for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
            confusion_reset(&confusions[method_index]);
        }
        for (line_index = 0; line_index < count; line_index++) {
            if (strcmp(keywords[line_index], names[name_index]) != 0) {
                continue;
            }
            line_total = line_total + 1;
            positive_total = positive_total + (size_t)labels[line_index];
            for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
                confusion_add(&confusions[method_index], margins[method_index][line_index] > 0.0, labels[line_index]);
            }
        }
        printf("  %-10s %5lu %4lu |", names[name_index], (unsigned long)line_total, (unsigned long)positive_total);
        for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
            printf(" %5.1f%%  FP%-3lu", 100.0 * confusion_accuracy(&confusions[method_index]),
                   (unsigned long)confusions[method_index].false_positive);
        }
        printf("\n");
    }
}

/* 1 when the word is the keyword itself (or a member of the tag): ROUTER's exact match covers those. */
static int word_is_keyword_itself(const char *word, const char *keyword)
{
    const char *members[SENSEBENCH_MAX_GROUP_MEMBERS];
    size_t member_count = sensebench_keyword_members(keyword, members);
    char lowered_word[WORD_BUFFER_SIZE];
    size_t member_index;

    lowercase_into(word, lowered_word, sizeof(lowered_word));
    for (member_index = 0; member_index < member_count; member_index++) {
        char lowered_member[WORD_BUFFER_SIZE];

        lowercase_into(members[member_index], lowered_member, sizeof(lowered_member));
        if (strcmp(lowered_word, lowered_member) == 0) {
            return 1;
        }
    }
    return 0;
}

/* Metrics of a method on the held-out lines whose word is not the keyword itself. */
static Metrics heldout_metrics_without_keyword_itself(const Analysis *analysis, const ModelResult *result,
                                                      Method method, size_t *line_count)
{
    double *scores = allocate_doubles(analysis->heldout_count);
    double *margins = allocate_doubles(analysis->heldout_count);
    int *labels = allocate_ints(analysis->heldout_count);
    Metrics metrics;
    size_t kept = 0;
    size_t line_index;

    memset(&metrics, 0, sizeof(metrics));
    metrics.auc = -1.0;
    if (scores != NULL && margins != NULL && labels != NULL) {
        for (line_index = 0; line_index < analysis->heldout_count; line_index++) {
            const TableRow *row = &analysis->heldout->rows[line_index];

            if (word_is_keyword_itself(row->fields[STANDINS_FIELD_WORD], analysis->heldout_keywords[line_index])) {
                continue;
            }
            scores[kept] = result->heldout_score[method][line_index];
            margins[kept] = result->heldout_margin[method][line_index];
            labels[kept] = analysis->heldout_labels[line_index];
            kept = kept + 1;
        }
        metrics = compute_metrics(scores, margins, labels, kept);
    }
    free(scores);
    free(margins);
    free(labels);
    *line_count = kept;
    return metrics;
}

static void print_model_report(const Analysis *analysis, const ModelResult *result)
{
    const double *train_margins[METHOD_COUNT];
    const double *heldout_margins[METHOD_COUNT];
    int method_index;
    size_t positives = 0;
    size_t line_index;

    for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
        train_margins[method_index] = result->train_margin[method_index];
        heldout_margins[method_index] = result->heldout_margin[method_index];
    }
    for (line_index = 0; line_index < analysis->heldout_count; line_index++) {
        positives = positives + (size_t)analysis->heldout_labels[line_index];
    }
    printf("\n  Held-out (data/standins.txt): %lu lines, %lu stand-ins (always saying stand-in: %.1f%% accuracy).\n",
           (unsigned long)analysis->heldout_count, (unsigned long)positives,
           100.0 * (double)positives / (double)analysis->heldout_count);
    print_metrics_header();
    for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
        print_metrics_row(METHOD_TITLES[method_index], &result->heldout_metrics[method_index],
                          result->operating_point[method_index]);
    }
    {
        size_t kept_count = 0;
        size_t kept_positives = 0;

        for (line_index = 0; line_index < analysis->heldout_count; line_index++) {
            if (!word_is_keyword_itself(analysis->heldout->rows[line_index].fields[STANDINS_FIELD_WORD],
                                        analysis->heldout_keywords[line_index])) {
                kept_count = kept_count + 1;
                kept_positives = kept_positives + (size_t)analysis->heldout_labels[line_index];
            }
        }
        printf("\n  Held-out without the lines whose word is the keyword itself (ROUTER's exact match handles\n");
        printf("  those): %lu lines, %lu stand-ins (same thresholds, nothing re-tuned).\n", (unsigned long)kept_count,
               (unsigned long)kept_positives);
        print_metrics_header();
        for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
            size_t unused_count = 0;
            Metrics subset = heldout_metrics_without_keyword_itself(analysis, result, (Method)method_index, &unused_count);

            print_metrics_row(METHOD_TITLES[method_index], &subset, "");
        }
    }
    printf("\n  Cross-validation on train (5 folds, out-of-fold; threshold and settings chosen without the fold).\n");
    print_metrics_header();
    for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
        print_metrics_row(METHOD_TITLES[method_index], &result->train_metrics[method_index], "");
    }
    printf("  recommended by cross-validation F0.5: %s\n", METHOD_NAMES[result->recommended]);
    print_keyword_table("Held-out, per keyword", analysis->heldout_keywords, analysis->heldout_labels,
                        heldout_margins, analysis->heldout_count, NULL);
    print_keyword_table("Train cross-validation (NOT held-out) for the word sets that have no held-out lines: SAD HAPPY WANT",
                        analysis->train_keywords, analysis->train_labels, train_margins,
                        analysis->train_count, "SAD HAPPY WANT");
}

/* ------------------------------------------------------------------ */
/* Calibration file                                                     */
/* ------------------------------------------------------------------ */

static void today_text(char *out, size_t out_size)
{
    time_t now = time(NULL);
    struct tm *local = localtime(&now);

    if (local == NULL || strftime(out, out_size, "%Y-%m-%d", local) == 0) {
        strcpy(out, "unknown date");
    }
}

static int write_exemplars(const Analysis *analysis, const char *path, const char *model_name)
{
    FILE *file = fopen(path, "w");
    size_t line_index;

    if (file == NULL) {
        return 0;
    }
    fprintf(file, "# Exemplar word vectors for the head+exemplars method (Cx) of standin_%s.txt.\n", model_name);
    fprintf(file, "# KEYWORD <TAB> role <TAB> word <TAB> dimension numbers: the word vector (see the header\n");
    fprintf(file, "# of standin_%s.txt) of each calibration line (data/standins_train.txt).\n", model_name);
    for (line_index = 0; line_index < analysis->train_count; line_index++) {
        const TableRow *row = &analysis->train->rows[line_index];
        size_t dimension_index;

        fprintf(file, "%s\t%s\t%s\t", row->fields[STANDINS_FIELD_KEYWORD], row->fields[STANDINS_FIELD_ROLE],
                row->fields[STANDINS_FIELD_WORD]);
        for (dimension_index = 0; dimension_index < analysis->dimension; dimension_index++) {
            fprintf(file, "%s%.9g", dimension_index == 0 ? "" : " ",
                    (double)analysis->train_vectors[line_index * analysis->dimension + dimension_index]);
        }
        fprintf(file, "\n");
    }
    return fclose(file) == 0;
}

static int write_calibration_files(const StandinCalConfig *config, const Analysis *analysis, ModelResult *result,
                                   const ThresholdFit *threshold_fit, const HeadFit *head_fits)
{
    StandinCalibration calibration;
    char path[PATH_SIZE];
    char date[DATE_SIZE];
    char error_text[CALIBRATION_ERROR_TEXT_SIZE];
    const HeadFit *chosen_head;
    Method head_method;
    size_t index;
    int ok;

    calibration_init(&calibration);
    copy_text(calibration.model_name, CALIBRATION_NAME_SIZE, result->model_name);
    calibration.dimension = analysis->dimension;
    calibration.global_threshold = threshold_fit->global_threshold;
    calibration.prior_lines = threshold_fit->prior_lines;
    calibration.keyword_count = threshold_fit->entry_count;
    memcpy(calibration.keywords, threshold_fit->entries, threshold_fit->entry_count * sizeof(KeywordThreshold));
    for (index = 0; index < analysis->references.count; index++) {
        CalibrationReference *reference = &calibration.references[index];

        strcpy(reference->name, analysis->references.names[index]);
        strcpy(reference->source, analysis->references.sources[index]);
        reference->vector = (float *)malloc(analysis->dimension * sizeof(float));
        if (reference->vector == NULL) {
            calibration.reference_count = index;
            calibration_free(&calibration);
            return 0;
        }
        memcpy(reference->vector, analysis->references.vectors + index * analysis->dimension,
               analysis->dimension * sizeof(float));
        calibration.reference_count = index + 1;
    }
    /* The head in the file is the better of C and Cx by out-of-fold F0.5. */
    head_method = METHOD_C;
    if (confusion_fbeta(&result->train_metrics[METHOD_CX].confusion, STANDIN_F_BETA)
        > confusion_fbeta(&result->train_metrics[METHOD_C].confusion, STANDIN_F_BETA)) {
        head_method = METHOD_CX;
    }
    chosen_head = &head_fits[head_method - METHOD_C];
    calibration.has_head = 1;
    calibration.head = chosen_head->head;
    strcpy(calibration.recommended, METHOD_NAMES[result->recommended]);
    today_text(date, sizeof(date));
    sprintf(path, "%s/standin_%s.txt", config->results_dir, result->model_name);
    ok = calibration_write(&calibration, path, date, error_text, sizeof(error_text));
    if (!ok) {
        fprintf(stderr, "%s\n", error_text);
    } else {
        printf("\n  wrote %s (head: %s)\n", path, METHOD_NAMES[head_method]);
    }
    memset(&calibration.head, 0, sizeof(calibration.head));   /* the head's arrays belong to head_fits */
    calibration_free(&calibration);
    if (ok && head_method == METHOD_CX) {
        sprintf(path, "%s/standin_%s_exemplars.txt", config->results_dir, result->model_name);
        if (write_exemplars(analysis, path, result->model_name)) {
            printf("  wrote %s\n", path);
        } else {
            fprintf(stderr, "cannot write %s\n", path);
            ok = 0;
        }
    }
    return ok;
}

/* ------------------------------------------------------------------ */
/* One model, and the summary over all models                           */
/* ------------------------------------------------------------------ */

static Method recommend_method(const ModelResult *result)
{
    Method best = METHOD_A;
    double best_fbeta = -1.0;
    int method_index;

    for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
        double fbeta = confusion_fbeta(&result->train_metrics[method_index].confusion, STANDIN_F_BETA);

        if (fbeta > best_fbeta) {
            best_fbeta = fbeta;
            best = (Method)method_index;
        }
    }
    return best;
}

static int analyse_model(const StandinCalConfig *config, const ModelProfile *profile, const DataTable *train,
                         const DataTable *heldout, const WordVectors *vectors, const TemplateList *templates,
                         ModelResult *result)
{
    Analysis analysis;
    ThresholdFit threshold_fit;
    HeadFit head_fits[2];
    char error_text[ERROR_TEXT_SIZE];
    int method_index;
    int ok;

    memset(&threshold_fit, 0, sizeof(threshold_fit));
    memset(head_fits, 0, sizeof(head_fits));
    strcpy(result->model_name, profile->name);
    if (!analysis_build(&analysis, train, heldout, templates, vectors, error_text)) {
        fprintf(stderr, "%s: %s\n", profile->name, error_text);
        return 0;
    }
    ok = model_result_allocate(result, train->count, heldout->count);
    if (ok) {
        run_methods_a_and_b(&analysis, result, &threshold_fit);
        ok = run_method_c(&analysis, result, METHOD_C, &head_fits[0])
             && run_method_c(&analysis, result, METHOD_CX, &head_fits[1]);
    }
    if (ok) {
        for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
            result->heldout_metrics[method_index] = compute_metrics(result->heldout_score[method_index],
                                                                    result->heldout_margin[method_index],
                                                                    analysis.heldout_labels, analysis.heldout_count);
        }
        result->recommended = recommend_method(result);
        print_model_report(&analysis, result);
        ok = write_calibration_files(config, &analysis, result, &threshold_fit, head_fits);
    }
    head_free(&head_fits[0].head);
    head_free(&head_fits[1].head);
    /* The held-out margins stay in result for the summary; the labels are re-read from the table there. */
    analysis_free(&analysis);
    return ok;
}

static int run_one_model(const StandinCalConfig *config, const ModelProfile *profile, const DataTable *train,
                         const DataTable *heldout, const TemplateList *templates, ModelResult *result)
{
    WordVectors vectors;
    CacheHeader header;
    char cache_path[PATH_SIZE];
    char error_text[ERROR_TEXT_SIZE];
    clock_t start = clock();
    int loaded_from_cache = 0;
    int ok;

    memset(&vectors, 0, sizeof(vectors));
    printf("\n== %s (prefix \"%s\")\n", profile->name, profile->prefix);
    fflush(stdout);
    sprintf(cache_path, "%s/standincal_vectors_%s.bin", config->cache_dir, profile->name);
    memset(&header, 0, sizeof(header));
    header.fingerprint = input_fingerprint(profile, train, heldout, templates);
    header.train_count = (unsigned long)train->count;
    header.heldout_count = (unsigned long)heldout->count;
    header.template_count = (unsigned long)templates->count;
    if (!config->refresh_cache) {
        /* The dimension is unknown before loading, so try the header's dimension from the file itself. */
        FILE *probe = fopen(cache_path, "rb");

        if (probe != NULL) {
            CacheHeader stored;

            if (fread(&stored, sizeof(stored), 1, probe) == 1) {
                header.dimension = stored.dimension;
                loaded_from_cache = cache_load(cache_path, &header, &vectors);
            }
            fclose(probe);
        }
    }
    if (loaded_from_cache) {
        printf("  word vectors read from %s (use --refresh to recompute)\n", cache_path);
    } else {
        printf("  loading the model and embedding %lu + %lu + %lu sentences ...\n", (unsigned long)train->count,
               (unsigned long)heldout->count, (unsigned long)templates->count);
        fflush(stdout);
        if (!collect_word_vectors(config, profile, train, heldout, templates, &vectors, error_text, sizeof(error_text))) {
            fprintf(stderr, "%s: %s\n", profile->name, error_text);
            return 0;
        }
        header.dimension = (unsigned long)vectors.dimension;
        if (!cache_save(cache_path, &header, &vectors)) {
            fprintf(stderr, "warning: cannot write %s\n", cache_path);
        }
    }
    ok = analyse_model(config, profile, train, heldout, &vectors, templates, result);
    word_vectors_free(&vectors);
    printf("\n  run time: %.1f s (CPU)\n", (double)(clock() - start) / (double)CLOCKS_PER_SEC);
    fflush(stdout);
    return ok;
}

static void print_summary(const ModelResult *results, size_t result_count)
{
    size_t index;
    int method_index;

    printf("\n== Summary: held-out F0.5 / precision / recall / AUC (calibrated on train only)\n");
    printf("%-11s", "model");
    for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
        printf(" | %-28s", METHOD_TITLES[method_index]);
    }
    printf(" | CV pick\n");
    for (index = 0; index < result_count; index++) {
        printf("%-11s", results[index].model_name);
        for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
            const Metrics *metrics = &results[index].heldout_metrics[method_index];

            printf(" | %.3f %4.1f%% %4.1f%% %5.3f  ", confusion_fbeta(&metrics->confusion, STANDIN_F_BETA),
                   100.0 * confusion_precision(&metrics->confusion), 100.0 * confusion_recall(&metrics->confusion),
                   metrics->auc);
        }
        printf(" | %s\n", METHOD_NAMES[results[index].recommended]);
    }
}

/* The ten held-out errors farthest on the wrong side of the threshold, for the best model and method. */
static void print_worst_errors(const ModelResult *result, Method method, const DataTable *heldout)
{
    size_t shown;
    int *printed = allocate_ints(heldout->count);

    printf("\n== The %d worst held-out errors: %s, method %s (%s)\n", SHOWN_ERROR_COUNT, result->model_name,
           METHOD_NAMES[method], result->operating_point[method]);
    if (printed == NULL) {
        return;
    }
    for (shown = 0; shown < SHOWN_ERROR_COUNT; shown++) {
        size_t line_index;
        long worst_index = -1;
        double worst_distance = 0.0;

        for (line_index = 0; line_index < heldout->count; line_index++) {
            const TableRow *row = &heldout->rows[line_index];
            int actual = strcmp(row->fields[STANDINS_FIELD_ROLE], STANDINS_ROLE_STANDIN) == 0;
            double margin = result->heldout_margin[method][line_index];
            int predicted = margin > 0.0;
            double distance = actual ? -margin : margin;

            if (printed[line_index] || predicted == actual) {
                continue;
            }
            if (worst_index < 0 || distance > worst_distance) {
                worst_index = (long)line_index;
                worst_distance = distance;
            }
        }
        if (worst_index < 0) {
            break;
        }
        printed[worst_index] = 1;
        {
            const TableRow *row = &heldout->rows[worst_index];

            printf("  %-9s %-7s %-10s margin %+.3f  %s\n", row->fields[STANDINS_FIELD_KEYWORD],
                   row->fields[STANDINS_FIELD_ROLE], row->fields[STANDINS_FIELD_WORD],
                   result->heldout_margin[method][worst_index], row->fields[STANDINS_FIELD_SENTENCE]);
        }
    }
    free(printed);
}

int standincal_run(const StandinCalConfig *config, const ProfileTable *profiles)
{
    char error_text[SENSEBENCH_ERROR_TEXT_SIZE];
    DataTable train;
    DataTable heldout;
    DataTable templates_main;
    DataTable templates_extra;
    TemplateList templates;
    ModelResult results[PROFILE_MAX_COUNT];
    size_t result_count = 0;
    size_t profile_index;
    int status = 0;

    memset(results, 0, sizeof(results));
    if (!standins_load(config->train_path, &train, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        return 1;
    }
    if (!standins_load(config->standins_path, &heldout, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        data_table_free(&train);
        return 1;
    }
    if (!templates_load(config->templates_path, &templates_main, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        data_table_free(&train);
        data_table_free(&heldout);
        return 1;
    }
    if (!templates_load(config->templates_extra_path, &templates_extra, error_text, sizeof(error_text))) {
        fprintf(stderr, "%s\n", error_text);
        data_table_free(&train);
        data_table_free(&heldout);
        data_table_free(&templates_main);
        return 1;
    }
    if (!template_list_build(&templates_main, &templates_extra, &templates)) {
        fprintf(stderr, "not enough memory\n");
        status = 1;
    }
    if (status == 0 && config->model_name != NULL && profile_table_find(profiles, config->model_name) == NULL) {
        fprintf(stderr, "unknown model \"%s\"\n", config->model_name);
        status = 1;
    }
    if (status == 0) {
        printf("Stand-in calibration: %lu train lines, %lu held-out lines, %lu template sentences\n",
               (unsigned long)train.count, (unsigned long)heldout.count, (unsigned long)templates.count);
    }
    for (profile_index = 0; status == 0 && profile_index < profiles->count; profile_index++) {
        const ModelProfile *profile = &profiles->profiles[profile_index];

        if (config->model_name != NULL && strcmp(config->model_name, profile->name) != 0) {
            continue;
        }
        if (!run_one_model(config, profile, &train, &heldout, &templates, &results[result_count])) {
            status = 1;
            break;
        }
        result_count = result_count + 1;
    }
    if (status == 0 && result_count > 0) {
        size_t best_model = 0;
        Method best_method = METHOD_A;
        double best_fbeta = -1.0;
        size_t model_index;

        print_summary(results, result_count);
        for (model_index = 0; model_index < result_count; model_index++) {
            int method_index;

            for (method_index = 0; method_index < METHOD_COUNT; method_index++) {
                double fbeta = confusion_fbeta(&results[model_index].heldout_metrics[method_index].confusion,
                                               STANDIN_F_BETA);

                if (fbeta > best_fbeta) {
                    best_fbeta = fbeta;
                    best_model = model_index;
                    best_method = (Method)method_index;
                }
            }
        }
        print_worst_errors(&results[best_model], best_method, &heldout);
    }
    for (profile_index = 0; profile_index < result_count + 1 && profile_index < PROFILE_MAX_COUNT; profile_index++) {
        model_result_free(&results[profile_index]);
    }
    template_list_free(&templates);
    data_table_free(&train);
    data_table_free(&heldout);
    data_table_free(&templates_main);
    data_table_free(&templates_extra);
    return status;
}
