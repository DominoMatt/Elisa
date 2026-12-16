/* The word-sense and stand-in benchmark (the "sensebench" command).
 *
 * Question 1: does a word's context vector (its token vectors from the
 * encoder's last layer, averaged over the word's WordPiece pieces) tell the
 * senses of a word apart? Question 2: can that vector spot a word that plays
 * a DOCTOR keyword's role ("mum" for MOTHER), which is what soft keyword
 * spotting needs? See README.md, "Word senses and stand-ins".
 *
 * Data files are TAB separated, one example per line; blank lines and lines
 * starting with # are ignored; errors read "file:line: expected ...". */
#ifndef SENSEBENCH_H
#define SENSEBENCH_H

#include <stddef.h>

#include "model_profile.h"
#include "model_session.h"
#include "wordpiece.h"

#define SENSEBENCH_ERROR_TEXT_SIZE 480
#define SENSEBENCH_MAX_FIELDS 4

#define SENSES_FIELD_COUNT 3
#define STANDINS_FIELD_COUNT 4
#define TEMPLATES_FIELD_COUNT 2

/* Field positions inside a row. */
#define SENSES_FIELD_WORD 0
#define SENSES_FIELD_SENSE 1
#define SENSES_FIELD_SENTENCE 2
#define STANDINS_FIELD_KEYWORD 0
#define STANDINS_FIELD_ROLE 1
#define STANDINS_FIELD_WORD 2
#define STANDINS_FIELD_SENTENCE 3
#define TEMPLATES_FIELD_KEYWORD 0
#define TEMPLATES_FIELD_SENTENCE 1

#define STANDINS_ROLE_STANDIN "standin"
#define STANDINS_ROLE_NOT "not"

typedef struct {
    const char *fields[SENSEBENCH_MAX_FIELDS];   /* point into the table's text */
    unsigned long line_number;
} TableRow;

typedef struct {
    TableRow *rows;
    size_t count;
    size_t field_count;
    char *text;                                  /* owned copy, TABs turned into NULs */
    char name[SENSEBENCH_ERROR_TEXT_SIZE / 4];   /* file name, for messages */
} DataTable;

/* Parsers. Return 1, or 0 with a "name:line: expected ..." message. */
int senses_parse(const char *text, size_t length, const char *name,
                 DataTable *table, char *error_text, size_t error_text_size);
int standins_parse(const char *text, size_t length, const char *name,
                   DataTable *table, char *error_text, size_t error_text_size);
int templates_parse(const char *text, size_t length, const char *name,
                    DataTable *table, char *error_text, size_t error_text_size);

/* Same, from a file. */
int senses_load(const char *path, DataTable *table, char *error_text, size_t error_text_size);
int standins_load(const char *path, DataTable *table, char *error_text, size_t error_text_size);
int templates_load(const char *path, DataTable *table, char *error_text, size_t error_text_size);

void data_table_free(DataTable *table);

/* Finds the WordPiece pieces of a whole word inside prefix + sentence, as
 * the encoder will see them (the model's prefix, [CLS] first). The search
 * starts after the prefix's own pieces. On success first_position is the
 * index of the word's first piece in the token list and piece_count how
 * many pieces it has. Matching is on pieces, so it is done after the
 * tokenizer's normalization (lowercase, accents, punctuation split), and a
 * match must not run into a following "##" continuation piece. */
int sensebench_locate_word(const WordPiece *tokenizer,
                           const char *prefix,
                           const char *word,
                           const char *sentence,
                           size_t *first_position,
                           size_t *piece_count,
                           char *error_text,
                           size_t error_text_size);

/* Area under the ROC curve: the chance that a random positive scores higher
 * than a random negative (ties count one half). labels are 1 or 0. Returns
 * -1 when one class is empty. */
double sensebench_auc(const double *scores, const int *labels, size_t count);

/* The threshold t that gives the best accuracy when "score > t" means
 * positive; the accuracy goes to *accuracy. Of equally good thresholds the
 * lowest is taken. */
double sensebench_best_threshold(const double *scores, const int *labels, size_t count, double *accuracy);

/* Shuffles the indices 0 .. count-1 with a fixed-seed generator, so the same
 * split comes out every run. */
void sensebench_shuffled_indices(size_t count, unsigned long seed, size_t *indices);

/* The word vector used by the benchmark: the mean of the last-layer vectors of the word's pieces
 * in the sentence. contextual_out has the model's hidden size in floats. Returns 1, or 0 with a
 * "file:line: ..." message. */
int sensebench_embed_word(const ModelSession *session, const char *file_name, unsigned long line_number,
                          const char *word, const char *sentence, float *contextual_out,
                          char *error_text, size_t error_text_size);

/* The DOCTOR keywords a data-file keyword stands for: itself, or the members of a tag such as
 * /FAMILY. members must hold SENSEBENCH_MAX_GROUP_MEMBERS pointers. Returns the count, 0 for an
 * unknown tag. */
#define SENSEBENCH_MAX_GROUP_MEMBERS 16
size_t sensebench_keyword_members(const char *keyword, const char **members);

typedef struct {
    const char *model_name;        /* NULL: every profile */
    const char *senses_path;
    const char *standins_path;
    const char *templates_path;
    unsigned long min_free_mb;
} SenseBenchConfig;

/* Runs the whole benchmark, one model at a time. Returns 0, or 1 on error. */
int sensebench_run(const SenseBenchConfig *config, const ProfileTable *profiles);

#endif
