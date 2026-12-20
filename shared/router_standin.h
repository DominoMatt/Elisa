/* Stand-in words: the numbers and the word vectors behind reply step 3.
 *
 * A stand-in is a word that plays the role of a keyword or a tag the script
 * knows: STEPDAD for /FAMILY, MISERABLE for SAD. Step 3 of router_reply
 * (router_reply.h) finds one with DistilBERT and gives it the tag for one
 * turn. This file holds what that needs apart from the reply logic:
 *
 *   1. The calibration file data/standin_distilbert.txt: a reference vector
 *      and a threshold per keyword or tag. Only [thresholds] and
 *      [references] are read; [head] and the "recommended" line are skipped.
 *      A word stands in for KEYWORD when cosine(word vector, reference) is
 *      above the keyword's own threshold (global_threshold when the keyword
 *      is not listed). Errors read "file:LINE: message".
 *   2. The targets of a decomposition pattern: its (/FAMILY) and (* SAD ...)
 *      slots that have a reference row. WANT is never a target.
 *   3. The word vector: encode the sentence with the model's profile, find
 *      the word's WordPiece pieces in it and take the mean of their
 *      last-layer vectors (no pooling, no normalization). The same method
 *      the ENCODER layer used to calibrate the file.
 *   4. A disk cache of word vectors, keyed by model, sentence and word, so
 *      the model runs on a sentence once. The model itself is loaded only
 *      when a needed vector is missing, and is released with
 *      standin_context_release_model.
 *
 * One heavy model at a time: the caller must not hold another model while
 * a call here may load DistilBERT. */
#ifndef ROUTER_STANDIN_H
#define ROUTER_STANDIN_H

#include <stddef.h>

#include "model_profile.h"
#include "model_session.h"
#include "router_cache.h"
#include "wordpiece.h"

#define STANDIN_MODEL_NAME "distilbert"
#define STANDIN_NAME_SIZE 32
#define STANDIN_MAX_ENTRIES 128
#define STANDIN_MAX_TARGETS 8
#define STANDIN_MAX_SET_MEMBERS 16
#define STANDIN_WORD_SIZE 32
#define STANDIN_ERROR_TEXT_SIZE 480
#define STANDIN_FORMAT_NAME "standin-calibration"
#define STANDIN_FORMAT_VERSION 1

/* Keywords that are never stand-in targets: the calibration is too weak. */
#define STANDIN_EXCLUDED_KEYWORD_LIST {"WANT", NULL}

typedef struct {
    char name[STANDIN_NAME_SIZE];
    double threshold;
} StandinThreshold;

typedef struct {
    char name[STANDIN_NAME_SIZE];
    float *vector;                 /* dimension floats, owned */
} StandinReference;

typedef struct {
    char model_name[STANDIN_NAME_SIZE];
    size_t dimension;
    double global_threshold;
    StandinThreshold thresholds[STANDIN_MAX_ENTRIES];
    size_t threshold_count;
    StandinReference references[STANDIN_MAX_ENTRIES];
    size_t reference_count;
} StandinCalibration;

/* Reads the file. Returns 0 with "file:LINE: message" on failure (nothing to
 * free then). Free with standin_calibration_free. */
int standin_calibration_load(const char *path,
                             StandinCalibration *calibration,
                             char *error_text,
                             size_t error_text_size);

/* The same from text in memory (name is for error messages). */
int standin_calibration_parse(const char *text,
                              const char *name,
                              StandinCalibration *calibration,
                              char *error_text,
                              size_t error_text_size);

void standin_calibration_free(StandinCalibration *calibration);

/* The reference vector of a keyword or tag, or NULL when there is no row. */
const float *standin_reference_vector(const StandinCalibration *calibration, const char *name);

/* The threshold of a keyword or tag: its own, else the global one. */
double standin_threshold_for(const StandinCalibration *calibration, const char *name);

/* 1 when the keyword is on the never-a-target list (WANT). */
int standin_keyword_is_excluded(const char *keyword);

/* Cosine of two vectors of the given dimension; 0 when either has length 0. */
double standin_cosine(const float *first, const float *second, size_t dimension);

/* One slot of a decomposition pattern that a stand-in word could fill. */
typedef struct {
    char reference_name[STANDIN_NAME_SIZE];   /* the row in [references]: "/FAMILY" or "SAD" */
    char tag_name[STANDIN_NAME_SIZE];         /* the turn tag to give the word: FAMILY or SAD */
    int is_tag_element;                       /* 1: (/FAMILY); 0: a word set (* SAD UNHAPPY ...) */
    char members[STANDIN_MAX_SET_MEMBERS][STANDIN_WORD_SIZE];   /* the set's words; none for a tag */
    int member_count;
} StandinTarget;

typedef struct {
    StandinTarget items[STANDIN_MAX_TARGETS];
    size_t count;
} StandinTargetList;

/* Adds the targets of pattern_text (printed as the trace does, for example
 * "(0 YOUR 0 (/FAMILY) 0)" or "(0 YOU ARE 0 (* SAD UNHAPPY) 0)") to list.
 * A tag element is a target when its tag has a reference row ("/FAMILY").
 * A set element gives one target per member that has a reference row
 * (SAD, HAPPY), skipping excluded keywords. A target already in the list
 * (same reference name) is not added twice. */
void standin_targets_from_pattern(const StandinCalibration *calibration,
                                  const char *pattern_text,
                                  StandinTargetList *list);

/* The calibration, the tokenizer, the word cache and, while one is needed,
 * the open model. */
typedef struct StandinContext StandinContext;

/* Loads the calibration (model name and dimension must fit the profile and
 * its config.json), the tokenizer and the word cache. word_cache_path may be
 * NULL for no cache on disk. No model is loaded. Returns NULL with a
 * message on failure. */
StandinContext *standin_context_open(const char *calibration_path,
                                     const ModelProfile *profile,
                                     const char *word_cache_path,
                                     unsigned long min_free_mb,
                                     char *error_text,
                                     size_t error_text_size);

void standin_context_close(StandinContext *context);

/* Frees the model if one is open (the cache and calibration stay). */
void standin_context_release_model(StandinContext *context);

const StandinCalibration *standin_context_calibration(const StandinContext *context);

/* The vectors of words (lowercase) in sentence. For each word i,
 * available[i] is 1 and vectors[i * dimension ...] holds the vector, or
 * available[i] is 0 when the word is not a whole word of the sentence or lies
 * beyond the model's maximum length. Vectors come from the cache; when some
 * are missing the model is loaded (once, and kept open), the sentence is
 * encoded once, and every new vector is cached. Returns 0 with a message when
 * the model cannot be loaded or run. */
int standin_word_vectors(StandinContext *context,
                         const char *sentence,
                         const char *const *words,
                         size_t word_count,
                         float *vectors,
                         int *available,
                         char *error_text,
                         size_t error_text_size);

#endif
