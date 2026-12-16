/* The stand-in calibration: what ROUTER needs to decide that a word in a
 * sentence stands in for a DOCTOR keyword, as a plain-text file, plus the
 * arithmetic to apply it (features and the small learned head).
 *
 * File ("standin_<model>.txt"), plain text, '#' starts a comment:
 *
 *     standin-calibration 1
 *     model distilbert
 *     dimension 768
 *     recommended B              (A global, B per keyword, C learned head)
 *     global_threshold 0.83      (method A; also the fallback for method B)
 *     prior_lines 9
 *     [thresholds]               (method B, one line per keyword:)
 *     KEYWORD <TAB> threshold <TAB> reference-source
 *     [references]               (one line per keyword and tag:)
 *     KEYWORD <TAB> reference-source <TAB> dimension numbers
 *     [head]                     (method C: key and numbers per line)
 *     ...
 *
 * Numbers use %.17g (references %.9g, they are floats), so a write and a
 * read give the same file again. A word stands in when
 *     cosine(word vector, reference of KEYWORD) > threshold of KEYWORD
 * (method A: the global threshold for every keyword). */
#ifndef STANDIN_CALIBRATION_H
#define STANDIN_CALIBRATION_H

#include <stddef.h>

#include "standin_stats.h"

#define CALIBRATION_ERROR_TEXT_SIZE 480
#define CALIBRATION_NAME_SIZE 32
#define CALIBRATION_SOURCE_SIZE 200
#define CALIBRATION_MAX_REFERENCES 64
#define CALIBRATION_FORMAT_NAME "standin-calibration"
#define CALIBRATION_FORMAT_VERSION 1

#define CALIBRATION_SECTION_THRESHOLDS "[thresholds]"
#define CALIBRATION_SECTION_REFERENCES "[references]"
#define CALIBRATION_SECTION_HEAD "[head]"

/* Features of the learned head. The vectors are first scaled to length 1
 * (word w, reference r, centroid c = the unit mean of all reference
 * vectors). The dimension is cut into FEATURE_BLOCK_COUNT equal blocks
 * (block b covers indices b*d/16 up to (b+1)*d/16).
 *   0                 cosine(w, r)
 *   1 .. 16           sum over block b of w[i] * r[i]  (they add up to feature 0)
 *   17 .. 32          mean over block b of |w[i] - r[i]|
 *   33                cosine(w, c)
 *   34                length of the raw word vector
 * With exemplars, three more, from the calibration lines of the same keyword:
 *   35                highest cosine of w to a stand-in line's word vector
 *   36                highest cosine of w to a `not` line's word vector
 *   37                feature 35 minus feature 36
 * (The line being scored is left out when it is itself a calibration line.) */
#define FEATURE_BLOCK_COUNT 16
#define FEATURE_COUNT_PLAIN (1 + 2 * FEATURE_BLOCK_COUNT + 2)
#define FEATURE_COUNT_WITH_EXEMPLARS (FEATURE_COUNT_PLAIN + 3)

typedef struct {
    size_t feature_count;
    size_t hidden_count;            /* 0: logistic regression on the features */
    int use_exemplars;
    double probability_threshold;   /* stand-in when probability > this */
    double *feature_mean;           /* feature_count */
    double *feature_std;
    double *hidden_weights;         /* hidden_count x feature_count */
    double *hidden_biases;          /* hidden_count */
    double *output_weights;         /* hidden_count, or feature_count when there is no hidden layer */
    double output_bias;
    float *centroid;                /* dimension, length 1 */
} StandinHead;

typedef struct {
    char name[CALIBRATION_NAME_SIZE];
    char source[CALIBRATION_SOURCE_SIZE];
    float *vector;                  /* dimension floats */
} CalibrationReference;

typedef struct {
    char model_name[CALIBRATION_NAME_SIZE];
    char recommended[CALIBRATION_NAME_SIZE];
    size_t dimension;
    double global_threshold;
    double prior_lines;
    size_t keyword_count;
    KeywordThreshold keywords[STANDIN_MAX_KEYWORDS];
    size_t reference_count;
    CalibrationReference references[CALIBRATION_MAX_REFERENCES];
    int has_head;
    StandinHead head;
} StandinCalibration;

void calibration_init(StandinCalibration *calibration);
void calibration_free(StandinCalibration *calibration);

/* Allocates the head's arrays for a feature count, hidden count and
 * dimension (centroid). Returns 1, or 0 when out of memory. */
int head_allocate(StandinHead *head, size_t feature_count, size_t hidden_count, size_t dimension);
void head_free(StandinHead *head);

/* The reference of a keyword or tag, or NULL. */
const CalibrationReference *calibration_find_reference(const StandinCalibration *calibration, const char *name);

/* Writes feature_count_for(use_exemplars) numbers to features_out. */
size_t standin_feature_count(int use_exemplars);
void standin_compute_features(const float *word, const float *reference, const float *centroid,
                              size_t dimension, int use_exemplars,
                              double standin_similarity, double not_similarity, double *features_out);

/* Probability that the line is a stand-in. */
double head_probability(const StandinHead *head, const double *features);

/* Returns 1, or 0 with a message. created_text goes into the header comment. */
int calibration_write(const StandinCalibration *calibration, const char *path, const char *created_text,
                      char *error_text, size_t error_text_size);
int calibration_read(const char *path, StandinCalibration *calibration,
                     char *error_text, size_t error_text_size);

#endif
