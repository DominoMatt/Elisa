/* Counting and threshold choosing for the stand-in calibration.
 *
 * A "stand-in" line is positive when the word plays the keyword's role. A
 * line is predicted positive when its score is above the threshold. All
 * functions here are plain arithmetic on arrays, so they are unit tested
 * without any model. See README.md, "Stand-in calibration". */
#ifndef STANDIN_STATS_H
#define STANDIN_STATS_H

#include <stddef.h>

#define STANDIN_KEYWORD_SIZE 32
#define STANDIN_MAX_KEYWORDS 64

/* F-beta with beta 0.5 weights precision twice as much as recall: a wrong
 * tag gives a wrong reply, a missed one only gives the ordinary reply. */
#define STANDIN_F_BETA 0.5

typedef struct {
    size_t true_positive;
    size_t false_positive;
    size_t false_negative;
    size_t true_negative;
} Confusion;

void confusion_reset(Confusion *confusion);
void confusion_add(Confusion *confusion, int predicted_positive, int actual_positive);
size_t confusion_total(const Confusion *confusion);

/* 0 when the denominator is 0. */
double confusion_precision(const Confusion *confusion);
double confusion_recall(const Confusion *confusion);
double confusion_accuracy(const Confusion *confusion);
double confusion_fbeta(const Confusion *confusion, double beta);

/* The threshold t, "score > t" meaning positive, with the best F-beta on
 * the given lines. Candidates are one value below every score, the midpoint
 * between each pair of neighbouring distinct scores, and one value above
 * every score (accept nothing). Of equally good candidates the highest is
 * taken (the most careful one). *best_fbeta receives the F-beta reached
 * (may be NULL). Returns 0 for count 0. */
double standin_choose_threshold(const double *scores, const int *labels, size_t count,
                                double beta, double *best_fbeta);

/* Pulls a keyword's own threshold toward the global one when the keyword
 * has few lines:  (n * own + prior * global) / (n + prior)  with n the
 * keyword's line count. prior_lines 0 keeps the own threshold; a keyword
 * with n = 0 gets the global threshold. */
double standin_shrink_threshold(double own_threshold, size_t line_count,
                                double global_threshold, double prior_lines);

typedef struct {
    char keyword[STANDIN_KEYWORD_SIZE];
    double threshold;          /* after shrinking */
    size_t line_count;         /* lines the keyword had */
} KeywordThreshold;

/* One entry per distinct keyword in keywords[0..count-1] (in order of first
 * appearance): its own F-beta threshold on its own lines, shrunk toward
 * global_threshold. Returns the entry count (at most max_entries). */
size_t standin_build_keyword_thresholds(const char *const *keywords, const double *scores,
                                        const int *labels, size_t count, double global_threshold,
                                        double prior_lines, double beta,
                                        KeywordThreshold *entries, size_t max_entries);

/* The keyword's threshold, or global_threshold when it has no entry. */
double standin_threshold_for(const KeywordThreshold *entries, size_t entry_count,
                             const char *keyword, double global_threshold);

#endif
