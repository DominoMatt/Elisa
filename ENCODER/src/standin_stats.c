/* Counting and threshold choosing for the stand-in calibration. See standin_stats.h. */

#include "standin_stats.h"

#include <stdlib.h>
#include <string.h>

/* A threshold this far below the lowest score accepts every line; this far
 * above the highest, none. */
#define THRESHOLD_MARGIN 1e-6
/* Two F-beta values closer than this count as equal. */
#define FBETA_TIE_TOLERANCE 1e-12

void confusion_reset(Confusion *confusion)
{
    memset(confusion, 0, sizeof(*confusion));
}

void confusion_add(Confusion *confusion, int predicted_positive, int actual_positive)
{
    if (predicted_positive && actual_positive) {
        confusion->true_positive = confusion->true_positive + 1;
    } else if (predicted_positive && !actual_positive) {
        confusion->false_positive = confusion->false_positive + 1;
    } else if (!predicted_positive && actual_positive) {
        confusion->false_negative = confusion->false_negative + 1;
    } else {
        confusion->true_negative = confusion->true_negative + 1;
    }
}

size_t confusion_total(const Confusion *confusion)
{
    return confusion->true_positive + confusion->false_positive
           + confusion->false_negative + confusion->true_negative;
}

static double ratio_or_zero(double numerator, double denominator)
{
    if (denominator <= 0.0) {
        return 0.0;
    }
    return numerator / denominator;
}

double confusion_precision(const Confusion *confusion)
{
    double predicted_positive = (double)(confusion->true_positive + confusion->false_positive);

    return ratio_or_zero((double)confusion->true_positive, predicted_positive);
}

double confusion_recall(const Confusion *confusion)
{
    double actual_positive = (double)(confusion->true_positive + confusion->false_negative);

    return ratio_or_zero((double)confusion->true_positive, actual_positive);
}

double confusion_accuracy(const Confusion *confusion)
{
    double correct = (double)(confusion->true_positive + confusion->true_negative);

    return ratio_or_zero(correct, (double)confusion_total(confusion));
}

double confusion_fbeta(const Confusion *confusion, double beta)
{
    double beta_squared = beta * beta;
    double true_positive = (double)confusion->true_positive;
    double numerator = (1.0 + beta_squared) * true_positive;
    double denominator = numerator + beta_squared * (double)confusion->false_negative
                         + (double)confusion->false_positive;

    return ratio_or_zero(numerator, denominator);
}

static void copy_text(char *destination, size_t destination_size, const char *source)
{
    size_t length = strlen(source);

    if (length >= destination_size) {
        length = destination_size - 1;
    }
    memcpy(destination, source, length);
    destination[length] = '\0';
}

static int compare_doubles(const void *first, const void *second)
{
    double first_value = *(const double *)first;
    double second_value = *(const double *)second;

    if (first_value < second_value) {
        return -1;
    }
    if (first_value > second_value) {
        return 1;
    }
    return 0;
}

static double fbeta_at_threshold(const double *scores, const int *labels, size_t count,
                                 double threshold, double beta)
{
    Confusion confusion;
    size_t index;

    confusion_reset(&confusion);
    for (index = 0; index < count; index++) {
        int predicted_positive = scores[index] > threshold;

        confusion_add(&confusion, predicted_positive, labels[index]);
    }
    return confusion_fbeta(&confusion, beta);
}

double standin_choose_threshold(const double *scores, const int *labels, size_t count,
                                double beta, double *best_fbeta)
{
    double *sorted;
    double best_threshold;
    double best_value = -1.0;
    size_t candidate_index;

    if (best_fbeta != NULL) {
        *best_fbeta = 0.0;
    }
    if (count == 0) {
        return 0.0;
    }
    sorted = (double *)malloc(count * sizeof(double));
    if (sorted == NULL) {
        return 0.0;
    }
    memcpy(sorted, scores, count * sizeof(double));
    qsort(sorted, count, sizeof(double), compare_doubles);
    best_threshold = sorted[0] - THRESHOLD_MARGIN;

    /* Candidate k = 0: below everything. Candidate k = count: above everything.
     * Candidate 0 < k < count: between sorted[k-1] and sorted[k] (skipped when equal). */
    for (candidate_index = 0; candidate_index <= count; candidate_index++) {
        double threshold;
        double value;

        if (candidate_index == 0) {
            threshold = sorted[0] - THRESHOLD_MARGIN;
        } else if (candidate_index == count) {
            threshold = sorted[count - 1] + THRESHOLD_MARGIN;
        } else if (sorted[candidate_index] == sorted[candidate_index - 1]) {
            continue;
        } else {
            threshold = 0.5 * (sorted[candidate_index] + sorted[candidate_index - 1]);
        }
        value = fbeta_at_threshold(scores, labels, count, threshold, beta);
        if (value >= best_value - FBETA_TIE_TOLERANCE) {
            best_value = value;
            best_threshold = threshold;
        }
    }
    free(sorted);
    if (best_fbeta != NULL) {
        *best_fbeta = best_value;
    }
    return best_threshold;
}

double standin_shrink_threshold(double own_threshold, size_t line_count,
                                double global_threshold, double prior_lines)
{
    double own_weight = (double)line_count;
    double total_weight = own_weight + prior_lines;

    if (total_weight <= 0.0) {
        return global_threshold;
    }
    return (own_weight * own_threshold + prior_lines * global_threshold) / total_weight;
}

size_t standin_build_keyword_thresholds(const char *const *keywords, const double *scores,
                                        const int *labels, size_t count, double global_threshold,
                                        double prior_lines, double beta,
                                        KeywordThreshold *entries, size_t max_entries)
{
    size_t entry_count = 0;
    size_t line_index;
    double *keyword_scores;
    int *keyword_labels;

    keyword_scores = (double *)malloc((count > 0 ? count : 1) * sizeof(double));
    keyword_labels = (int *)malloc((count > 0 ? count : 1) * sizeof(int));
    if (keyword_scores == NULL || keyword_labels == NULL) {
        free(keyword_scores);
        free(keyword_labels);
        return 0;
    }
    for (line_index = 0; line_index < count; line_index++) {
        const char *keyword = keywords[line_index];
        size_t entry_index;
        size_t keyword_line_count = 0;
        size_t other_index;
        double own_threshold;
        int already_done = 0;

        for (entry_index = 0; entry_index < entry_count; entry_index++) {
            if (strcmp(entries[entry_index].keyword, keyword) == 0) {
                already_done = 1;
                break;
            }
        }
        if (already_done || entry_count >= max_entries) {
            continue;
        }
        for (other_index = 0; other_index < count; other_index++) {
            if (strcmp(keywords[other_index], keyword) != 0) {
                continue;
            }
            keyword_scores[keyword_line_count] = scores[other_index];
            keyword_labels[keyword_line_count] = labels[other_index];
            keyword_line_count = keyword_line_count + 1;
        }
        own_threshold = standin_choose_threshold(keyword_scores, keyword_labels, keyword_line_count,
                                                 beta, NULL);
        copy_text(entries[entry_count].keyword, STANDIN_KEYWORD_SIZE, keyword);
        entries[entry_count].line_count = keyword_line_count;
        entries[entry_count].threshold = standin_shrink_threshold(own_threshold, keyword_line_count,
                                                                  global_threshold, prior_lines);
        entry_count = entry_count + 1;
    }
    free(keyword_scores);
    free(keyword_labels);
    return entry_count;
}

double standin_threshold_for(const KeywordThreshold *entries, size_t entry_count,
                             const char *keyword, double global_threshold)
{
    size_t entry_index;

    for (entry_index = 0; entry_index < entry_count; entry_index++) {
        if (strcmp(entries[entry_index].keyword, keyword) == 0) {
            return entries[entry_index].threshold;
        }
    }
    return global_threshold;
}
