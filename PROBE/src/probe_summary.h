/* The summary maths of a batch run: no model, no files, only counting.
 *
 * A probe has five columns: ELIZA 1966 (the baseline), the three models
 * (MiniLM, e5, DistilBERT) and the cascade. For every LABELED turn the
 * caller gives the intent each column answered; a prediction is correct when
 * it is any label of the turn. The summary keeps
 *
 *   - the accuracy of each column overall and per tag;
 *   - the "top pick only" accuracy of each model, without the crisis rules
 *     (the number `probe eval` prints);
 *   - a confusion count per column: (first label, wrong prediction) pairs,
 *     and the most frequent ones on request.
 *
 * A turn with no label is not counted at all. */
#ifndef PROBE_SUMMARY_H
#define PROBE_SUMMARY_H

#include <stddef.h>

#include "probe_batch.h"
#include "router_data.h"

#define PROBE_COLUMN_COUNT 5
#define PROBE_MODEL_COUNT 3
#define PROBE_COLUMN_ELIZA 0
#define PROBE_COLUMN_FIRST_MODEL 1
#define PROBE_COLUMN_CASCADE 4
#define SUMMARY_MAX_TAGS 16
#define SUMMARY_NO_PREDICTION (-1)
#define SUMMARY_NO_TAG_NAME "(no tag)"
#define SUMMARY_OTHER_TAGS_NAME "(other tags)"

/* "eliza", "minilm", "e5", "distilbert" or "cascade". */
const char *probe_column_name(size_t column);

typedef struct {
    size_t turns;
    size_t correct[PROBE_COLUMN_COUNT];
} SummaryCounts;

typedef struct {
    char name[BATCH_TAG_SIZE + 16];
    SummaryCounts counts;
} SummaryTagCounts;

typedef struct {
    size_t class_count;
    size_t labeled_turns;
    SummaryCounts overall;
    size_t top_pick_correct[PROBE_MODEL_COUNT];
    SummaryTagCounts tags[SUMMARY_MAX_TAGS];
    size_t tag_count;
    size_t *confusion;   /* PROBE_COLUMN_COUNT x class_count x class_count: [column][first label][predicted] */
} ProbeSummary;

typedef struct {
    size_t true_index;        /* the turn's first label */
    size_t predicted_index;
    size_t count;
} SummaryConfusion;

/* Returns 0 when memory runs out. Free with summary_free. */
int summary_init(ProbeSummary *summary, size_t class_count);

void summary_free(ProbeSummary *summary);

/* Adds one turn. predicted[column] is an intent index or
 * SUMMARY_NO_PREDICTION; top_pick[model] is the model's top intent without
 * the crisis rules. A turn without a label is ignored. */
void summary_add_turn(ProbeSummary *summary,
                      const BatchTurn *turn,
                      const int predicted[PROBE_COLUMN_COUNT],
                      const int top_pick[PROBE_MODEL_COUNT]);

/* 100 * correct / turns, or 0 when there are no turns. */
double summary_percent(size_t correct, size_t turns);

/* The most frequent wrong pairs of a column, most frequent first (ties:
 * lower first label, then lower prediction). Returns how many were written,
 * at most capacity. */
size_t summary_top_confusions(const ProbeSummary *summary,
                              size_t column,
                              SummaryConfusion *pairs,
                              size_t capacity);

#endif
