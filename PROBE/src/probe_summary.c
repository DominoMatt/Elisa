/* The summary maths of a batch run. See probe_summary.h. */

#include "probe_summary.h"

#include <stdlib.h>
#include <string.h>

#define PERCENT 100.0

static const char *const COLUMN_NAMES[PROBE_COLUMN_COUNT] = {"eliza", "minilm", "e5", "distilbert", "cascade"};

const char *probe_column_name(size_t column)
{
    if (column >= PROBE_COLUMN_COUNT) {
        return "?";
    }
    return COLUMN_NAMES[column];
}

int summary_init(ProbeSummary *summary, size_t class_count)
{
    size_t cell_count = (size_t)PROBE_COLUMN_COUNT * class_count * class_count;

    memset(summary, 0, sizeof(*summary));
    summary->class_count = class_count;
    summary->confusion = (size_t *)calloc(cell_count + 1, sizeof(size_t));
    return summary->confusion != NULL;
}

void summary_free(ProbeSummary *summary)
{
    free(summary->confusion);
    summary->confusion = NULL;
}

double summary_percent(size_t correct, size_t turns)
{
    if (turns == 0) {
        return 0.0;
    }
    return PERCENT * (double)correct / (double)turns;
}

/* The counts of a tag, created at its first turn. When SUMMARY_MAX_TAGS tags
 * exist already, further new tags share the last entry. */
static SummaryCounts *counts_for_tag(ProbeSummary *summary, const char *tag)
{
    const char *name = tag[0] == '\0' ? SUMMARY_NO_TAG_NAME : tag;
    size_t tag_index;
    SummaryTagCounts *entry;

    for (tag_index = 0; tag_index < summary->tag_count; tag_index++) {
        if (strcmp(summary->tags[tag_index].name, name) == 0) {
            return &summary->tags[tag_index].counts;
        }
    }
    if (summary->tag_count == SUMMARY_MAX_TAGS) {
        entry = &summary->tags[SUMMARY_MAX_TAGS - 1];
        strcpy(entry->name, SUMMARY_OTHER_TAGS_NAME);
        return &entry->counts;
    }
    entry = &summary->tags[summary->tag_count];
    strcpy(entry->name, name);
    memset(&entry->counts, 0, sizeof(entry->counts));
    summary->tag_count = summary->tag_count + 1;
    return &entry->counts;
}

void summary_add_turn(ProbeSummary *summary,
                      const BatchTurn *turn,
                      const int predicted[PROBE_COLUMN_COUNT],
                      const int top_pick[PROBE_MODEL_COUNT])
{
    SummaryCounts *tag_counts;
    size_t column;
    size_t model;
    size_t first_label;

    if (turn->label_count == 0) {
        return;
    }
    first_label = turn->label_indices[0];
    tag_counts = counts_for_tag(summary, turn->tag);
    summary->labeled_turns = summary->labeled_turns + 1;
    summary->overall.turns = summary->overall.turns + 1;
    tag_counts->turns = tag_counts->turns + 1;
    for (column = 0; column < PROBE_COLUMN_COUNT; column++) {
        int prediction = predicted[column];
        int is_correct = prediction != SUMMARY_NO_PREDICTION && batch_turn_label_matches(turn, (size_t)prediction);

        if (is_correct) {
            summary->overall.correct[column] = summary->overall.correct[column] + 1;
            tag_counts->correct[column] = tag_counts->correct[column] + 1;
        } else if (prediction != SUMMARY_NO_PREDICTION && (size_t)prediction < summary->class_count) {
            size_t cell = (column * summary->class_count + first_label) * summary->class_count + (size_t)prediction;

            summary->confusion[cell] = summary->confusion[cell] + 1;
        }
    }
    for (model = 0; model < PROBE_MODEL_COUNT; model++) {
        if (top_pick[model] != SUMMARY_NO_PREDICTION && batch_turn_label_matches(turn, (size_t)top_pick[model])) {
            summary->top_pick_correct[model] = summary->top_pick_correct[model] + 1;
        }
    }
}

size_t summary_top_confusions(const ProbeSummary *summary,
                              size_t column,
                              SummaryConfusion *pairs,
                              size_t capacity)
{
    size_t written = 0;
    size_t true_index;
    size_t predicted_index;

    if (column >= PROBE_COLUMN_COUNT) {
        return 0;
    }
    /* Walking the cells in index order and inserting after equal counts keeps
     * the tie rule: lower first label, then lower prediction, comes first. */
    for (true_index = 0; true_index < summary->class_count; true_index++) {
        for (predicted_index = 0; predicted_index < summary->class_count; predicted_index++) {
            size_t cell = (column * summary->class_count + true_index) * summary->class_count + predicted_index;
            size_t count = summary->confusion[cell];
            size_t position;

            if (count == 0) {
                continue;
            }
            position = written;
            while (position > 0 && pairs[position - 1].count < count) {
                position--;
            }
            if (position >= capacity) {
                continue;
            }
            if (written < capacity) {
                written++;
            }
            memmove(pairs + position + 1, pairs + position, (written - position - 1) * sizeof(SummaryConfusion));
            pairs[position].true_index = true_index;
            pairs[position].predicted_index = predicted_index;
            pairs[position].count = count;
        }
    }
    return written;
}
