/* The text of a batch run. See probe_report.h. */

#include "probe_report.h"
#include "turn_display.h"

#include <string.h>

#define MS_PER_SECOND 1000.0
#define NOT_AVAILABLE "-"

/* ------------------------------------------------------------------ */
/* The summary's counting                                               */
/* ------------------------------------------------------------------ */

void report_build_summary(const Probe *probe,
                          const BatchTurnSet *turns,
                          const ProbeTurnResult *results,
                          ProbeSummary *summary)
{
    size_t turn_index;

    (void)probe;
    for (turn_index = 0; turn_index < turns->count; turn_index++) {
        int predicted[PROBE_COLUMN_COUNT];
        int top_pick[PROBE_MODEL_COUNT];
        size_t column_index;
        size_t model_index;

        for (column_index = 0; column_index < PROBE_COLUMN_COUNT; column_index++) {
            const ProbeColumn *column = &results[turn_index].columns[column_index];

            predicted[column_index] = column->has_reading ? column->intent_index : SUMMARY_NO_PREDICTION;
        }
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            top_pick[model_index] = results[turn_index].top_pick_index[model_index];
        }
        summary_add_turn(summary, &turns->items[turn_index], predicted, top_pick);
    }
}

/* ------------------------------------------------------------------ */
/* One turn                                                             */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* The summary                                                          */
/* ------------------------------------------------------------------ */

static void print_model_stats(FILE *out, size_t model_index, const ProbeModelStats *stats)
{
    char peak_text[24];

    if (stats->turn_count == 0) {
        fprintf(out, "  %-10s not run (the cascade never asked it)\n", probe_model_name(model_index));
        return;
    }
    if (stats->was_loaded) {
        if (stats->peak_mb > 0) {
            sprintf(peak_text, "%lu MB", stats->peak_mb);
        } else {
            strcpy(peak_text, NOT_AVAILABLE);
        }
        fprintf(out, "  %-10s loaded     %6.2f s (load %.2f s, encode %.2f s for %lu of %lu turns)   peak RAM %s%s\n",
                probe_model_name(model_index), stats->total_milliseconds / MS_PER_SECOND,
                stats->load_milliseconds / MS_PER_SECOND, stats->encode_milliseconds / MS_PER_SECOND,
                (unsigned long)stats->embedded_count, (unsigned long)stats->turn_count, peak_text,
                stats->peak_was_reset ? "" : " (may include earlier phases)");
    } else {
        fprintf(out, "  %-10s not loaded %6.2f s (all %lu vectors were in the store)   peak RAM %s\n",
                probe_model_name(model_index), stats->total_milliseconds / MS_PER_SECOND,
                (unsigned long)stats->turn_count, NOT_AVAILABLE);
    }
}

static void print_counts_row(FILE *out, const char *label, const SummaryCounts *counts)
{
    size_t column;

    fprintf(out, "  %-14s %5lu", label, (unsigned long)counts->turns);
    for (column = 0; column < PROBE_COLUMN_COUNT; column++) {
        fprintf(out, "  %6.1f%%", summary_percent(counts->correct[column], counts->turns));
    }
    fprintf(out, "\n");
}

static void print_confusions(FILE *out, const Probe *probe, const ProbeSummary *summary)
{
    size_t column;

    fprintf(out, "\nmost frequent wrong answers (first label -> answered, count):\n");
    for (column = 0; column < PROBE_COLUMN_COUNT; column++) {
        SummaryConfusion pairs[REPORT_CONFUSIONS_SHOWN];
        size_t pair_count = summary_top_confusions(summary, column, pairs, REPORT_CONFUSIONS_SHOWN);
        size_t pair_index;

        fprintf(out, "  %s:", probe_column_name(column));
        if (pair_count == 0) {
            fprintf(out, " none\n");
            continue;
        }
        for (pair_index = 0; pair_index < pair_count; pair_index++) {
            fprintf(out, "%s %s -> %s %lu", pair_index == 0 ? "" : ";",
                    probe->table.intents[pairs[pair_index].true_index].name,
                    probe->table.intents[pairs[pair_index].predicted_index].name,
                    (unsigned long)pairs[pair_index].count);
        }
        fprintf(out, "\n");
    }
}

void report_print_summary(FILE *out,
                          const Probe *probe,
                          const BatchTurnSet *turns,
                          const ProbeStats *stats,
                          const ProbeSummary *summary,
                          int use_standin)
{
    size_t model_index;
    size_t column;
    size_t tag_index;

    fprintf(out, "==== summary ====\n");
    fprintf(out, "turns: %lu, labeled: %lu\n", (unsigned long)turns->count,
            (unsigned long)summary->labeled_turns);
    fprintf(out, "\ntime (the process's clock, one thread) and peak RAM per model:\n");
    fprintf(out, "  %-10s %-10s %.2f s\n", "eliza", "no model", stats->eliza_milliseconds / MS_PER_SECOND);
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        print_model_stats(out, model_index, &stats->models[model_index]);
    }
    fprintf(out, "  %-10s step 3 %s", "replies", use_standin ? "on" : "off");
    if (use_standin) {
        fprintf(out, ", DistilBERT %s", stats->replies.model_was_loaded
                                            ? "loaded for word vectors"
                                            : "not loaded (word vectors were cached)");
    }
    fprintf(out, "  %.2f s   peak RAM %lu MB%s\n", stats->replies.total_milliseconds / MS_PER_SECOND,
            stats->replies.peak_mb, stats->replies.peak_was_reset ? "" : " (may include earlier phases)");
    if (summary->labeled_turns == 0) {
        fprintf(out, "\nno turn has a label, so there is no accuracy to report\n");
        return;
    }
    fprintf(out, "\naccuracy (any label counts; a column that flags a crisis answers crisis):\n");
    fprintf(out, "  %-14s %5s", "", "turns");
    for (column = 0; column < PROBE_COLUMN_COUNT; column++) {
        fprintf(out, "  %7s", probe_column_name(column));
    }
    fprintf(out, "\n");
    print_counts_row(out, "overall", &summary->overall);
    for (tag_index = 0; tag_index < summary->tag_count; tag_index++) {
        print_counts_row(out, summary->tags[tag_index].name, &summary->tags[tag_index].counts);
    }
    fprintf(out, "\ntop pick only, no crisis rules (what probe eval prints):");
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        fprintf(out, "  %s %.1f%%", probe_model_name(model_index),
                summary_percent(summary->top_pick_correct[model_index], summary->labeled_turns));
    }
    fprintf(out, "\n");
    print_confusions(out, probe, summary);
}

/* ------------------------------------------------------------------ */
/* The whole report                                                     */
/* ------------------------------------------------------------------ */

void report_print_batch(FILE *out,
                        const Probe *probe,
                        const char *batch_file_name,
                        const BatchTurnSet *turns,
                        const ProbeTurnResult *results,
                        const ProbeStats *stats,
                        const ProbeSummary *summary,
                        int use_standin)
{
    size_t turn_index;

    if (probe->notice[0] != '\0') {
        report_print_system_message(out, probe->notice);
        fprintf(out, "\n");
    }
    fprintf(out, "probe batch %s: %lu turns, %lu labeled, script %s, step 3 %s\n\n", batch_file_name,
            (unsigned long)turns->count, (unsigned long)summary->labeled_turns, probe->config.script_name,
            use_standin ? "on" : "off");
    for (turn_index = 0; turn_index < turns->count; turn_index++) {
        report_print_turn(out, probe, &turns->items[turn_index], &results[turn_index], turn_index + 1);
    }
    report_print_summary(out, probe, turns, stats, summary, use_standin);
}

/* ------------------------------------------------------------------ */
/* The flow block                                                       */
/* ------------------------------------------------------------------ */

#define NO_KEYWORD_DETAIL_PREFIX "no keyword"

static int reply_is_generic(const ProbeColumn *column)
{
    size_t prefix_length = strlen(NO_KEYWORD_DETAIL_PREFIX);

    if (!column->has_reply || column->is_crisis || column->reply.step != REPLY_STEP_ELIZA) {
        return 0;
    }
    return strncmp(column->reply.detail, NO_KEYWORD_DETAIL_PREFIX, prefix_length) == 0;
}

static int reply_was_spoken_earlier(const ProbeTurnResult *results, size_t conversation_start, size_t turn_index)
{
    const char *reply_text = results[turn_index].columns[PROBE_COLUMN_CASCADE].reply.text;
    size_t earlier_index;

    for (earlier_index = conversation_start; earlier_index < turn_index; earlier_index++) {
        const ProbeColumn *earlier = &results[earlier_index].columns[PROBE_COLUMN_CASCADE];

        if (earlier->has_reply && !earlier->is_crisis && strcmp(earlier->reply.text, reply_text) == 0) {
            return 1;
        }
    }
    return 0;
}

void report_build_flow(const Probe *probe,
                       const BatchTurnSet *turns,
                       const ProbeTurnResult *results,
                       const int *conversation_starts,
                       int by_tag,
                       const ProbeFlowCounts *rules,
                       ProbeFlowReport *flow)
{
    size_t conversation_start = 0;
    size_t turn_index;

    memset(flow, 0, sizeof(*flow));
    flow->turns = turns->count;
    flow->by_tag = by_tag;
    flow->rules = *rules;
    for (turn_index = 0; turn_index < turns->count; turn_index++) {
        const ProbeColumn *column = &results[turn_index].columns[PROBE_COLUMN_CASCADE];
        int turn_starts_conversation = turn_index == 0 || conversation_starts[turn_index];
        int turn_is_last_of_conversation = turn_index + 1 == turns->count || conversation_starts[turn_index + 1];

        if (turn_starts_conversation) {
            conversation_start = turn_index;
            flow->conversations++;
        }
        if (column->has_reply && !column->is_crisis && reply_was_spoken_earlier(results, conversation_start, turn_index)) {
            flow->repeated_replies++;
        }
        if (column->has_reading && !column->is_crisis && !turn_is_last_of_conversation
            && probe_column_intent_name(probe, column) != NULL
            && strcmp(probe_column_intent_name(probe, column), "goodbye") == 0) {
            const BatchTurn *turn = &turns->items[turn_index];

            flow->mid_goodbyes++;
            if (turn->label_count > 0 && !batch_turn_label_matches(turn, (size_t)column->intent_index)) {
                flow->mid_goodbyes_against_label++;
            }
        }
        if (reply_is_generic(column)) {
            flow->generic_replies++;
        }
    }
}

void report_print_flow(FILE *out, const ProbeFlowReport *flow)
{
    fprintf(out, "\nflow (the spoken cascade replies; %s):\n",
            flow->by_tag ? "one conversation per tag run, --conversations" : "the whole file is one conversation");
    fprintf(out, "  turns %lu, conversations %lu\n", (unsigned long)flow->turns, (unsigned long)flow->conversations);
    fprintf(out, "  repeated replies (same text twice in a conversation, crisis excluded): %lu\n",
            (unsigned long)flow->repeated_replies);
    fprintf(out, "  goodbyes not on the last turn of their conversation: %lu (%lu against the label)\n",
            (unsigned long)flow->mid_goodbyes, (unsigned long)flow->mid_goodbyes_against_label);
    fprintf(out, "  generic replies (ELIZA's NONE rules or memory, no keyword): %lu\n",
            (unsigned long)flow->generic_replies);
    fprintf(out, "  rules fired: repeat avoided %lu, repeat kept %lu, welcome back %lu, second hello %lu\n",
            (unsigned long)flow->rules.repeat_avoided,
            (unsigned long)flow->rules.repeat_kept, (unsigned long)flow->rules.welcome_back,
            (unsigned long)flow->rules.second_hello);
}
