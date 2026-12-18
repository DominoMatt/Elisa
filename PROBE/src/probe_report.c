/* The text of a batch run. See probe_report.h. */

#include "probe_report.h"

#include <string.h>

#include "probe_backing.h"

#define MS_PER_SECOND 1000.0
#define NOT_AVAILABLE "-"
#define UNDECIDED_MARK "(undecided)"
#define LABEL_JOIN_SIZE 200
#define DETAIL_INDENT "                "
#define PATH_PIECE_SIZE 256
#define PATH_TEXT_SIZE 512
#define UNDECIDED_READINGS_NAMED 2
#define NOT_USED_MARK "(not used by cascade)"
#define NOT_RUN_MARK "(not run)"
#define CRISIS_REPLY_MARK "(crisis) "
#define CRISIS_PREVIEW_MAX_CHARS 40
#define CRISIS_PREVIEW_ELLIPSIS "..."

void report_print_wrapped(FILE *out, const char *prefix, const char *message)
{
    size_t prefix_length = strlen(prefix);
    size_t column = prefix_length;
    size_t position = 0;
    int line_has_word = 0;

    fprintf(out, "%s", prefix);
    while (message[position] != '\0') {
        size_t word_length = 0;
        size_t word_index;

        while (message[position] == ' ' || message[position] == '\n' || message[position] == '\t') {
            position++;
        }
        while (message[position + word_length] != '\0' && message[position + word_length] != ' '
               && message[position + word_length] != '\n' && message[position + word_length] != '\t') {
            word_length++;
        }
        if (word_length == 0) {
            break;
        }
        if (line_has_word && column + 1 + word_length > REPORT_SYSTEM_WIDTH) {
            fprintf(out, "\n%*s", (int)prefix_length, "");
            column = prefix_length;
            line_has_word = 0;
        }
        if (line_has_word) {
            fprintf(out, " ");
            column++;
        }
        for (word_index = 0; word_index < word_length; word_index++) {
            fputc(message[position + word_index], out);
        }
        column = column + word_length;
        line_has_word = 1;
        position = position + word_length;
    }
    fprintf(out, "\n");
}

void report_print_system_message(FILE *out, const char *message)
{
    report_print_wrapped(out, REPORT_SYSTEM_PREFIX, message);
}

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

static void join_labels(const Probe *probe, const BatchTurn *turn, char *out, size_t out_size)
{
    size_t label_index;

    out[0] = '\0';
    for (label_index = 0; label_index < turn->label_count; label_index++) {
        const char *name = probe->table.intents[turn->label_indices[label_index]].name;

        if (strlen(out) + strlen(name) + 2 >= out_size) {
            return;
        }
        if (label_index > 0) {
            strcat(out, "|");
        }
        strcat(out, name);
    }
}

static void append_to(char *out, size_t out_size, const char *text)
{
    size_t used = strlen(out);
    size_t room = out_size - used - 1;
    size_t length = strlen(text);

    if (length > room) {
        length = room;
    }
    memcpy(out + used, text, length);
    out[used + length] = '\0';
}

/* The term net's hit for a column ("" when none): the cascade column reads the
 * cascade's verdict, a model column its own. */
static const char *column_term(const ProbeTurnResult *result, size_t column_index)
{
    size_t model_index;

    if (column_index == PROBE_COLUMN_CASCADE) {
        return result->cascade.verdict.term;
    }
    if (column_index < PROBE_COLUMN_FIRST_MODEL) {
        return "";
    }
    model_index = column_index - PROBE_COLUMN_FIRST_MODEL;
    if (model_index >= PROBE_MODEL_COUNT) {
        return "";
    }
    return result->outputs[model_index].verdict.term;
}

/* "crisis (term net: 'kms')", or "crisis (term net)" when the term is not known. */
static void describe_term_hit(const char *term, char *out, size_t out_size)
{
    out[0] = '\0';
    append_to(out, out_size, "crisis (term net");
    if (term[0] != '\0') {
        append_to(out, out_size, ": '");
        append_to(out, out_size, term);
        append_to(out, out_size, "'");
    }
    append_to(out, out_size, ")");
}

static void print_column_row(FILE *out, const Probe *probe, const BatchTurn *turn, size_t column_index,
                             const ProbeColumn *column, const char *term)
{
    const char *verdict_text = "";
    const char *intent_text = probe_column_intent_name(probe, column);
    char probability_text[16];
    char term_text[PATH_PIECE_SIZE];

    if (!column->has_reading) {
        fprintf(out, "  %-10s no reading\n", probe_column_name(column_index));
        return;
    }
    if (turn->label_count > 0) {
        verdict_text = batch_turn_label_matches(turn, (size_t)column->intent_index) ? "OK" : "miss";
    }
    if (column->has_probability) {
        sprintf(probability_text, "%.1f%%", 100.0 * column->probability);
    } else {
        strcpy(probability_text, NOT_AVAILABLE);
    }
    if (column->is_crisis && term[0] != '\0') {
        /* a term hit has no probability worth showing: the term net decided, not the head */
        describe_term_hit(term, term_text, sizeof(term_text));
        intent_text = term_text;
        strcpy(probability_text, NOT_AVAILABLE);
    }
    fprintf(out, "  %-10s %-16s %7s  %-4s", probe_column_name(column_index), intent_text, probability_text,
            verdict_text);
    if (column->has_reply && column->is_1966_reply) {
        fprintf(out, "  [1966] %s\n", column->reply.detail);
    } else if (column->has_reply) {
        fprintf(out, "  [%s] %s\n", reply_step_name(column->reply.step), column->reply.detail);
    } else {
        fprintf(out, "  no reply\n");
    }
}

/* How the cascade decided about crisis, when a model's flag was involved. */
static void print_cascade_crisis_lines(FILE *out, const Probe *probe, const ProbeTurnResult *result)
{
    const char *model_names[PROBE_MODEL_COUNT];
    char verdict_text[CRISIS_DESCRIPTION_SIZE * 2];
    size_t model_index;

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        model_names[model_index] = probe_model_name(model_index);
    }
    for (model_index = 0; model_index < result->cascade.stages_run; model_index++) {
        char stage_note[CRISIS_DESCRIPTION_SIZE * 2];

        backing_describe_stage_note(&probe->cascade_config, &result->cascade, model_index, model_names, stage_note,
                                    sizeof(stage_note));
        if (stage_note[0] != '\0') {
            fprintf(out, "%s%s\n", DETAIL_INDENT, stage_note);
        }
    }
    backing_describe_verdict(&probe->cascade_config, &result->cascade, model_names, verdict_text, sizeof(verdict_text));
    if (verdict_text[0] != '\0') {
        fprintf(out, "%s%s\n", DETAIL_INDENT, verdict_text);
    }
}

/* "undecided after 3 models; averaged: goodbye 40.0% against greeting 35.0%".
 * The pair is what the answer reads (router_readings, as the cascade column
 * does): the crisis intent is never named unless the verdict is crisis. */
static void describe_undecided(const CascadeResult *cascade, char *out, size_t out_size)
{
    RouterChoice readings[UNDECIDED_READINGS_NAMED];
    size_t reading_count;
    char piece[PATH_PIECE_SIZE];

    sprintf(piece, "undecided after %lu models", (unsigned long)cascade->stages_run);
    out[0] = '\0';
    append_to(out, out_size, piece);
    reading_count = router_readings(cascade->choices, cascade->choice_count, &cascade->verdict, readings,
                                    UNDECIDED_READINGS_NAMED);
    if (reading_count == 0) {
        return;
    }
    sprintf(piece, "; averaged: %s %.1f%%", readings[0].name, 100.0 * readings[0].probability);
    append_to(out, out_size, piece);
    if (reading_count > 1) {
        sprintf(piece, " against %s %.1f%%", readings[1].name, 100.0 * readings[1].probability);
        append_to(out, out_size, piece);
    }
}

void report_describe_cascade_path(const ProbeTurnResult *result, char *out, size_t out_size)
{
    const CascadeResult *cascade = &result->cascade;
    RouterChoice stop_readings[ROUTER_MAX_INTENTS];
    char models_text[64];
    char piece[PATH_PIECE_SIZE];

    probe_cascade_models_text(result, models_text, sizeof(models_text));
    sprintf(piece, "used %s; stopped: ", models_text);
    out[0] = '\0';
    append_to(out, out_size, piece);
    switch (cascade->stop) {
    case CASCADE_STOP_CRISIS:
        if (cascade->verdict.term[0] != '\0') {
            describe_term_hit(cascade->verdict.term, piece, sizeof(piece));
        } else {
            sprintf(piece, "crisis, flagged by %s", probe_model_name(cascade->stop_stage));
        }
        break;
    case CASCADE_STOP_CONFIDENT:
        /* the stage's top reading: a crisis flag that was not counted is not what it was confident about */
        cascade_stage_readings(&cascade->outputs[cascade->stop_stage], stop_readings, ROUTER_MAX_INTENTS);
        sprintf(piece, "%s is confident (%.1f%%)", probe_model_name(cascade->stop_stage),
                100.0 * stop_readings[0].probability);
        break;
    case CASCADE_STOP_AGREE:
        cascade_stage_readings(&cascade->outputs[cascade->stop_stage], stop_readings, ROUTER_MAX_INTENTS);
        sprintf(piece, "%s and %s agree on %s", probe_model_name(cascade->stop_stage),
                probe_model_name(cascade->agree_stage), stop_readings[0].name);
        break;
    case CASCADE_STOP_UNDECIDED:
    default:
        describe_undecided(cascade, piece, sizeof(piece));
        break;
    }
    append_to(out, out_size, piece);
}

/* The crisis reply in a column row: "(crisis) " and its first clause, cut at a comma or full stop. The whole fixed
 * text is printed once, below the block, so three flagging columns do not repeat it. */
static void describe_crisis_reply_preview(const char *text, char *out, size_t out_size)
{
    size_t length = 0;

    while (text[length] != '\0' && text[length] != ',' && text[length] != '.'
           && length < CRISIS_PREVIEW_MAX_CHARS) {
        length++;
    }
    out[0] = '\0';
    append_to(out, out_size, CRISIS_REPLY_MARK);
    if (strlen(out) + length + strlen(CRISIS_PREVIEW_ELLIPSIS) >= out_size) {
        length = 0;
    }
    strncat(out, text, length);
    append_to(out, out_size, CRISIS_PREVIEW_ELLIPSIS);
}

void report_describe_reply_source(const Probe *probe,
                                  const ProbeTurnResult *result,
                                  size_t cycle_position,
                                  size_t cycle_count,
                                  char *out,
                                  size_t out_size)
{
    const CascadeResult *cascade = &result->cascade;
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    char piece[PATH_PIECE_SIZE];
    size_t model_index = 0;
    size_t stage_index;

    out[0] = '\0';
    if (!column->has_reading) {
        return;
    }
    if (cascade->stop == CASCADE_STOP_CRISIS) {
        if (cascade->verdict.term[0] != '\0') {
            describe_term_hit(cascade->verdict.term, piece, sizeof(piece));
            append_to(out, out_size, piece);
            append_to(out, out_size, "; answered with the fixed crisis reply");
            return;
        }
        sprintf(piece, "crisis flagged by %s; answered with the fixed crisis reply", probe_model_name(cascade->stop_stage));
        append_to(out, out_size, piece);
        return;
    }
    if (probe_cascade_reply_model_index(result, &model_index)) {
        const char *model_name = probe_model_name(model_index);
        const ProbeColumn *model_column = &result->columns[PROBE_COLUMN_FIRST_MODEL + model_index];

        if (cascade->stop == CASCADE_STOP_AGREE) {
            sprintf(piece, "reading from %s, agreed with %s (%s %.1f%% averaged)", model_name,
                    probe_model_name(cascade->agree_stage), probe_column_intent_name(probe, column),
                    100.0 * column->probability);
        } else {
            sprintf(piece, "reading from %s (%s %.1f%%)", model_name, probe_column_intent_name(probe, column),
                    100.0 * column->probability);
        }
        append_to(out, out_size, piece);
        if (!column->has_reply) {
            return;
        }
        if (cycle_count > 0 && column->reply.step == REPLY_STEP_INTENT_REPLY) {
            sprintf(piece, "; reply %lu of %lu", (unsigned long)cycle_position, (unsigned long)cycle_count);
        } else {
            sprintf(piece, "; %s step", reply_step_name(column->reply.step));
        }
        append_to(out, out_size, piece);
        if (model_column->is_crisis) {
            append_to(out, out_size, " (its own column flagged a crisis the cascade did not accept)");
        }
        return;
    }
    sprintf(piece, "reading averaged over ");
    append_to(out, out_size, piece);
    for (stage_index = 0; stage_index < cascade->stages_run; stage_index++) {
        if (stage_index > 0) {
            append_to(out, out_size, ", ");
        }
        append_to(out, out_size, probe_model_name(stage_index));
    }
    sprintf(piece, " (%s %.1f%%)", probe_column_intent_name(probe, column), 100.0 * column->probability);
    append_to(out, out_size, piece);
    if (!column->has_reply) {
        return;
    }
    if (cycle_count > 0 && column->reply.step == REPLY_STEP_INTENT_REPLY) {
        sprintf(piece, "; reply %lu of %lu", (unsigned long)cycle_position, (unsigned long)cycle_count);
    } else {
        sprintf(piece, "; %s step", reply_step_name(column->reply.step));
    }
    append_to(out, out_size, piece);
}

static void print_cascade_note(FILE *out, const Probe *probe, const ProbeTurnResult *result)
{
    char path_text[PATH_TEXT_SIZE];

    report_describe_cascade_path(result, path_text, sizeof(path_text));
    fprintf(out, "%s%s\n", DETAIL_INDENT, path_text);
    print_cascade_crisis_lines(out, probe, result);
}

/* Under a model column that shows crisis while the cascade does not: why the
 * cascade did not count the flag. "" when the flag was counted or the model
 * was not part of the cascade. */
static void describe_unaccepted_flag(const ProbeTurnResult *result, size_t model_index, char *out, size_t out_size)
{
    const CascadeResult *cascade = &result->cascade;
    size_t stage_index;
    int has_earlier_name = 0;

    out[0] = '\0';
    if (model_index >= cascade->stages_run || crisis_verdict_is_crisis(&cascade->verdict)) {
        return;
    }
    append_to(out, out_size, "(flag not counted by the cascade: ");
    if (cascade->crisis_basis == CASCADE_CRISIS_DROPPED) {
        append_to(out, out_size, "contradicted by ");
        for (stage_index = cascade->weak_stage + 1; stage_index < cascade->stages_run; stage_index++) {
            if (has_earlier_name) {
                append_to(out, out_size, " and ");
            }
            append_to(out, out_size, probe_model_name(stage_index));
            has_earlier_name = 1;
        }
    } else {
        append_to(out, out_size, "not backed");
    }
    append_to(out, out_size, ")");
}

void report_print_turn_echo(FILE *out,
                            const Probe *probe,
                            const BatchTurn *turn,
                            const ProbeTurnResult *result,
                            size_t turn_number,
                            int echo_text)
{
    size_t column_index;

    fprintf(out, "#%lu", (unsigned long)turn_number);
    if (turn->label_count > 0) {
        char labels[LABEL_JOIN_SIZE];

        join_labels(probe, turn, labels, sizeof(labels));
        fprintf(out, "  labels: %s", labels);
    }
    if (turn->tag[0] != '\0') {
        fprintf(out, "  tag: %s", turn->tag);
    }
    if (echo_text) {
        fprintf(out, "\n> %s\n", turn->text);
    } else {
        fprintf(out, "\n");
    }
    for (column_index = 0; column_index < PROBE_COLUMN_COUNT; column_index++) {
        const ProbeColumn *column = &result->columns[column_index];
        int is_model_column = column_index >= PROBE_COLUMN_FIRST_MODEL && column_index < PROBE_COLUMN_CASCADE;
        size_t model_index = column_index - PROBE_COLUMN_FIRST_MODEL;

        if (is_model_column && result->model_is_skipped[model_index]) {
            fprintf(out, "  %-10s %s\n", probe_column_name(column_index), NOT_RUN_MARK);
            continue;
        }
        print_column_row(out, probe, turn, column_index, column, column_term(result, column_index));
        if (is_model_column && model_index >= result->cascade.stages_run) {
            fprintf(out, "%s%s\n", DETAIL_INDENT, NOT_USED_MARK);
        }
        if (is_model_column && column->is_crisis) {
            char flag_note[PATH_PIECE_SIZE];

            describe_unaccepted_flag(result, model_index, flag_note, sizeof(flag_note));
            if (flag_note[0] != '\0') {
                fprintf(out, "%s%s\n", DETAIL_INDENT, flag_note);
            }
        }
        if (column_index == PROBE_COLUMN_CASCADE) {
            print_cascade_note(out, probe, result);
            if (column->is_undecided) {
                fprintf(out, "%s%s\n", DETAIL_INDENT, UNDECIDED_MARK);
            }
        }
        if (column->has_reply && column->reply.step == REPLY_STEP_CRISIS) {
            char preview[PATH_PIECE_SIZE];

            describe_crisis_reply_preview(column->reply.text, preview, sizeof(preview));
            fprintf(out, "%sreply: %s\n", DETAIL_INDENT, preview);
        } else if (column->has_reply) {
            fprintf(out, "%sreply: %s\n", DETAIL_INDENT, column->reply.text);
        } else if (column->has_reading) {
            fprintf(out, "%sreply: (none: %s)\n", DETAIL_INDENT, column->reply.text);
        }
    }
    fprintf(out, "\n");
}

void report_print_turn(FILE *out,
                       const Probe *probe,
                       const BatchTurn *turn,
                       const ProbeTurnResult *result,
                       size_t turn_number)
{
    report_print_turn_echo(out, probe, turn, result, turn_number, 1);
}

void report_print_turn_timing(FILE *out, const ProbeStats *stats, int use_standin)
{
    size_t model_index;

    fprintf(out, "  time: eliza %.2f s", stats->eliza_milliseconds / MS_PER_SECOND);
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        const ProbeModelStats *model_stats = &stats->models[model_index];

        if (model_stats->turn_count == 0) {
            fprintf(out, " | %s not run", probe_model_name(model_index));
            continue;
        }
        fprintf(out, " | %s %.2f s %s", probe_model_name(model_index), model_stats->total_milliseconds / MS_PER_SECOND,
                model_stats->was_loaded ? "loaded" : "cached");
    }
    fprintf(out, " | replies %.2f s", stats->replies.total_milliseconds / MS_PER_SECOND);
    if (!use_standin) {
        fprintf(out, " (step 3 off)");
    } else if (stats->replies.model_was_loaded) {
        fprintf(out, " (distilbert loaded for word vectors)");
    } else {
        fprintf(out, " (no model)");
    }
    fprintf(out, "\n\n");
}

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
