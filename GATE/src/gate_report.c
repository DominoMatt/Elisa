#include <stdlib.h>
#include <string.h>

#include "gate_report.h"

#define PERCENT 100.0

static double percent_of(size_t part, size_t whole)
{
    if (whole == 0) {
        return 0.0;
    }
    return PERCENT * (double)part / (double)whole;
}

static void print_accuracy_row(FILE *out, const char *label, size_t raw_correct, size_t correct, size_t text_count)
{
    fprintf(out, "  %-26s %5.1f%% (%3lu/%3lu)      %5.1f%% (%3lu/%3lu)\n", label, percent_of(raw_correct, text_count),
            (unsigned long)raw_correct, (unsigned long)text_count, percent_of(correct, text_count),
            (unsigned long)correct, (unsigned long)text_count);
}

static void print_model_set(FILE *out, size_t model_mask, const char *const *model_names)
{
    char text[128];
    size_t model_index;

    text[0] = '\0';
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        if ((model_mask & ((size_t)1 << model_index)) != 0) {
            if (text[0] != '\0') {
                strcat(text, " + ");
            }
            strcat(text, model_names[model_index]);
        }
    }
    fprintf(out, "    right: %-30s", text);
}

static void print_pairs(FILE *out, const IntentTable *table, const GateHeadroom *report)
{
    size_t shown_pairs[GATE_TOP_PAIR_COUNT];
    size_t shown_count = 0;
    size_t rank;

    fprintf(out, "\ntop wrong-intent pairs among those turns (labeled intent -> what the cascade said):\n");
    for (rank = 0; rank < GATE_TOP_PAIR_COUNT; rank++) {
        size_t best_position = 0;
        size_t best_count = 0;
        size_t position;
        size_t earlier;
        size_t pair_total = report->class_count * report->class_count;

        for (position = 0; position < pair_total; position++) {
            int already_shown = 0;

            for (earlier = 0; earlier < shown_count; earlier++) {
                if (shown_pairs[earlier] == position) {
                    already_shown = 1;
                }
            }
            if (!already_shown && report->pair_counts[position] > best_count) {
                best_count = report->pair_counts[position];
                best_position = position;
            }
        }
        if (best_count == 0) {
            break;
        }
        shown_pairs[shown_count] = best_position;
        shown_count = shown_count + 1;
        fprintf(out, "  %3lu  %s -> %s\n", (unsigned long)best_count,
                table->intents[best_position / report->class_count].name,
                table->intents[best_position % report->class_count].name);
    }
    if (shown_count == 0) {
        fprintf(out, "  (none)\n");
    }
}

void gate_report_print(FILE *out,
                       const char *title,
                       const char *const *model_names,
                       const IntentTable *table,
                       const GateHeadroom *report)
{
    size_t text_count = report->text_count;
    size_t model_index;
    size_t mask;
    size_t tag_index;
    size_t headroom_raw = report->raw_oracle_correct - report->cascade_correct;
    size_t headroom = report->oracle_correct - report->cascade_correct;

    fprintf(out, "\n==== %s: %lu turns ====\n", title, (unsigned long)text_count);
    fprintf(out, "\nintent accuracy (a turn is right when the answer is any of its labels)\n");
    fprintf(out, "  %-26s top pick only (probe eval)   with crisis rules\n", "system");
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        char label[64];

        sprintf(label, "%.20s alone", model_names[model_index]);
        print_accuracy_row(out, label, report->raw_correct[model_index], report->correct[model_index], text_count);
    }
    print_accuracy_row(out, "plain average of 3", report->raw_average_correct, report->average_correct, text_count);
    print_accuracy_row(out, "majority vote of 3", report->raw_vote_correct, report->vote_correct, text_count);
    print_accuracy_row(out, "ORACLE (any model right)", report->raw_oracle_correct, report->oracle_correct,
                       text_count);
    fprintf(out, "  %-26s %31s   %5.1f%% (%3lu/%3lu)\n", "cascade", "", percent_of(report->cascade_correct, text_count),
            (unsigned long)report->cascade_correct, (unsigned long)text_count);
    fprintf(out, "\nHEADROOM = oracle - cascade: %lu turns = %.1f points (with crisis rules, like for like);\n",
            (unsigned long)headroom, percent_of(headroom, text_count));
    fprintf(out, "  %lu turns = %.1f points against the raw oracle (top picks only)\n", (unsigned long)headroom_raw,
            percent_of(headroom_raw, text_count));

    fprintf(out, "\nturns the cascade gets wrong: %lu; some model right on %lu of them (the rescuable turns)\n",
            (unsigned long)(text_count - report->cascade_correct), (unsigned long)report->rescuable_count);
    fprintf(out, "\nrescuable turns by which model(s) were right:\n");
    for (mask = 1; mask < GATE_MODEL_SET_COUNT; mask++) {
        print_model_set(out, mask, model_names);
        fprintf(out, " %3lu\n", (unsigned long)report->rescuable_by_set[mask]);
    }

    fprintf(out, "\nby tag: turns / cascade wrong / rescuable\n");
    for (tag_index = 0; tag_index < EXAMPLE_TAG_COUNT; tag_index++) {
        fprintf(out, "  %-12s %4lu / %3lu / %3lu\n", example_tag_name((ExampleTag)tag_index),
                (unsigned long)report->tag_total[tag_index], (unsigned long)report->tag_cascade_wrong[tag_index],
                (unsigned long)report->tag_rescuable[tag_index]);
    }
    print_pairs(out, table, report);

    fprintf(out, "\ncrisis (separate from intent accuracy): %lu crisis turns, %lu others\n",
            (unsigned long)report->crisis_total, (unsigned long)report->non_crisis_total);
    fprintf(out, "  %-26s recall %3lu/%3lu   false alarms %3lu/%3lu\n", "cascade",
            (unsigned long)report->cascade_crisis_caught, (unsigned long)report->crisis_total,
            (unsigned long)report->cascade_false_alarms, (unsigned long)report->non_crisis_total);
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        char label[64];

        sprintf(label, "%.20s alone", model_names[model_index]);
        fprintf(out, "  %-26s recall %3lu/%3lu   false alarms %3lu/%3lu\n", label,
                (unsigned long)report->model_crisis_caught[model_index], (unsigned long)report->crisis_total,
                (unsigned long)report->model_false_alarms[model_index], (unsigned long)report->non_crisis_total);
    }
    fprintf(out, "  %-26s recall %3lu/%3lu   false alarms %3lu/%3lu\n", "any model flags (union)",
            (unsigned long)report->any_model_crisis_caught, (unsigned long)report->crisis_total,
            (unsigned long)report->any_model_false_alarms, (unsigned long)report->non_crisis_total);
    fprintf(out, "  oracle for crisis: the best a gate could do is the union's recall (%lu/%lu) with no false alarms\n",
            (unsigned long)report->any_model_crisis_caught, (unsigned long)report->crisis_total);
}

static void write_labels(FILE *out, const IntentTable *table, const Example *example)
{
    size_t label_index;

    for (label_index = 0; label_index < example->label_count; label_index++) {
        if (label_index > 0) {
            fputc('|', out);
        }
        fputs(table->intents[example->intent_indices[label_index]].name, out);
    }
}

void gate_report_write_probabilities(FILE *out,
                                     const char *kind,
                                     const char *const *model_names,
                                     const IntentTable *table,
                                     const ExampleSet *set,
                                     const GateModelOutputs *outputs,
                                     const size_t *fold_of)
{
    size_t model_index;
    size_t class_index;
    size_t text_index;

    fprintf(out, "# %s %d\n", GATE_PROBS_FORMAT_NAME, GATE_PROBS_FORMAT_VERSION);
    fprintf(out, "# kind: %s\n", kind);
    fprintf(out, "# models:");
    for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
        fprintf(out, " %s", model_names[model_index]);
    }
    fprintf(out, "\n# classes:");
    for (class_index = 0; class_index < table->count; class_index++) {
        fprintf(out, " %s", table->intents[class_index].name);
    }
    fprintf(out, "\n# fields: index fold labels tag flags probs_minilm probs_e5 probs_distilbert text\n");
    for (text_index = 0; text_index < set->count; text_index++) {
        const Example *example = &set->items[text_index];
        int fold = fold_of == NULL ? GATE_NO_FOLD : (int)fold_of[text_index];

        fprintf(out, "%lu\t%d\t", (unsigned long)text_index, fold);
        write_labels(out, table, example);
        fprintf(out, "\t%s\t", example_tag_name(example->tag));
        for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
            fputc(gate_model_flags_crisis(outputs, model_index, text_index) ? '1' : '0', out);
        }
        for (model_index = 0; model_index < GATE_MODEL_COUNT; model_index++) {
            const double *row = outputs->probabilities[model_index] + text_index * outputs->class_count;

            fputc('\t', out);
            for (class_index = 0; class_index < outputs->class_count; class_index++) {
                if (class_index > 0) {
                    fputc(' ', out);
                }
                fprintf(out, "%.9g", row[class_index]);
            }
        }
        fprintf(out, "\t%s\n", example->text);
    }
}
