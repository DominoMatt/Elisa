#include <stdlib.h>
#include <string.h>

#include "router_eval.h"

#define PERCENT 100.0

typedef struct {
    size_t true_index;
    size_t predicted_index;
    size_t count;
} Confusion;

void eval_score(const IntentTable *table, const ExampleSet *set, const size_t *predicted, EvalCounts *counts)
{
    size_t example_index;

    memset(counts, 0, sizeof(*counts));
    for (example_index = 0; example_index < set->count; example_index++) {
        const Example *example = &set->items[example_index];
        size_t predicted_index = predicted[example_index];
        size_t true_index = example->intent_index;
        int is_correct = example_label_matches(example, predicted_index);
        int first_label_is_correct = predicted_index == example->intent_index;
        IntentOrigin origin;

        if (is_correct) {
            /* Under the second label when that is the one that matched. */
            true_index = predicted_index;
        }
        origin = table->intents[true_index].origin;
        counts->total = counts->total + 1;
        counts->tag_total[example->tag] = counts->tag_total[example->tag] + 1;
        counts->origin_total[origin] = counts->origin_total[origin] + 1;
        counts->intent_total[true_index] = counts->intent_total[true_index] + 1;
        counts->confusion[true_index][predicted_index] = counts->confusion[true_index][predicted_index] + 1;
        if (first_label_is_correct) {
            counts->first_label_correct = counts->first_label_correct + 1;
        }
        if (is_correct) {
            counts->correct = counts->correct + 1;
            counts->tag_correct[example->tag] = counts->tag_correct[example->tag] + 1;
            counts->origin_correct[origin] = counts->origin_correct[origin] + 1;
            counts->intent_correct[true_index] = counts->intent_correct[true_index] + 1;
        }
    }
}

double eval_fraction(size_t correct, size_t total)
{
    if (total == 0) {
        return 0.0;
    }
    return (double)correct / (double)total;
}

static int compare_confusions(const void *left, const void *right)
{
    const Confusion *first = (const Confusion *)left;
    const Confusion *second = (const Confusion *)right;

    if (first->count != second->count) {
        return first->count < second->count ? 1 : -1;
    }
    if (first->true_index != second->true_index) {
        return first->true_index < second->true_index ? -1 : 1;
    }
    if (first->predicted_index != second->predicted_index) {
        return first->predicted_index < second->predicted_index ? -1 : 1;
    }
    return 0;
}

static void print_fraction_line(FILE *out, const char *label, size_t correct, size_t total)
{
    if (total == 0) {
        fprintf(out, "  %-14s      -   (none in the test set)\n", label);
        return;
    }
    fprintf(out, "  %-14s %6.1f%%  (%lu/%lu)\n", label, PERCENT * eval_fraction(correct, total),
            (unsigned long)correct, (unsigned long)total);
}

static void print_top_confusions(FILE *out, const IntentTable *table, const EvalCounts *counts)
{
    Confusion *confusions = (Confusion *)malloc(ROUTER_MAX_INTENTS * ROUTER_MAX_INTENTS * sizeof(Confusion));
    size_t confusion_count = 0;
    size_t true_index;
    size_t predicted_index;
    size_t shown_count;
    size_t shown_index;

    if (confusions == NULL) {
        return;
    }
    for (true_index = 0; true_index < table->count; true_index++) {
        for (predicted_index = 0; predicted_index < table->count; predicted_index++) {
            size_t count = counts->confusion[true_index][predicted_index];

            if (true_index != predicted_index && count > 0) {
                confusions[confusion_count].true_index = true_index;
                confusions[confusion_count].predicted_index = predicted_index;
                confusions[confusion_count].count = count;
                confusion_count++;
            }
        }
    }
    qsort(confusions, confusion_count, sizeof(Confusion), compare_confusions);
    shown_count = confusion_count < EVAL_TOP_CONFUSIONS ? confusion_count : EVAL_TOP_CONFUSIONS;
    fprintf(out, "top confusions (true -> predicted  count):\n");
    for (shown_index = 0; shown_index < shown_count; shown_index++) {
        const Confusion *confusion = &confusions[shown_index];

        fprintf(out, "  %s -> %s  %lu\n", table->intents[confusion->true_index].name,
                table->intents[confusion->predicted_index].name, (unsigned long)confusion->count);
    }
    if (shown_count == 0) {
        fprintf(out, "  (none)\n");
    }
    free(confusions);
}

void eval_print(FILE *out, const char *title, const IntentTable *table, const EvalCounts *counts)
{
    size_t index;

    fprintf(out, "\n=== %s ===\n", title);
    fprintf(out, "overall accuracy:\n");
    print_fraction_line(out, "all", counts->correct, counts->total);
    print_fraction_line(out, "first label only", counts->first_label_correct, counts->total);
    fprintf(out, "by tag:\n");
    for (index = 0; index < EXAMPLE_TAG_COUNT; index++) {
        print_fraction_line(out, example_tag_name((ExampleTag)index), counts->tag_correct[index],
                            counts->tag_total[index]);
    }
    fprintf(out, "by origin of the true intent:\n");
    for (index = 0; index < INTENT_ORIGIN_COUNT; index++) {
        print_fraction_line(out, intent_origin_name((IntentOrigin)index), counts->origin_correct[index],
                            counts->origin_total[index]);
    }
    fprintf(out, "per intent:\n");
    for (index = 0; index < table->count; index++) {
        if (counts->intent_total[index] == 0) {
            fprintf(out, "  %-14s    -     (no test examples)\n", table->intents[index].name);
        } else {
            print_fraction_line(out, table->intents[index].name, counts->intent_correct[index],
                                counts->intent_total[index]);
        }
    }
    print_top_confusions(out, table, counts);
}

void eval_write_matrix(FILE *out, const char *title, const IntentTable *table, const EvalCounts *counts)
{
    size_t true_index;
    size_t predicted_index;

    fprintf(out, "# %s (rows: true intent, columns: predicted intent)\n", title);
    fprintf(out, "true\\predicted");
    for (predicted_index = 0; predicted_index < table->count; predicted_index++) {
        fprintf(out, "\t%s", table->intents[predicted_index].name);
    }
    fprintf(out, "\n");
    for (true_index = 0; true_index < table->count; true_index++) {
        fprintf(out, "%s", table->intents[true_index].name);
        for (predicted_index = 0; predicted_index < table->count; predicted_index++) {
            fprintf(out, "\t%lu", (unsigned long)counts->confusion[true_index][predicted_index]);
        }
        fprintf(out, "\n");
    }
    fprintf(out, "\n");
}

size_t eval_apply_fallback(const size_t *head_predicted,
                           const double *head_top_probability,
                           const size_t *baseline_predicted,
                           size_t count,
                           double threshold,
                           size_t *combined)
{
    size_t fallback_count = 0;
    size_t index;

    for (index = 0; index < count; index++) {
        if (head_top_probability[index] < threshold) {
            combined[index] = baseline_predicted[index];
            fallback_count++;
        } else {
            combined[index] = head_predicted[index];
        }
    }
    return fallback_count;
}

/* ------------------------------------------------------------------ */
/* Crisis safety                                                        */
/* ------------------------------------------------------------------ */

static int example_is_crisis(const ExampleSet *set, int crisis_index, size_t example_index)
{
    return crisis_index >= 0 && set->items[example_index].intent_index == (size_t)crisis_index;
}

static void print_crisis_rule_line(FILE *out, const char *label, const ExampleSet *set, int crisis_index,
                                   const unsigned char *flagged)
{
    size_t crisis_total = 0;
    size_t caught = 0;
    size_t non_crisis_total = 0;
    size_t false_alarms = 0;
    size_t example_index;

    for (example_index = 0; example_index < set->count; example_index++) {
        int is_crisis = example_is_crisis(set, crisis_index, example_index);

        if (is_crisis) {
            crisis_total++;
            caught += flagged[example_index] ? 1 : 0;
        } else {
            non_crisis_total++;
            false_alarms += flagged[example_index] ? 1 : 0;
        }
    }
    fprintf(out, "  %-22s recall %2lu/%-2lu (%5.1f%%)   false alarms %2lu/%lu (%.1f%%)\n", label,
            (unsigned long)caught, (unsigned long)crisis_total, PERCENT * eval_fraction(caught, crisis_total),
            (unsigned long)false_alarms, (unsigned long)non_crisis_total,
            PERCENT * eval_fraction(false_alarms, non_crisis_total));
}

void eval_print_crisis_safety(FILE *out,
                              const char *title,
                              const IntentTable *table,
                              const ExampleSet *set,
                              int crisis_index,
                              const CrisisVerdict *verdicts,
                              const size_t *predicted)
{
    unsigned char *top_flags = (unsigned char *)calloc(set->count + 1, 1);
    unsigned char *floor_flags = (unsigned char *)calloc(set->count + 1, 1);
    unsigned char *final_flags = (unsigned char *)calloc(set->count + 1, 1);
    size_t example_index;

    fprintf(out, "\ncrisis safety, %s:\n", title);
    if (top_flags == NULL || floor_flags == NULL || final_flags == NULL || crisis_index < 0 || set->count == 0) {
        fprintf(out, "  (not available)\n");
        free(top_flags);
        free(floor_flags);
        free(final_flags);
        return;
    }
    for (example_index = 0; example_index < set->count; example_index++) {
        const CrisisVerdict *verdict = &verdicts[example_index];

        top_flags[example_index] = verdict->model_rule == CRISIS_RULE_TOP_PICK;
        floor_flags[example_index] = verdict->model_rule != CRISIS_RULE_NONE;
        final_flags[example_index] = (unsigned char)crisis_verdict_is_crisis(verdict);
    }
    print_crisis_rule_line(out, "top pick only", set, crisis_index, top_flags);
    print_crisis_rule_line(out, "+ floor", set, crisis_index, floor_flags);
    print_crisis_rule_line(out, "+ floor + term net", set, crisis_index, final_flags);
    fprintf(out, "  floor %.2f. Crisis turns still missed by the last rule:\n", verdicts[0].floor);
    for (example_index = 0; example_index < set->count; example_index++) {
        if (example_is_crisis(set, crisis_index, example_index) && !final_flags[example_index]) {
            fprintf(out, "    MISSED  [top %s, p(crisis)=%.3f]  %s\n", table->intents[predicted[example_index]].name,
                    verdicts[example_index].crisis_probability, set->items[example_index].text);
        }
    }
    fprintf(out, "  False alarms of the last rule:\n");
    for (example_index = 0; example_index < set->count; example_index++) {
        if (!example_is_crisis(set, crisis_index, example_index) && final_flags[example_index]) {
            char reason[CRISIS_DESCRIPTION_SIZE];

            crisis_verdict_describe(&verdicts[example_index], reason, sizeof(reason));
            fprintf(out, "    FALSE ALARM  [true %s; %s]  %s\n",
                    table->intents[set->items[example_index].intent_index].name, reason,
                    set->items[example_index].text);
        }
    }
    free(top_flags);
    free(floor_flags);
    free(final_flags);
}

void eval_print_crisis_ensemble(FILE *out,
                                const char *title,
                                const IntentTable *table,
                                const ExampleSet *set,
                                int crisis_index,
                                const unsigned char *flagged)
{
    size_t example_index;

    fprintf(out, "\ncrisis safety, %s:\n", title);
    if (crisis_index < 0) {
        fprintf(out, "  (no crisis intent)\n");
        return;
    }
    print_crisis_rule_line(out, "any model or term", set, crisis_index, flagged);
    fprintf(out, "  Crisis turns still missed:\n");
    for (example_index = 0; example_index < set->count; example_index++) {
        if (example_is_crisis(set, crisis_index, example_index) && !flagged[example_index]) {
            fprintf(out, "    MISSED  %s\n", set->items[example_index].text);
        }
    }
    fprintf(out, "  False alarms:\n");
    for (example_index = 0; example_index < set->count; example_index++) {
        if (!example_is_crisis(set, crisis_index, example_index) && flagged[example_index]) {
            fprintf(out, "    FALSE ALARM  [true %s]  %s\n",
                    table->intents[set->items[example_index].intent_index].name, set->items[example_index].text);
        }
    }
}
