/* `frankenstein label FILE`. See frank_label.h. */

#include "frank_label.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "turn_file.h"
#include "turn_display.h"

#define COMMA_AS_SPACE ','
#define PERCENT 100.0

/* ------------------------------------------------------------------ */
/* The readings                                                         */
/* ------------------------------------------------------------------ */

static double probability_of_class(const CascadeModelOutput *output, size_t class_index)
{
    size_t choice_index;

    for (choice_index = 0; choice_index < output->choice_count; choice_index++) {
        if (output->choices[choice_index].class_index == class_index) {
            return output->choices[choice_index].probability;
        }
    }
    return 0.0;
}

static int list_has_intent(const LabelCandidateList *list, size_t intent_index)
{
    size_t item_index;

    for (item_index = 0; item_index < list->count; item_index++) {
        if (list->items[item_index].intent_index == intent_index) {
            return 1;
        }
    }
    return 0;
}

/* 1 when a should come before b. */
static int candidate_ranks_before(const LabelCandidate *a, const LabelCandidate *b)
{
    if (a->mean_probability != b->mean_probability) {
        return a->mean_probability > b->mean_probability;
    }
    return a->intent_index < b->intent_index;
}

void label_collect_candidates(const CascadeModelOutput outputs[PROBE_MODEL_COUNT], LabelCandidateList *list)
{
    size_t model_index;
    size_t item_index;
    size_t other_index;

    list->count = 0;
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        size_t top_count = outputs[model_index].choice_count;
        size_t rank;

        if (top_count > LABEL_TOP_PER_MODEL) {
            top_count = LABEL_TOP_PER_MODEL;
        }
        for (rank = 0; rank < top_count; rank++) {
            size_t intent_index = outputs[model_index].choices[rank].class_index;
            LabelCandidate *candidate;
            size_t each_model;
            double probability_sum = 0.0;

            if (list_has_intent(list, intent_index)) {
                continue;
            }
            candidate = &list->items[list->count];
            candidate->intent_index = intent_index;
            for (each_model = 0; each_model < PROBE_MODEL_COUNT; each_model++) {
                double probability = probability_of_class(&outputs[each_model], intent_index);

                candidate->model_probability[each_model] = probability;
                probability_sum = probability_sum + probability;
            }
            candidate->mean_probability = probability_sum / (double)PROBE_MODEL_COUNT;
            list->count = list->count + 1;
        }
    }
    /* insertion sort: at most nine items */
    for (item_index = 1; item_index < list->count; item_index++) {
        LabelCandidate moving = list->items[item_index];

        other_index = item_index;
        while (other_index > 0 && candidate_ranks_before(&moving, &list->items[other_index - 1])) {
            list->items[other_index] = list->items[other_index - 1];
            other_index--;
        }
        list->items[other_index] = moving;
    }
}

/* ------------------------------------------------------------------ */
/* The answer                                                           */
/* ------------------------------------------------------------------ */

static void set_invalid(LabelAnswer *result, const char *message)
{
    result->kind = LABEL_ANSWER_INVALID;
    result->label_count = 0;
    strncpy(result->message, message, LABEL_MESSAGE_SIZE - 1);
    result->message[LABEL_MESSAGE_SIZE - 1] = '\0';
}

static int label_is_in(const LabelAnswer *result, size_t intent_index)
{
    size_t label_index;

    for (label_index = 0; label_index < result->label_count; label_index++) {
        if (result->label_indices[label_index] == intent_index) {
            return 1;
        }
    }
    return 0;
}

void label_parse_answer(const char *answer,
                        const LabelCandidateList *candidates,
                        const IntentTable *table,
                        LabelAnswer *result)
{
    char buffer[LABEL_ANSWER_SIZE];
    char *token;
    int crisis_index = intent_table_find(table, CRISIS_INTENT_NAME);
    int other_was_typed = 0;
    size_t buffer_index;

    memset(result, 0, sizeof(*result));
    if (strlen(answer) >= sizeof(buffer)) {
        set_invalid(result, "That answer is too long.");
        return;
    }
    strcpy(buffer, answer);
    for (buffer_index = 0; buffer[buffer_index] != '\0'; buffer_index++) {
        if (buffer[buffer_index] == COMMA_AS_SPACE || buffer[buffer_index] == '\t' || buffer[buffer_index] == '\r'
            || buffer[buffer_index] == '\n') {
            buffer[buffer_index] = ' ';
        }
    }
    token = strtok(buffer, " ");
    if (token == NULL) {
        result->kind = LABEL_ANSWER_SKIP;
        return;
    }
    while (token != NULL) {
        char *end = NULL;
        unsigned long number;
        size_t intent_index;

        if (!isdigit((unsigned char)token[0])) {
            set_invalid(result, "Type the numbers of the readings (for example 2 1), 0 for other, or Enter to skip.");
            return;
        }
        number = strtoul(token, &end, 10);
        if (*end != '\0') {
            set_invalid(result, "Type the numbers of the readings (for example 2 1), 0 for other, or Enter to skip.");
            return;
        }
        if (number == LABEL_OTHER_NUMBER) {
            other_was_typed = 1;
        } else if (number > candidates->count) {
            set_invalid(result, "There is no reading with that number.");
            return;
        } else {
            intent_index = candidates->items[number - 1].intent_index;
            if (label_is_in(result, intent_index)) {
                set_invalid(result, "Each reading can be named only once.");
                return;
            }
            if (result->label_count >= ROUTER_MAX_LABELS) {
                set_invalid(result, "At most four labels.");
                return;
            }
            result->label_indices[result->label_count] = intent_index;
            result->label_count = result->label_count + 1;
        }
        token = strtok(NULL, " ");
    }
    if (other_was_typed) {
        if (result->label_count > 0) {
            set_invalid(result, "0 (other) cannot be mixed with other readings; name the intent after typing 0.");
            return;
        }
        result->kind = LABEL_ANSWER_OTHER;
        return;
    }
    if (result->label_count > 1 && crisis_index >= 0 && label_is_in(result, (size_t)crisis_index)) {
        set_invalid(result, "crisis can only be a single label.");
        return;
    }
    result->kind = LABEL_ANSWER_LABELS;
}

void label_parse_other_name(const char *name, const IntentTable *table, LabelAnswer *result)
{
    char buffer[LABEL_ANSWER_SIZE];
    size_t length = strlen(name);
    size_t start = 0;
    int intent_index;

    memset(result, 0, sizeof(*result));
    if (length >= sizeof(buffer)) {
        set_invalid(result, "That name is too long.");
        return;
    }
    strcpy(buffer, name);
    while (length > 0 && isspace((unsigned char)buffer[length - 1])) {
        length--;
    }
    buffer[length] = '\0';
    while (isspace((unsigned char)buffer[start])) {
        start++;
    }
    if (buffer[start] == '\0') {
        result->kind = LABEL_ANSWER_SKIP;
        return;
    }
    intent_index = intent_table_find(table, buffer + start);
    if (intent_index < 0) {
        set_invalid(result, "That is not an intent of this script or of the guard. Type another name, or Enter to skip.");
        return;
    }
    result->kind = LABEL_ANSWER_LABELS;
    result->label_indices[0] = (size_t)intent_index;
    result->label_count = 1;
}

void label_join_labels(const IntentTable *table, const LabelAnswer *answer, char *out, size_t out_size)
{
    size_t label_index;

    out[0] = '\0';
    for (label_index = 0; label_index < answer->label_count; label_index++) {
        const char *name = table->intents[answer->label_indices[label_index]].name;

        if (strlen(out) + strlen(name) + 2 >= out_size) {
            return;
        }
        if (label_index > 0) {
            strcat(out, "|");
        }
        strcat(out, name);
    }
}

/* ------------------------------------------------------------------ */
/* The file                                                             */
/* ------------------------------------------------------------------ */

static char *copy_text(const char *text, size_t length)
{
    char *copy = (char *)malloc(length + 1);

    if (copy == NULL) {
        return NULL;
    }
    memcpy(copy, text, length);
    copy[length] = '\0';
    return copy;
}

static int add_line(LabelFile *file, size_t *capacity, const char *text, size_t length)
{
    char *line = copy_text(text, length);

    if (line == NULL) {
        return 0;
    }
    if (file->count == *capacity) {
        size_t new_capacity = *capacity == 0 ? 64 : *capacity * 2;
        char **grown = (char **)realloc(file->lines, new_capacity * sizeof(char *));

        if (grown == NULL) {
            free(line);
            return 0;
        }
        file->lines = grown;
        *capacity = new_capacity;
    }
    file->lines[file->count] = line;
    file->count = file->count + 1;
    return 1;
}

int label_file_read(const char *path, LabelFile *file, char *error_text, size_t error_text_size)
{
    FILE *stream = fopen(path, "rb");
    char *content;
    long size;
    size_t read_count;
    size_t capacity = 0;
    size_t line_start = 0;
    size_t position;

    memset(file, 0, sizeof(*file));
    if (stream == NULL) {
        sprintf(error_text, "cannot read %.300s", path);
        return 0;
    }
    fseek(stream, 0, SEEK_END);
    size = ftell(stream);
    fseek(stream, 0, SEEK_SET);
    if (size < 0) {
        fclose(stream);
        sprintf(error_text, "cannot read %.300s", path);
        return 0;
    }
    content = (char *)malloc((size_t)size + 1);
    if (content == NULL) {
        fclose(stream);
        sprintf(error_text, "out of memory");
        return 0;
    }
    read_count = fread(content, 1, (size_t)size, stream);
    fclose(stream);
    content[read_count] = '\0';
    file->ends_with_newline = read_count == 0 || content[read_count - 1] == '\n';
    for (position = 0; position < read_count; position++) {
        if (content[position] == '\n') {
            if (!add_line(file, &capacity, content + line_start, position - line_start)) {
                free(content);
                label_file_free(file);
                sprintf(error_text, "out of memory");
                return 0;
            }
            line_start = position + 1;
        }
    }
    if (line_start < read_count) {
        if (!add_line(file, &capacity, content + line_start, read_count - line_start)) {
            free(content);
            label_file_free(file);
            sprintf(error_text, "out of memory");
            return 0;
        }
    }
    free(content);
    (void)error_text_size;
    return 1;
}

void label_file_free(LabelFile *file)
{
    size_t line_index;

    for (line_index = 0; line_index < file->count; line_index++) {
        free(file->lines[line_index]);
    }
    free(file->lines);
    file->lines = NULL;
    file->count = 0;
}

int label_file_write(const char *path, const LabelFile *file, char *error_text, size_t error_text_size)
{
    char temporary_path[1024];
    FILE *stream;
    size_t line_index;
    int failed = 0;

    if (strlen(path) + strlen(LABEL_TEMPORARY_SUFFIX) >= sizeof(temporary_path)) {
        sprintf(error_text, "the path is too long: %.200s", path);
        return 0;
    }
    sprintf(temporary_path, "%s%s", path, LABEL_TEMPORARY_SUFFIX);
    stream = fopen(temporary_path, "wb");
    if (stream == NULL) {
        sprintf(error_text, "cannot write %.300s", temporary_path);
        return 0;
    }
    for (line_index = 0; line_index < file->count; line_index++) {
        if (fputs(file->lines[line_index], stream) == EOF) {
            failed = 1;
        }
        if (line_index + 1 < file->count || file->ends_with_newline) {
            if (fputc('\n', stream) == EOF) {
                failed = 1;
            }
        }
    }
    if (fclose(stream) != 0) {
        failed = 1;
    }
    if (failed) {
        remove(temporary_path);
        sprintf(error_text, "cannot write %.300s", temporary_path);
        return 0;
    }
    if (rename(temporary_path, path) != 0) {
        remove(temporary_path);
        sprintf(error_text, "cannot replace %.300s", path);
        return 0;
    }
    (void)error_text_size;
    return 1;
}

/* Finds the two tabs of a three-field line; 0 when it has not exactly that. */
static int find_field_tabs(const char *line, const char **first_tab, const char **second_tab)
{
    const char *first = strchr(line, '\t');
    const char *second;

    if (first == NULL) {
        return 0;
    }
    second = strchr(first + 1, '\t');
    if (second == NULL) {
        return 0;
    }
    *first_tab = first;
    *second_tab = second;
    return 1;
}

/* 1 when a line's note says the person ignored the turn (:wrong, then i): "ignored", or "...; ignored" at the end
 * of a crisis file's evidence. Such a line is never offered for a label. */
static int note_marks_ignored(const char *note)
{
    const char *marker = "ignored";
    size_t note_length = strlen(note);
    size_t marker_length = strlen(marker);

    if (note_length < marker_length || strcmp(note + note_length - marker_length, marker) != 0) {
        return 0;
    }
    return note_length == marker_length || (note_length >= marker_length + 2
                                            && strncmp(note + note_length - marker_length - 2, "; ", 2) == 0);
}

int label_line_is_unlabeled(const char *line, const char **text_start)
{
    const char *note_tab;
    const char *first_tab;
    const char *second_tab;
    size_t label_length;

    if (line[0] == '#' || line[0] == '\0') {
        return 0;
    }
    if (!find_field_tabs(line, &first_tab, &second_tab)) {
        return 0;
    }
    label_length = (size_t)(first_tab - line);
    if (label_length != 0 && !(label_length == 1 && line[0] == LABEL_UNKNOWN[0])) {
        return 0;
    }
    note_tab = strchr(second_tab + 1, '\t');
    if (note_tab != NULL && note_marks_ignored(note_tab + 1)) {
        return 0;
    }
    *text_start = second_tab + 1;
    return 1;
}

char *label_line_with_labels(const char *line, const char *labels_text)
{
    const char *first_tab;
    const char *second_tab;
    size_t labels_length = strlen(labels_text);
    size_t rest_length;
    char *new_line;

    if (!find_field_tabs(line, &first_tab, &second_tab)) {
        return NULL;
    }
    rest_length = strlen(first_tab);
    new_line = (char *)malloc(labels_length + rest_length + 1);
    if (new_line == NULL) {
        return NULL;
    }
    memcpy(new_line, labels_text, labels_length);
    memcpy(new_line + labels_length, first_tab, rest_length + 1);
    return new_line;
}

/* ------------------------------------------------------------------ */
/* The session                                                          */
/* ------------------------------------------------------------------ */

/* Reads one line of the person's answer without its line end. 0 at the end of input. */
static int read_answer(FILE *input, FILE *output, int show_prompt, char *answer, size_t answer_size)
{
    size_t length;

    if (show_prompt) {
        fputs(LABEL_PROMPT, output);
        fflush(output);
    }
    if (fgets(answer, (int)answer_size, input) == NULL) {
        return 0;
    }
    length = strlen(answer);
    while (length > 0 && (answer[length - 1] == '\n' || answer[length - 1] == '\r')) {
        length--;
    }
    answer[length] = '\0';
    return 1;
}

static void show_turn(FILE *output, const Probe *probe, const char *text, const LabelCandidateList *candidates,
                      size_t position, size_t total)
{
    size_t item_index;
    size_t model_index;

    fprintf(output, "\n[%lu/%lu] %s\n", (unsigned long)position, (unsigned long)total, text);
    for (item_index = 0; item_index < candidates->count; item_index++) {
        const LabelCandidate *candidate = &candidates->items[item_index];

        fprintf(output, "  %lu) %-18s mean %5.1f%%  (", (unsigned long)(item_index + 1),
                probe->table.intents[candidate->intent_index].name, PERCENT * candidate->mean_probability);
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            fprintf(output, "%s%s %.0f%%", model_index == 0 ? "" : ", ", probe_model_name(model_index),
                    PERCENT * candidate->model_probability[model_index]);
        }
        fprintf(output, ")\n");
    }
    fprintf(output, "  %d) other: you type an intent name\n", LABEL_OTHER_NUMBER);
    fprintf(output, "Readings (for example 2 1), 0, or Enter to skip:\n");
}

typedef enum {
    ASK_LABELED,
    ASK_SKIPPED,
    ASK_STOP
} AskOutcome;

/* Asks until the answer is good. */
static AskOutcome ask_for_labels(const Probe *probe, const LabelCandidateList *candidates, FILE *input,
                                 FILE *output, int show_prompt, LabelAnswer *answer)
{
    char typed[LABEL_ANSWER_SIZE];

    for (;;) {
        int name_was_asked = 0;

        if (!read_answer(input, output, show_prompt, typed, sizeof(typed))) {
            return ASK_STOP;
        }
        if (strcmp(typed, LABEL_QUIT_COMMAND) == 0) {
            return ASK_STOP;
        }
        label_parse_answer(typed, candidates, &probe->table, answer);
        while (answer->kind == LABEL_ANSWER_OTHER || (answer->kind == LABEL_ANSWER_INVALID && name_was_asked)) {
            name_was_asked = 1;
            if (answer->kind == LABEL_ANSWER_INVALID) {
                fprintf(output, "  %s\n", answer->message);
            }
            fprintf(output, "Intent name (Enter to skip):\n");
            if (!read_answer(input, output, show_prompt, typed, sizeof(typed))) {
                return ASK_STOP;
            }
            label_parse_other_name(typed, &probe->table, answer);
        }
        if (answer->kind == LABEL_ANSWER_INVALID) {
            fprintf(output, "  %s\n", answer->message);
            continue;
        }
        return answer->kind == LABEL_ANSWER_SKIP ? ASK_SKIPPED : ASK_LABELED;
    }
}

/* Runs every unlabeled text through the three models, one model at a time
 * (a model loads only when a vector is missing). */
static int route_texts(const Probe *probe, const char *const *texts, size_t text_count, ProbeTurnResult *results,
                       char *error_text, size_t error_text_size)
{
    size_t model_index;

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        ProbeModelStats stats;

        if (probe->config.progress != NULL) {
            fprintf(probe->config.progress, "  [%s] reading %lu turns (loaded only if a vector is missing)\n",
                    probe_model_name(model_index), (unsigned long)text_count);
        }
        if (!probe_phase_model(probe, model_index, texts, text_count, results, &stats, error_text,
                               error_text_size)) {
            return 0;
        }
    }
    return 1;
}

int probe_label_run(const Probe *probe,
                    const char *file_path,
                    FILE *input,
                    FILE *output,
                    int show_prompt,
                    char *error_text,
                    size_t error_text_size)
{
    LabelFile file;
    size_t *line_numbers = NULL;
    const char **texts = NULL;
    char **text_copies = NULL;
    ProbeTurnResult *results = NULL;
    size_t unlabeled_count = 0;
    size_t line_index;
    size_t position;
    size_t labeled_count = 0;
    size_t skipped_count = 0;
    int stopped = 0;
    int succeeded = 0;

    if (!label_file_read(file_path, &file, error_text, error_text_size)) {
        return 0;
    }
    line_numbers = (size_t *)malloc((file.count + 1) * sizeof(size_t));
    texts = (const char **)malloc((file.count + 1) * sizeof(const char *));
    text_copies = (char **)calloc(file.count + 1, sizeof(char *));
    if (line_numbers == NULL || texts == NULL || text_copies == NULL) {
        sprintf(error_text, "out of memory");
        goto cleanup;
    }
    for (line_index = 0; line_index < file.count; line_index++) {
        const char *text_start;

        if (label_line_is_unlabeled(file.lines[line_index], &text_start)) {
            /* the text ends at the next TAB: a fourth field (a note) is not part of it */
            size_t text_length = strcspn(text_start, "\t");
            char *text_copy = (char *)malloc(text_length + 1);

            if (text_copy == NULL) {
                sprintf(error_text, "out of memory");
                goto cleanup;
            }
            memcpy(text_copy, text_start, text_length);
            text_copy[text_length] = '\0';
            batch_text_unescape(text_copy);
            text_copies[unlabeled_count] = text_copy;
            line_numbers[unlabeled_count] = line_index;
            texts[unlabeled_count] = text_copy;
            unlabeled_count++;
        }
    }
    if (unlabeled_count == 0) {
        fprintf(output, "%s: no turn without a label (a line \"-<TAB>tag<TAB>text\"); nothing to do.\n", file_path);
        succeeded = 1;
        goto cleanup;
    }
    results = (ProbeTurnResult *)calloc(unlabeled_count, sizeof(ProbeTurnResult));
    if (results == NULL) {
        sprintf(error_text, "out of memory");
        goto cleanup;
    }
    if (!route_texts(probe, texts, unlabeled_count, results, error_text, error_text_size)) {
        goto cleanup;
    }
    fprintf(output, "%s: %lu turns without a label.\n", file_path, (unsigned long)unlabeled_count);
    for (position = 0; position < unlabeled_count && !stopped; position++) {
        LabelCandidateList candidates;
        LabelAnswer answer;
        AskOutcome outcome;

        label_collect_candidates(results[position].outputs, &candidates);
        show_turn(output, probe, texts[position], &candidates, position + 1, unlabeled_count);
        outcome = ask_for_labels(probe, &candidates, input, output, show_prompt, &answer);
        if (outcome == ASK_STOP) {
            stopped = 1;
        } else if (outcome == ASK_SKIPPED) {
            skipped_count++;
        } else {
            char labels_text[LABEL_ANSWER_SIZE];
            char *new_line;

            label_join_labels(&probe->table, &answer, labels_text, sizeof(labels_text));
            new_line = label_line_with_labels(file.lines[line_numbers[position]], labels_text);
            if (new_line == NULL) {
                sprintf(error_text, "out of memory");
                goto cleanup;
            }
            free(file.lines[line_numbers[position]]);
            file.lines[line_numbers[position]] = new_line;
            labeled_count++;
            fprintf(output, "  -> %s\n", labels_text);
        }
    }
    if (labeled_count > 0 && !label_file_write(file_path, &file, error_text, error_text_size)) {
        goto cleanup;
    }
    fprintf(output, "\nlabeled %lu, skipped %lu, left unasked %lu%s\n", (unsigned long)labeled_count,
            (unsigned long)skipped_count, (unsigned long)(unlabeled_count - labeled_count - skipped_count),
            labeled_count > 0 ? "; the file was rewritten" : "; the file was not changed");
    succeeded = 1;

cleanup:
    free(results);
    if (text_copies != NULL) {
        for (line_index = 0; line_index < unlabeled_count; line_index++) {
            free(text_copies[line_index]);
        }
    }
    free(text_copies);
    free(texts);
    free(line_numbers);
    label_file_free(&file);
    return succeeded;
}
