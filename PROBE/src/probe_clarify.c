/* See probe_clarify.h. */
#include "probe_clarify.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>


#define LINE_SIZE 512
#define ANSWER_SIZE 32
#define COMMENT_START '#'
#define FIELD_SEPARATOR '\t'

static void set_error(char *error_text, size_t error_text_size, const char *file_name, size_t line_number,
                      const char *message)
{
    char text[CLARIFY_QUESTION_SIZE];

    if (line_number > 0) {
        sprintf(text, "%.150s:%lu: %.80s", file_name, (unsigned long)line_number, message);
    } else {
        sprintf(text, "%.150s: %.80s", file_name, message);
    }
    strncpy(error_text, text, error_text_size - 1);
    error_text[error_text_size - 1] = '\0';
}

static void strip_line_end(char *line)
{
    size_t length = strlen(line);

    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r')) {
        length--;
    }
    line[length] = '\0';
}

int clarify_load(const char *path,
                 const IntentTable *table,
                 ClarifyTable *clarify,
                 char *error_text,
                 size_t error_text_size)
{
    FILE *file = fopen(path, "r");
    char line[LINE_SIZE];
    size_t line_number = 0;
    size_t intent_index;

    memset(clarify, 0, sizeof(*clarify));
    clarify->count = table->count;
    if (file == NULL) {
        set_error(error_text, error_text_size, path, 0, "cannot open the clarifying phrases");
        return 0;
    }
    while (fgets(line, sizeof(line), file) != NULL) {
        char *separator;
        const char *phrase;
        int found_index;

        line_number++;
        strip_line_end(line);
        if (line[0] == '\0' || line[0] == COMMENT_START) {
            continue;
        }
        separator = strchr(line, FIELD_SEPARATOR);
        if (separator == NULL) {
            fclose(file);
            set_error(error_text, error_text_size, path, line_number, "expected intent<TAB>phrase");
            return 0;
        }
        *separator = '\0';
        phrase = separator + 1;
        found_index = intent_table_find(table, line);
        if (found_index == NOT_FOUND_INDEX) {
            fclose(file);
            set_error(error_text, error_text_size, path, line_number, "unknown intent");
            return 0;
        }
        if (clarify->has_phrase[found_index] || clarify->phrases[found_index][0] != '\0') {
            fclose(file);
            set_error(error_text, error_text_size, path, line_number, "the intent has a phrase already");
            return 0;
        }
        if (phrase[0] == '\0' || strlen(phrase) >= CLARIFY_PHRASE_SIZE || strchr(phrase, FIELD_SEPARATOR) != NULL) {
            fclose(file);
            set_error(error_text, error_text_size, path, line_number, "the phrase is empty, too long or has a tab");
            return 0;
        }
        strcpy(clarify->phrases[found_index], phrase);
        if (strcmp(phrase, CLARIFY_NO_PHRASE) != 0) {
            clarify->has_phrase[found_index] = 1;
        }
    }
    fclose(file);
    for (intent_index = 0; intent_index < table->count; intent_index++) {
        if (clarify->phrases[intent_index][0] == '\0') {
            char message[CLARIFY_PHRASE_SIZE + INTENT_NAME_SIZE];

            sprintf(message, "no line for the intent %s", table->intents[intent_index].name);
            set_error(error_text, error_text_size, path, 0, message);
            return 0;
        }
    }
    return 1;
}

int clarify_decide(const ClarifyTable *clarify,
                   const IntentTable *table,
                   const AskTurn *turn,
                   double ratio,
                   ClarifyQuestion *question)
{
    AskRule rule;
    size_t first_class;
    size_t second_class;
    int none_index = intent_table_find(table, CLARIFY_NONE_INTENT_NAME);

    rule.kind = ASK_RULE_RATIO_BELOW;
    rule.setting = ratio;
    if (!ask_rule_fires(&rule, turn)) {
        return 0;
    }
    first_class = turn->pair_class[0];
    second_class = turn->pair_class[1];
    if (first_class >= clarify->count || second_class >= clarify->count) {
        return 0;
    }
    if (none_index != NOT_FOUND_INDEX && first_class == (size_t)none_index) {
        first_class = second_class;
        second_class = (size_t)none_index;
    }
    if (!clarify->has_phrase[first_class] || !clarify->has_phrase[second_class]) {
        return 0;
    }
    question->first_class = first_class;
    question->second_class = second_class;
    sprintf(question->question, "DO YOU MEAN %s, OR %s?", clarify->phrases[first_class],
            clarify->phrases[second_class]);
    sprintf(question->numbered, "PLEASE ANSWER 1 FOR %s, OR 2 FOR %s.", clarify->phrases[first_class],
            clarify->phrases[second_class]);
    return 1;
}

static int answer_is_one_of(const char *answer, const char *const *words)
{
    size_t word_index;

    for (word_index = 0; words[word_index] != NULL; word_index++) {
        if (strcmp(answer, words[word_index]) == 0) {
            return 1;
        }
    }
    return 0;
}

ClarifyAnswer clarify_parse_answer(const char *line)
{
    static const char *const FIRST_WORDS[] = {"1", "a", "first", "the first", NULL};
    static const char *const SECOND_WORDS[] = {"2", "b", "second", "the second", NULL};
    static const char *const YES_OR_NO_WORDS[] = {"yes", "no", "y", "n", NULL};
    char answer[ANSWER_SIZE];
    size_t index;

    if (strlen(line) >= sizeof(answer)) {
        return CLARIFY_ANSWER_NEITHER;
    }
    for (index = 0; line[index] != '\0'; index++) {
        answer[index] = (char)tolower((unsigned char)line[index]);
    }
    answer[index] = '\0';
    if (answer_is_one_of(answer, FIRST_WORDS)) {
        return CLARIFY_ANSWER_FIRST;
    }
    if (answer_is_one_of(answer, SECOND_WORDS)) {
        return CLARIFY_ANSWER_SECOND;
    }
    if (answer_is_one_of(answer, YES_OR_NO_WORDS)) {
        return CLARIFY_ANSWER_YES_OR_NO;
    }
    return CLARIFY_ANSWER_NEITHER;
}
