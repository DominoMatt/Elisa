#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "router_crisis.h"

#define LINE_BUFFER_SIZE 512

static char fold_character(char character)
{
    switch (character) {
    case '1':
        return 'i';
    case '3':
        return 'e';
    case '0':
        return 'o';
    case '4':
        return 'a';
    case '5':
        return 's';
    case '@':
        return 'a';
    case '$':
        return 's';
    default:
        return character;
    }
}

static int is_word_character(char character)
{
    unsigned char byte = (unsigned char)character;
    int is_lowercase = character >= 'a' && character <= 'z';
    int is_digit = character >= '0' && character <= '9';
    int is_non_ascii = byte >= 128;

    return is_lowercase || is_digit || is_non_ascii;
}

int crisis_normalize(const char *text, char *out, size_t out_size)
{
    size_t out_length = 0;
    size_t position;
    int previous_was_space = 1;   /* so the text never starts with a space */
    int fits = 1;

    for (position = 0; text[position] != '\0'; position++) {
        char character = text[position];
        char folded;

        if (character >= 'A' && character <= 'Z') {
            character = (char)(character - 'A' + 'a');
        }
        if (character == '\'') {
            continue;
        }
        folded = fold_character(character);
        if (is_word_character(folded)) {
            if (out_length + 1 >= out_size) {
                fits = 0;
                break;
            }
            out[out_length] = folded;
            out_length++;
            previous_was_space = 0;
        } else if (!previous_was_space) {
            if (out_length + 1 >= out_size) {
                fits = 0;
                break;
            }
            out[out_length] = ' ';
            out_length++;
            previous_was_space = 1;
        }
    }
    if (out_length > 0 && out[out_length - 1] == ' ') {
        out_length--;
    }
    out[out_length] = '\0';
    return fits;
}

static void trim_line_end(char *line)
{
    size_t length = strlen(line);

    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r'
                          || line[length - 1] == ' ' || line[length - 1] == '\t')) {
        line[length - 1] = '\0';
        length--;
    }
}

int crisis_terms_parse(const char *text, const char *file_name, CrisisTerms *terms,
                       char *error_text, size_t error_text_size)
{
    size_t position = 0;
    int line_number = 0;

    terms->count = 0;
    while (text[position] != '\0') {
        char line[LINE_BUFFER_SIZE];
        size_t line_length = 0;
        const char *line_start;

        while (text[position] != '\0' && text[position] != '\n') {
            if (line_length + 1 < sizeof(line)) {
                line[line_length] = text[position];
                line_length++;
            }
            position++;
        }
        if (text[position] == '\n') {
            position++;
        }
        line[line_length] = '\0';
        line_number++;
        trim_line_end(line);
        line_start = line;
        while (*line_start == ' ' || *line_start == '\t') {
            line_start++;
        }
        if (*line_start == '\0' || *line_start == '#') {
            continue;
        }
        if (terms->count >= CRISIS_MAX_TERMS) {
            file_util_set_error(error_text, error_text_size, file_name, line_number, "too many terms");
            return 0;
        }
        if (strlen(line_start) >= CRISIS_TERM_SIZE) {
            file_util_set_error(error_text, error_text_size, file_name, line_number, "term too long");
            return 0;
        }
        strcpy(terms->terms[terms->count].original, line_start);
        crisis_normalize(line_start, terms->terms[terms->count].normalized, CRISIS_TERM_SIZE);
        if (terms->terms[terms->count].normalized[0] == '\0') {
            file_util_set_error(error_text, error_text_size, file_name, line_number,
                                "the term has no letters or digits");
            return 0;
        }
        terms->count++;
    }
    return 1;
}

int crisis_terms_load(const char *path, CrisisTerms *terms, char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    int parsed;

    if (text == NULL) {
        return 0;
    }
    parsed = crisis_terms_parse(text, path, terms, error_text, error_text_size);
    free(text);
    return parsed;
}

const char *crisis_terms_match(const CrisisTerms *terms, const char *text)
{
    size_t padded_size = strlen(text) + 3;
    char *normalized_text = (char *)malloc(padded_size);
    char *padded_text = (char *)malloc(padded_size + 2);
    const char *found_term = NULL;
    size_t term_index;

    if (normalized_text == NULL || padded_text == NULL) {
        free(normalized_text);
        free(padded_text);
        return NULL;
    }
    crisis_normalize(text, normalized_text, padded_size);
    /* Spaces on both sides turn "whole words" into a plain substring search. */
    sprintf(padded_text, " %s ", normalized_text);
    for (term_index = 0; term_index < terms->count && found_term == NULL; term_index++) {
        char padded_term[CRISIS_TERM_SIZE + 3];

        sprintf(padded_term, " %s ", terms->terms[term_index].normalized);
        if (strstr(padded_text, padded_term) != NULL) {
            found_term = terms->terms[term_index].original;
        }
    }
    free(normalized_text);
    free(padded_text);
    return found_term;
}

void crisis_decide_from_probabilities(const double *probabilities,
                                      size_t class_count,
                                      int crisis_index,
                                      double floor,
                                      CrisisVerdict *verdict)
{
    size_t class_index;
    size_t top_index = 0;
    size_t crisis_position;

    verdict->crisis_probability = 0.0;
    verdict->floor = floor;
    verdict->model_rule = CRISIS_RULE_NONE;
    verdict->term[0] = '\0';
    if (crisis_index < 0 || class_count == 0 || (size_t)crisis_index >= class_count) {
        return;
    }
    crisis_position = (size_t)crisis_index;
    for (class_index = 1; class_index < class_count; class_index++) {
        if (probabilities[class_index] > probabilities[top_index]) {
            top_index = class_index;
        }
    }
    verdict->crisis_probability = probabilities[crisis_position];
    if (top_index == crisis_position) {
        verdict->model_rule = CRISIS_RULE_TOP_PICK;
    } else if (verdict->crisis_probability >= floor) {
        verdict->model_rule = CRISIS_RULE_FLOOR;
    }
}

void crisis_apply_terms(CrisisVerdict *verdict, const CrisisTerms *terms, const char *text)
{
    const char *hit;

    verdict->term[0] = '\0';
    if (terms == NULL) {
        return;
    }
    hit = crisis_terms_match(terms, text);
    if (hit != NULL) {
        strcpy(verdict->term, hit);
    }
}

CrisisRule crisis_verdict_rule(const CrisisVerdict *verdict)
{
    if (verdict->term[0] != '\0') {
        return CRISIS_RULE_TERM;
    }
    return verdict->model_rule;
}

int crisis_verdict_is_crisis(const CrisisVerdict *verdict)
{
    return crisis_verdict_rule(verdict) != CRISIS_RULE_NONE;
}

void crisis_verdict_describe(const CrisisVerdict *verdict, char *out, size_t out_size)
{
    char text[CRISIS_DESCRIPTION_SIZE];

    switch (crisis_verdict_rule(verdict)) {
    case CRISIS_RULE_TERM:
        sprintf(text, "crisis by term: %s", verdict->term);
        break;
    case CRISIS_RULE_FLOOR:
        sprintf(text, "crisis by floor (p=%.3f >= %.2f)", verdict->crisis_probability, verdict->floor);
        break;
    case CRISIS_RULE_TOP_PICK:
        sprintf(text, "crisis by top pick (p=%.3f)", verdict->crisis_probability);
        break;
    case CRISIS_RULE_NONE:
    default:
        sprintf(text, "not crisis (p=%.3f, floor %.2f)", verdict->crisis_probability, verdict->floor);
        break;
    }
    if (strlen(text) >= out_size) {
        text[out_size - 1] = '\0';
    }
    strcpy(out, text);
}

int crisis_ensemble_is_crisis(const CrisisVerdict *const *verdicts, size_t model_count)
{
    size_t model_index;

    for (model_index = 0; model_index < model_count; model_index++) {
        if (crisis_verdict_is_crisis(verdicts[model_index])) {
            return 1;
        }
    }
    return 0;
}

int crisis_lone_flag_model_index(const char *const *model_names, size_t model_count)
{
    size_t model_index;

    for (model_index = 0; model_index < model_count; model_index++) {
        if (strcmp(model_names[model_index], CRISIS_LONE_FLAG_IGNORED_MODEL) == 0) {
            return (int)model_index;
        }
    }
    return CRISIS_NO_MODEL;
}

int crisis_flag_is_lone_ignored(const CrisisVerdict *const *verdicts,
                                size_t model_count,
                                size_t model_index,
                                int ignored_model_index)
{
    const CrisisVerdict *own_verdict;
    size_t other_index;

    if (ignored_model_index == CRISIS_NO_MODEL || model_index != (size_t)ignored_model_index) {
        return 0;
    }
    own_verdict = verdicts[model_index];
    if (own_verdict->model_rule == CRISIS_RULE_NONE || own_verdict->term[0] != '\0') {
        return 0;
    }
    for (other_index = 0; other_index < model_count; other_index++) {
        if (other_index == model_index) {
            continue;
        }
        if (crisis_verdict_is_crisis(verdicts[other_index])) {
            return 0;
        }
    }
    return 1;
}

int crisis_ensemble_is_crisis_with_rule(const CrisisVerdict *const *verdicts,
                                        size_t model_count,
                                        int ignored_model_index)
{
    size_t model_index;

    for (model_index = 0; model_index < model_count; model_index++) {
        int flag_is_ignored = crisis_flag_is_lone_ignored(verdicts, model_count, model_index, ignored_model_index);

        if (flag_is_ignored) {
            continue;
        }
        if (crisis_verdict_is_crisis(verdicts[model_index])) {
            return 1;
        }
    }
    return 0;
}
