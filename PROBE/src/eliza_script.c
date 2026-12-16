/* Script loading: turns the parenthesized script text into the engine's
 * keyword table. See README.md for the file format. */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "eliza_internal.h"
#include "sexpr.h"
#include "text_util.h"

#define FILE_READ_CHUNK_SIZE 4096
#define MAX_DIGITS_IN_NUMBER 4
#define MAX_RANK 9999
#define MEMORY_ENTRY_NAME "MEMORY"
#define NONE_ENTRY_NAME "NONE"
#define NEWKEY_NAME "NEWKEY"
#define PRE_NAME "PRE"
#define TAG_LIST_NAME "DLIST"
#define START_MARKER "START"
#define NOTICE_NAME "NOTICE"
#define COMMENT_START_CHARACTER ';'
/* room for the word NOTICE, one space and the terminator */
#define NOTICE_RAW_EXTRA_SIZE 8
#define SUBSTITUTION_MARKER "="
#define MEMORY_SEPARATOR "="

typedef struct LoadContext {
    ElizaEngine *engine;
    const char *script_name;
    char error_text[ELIZA_ERROR_TEXT_SIZE];
    int has_error;
} LoadContext;

/* ------------------------------------------------------------------ */
/* Error reporting                                                      */
/* ------------------------------------------------------------------ */

/* Records the first error only. Returns 0 so callers can "return fail(...)". */
static int fail(LoadContext *context, int line_number, const char *message, const char *found_text)
{
    TextBuffer buffer;

    if (context->has_error) {
        return 0;
    }
    context->has_error = 1;
    text_buffer_init(&buffer, context->error_text, ELIZA_ERROR_TEXT_SIZE);
    text_buffer_append(&buffer, context->script_name);
    if (line_number > 0) {
        text_buffer_append_char(&buffer, ':');
        text_buffer_append_number(&buffer, line_number);
    }
    text_buffer_append(&buffer, ": ");
    text_buffer_append(&buffer, message);
    if (found_text != NULL) {
        text_buffer_append(&buffer, " (found '");
        text_buffer_append(&buffer, found_text);
        text_buffer_append(&buffer, "')");
    }
    return 0;
}

static int fail_out_of_memory(LoadContext *context, int line_number)
{
    return fail(context, line_number, "out of memory", NULL);
}

/* ------------------------------------------------------------------ */
/* Releasing memory                                                     */
/* ------------------------------------------------------------------ */

static void free_pattern(Pattern *pattern)
{
    int element_index;
    int choice_index;

    for (element_index = 0; element_index < pattern->element_count; element_index++) {
        PatternElement *element = &pattern->elements[element_index];

        for (choice_index = 0; choice_index < element->choice_count; choice_index++) {
            free(element->choices[choice_index]);
        }
        free(element->choices);
        free(element->tag_name);
    }
    free(pattern->elements);
    pattern->elements = NULL;
    pattern->element_count = 0;
}

static void free_reassembly_text(ReassemblyText *text)
{
    int element_index;

    for (element_index = 0; element_index < text->element_count; element_index++) {
        free(text->elements[element_index].literal_word);
    }
    free(text->elements);
    text->elements = NULL;
    text->element_count = 0;
}

static void free_decomposition(Decomposition *decomposition)
{
    int rule_index;

    free_pattern(&decomposition->pattern);
    for (rule_index = 0; rule_index < decomposition->rule_count; rule_index++) {
        ReassemblyRule *rule = &decomposition->rules[rule_index];

        free_reassembly_text(&rule->text);
        free(rule->target_name);
    }
    free(decomposition->rules);
}

static void free_keyword(Keyword *keyword)
{
    int index;

    if (keyword == NULL) {
        return;
    }
    free(keyword->word);
    free(keyword->substitution);
    free(keyword->link_name);
    for (index = 0; index < keyword->tag_count; index++) {
        free(keyword->tags[index]);
    }
    free(keyword->tags);
    for (index = 0; index < keyword->decomposition_count; index++) {
        free_decomposition(&keyword->decompositions[index]);
    }
    free(keyword->decompositions);
    free(keyword);
}

void eliza_release_engine(ElizaEngine *engine)
{
    int index;

    if (engine == NULL) {
        return;
    }
    for (index = 0; index < engine->keyword_count; index++) {
        free_keyword(engine->keywords[index]);
    }
    free(engine->keywords);
    free_keyword(engine->none_keyword);
    free(engine->memory_keyword_name);
    for (index = 0; index < engine->memory_rule_count; index++) {
        free_pattern(&engine->memory_rules[index].pattern);
        free_reassembly_text(&engine->memory_rules[index].text);
    }
    free(engine->memory_rules);
    free(engine);
}

/* ------------------------------------------------------------------ */
/* Small helpers                                                        */
/* ------------------------------------------------------------------ */

/* Returns -1 when the text is not a plain number of at most 4 digits. */
static int parse_small_number(const char *text)
{
    if (!text_is_all_digits(text)) {
        return -1;
    }
    if (strlen(text) > MAX_DIGITS_IN_NUMBER) {
        return -1;
    }
    return atoi(text);
}

static int node_is_atom_with_text(const SExpr *node, const char *expected_text)
{
    if (node->is_list) {
        return 0;
    }
    return strcmp(node->atom_text, expected_text) == 0;
}

/* A link looks like (=WHAT) or (= WHAT). */
static int node_is_link_list(const SExpr *node)
{
    const SExpr *first_child;

    if (!node->is_list || node->child_count == 0) {
        return 0;
    }
    first_child = node->children[0];
    if (first_child->is_list) {
        return 0;
    }
    return first_child->atom_text[0] == '=';
}

/* Stores a copy of the link's target keyword name in *target_name. */
static int read_link_target(LoadContext *context, SExpr *link_list, char **target_name)
{
    const char *first_text = link_list->children[0]->atom_text;
    const char *name_text;

    if (first_text[1] != '\0') {
        name_text = first_text + 1;
        if (link_list->child_count != 1) {
            return fail(context, link_list->line_number, "expected only a keyword name in the link", NULL);
        }
    } else {
        if (link_list->child_count != 2 || link_list->children[1]->is_list) {
            return fail(context, link_list->line_number, "expected a keyword name after '='", NULL);
        }
        name_text = link_list->children[1]->atom_text;
    }
    *target_name = copy_string(name_text);
    if (*target_name == NULL) {
        return fail_out_of_memory(context, link_list->line_number);
    }
    return 1;
}

static void *allocate_zeroed_array(size_t element_count, size_t element_size)
{
    if (element_count == 0) {
        return NULL;
    }
    return calloc(element_count, element_size);
}

/* ------------------------------------------------------------------ */
/* Patterns                                                             */
/* ------------------------------------------------------------------ */

/* Collects the words of a (* A B C) group. first_text is the text after the '*'. */
static int parse_choice_group(LoadContext *context, SExpr *group, const char *first_text, PatternElement *element)
{
    int child_index;
    int capacity = group->child_count;

    element->kind = ELEMENT_WORD_CHOICE;
    element->choices = (char **)allocate_zeroed_array((size_t)capacity, sizeof(char *));
    if (element->choices == NULL) {
        return fail_out_of_memory(context, group->line_number);
    }
    if (first_text[0] != '\0') {
        element->choices[element->choice_count] = copy_string(first_text);
        if (element->choices[element->choice_count] == NULL) {
            return fail_out_of_memory(context, group->line_number);
        }
        element->choice_count = element->choice_count + 1;
    }
    for (child_index = 1; child_index < group->child_count; child_index++) {
        SExpr *child = group->children[child_index];

        if (child->is_list) {
            return fail(context, child->line_number, "expected a word inside (* ...)", NULL);
        }
        element->choices[element->choice_count] = copy_string(child->atom_text);
        if (element->choices[element->choice_count] == NULL) {
            return fail_out_of_memory(context, child->line_number);
        }
        element->choice_count = element->choice_count + 1;
    }
    if (element->choice_count == 0) {
        return fail(context, group->line_number, "expected at least one word after '*'", NULL);
    }
    if (element->choice_count > ELIZA_MAX_ALTERNATIVES) {
        return fail(context, group->line_number, "too many alternatives in (* ...)", NULL);
    }
    return 1;
}

static int parse_tag_element(LoadContext *context, SExpr *group, const char *first_text, PatternElement *element)
{
    const char *tag_text;

    element->kind = ELEMENT_TAG;
    if (first_text[0] != '\0') {
        tag_text = first_text;
        if (group->child_count != 1) {
            return fail(context, group->line_number, "expected exactly one tag name in (/TAG)", NULL);
        }
    } else {
        if (group->child_count != 2 || group->children[1]->is_list) {
            return fail(context, group->line_number, "expected a tag name after '/'", NULL);
        }
        tag_text = group->children[1]->atom_text;
    }
    element->tag_name = copy_string(tag_text);
    if (element->tag_name == NULL) {
        return fail_out_of_memory(context, group->line_number);
    }
    return 1;
}

static int parse_pattern_group(LoadContext *context, SExpr *group, PatternElement *element)
{
    SExpr *first_child;
    const char *first_text;

    if (group->child_count == 0 || group->children[0]->is_list) {
        return fail(context, group->line_number, "expected (* WORD ...) or (/TAG)", NULL);
    }
    first_child = group->children[0];
    first_text = first_child->atom_text;
    if (first_text[0] == '*') {
        return parse_choice_group(context, group, first_text + 1, element);
    }
    if (first_text[0] == '/') {
        return parse_tag_element(context, group, first_text + 1, element);
    }
    return fail(context, group->line_number, "expected (* WORD ...) or (/TAG)", first_text);
}

static int parse_pattern_atom(LoadContext *context, SExpr *atom, PatternElement *element)
{
    const char *text = atom->atom_text;
    int number;

    if (text_is_all_digits(text)) {
        number = parse_small_number(text);
        if (number < 0 || number > ELIZA_MAX_WORDS) {
            return fail(context, atom->line_number, "word count in pattern is too large", text);
        }
        if (number == 0) {
            element->kind = ELEMENT_ANY_WORDS;
        } else {
            element->kind = ELEMENT_EXACT_COUNT;
            element->word_count_required = number;
        }
        return 1;
    }
    element->kind = ELEMENT_WORD_CHOICE;
    element->choices = (char **)allocate_zeroed_array(1, sizeof(char *));
    if (element->choices == NULL) {
        return fail_out_of_memory(context, atom->line_number);
    }
    element->choices[0] = copy_string(text);
    if (element->choices[0] == NULL) {
        return fail_out_of_memory(context, atom->line_number);
    }
    element->choice_count = 1;
    return 1;
}

static int parse_pattern(LoadContext *context, SExpr **items, int item_count, int line_number, Pattern *pattern)
{
    int item_index;

    if (item_count == 0) {
        return fail(context, line_number, "expected at least one element in the pattern", NULL);
    }
    if (item_count > ELIZA_MAX_PATTERN_ELEMENTS) {
        return fail(context, line_number, "too many elements in the pattern", NULL);
    }
    pattern->elements = (PatternElement *)allocate_zeroed_array((size_t)item_count, sizeof(PatternElement));
    if (pattern->elements == NULL) {
        return fail_out_of_memory(context, line_number);
    }
    pattern->element_count = item_count;
    for (item_index = 0; item_index < item_count; item_index++) {
        SExpr *item = items[item_index];
        PatternElement *element = &pattern->elements[item_index];
        int item_ok;

        if (item->is_list) {
            item_ok = parse_pattern_group(context, item, element);
        } else {
            item_ok = parse_pattern_atom(context, item, element);
        }
        if (!item_ok) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Reassembly                                                           */
/* ------------------------------------------------------------------ */

static int set_part_reference(LoadContext *context, SExpr *node, const char *number_text, int max_part_number, ReassemblyElement *element)
{
    int part_number = parse_small_number(number_text);

    if (part_number < 1 || part_number > max_part_number) {
        return fail(context, node->line_number, "part number does not exist in the pattern", number_text);
    }
    element->is_reference = 1;
    element->part_number = part_number;
    return 1;
}

static int parse_reassembly_item(LoadContext *context, SExpr *node, int max_part_number, int bare_numbers_are_references, ReassemblyElement *element)
{
    if (node->is_list) {
        int is_single_number = node->child_count == 1
            && !node->children[0]->is_list
            && text_is_all_digits(node->children[0]->atom_text);

        if (!is_single_number) {
            return fail(context, node->line_number, "expected a part number such as (3)", NULL);
        }
        return set_part_reference(context, node, node->children[0]->atom_text, max_part_number, element);
    }
    if (bare_numbers_are_references && text_is_all_digits(node->atom_text)) {
        return set_part_reference(context, node, node->atom_text, max_part_number, element);
    }
    element->literal_word = copy_string(node->atom_text);
    if (element->literal_word == NULL) {
        return fail_out_of_memory(context, node->line_number);
    }
    return 1;
}

static int parse_reassembly_text(LoadContext *context, SExpr **items, int item_count, int line_number, int max_part_number, int bare_numbers_are_references, ReassemblyText *text)
{
    int item_index;

    if (item_count == 0) {
        return 1;
    }
    text->elements = (ReassemblyElement *)allocate_zeroed_array((size_t)item_count, sizeof(ReassemblyElement));
    if (text->elements == NULL) {
        return fail_out_of_memory(context, line_number);
    }
    text->element_count = item_count;
    for (item_index = 0; item_index < item_count; item_index++) {
        ReassemblyElement *element = &text->elements[item_index];

        if (!parse_reassembly_item(context, items[item_index], max_part_number, bare_numbers_are_references, element)) {
            return 0;
        }
    }
    return 1;
}

static int parse_pre_rule(LoadContext *context, SExpr *node, int max_part_number, ReassemblyRule *rule)
{
    SExpr *text_list;
    SExpr *link_list;

    if (node->child_count != 3 || !node->children[1]->is_list || !node_is_link_list(node->children[2])) {
        return fail(context, node->line_number, "expected (PRE (reply text) (=KEYWORD))", NULL);
    }
    text_list = node->children[1];
    link_list = node->children[2];
    rule->kind = RULE_PRE;
    if (!parse_reassembly_text(context, text_list->children, text_list->child_count, text_list->line_number, max_part_number, 0, &rule->text)) {
        return 0;
    }
    return read_link_target(context, link_list, &rule->target_name);
}

static int parse_reassembly_rule(LoadContext *context, SExpr *node, int max_part_number, ReassemblyRule *rule)
{
    rule->line_number = node->line_number;
    if (!node->is_list || node->child_count == 0) {
        return fail(context, node->line_number, "expected a reassembly rule in parentheses", NULL);
    }
    if (node_is_atom_with_text(node->children[0], NEWKEY_NAME) && node->child_count == 1) {
        rule->kind = RULE_NEWKEY;
        return 1;
    }
    if (node_is_atom_with_text(node->children[0], PRE_NAME)) {
        return parse_pre_rule(context, node, max_part_number, rule);
    }
    if (node_is_link_list(node)) {
        rule->kind = RULE_LINK;
        return read_link_target(context, node, &rule->target_name);
    }
    rule->kind = RULE_TEXT;
    return parse_reassembly_text(context, node->children, node->child_count, node->line_number, max_part_number, 0, &rule->text);
}

static int parse_decomposition(LoadContext *context, SExpr *node, Decomposition *decomposition)
{
    SExpr *pattern_list;
    int rule_count = node->child_count - 1;
    int rule_index;

    if (node->child_count < 2) {
        return fail(context, node->line_number, "expected a pattern followed by at least one reassembly rule", NULL);
    }
    pattern_list = node->children[0];
    if (!pattern_list->is_list) {
        return fail(context, pattern_list->line_number, "expected a decomposition pattern in parentheses", pattern_list->atom_text);
    }
    if (rule_count > ELIZA_MAX_REASSEMBLY_RULES) {
        return fail(context, node->line_number, "too many reassembly rules for one pattern", NULL);
    }
    if (!parse_pattern(context, pattern_list->children, pattern_list->child_count, pattern_list->line_number, &decomposition->pattern)) {
        return 0;
    }
    decomposition->rules = (ReassemblyRule *)allocate_zeroed_array((size_t)rule_count, sizeof(ReassemblyRule));
    if (decomposition->rules == NULL) {
        return fail_out_of_memory(context, node->line_number);
    }
    decomposition->rule_count = rule_count;
    for (rule_index = 0; rule_index < rule_count; rule_index++) {
        ReassemblyRule *rule = &decomposition->rules[rule_index];

        if (!parse_reassembly_rule(context, node->children[rule_index + 1], decomposition->pattern.element_count, rule)) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Keyword entries                                                      */
/* ------------------------------------------------------------------ */

static int parse_tag_list(LoadContext *context, Keyword *keyword, SExpr *tag_list)
{
    int child_index;

    if (!tag_list->is_list || tag_list->child_count == 0) {
        return fail(context, tag_list->line_number, "expected a tag list such as (/FAMILY) after DLIST", NULL);
    }
    if (tag_list->child_count > ELIZA_MAX_TAGS) {
        return fail(context, tag_list->line_number, "too many tags on one keyword", NULL);
    }
    keyword->tags = (char **)allocate_zeroed_array((size_t)tag_list->child_count, sizeof(char *));
    if (keyword->tags == NULL) {
        return fail_out_of_memory(context, tag_list->line_number);
    }
    for (child_index = 0; child_index < tag_list->child_count; child_index++) {
        SExpr *child = tag_list->children[child_index];
        const char *tag_text;

        if (child->is_list) {
            return fail(context, child->line_number, "expected a tag name", NULL);
        }
        tag_text = child->atom_text;
        if (child_index == 0 && tag_text[0] == '/') {
            tag_text = tag_text + 1;
        }
        if (tag_text[0] == '\0') {
            continue;
        }
        keyword->tags[keyword->tag_count] = copy_string(tag_text);
        if (keyword->tags[keyword->tag_count] == NULL) {
            return fail_out_of_memory(context, child->line_number);
        }
        keyword->tag_count = keyword->tag_count + 1;
    }
    return 1;
}

static int parse_keyword_rank(LoadContext *context, Keyword *keyword, SExpr *atom)
{
    int rank = parse_small_number(atom->atom_text);

    if (rank < 0 || rank > MAX_RANK) {
        return fail(context, atom->line_number, "rank must be a whole number from 0 to 9999", atom->atom_text);
    }
    keyword->rank = rank;
    return 1;
}

/* Handles one item of a keyword entry. *item_index is advanced past
 * extra items the entry form consumes (the word after '=' or DLIST). */
static int parse_keyword_item(LoadContext *context, Keyword *keyword, SExpr *entry, int *item_index)
{
    SExpr *item = entry->children[*item_index];

    if (item->is_list) {
        if (node_is_link_list(item)) {
            if (keyword->link_name != NULL) {
                return fail(context, item->line_number, "keyword already has a link", NULL);
            }
            return read_link_target(context, item, &keyword->link_name);
        }
        if (keyword->decomposition_count >= ELIZA_MAX_DECOMPOSITIONS) {
            return fail(context, item->line_number, "too many decomposition patterns on one keyword", NULL);
        }
        keyword->decomposition_count = keyword->decomposition_count + 1;
        return parse_decomposition(context, item, &keyword->decompositions[keyword->decomposition_count - 1]);
    }
    if (strcmp(item->atom_text, SUBSTITUTION_MARKER) == 0) {
        SExpr *replacement;

        *item_index = *item_index + 1;
        if (*item_index >= entry->child_count || entry->children[*item_index]->is_list) {
            return fail(context, item->line_number, "expected a replacement word after '='", NULL);
        }
        replacement = entry->children[*item_index];
        keyword->substitution = copy_string(replacement->atom_text);
        if (keyword->substitution == NULL) {
            return fail_out_of_memory(context, item->line_number);
        }
        return 1;
    }
    if (strcmp(item->atom_text, TAG_LIST_NAME) == 0) {
        *item_index = *item_index + 1;
        if (*item_index >= entry->child_count) {
            return fail(context, item->line_number, "expected a tag list such as (/FAMILY) after DLIST", NULL);
        }
        return parse_tag_list(context, keyword, entry->children[*item_index]);
    }
    if (text_is_all_digits(item->atom_text)) {
        return parse_keyword_rank(context, keyword, item);
    }
    return fail(context, item->line_number, "expected '=', a rank, DLIST or a parenthesized rule", item->atom_text);
}

static int fill_keyword_from_entry(LoadContext *context, Keyword *keyword, SExpr *entry)
{
    int item_index;

    keyword->line_number = entry->line_number;
    keyword->word = copy_string(entry->children[0]->atom_text);
    if (keyword->word == NULL) {
        return fail_out_of_memory(context, entry->line_number);
    }
    keyword->decompositions = (Decomposition *)allocate_zeroed_array(ELIZA_MAX_DECOMPOSITIONS, sizeof(Decomposition));
    if (keyword->decompositions == NULL) {
        return fail_out_of_memory(context, entry->line_number);
    }
    for (item_index = 1; item_index < entry->child_count; item_index++) {
        if (!parse_keyword_item(context, keyword, entry, &item_index)) {
            return 0;
        }
    }
    return 1;
}

static int add_keyword_to_engine(LoadContext *context, Keyword *keyword)
{
    ElizaEngine *engine = context->engine;
    Keyword **grown_array;

    if (engine->keyword_count >= ELIZA_MAX_KEYWORDS) {
        return fail(context, keyword->line_number, "too many keywords in the script", NULL);
    }
    grown_array = (Keyword **)realloc(engine->keywords, ((size_t)engine->keyword_count + 1) * sizeof(Keyword *));
    if (grown_array == NULL) {
        return fail_out_of_memory(context, keyword->line_number);
    }
    engine->keywords = grown_array;
    engine->keywords[engine->keyword_count] = keyword;
    engine->keyword_count = engine->keyword_count + 1;
    return 1;
}

static int parse_keyword_entry(LoadContext *context, SExpr *entry, int is_none_entry)
{
    Keyword *keyword = (Keyword *)calloc(1, sizeof(Keyword));

    if (keyword == NULL) {
        return fail_out_of_memory(context, entry->line_number);
    }
    if (!fill_keyword_from_entry(context, keyword, entry)) {
        free_keyword(keyword);
        return 0;
    }
    if (eliza_find_keyword(context->engine, keyword->word) != NULL || (is_none_entry && context->engine->none_keyword != NULL)) {
        fail(context, entry->line_number, "keyword is defined twice", keyword->word);
        free_keyword(keyword);
        return 0;
    }
    if (is_none_entry) {
        context->engine->none_keyword = keyword;
        return 1;
    }
    if (!add_keyword_to_engine(context, keyword)) {
        free_keyword(keyword);
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* MEMORY entry:  (MEMORY MY (0 YOUR 0 = LETS DISCUSS WHY YOUR 3) ...)  */
/* ------------------------------------------------------------------ */

static int find_memory_separator(SExpr *rule_list)
{
    int child_index;

    for (child_index = 0; child_index < rule_list->child_count; child_index++) {
        if (node_is_atom_with_text(rule_list->children[child_index], MEMORY_SEPARATOR)) {
            return child_index;
        }
    }
    return -1;
}

static int parse_memory_rule(LoadContext *context, SExpr *rule_list, MemoryRule *rule)
{
    int separator_index;
    int reply_item_count;

    if (!rule_list->is_list) {
        return fail(context, rule_list->line_number, "expected a memory rule in parentheses", rule_list->atom_text);
    }
    separator_index = find_memory_separator(rule_list);
    if (separator_index < 0) {
        return fail(context, rule_list->line_number, "expected '=' between the pattern and the memory text", NULL);
    }
    if (!parse_pattern(context, rule_list->children, separator_index, rule_list->line_number, &rule->pattern)) {
        return 0;
    }
    reply_item_count = rule_list->child_count - separator_index - 1;
    if (reply_item_count == 0) {
        return fail(context, rule_list->line_number, "expected memory text after '='", NULL);
    }
    return parse_reassembly_text(context, rule_list->children + separator_index + 1, reply_item_count, rule_list->line_number, rule->pattern.element_count, 1, &rule->text);
}

static int parse_memory_entry(LoadContext *context, SExpr *entry)
{
    ElizaEngine *engine = context->engine;
    int rule_count = entry->child_count - 2;
    int rule_index;

    if (engine->memory_keyword_name != NULL) {
        return fail(context, entry->line_number, "MEMORY is defined twice", NULL);
    }
    if (entry->child_count < 3 || entry->children[1]->is_list) {
        return fail(context, entry->line_number, "expected (MEMORY KEYWORD rule ...)", NULL);
    }
    if (rule_count > ELIZA_MAX_MEMORY_RULES) {
        return fail(context, entry->line_number, "too many memory rules", NULL);
    }
    engine->memory_keyword_name = copy_string(entry->children[1]->atom_text);
    engine->memory_rules = (MemoryRule *)allocate_zeroed_array((size_t)rule_count, sizeof(MemoryRule));
    if (engine->memory_keyword_name == NULL || engine->memory_rules == NULL) {
        return fail_out_of_memory(context, entry->line_number);
    }
    engine->memory_rule_count = rule_count;
    for (rule_index = 0; rule_index < rule_count; rule_index++) {
        if (!parse_memory_rule(context, entry->children[rule_index + 2], &engine->memory_rules[rule_index])) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Whole script                                                         */
/* ------------------------------------------------------------------ */

/* Copies the raw text between a list's parentheses: comments dropped,
 * outer spaces trimmed, and whitespace runs collapsed to one space only
 * when collapse_whitespace is set (the opening line keeps its spacing). Case and
 * punctuation survive because the text comes from the source, not from
 * the uppercased atoms. The caller can check
 * buffer->was_truncated. */
static void copy_list_source_text(const SExpr *list, char *storage, size_t capacity,
                                   int collapse_whitespace, TextBuffer *buffer)
{
    const char *cursor = list->source_begin;
    int previous_was_blank = 1;
    int inside_comment = 0;

    text_buffer_init(buffer, storage, capacity);
    while (cursor < list->source_end) {
        char character = *cursor;
        int is_blank = (character == ' ' || character == '\n' || character == '\r' || character == '\t');

        cursor = cursor + 1;
        if (inside_comment) {
            if (character == '\n') {
                inside_comment = 0;
            }
            continue;
        }
        if (character == COMMENT_START_CHARACTER) {
            inside_comment = 1;
            continue;
        }
        if (is_blank && previous_was_blank && (collapse_whitespace || buffer->length == 0)) {
            continue;
        }
        previous_was_blank = is_blank;
        if (is_blank) {
            character = ' ';
        }
        text_buffer_append_char(buffer, character);
    }
    while (buffer->length > 0 && buffer->data[buffer->length - 1] == ' ') {
        buffer->length = buffer->length - 1;
    }
    buffer->data[buffer->length] = '\0';
}

static void copy_opening_line(ElizaEngine *engine, const SExpr *opening_list)
{
    TextBuffer buffer;

    copy_list_source_text(opening_list, engine->opening_line, ELIZA_MAX_OPENING_LENGTH, 0, &buffer);
}

static int list_starts_with_notice_word(const SExpr *list)
{
    const SExpr *head;

    if (list->child_count == 0) {
        return 0;
    }
    head = list->children[0];
    if (head->is_list) {
        return 0;
    }
    return strcmp(head->atom_text, NOTICE_NAME) == 0;
}

static int list_has_nested_list(const SExpr *list)
{
    int child_index;

    for (child_index = 0; child_index < list->child_count; child_index++) {
        if (list->children[child_index]->is_list) {
            return 1;
        }
    }
    return 0;
}

/* After the opening line, (NOTICE ...) is a keyword entry when it has
 * rules, a nested list or a substitution; a plain run of words is a
 * notice in the wrong place. */
static int list_looks_like_misplaced_notice(const SExpr *list)
{
    const SExpr *second_child;

    if (!list_starts_with_notice_word(list)) {
        return 0;
    }
    if (list_has_nested_list(list)) {
        return 0;
    }
    if (list->child_count >= 2) {
        second_child = list->children[1];
        if (strcmp(second_child->atom_text, SUBSTITUTION_MARKER) == 0) {
            return 0;
        }
    }
    return 1;
}

static int read_notice(LoadContext *context, const SExpr *notice_list, int notice_already_seen)
{
    char raw_text[ELIZA_MAX_NOTICE_LENGTH + NOTICE_RAW_EXTRA_SIZE];
    TextBuffer buffer;
    const char *notice_text;
    size_t notice_name_length = strlen(NOTICE_NAME);

    if (notice_already_seen) {
        return fail(context, notice_list->line_number, "only one NOTICE is allowed", NULL);
    }
    if (list_has_nested_list(notice_list)) {
        return fail(context, notice_list->line_number, "NOTICE must hold plain text, not nested lists", NULL);
    }
    if (notice_list->child_count < 2) {
        return fail(context, notice_list->line_number, "NOTICE needs some text after the word NOTICE", NULL);
    }
    copy_list_source_text(notice_list, raw_text, sizeof(raw_text), 1, &buffer);
    notice_text = raw_text + notice_name_length;
    while (*notice_text == ' ') {
        notice_text = notice_text + 1;
    }
    if (buffer.was_truncated || strlen(notice_text) >= ELIZA_MAX_NOTICE_LENGTH) {
        return fail(context, notice_list->line_number, "NOTICE text is too long", NULL);
    }
    strcpy(context->engine->notice, notice_text);
    return 1;
}

static int parse_top_level_list(LoadContext *context, SExpr *entry)
{
    SExpr *head;

    if (entry->child_count == 0) {
        return fail(context, entry->line_number, "expected a keyword name inside the parentheses", NULL);
    }
    head = entry->children[0];
    if (head->is_list) {
        return fail(context, head->line_number, "expected a keyword name", NULL);
    }
    if (strcmp(head->atom_text, MEMORY_ENTRY_NAME) == 0) {
        return parse_memory_entry(context, entry);
    }
    if (strcmp(head->atom_text, NONE_ENTRY_NAME) == 0) {
        return parse_keyword_entry(context, entry, 1);
    }
    return parse_keyword_entry(context, entry, 0);
}

static int read_top_level_items(LoadContext *context, SExpr *root)
{
    int item_index;
    int opening_line_seen = 0;
    int notice_seen = 0;

    for (item_index = 0; item_index < root->child_count; item_index++) {
        SExpr *item = root->children[item_index];

        if (!item->is_list) {
            if (strcmp(item->atom_text, START_MARKER) == 0) {
                continue;
            }
            return fail(context, item->line_number, "expected '(' or START at the top level of the script", item->atom_text);
        }
        if (!opening_line_seen && list_starts_with_notice_word(item)) {
            if (!read_notice(context, item, notice_seen)) {
                return 0;
            }
            notice_seen = 1;
            continue;
        }
        if (opening_line_seen && list_looks_like_misplaced_notice(item)) {
            return fail(context, item->line_number, "NOTICE must come before the opening line", NULL);
        }
        if (!opening_line_seen) {
            copy_opening_line(context->engine, item);
            opening_line_seen = 1;
            continue;
        }
        if (!parse_top_level_list(context, item)) {
            return 0;
        }
    }
    if (!opening_line_seen) {
        return fail(context, 0, "the script has no opening line (a list such as (HELLO THERE) must come first)", NULL);
    }
    return 1;
}

static int resolve_link(LoadContext *context, const char *target_name, int line_number, Keyword **target)
{
    *target = eliza_find_keyword(context->engine, target_name);
    if (*target == NULL) {
        return fail(context, line_number, "link points to a keyword that is not defined", target_name);
    }
    return 1;
}

static int resolve_keyword_links(LoadContext *context, Keyword *keyword)
{
    int decomposition_index;
    int rule_index;

    if (keyword->link_name != NULL) {
        if (!resolve_link(context, keyword->link_name, keyword->line_number, &keyword->link_target)) {
            return 0;
        }
    }
    for (decomposition_index = 0; decomposition_index < keyword->decomposition_count; decomposition_index++) {
        Decomposition *decomposition = &keyword->decompositions[decomposition_index];

        for (rule_index = 0; rule_index < decomposition->rule_count; rule_index++) {
            ReassemblyRule *rule = &decomposition->rules[rule_index];

            if (rule->target_name == NULL) {
                continue;
            }
            if (!resolve_link(context, rule->target_name, rule->line_number, &rule->target)) {
                return 0;
            }
        }
    }
    return 1;
}

static int resolve_links(LoadContext *context)
{
    ElizaEngine *engine = context->engine;
    int keyword_index;

    for (keyword_index = 0; keyword_index < engine->keyword_count; keyword_index++) {
        if (!resolve_keyword_links(context, engine->keywords[keyword_index])) {
            return 0;
        }
    }
    if (engine->none_keyword != NULL) {
        if (!resolve_keyword_links(context, engine->none_keyword)) {
            return 0;
        }
    }
    if (engine->memory_keyword_name != NULL) {
        return resolve_link(context, engine->memory_keyword_name, 0, &engine->memory_keyword);
    }
    return 1;
}

static int build_engine(LoadContext *context, const char *script_text)
{
    SExprError parse_error;
    SExpr *root;
    int built_ok;

    root = sexpr_parse(script_text, &parse_error);
    if (root == NULL) {
        return fail(context, parse_error.line_number, parse_error.message, NULL);
    }
    built_ok = read_top_level_items(context, root);
    if (built_ok) {
        built_ok = resolve_links(context);
    }
    sexpr_free(root);
    return built_ok;
}

static void copy_error_text(const char *message, char *error_text, size_t error_text_size)
{
    TextBuffer buffer;

    if (error_text == NULL || error_text_size == 0) {
        return;
    }
    text_buffer_init(&buffer, error_text, error_text_size);
    text_buffer_append(&buffer, message);
}

ElizaEngine *eliza_load_script_from_string(const char *script_text, const char *script_name, char *error_text, size_t error_text_size)
{
    LoadContext context;
    ElizaEngine *engine = (ElizaEngine *)calloc(1, sizeof(ElizaEngine));

    if (engine == NULL) {
        copy_error_text("out of memory", error_text, error_text_size);
        return NULL;
    }
    engine->limit_counter = ELIZA_LIMIT_INITIAL;
    context.engine = engine;
    context.script_name = script_name;
    context.error_text[0] = '\0';
    context.has_error = 0;

    if (!build_engine(&context, script_text)) {
        copy_error_text(context.error_text, error_text, error_text_size);
        eliza_release_engine(engine);
        return NULL;
    }
    return engine;
}

/* Reads a whole file into a NUL-terminated buffer. Returns NULL and
 * fills message on failure. */
static char *read_whole_file(const char *path, const char **failure_message)
{
    FILE *script_file = fopen(path, "rb");
    char *contents = NULL;
    size_t contents_size = 0;

    if (script_file == NULL) {
        *failure_message = "cannot open script file";
        return NULL;
    }
    for (;;) {
        char *grown_contents = (char *)realloc(contents, contents_size + FILE_READ_CHUNK_SIZE + 1);
        size_t bytes_read;

        if (grown_contents == NULL) {
            free(contents);
            fclose(script_file);
            *failure_message = "out of memory while reading script";
            return NULL;
        }
        contents = grown_contents;
        bytes_read = fread(contents + contents_size, 1, FILE_READ_CHUNK_SIZE, script_file);
        contents_size = contents_size + bytes_read;
        if (contents_size > ELIZA_MAX_SCRIPT_BYTES) {
            free(contents);
            fclose(script_file);
            *failure_message = "script file is too large";
            return NULL;
        }
        if (bytes_read < FILE_READ_CHUNK_SIZE) {
            break;
        }
    }
    fclose(script_file);
    contents[contents_size] = '\0';
    return contents;
}

ElizaEngine *eliza_load_script(const char *script_path, char *error_text, size_t error_text_size)
{
    const char *failure_message = NULL;
    char *script_text = read_whole_file(script_path, &failure_message);
    ElizaEngine *engine;
    char message[ELIZA_ERROR_TEXT_SIZE];
    TextBuffer buffer;

    if (script_text == NULL) {
        text_buffer_init(&buffer, message, ELIZA_ERROR_TEXT_SIZE);
        text_buffer_append(&buffer, script_path);
        text_buffer_append(&buffer, ": ");
        text_buffer_append(&buffer, failure_message);
        copy_error_text(message, error_text, error_text_size);
        return NULL;
    }
    engine = eliza_load_script_from_string(script_text, script_path, error_text, error_text_size);
    free(script_text);
    return engine;
}
