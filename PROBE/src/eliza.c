/* ELIZA runtime: scanning, matching, reassembly and memory.
 *
 * Follows Weizenbaum, "ELIZA - A Computer Program for the Study of
 * Natural Language Communication Between Man and Machine", CACM 9(1),
 * January 1966. Comments marked [1966] point at details taken from it. */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "eliza_internal.h"
#include "text_util.h"

/* Input characters that end a clause. [1966] names the comma and the
 * period; "?", "!", ";" and ":" are treated the same way here so that
 * modern typed input behaves sensibly. */
#define DELIMITER_CHARACTERS ".,?!;:"

/* FNV-1a, 32 bit. The 1966 program hashed the last word of the input to
 * pick one of its four memory rules; the original hash is not known to
 * us, so this standard one stands in for it. */
#define HASH_OFFSET_BASIS 2166136261UL
#define HASH_PRIME 16777619UL
#define HASH_32_BIT_MASK 0xFFFFFFFFUL

typedef struct Token {
    int is_delimiter;
    char text[ELIZA_WORD_BUFFER_SIZE];
} Token;

typedef struct TokenList {
    Token tokens[ELIZA_MAX_TOKENS];
    int count;
} TokenList;

/* Keywords found in the input, highest rank first. */
typedef struct KeyStack {
    Keyword *entries[ELIZA_MAX_KEYSTACK];
    int count;
} KeyStack;

/* The words of the input matched by one pattern element. */
typedef struct PartRange {
    int first_word;
    int word_count;
} PartRange;

typedef enum ApplyOutcome {
    APPLY_REPLIED,
    APPLY_NO_REPLY   /* NEWKEY, or no pattern matched: try the next keyword */
} ApplyOutcome;

/* ------------------------------------------------------------------ */
/* Tracing                                                              */
/* ------------------------------------------------------------------ */

void eliza_set_trace(ElizaEngine *engine, ElizaTraceFunction trace_function, void *user_data)
{
    engine->trace_function = trace_function;
    engine->trace_user_data = user_data;
}

static int tracing_is_on(const ElizaEngine *engine)
{
    return engine->trace_function != NULL;
}

static void emit_trace(const ElizaEngine *engine, const char *line)
{
    if (tracing_is_on(engine)) {
        engine->trace_function(line, engine->trace_user_data);
    }
}

static void append_word_list(TextBuffer *buffer, const WordList *list)
{
    int word_index;

    for (word_index = 0; word_index < list->count; word_index++) {
        if (word_index > 0) {
            text_buffer_append_char(buffer, ' ');
        }
        text_buffer_append(buffer, list->words[word_index].text);
    }
}

static void append_word_range(TextBuffer *buffer, const WordList *text, const PartRange *range)
{
    int offset;

    for (offset = 0; offset < range->word_count; offset++) {
        if (offset > 0) {
            text_buffer_append_char(buffer, ' ');
        }
        text_buffer_append(buffer, text->words[range->first_word + offset].text);
    }
}

static void append_pattern(TextBuffer *buffer, const Pattern *pattern)
{
    int element_index;
    int choice_index;

    text_buffer_append_char(buffer, '(');
    for (element_index = 0; element_index < pattern->element_count; element_index++) {
        const PatternElement *element = &pattern->elements[element_index];

        if (element_index > 0) {
            text_buffer_append_char(buffer, ' ');
        }
        if (element->kind == ELEMENT_ANY_WORDS) {
            text_buffer_append(buffer, "0");
        } else if (element->kind == ELEMENT_EXACT_COUNT) {
            text_buffer_append_number(buffer, element->word_count_required);
        } else if (element->kind == ELEMENT_TAG) {
            text_buffer_append(buffer, "(/");
            text_buffer_append(buffer, element->tag_name);
            text_buffer_append_char(buffer, ')');
        } else if (element->choice_count == 1) {
            text_buffer_append(buffer, element->choices[0]);
        } else {
            text_buffer_append(buffer, "(*");
            for (choice_index = 0; choice_index < element->choice_count; choice_index++) {
                text_buffer_append_char(buffer, ' ');
                text_buffer_append(buffer, element->choices[choice_index]);
            }
            text_buffer_append_char(buffer, ')');
        }
    }
    text_buffer_append_char(buffer, ')');
}

static void append_reassembly_text(TextBuffer *buffer, const ReassemblyText *text)
{
    int element_index;

    text_buffer_append_char(buffer, '(');
    for (element_index = 0; element_index < text->element_count; element_index++) {
        const ReassemblyElement *element = &text->elements[element_index];

        if (element_index > 0) {
            text_buffer_append_char(buffer, ' ');
        }
        if (element->is_reference) {
            text_buffer_append_char(buffer, '(');
            text_buffer_append_number(buffer, element->part_number);
            text_buffer_append_char(buffer, ')');
        } else {
            text_buffer_append(buffer, element->literal_word);
        }
    }
    text_buffer_append_char(buffer, ')');
}

static void append_reassembly_rule(TextBuffer *buffer, const ReassemblyRule *rule)
{
    if (rule->kind == RULE_NEWKEY) {
        text_buffer_append(buffer, "(NEWKEY)");
    } else if (rule->kind == RULE_LINK) {
        text_buffer_append(buffer, "(=");
        text_buffer_append(buffer, rule->target_name);
        text_buffer_append_char(buffer, ')');
    } else if (rule->kind == RULE_PRE) {
        text_buffer_append(buffer, "(PRE ");
        append_reassembly_text(buffer, &rule->text);
        text_buffer_append(buffer, " (=");
        text_buffer_append(buffer, rule->target_name);
        text_buffer_append(buffer, "))");
    } else {
        append_reassembly_text(buffer, &rule->text);
    }
}

/* Emits "label" + detail text as one trace line. */
static void trace_labelled_words(const ElizaEngine *engine, const char *label, const WordList *words)
{
    char line[ELIZA_MAX_TRACE_LINE];
    TextBuffer buffer;

    if (!tracing_is_on(engine)) {
        return;
    }
    text_buffer_init(&buffer, line, sizeof(line));
    text_buffer_append(&buffer, label);
    append_word_list(&buffer, words);
    emit_trace(engine, line);
}

static void trace_message(const ElizaEngine *engine, const char *message, const char *detail)
{
    char line[ELIZA_MAX_TRACE_LINE];
    TextBuffer buffer;

    if (!tracing_is_on(engine)) {
        return;
    }
    text_buffer_init(&buffer, line, sizeof(line));
    text_buffer_append(&buffer, message);
    text_buffer_append(&buffer, detail);
    emit_trace(engine, line);
}

static void trace_keystack(const ElizaEngine *engine, const KeyStack *stack)
{
    char line[ELIZA_MAX_TRACE_LINE];
    TextBuffer buffer;
    int entry_index;

    if (!tracing_is_on(engine)) {
        return;
    }
    text_buffer_init(&buffer, line, sizeof(line));
    text_buffer_append(&buffer, "keystack (top first): ");
    if (stack->count == 0) {
        text_buffer_append(&buffer, "(empty)");
    }
    for (entry_index = 0; entry_index < stack->count; entry_index++) {
        if (entry_index > 0) {
            text_buffer_append(&buffer, ", ");
        }
        text_buffer_append(&buffer, stack->entries[entry_index]->word);
        text_buffer_append(&buffer, " (rank ");
        text_buffer_append_number(&buffer, stack->entries[entry_index]->rank);
        text_buffer_append_char(&buffer, ')');
    }
    emit_trace(engine, line);
}

static void trace_match(const ElizaEngine *engine, int decomposition_number, const Decomposition *decomposition, const WordList *text, const PartRange *ranges)
{
    char line[ELIZA_MAX_TRACE_LINE];
    TextBuffer buffer;
    int part_index;

    if (!tracing_is_on(engine)) {
        return;
    }
    text_buffer_init(&buffer, line, sizeof(line));
    text_buffer_append(&buffer, "decomposition ");
    text_buffer_append_number(&buffer, decomposition_number);
    text_buffer_append(&buffer, " matched: ");
    append_pattern(&buffer, &decomposition->pattern);
    emit_trace(engine, line);

    text_buffer_init(&buffer, line, sizeof(line));
    text_buffer_append(&buffer, "parts:");
    for (part_index = 0; part_index < decomposition->pattern.element_count; part_index++) {
        text_buffer_append_char(&buffer, ' ');
        text_buffer_append_number(&buffer, part_index + 1);
        text_buffer_append(&buffer, "=\"");
        append_word_range(&buffer, text, &ranges[part_index]);
        text_buffer_append_char(&buffer, '"');
    }
    emit_trace(engine, line);
}

static void trace_rule_choice(const ElizaEngine *engine, int rule_number, const Decomposition *decomposition, const ReassemblyRule *rule)
{
    char line[ELIZA_MAX_TRACE_LINE];
    TextBuffer buffer;

    if (!tracing_is_on(engine)) {
        return;
    }
    text_buffer_init(&buffer, line, sizeof(line));
    text_buffer_append(&buffer, "reassembly rule ");
    text_buffer_append_number(&buffer, rule_number);
    text_buffer_append(&buffer, " of ");
    text_buffer_append_number(&buffer, decomposition->rule_count);
    text_buffer_append(&buffer, ": ");
    append_reassembly_rule(&buffer, rule);
    emit_trace(engine, line);
}

/* ------------------------------------------------------------------ */
/* Word lists                                                           */
/* ------------------------------------------------------------------ */

static void word_list_append(WordList *list, const char *text)
{
    size_t length;
    Word *new_word;

    if (list->count >= ELIZA_MAX_WORDS) {
        return;
    }
    length = strlen(text);
    if (length > ELIZA_MAX_WORD_LENGTH) {
        length = ELIZA_MAX_WORD_LENGTH;
    }
    new_word = &list->words[list->count];
    memcpy(new_word->text, text, length);
    new_word->text[length] = '\0';
    list->count = list->count + 1;
}

/* Splits a phrase on spaces and appends each word. */
static void word_list_append_phrase(WordList *list, const char *phrase)
{
    char word_text[ELIZA_WORD_BUFFER_SIZE];
    size_t word_length = 0;
    size_t index;

    for (index = 0; ; index++) {
        char character = phrase[index];

        if (character != ' ' && character != '\0') {
            if (word_length < ELIZA_MAX_WORD_LENGTH) {
                word_text[word_length] = character;
                word_length = word_length + 1;
            }
            continue;
        }
        if (word_length > 0) {
            word_text[word_length] = '\0';
            word_list_append(list, word_text);
            word_length = 0;
        }
        if (character == '\0') {
            break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Keyword lookup                                                       */
/* ------------------------------------------------------------------ */

Keyword *eliza_find_keyword(const ElizaEngine *engine, const char *word_text)
{
    int keyword_index;

    for (keyword_index = 0; keyword_index < engine->keyword_count; keyword_index++) {
        Keyword *keyword = engine->keywords[keyword_index];

        if (strcmp(keyword->word, word_text) == 0) {
            return keyword;
        }
    }
    return NULL;
}

static int keyword_has_tag(const Keyword *keyword, const char *tag_name)
{
    int tag_index;

    for (tag_index = 0; tag_index < keyword->tag_count; tag_index++) {
        if (strcmp(keyword->tags[tag_index], tag_name) == 0) {
            return 1;
        }
    }
    return 0;
}

/* Entries that only carry a substitution or tags (like ME = YOU, or
 * THINK DLIST(/BELIEF)) are never put on the keystack. */
static int keyword_has_rules(const Keyword *keyword)
{
    if (keyword->decomposition_count > 0) {
        return 1;
    }
    return keyword->link_target != NULL;
}

/* ------------------------------------------------------------------ */
/* Step 1: split the input into words and delimiters                    */
/* ------------------------------------------------------------------ */

static void token_list_add(TokenList *tokens, int is_delimiter, const char *text)
{
    Token *new_token;

    if (tokens->count >= ELIZA_MAX_TOKENS) {
        return;
    }
    new_token = &tokens->tokens[tokens->count];
    new_token->is_delimiter = is_delimiter;
    strcpy(new_token->text, text);
    tokens->count = tokens->count + 1;
}

static void flush_current_word(TokenList *tokens, char *current_word, size_t *current_length)
{
    if (*current_length == 0) {
        return;
    }
    current_word[*current_length] = '\0';
    token_list_add(tokens, 0, current_word);
    *current_length = 0;
}

static int is_delimiter_character(char character)
{
    return strchr(DELIMITER_CHARACTERS, character) != NULL;
}

/* Letters and digits make words. An apostrophe stays inside a word
 * (DON'T, I'M) but is otherwise a separator. Every other character
 * separates words. Input beyond ELIZA_MAX_INPUT_CHARS is ignored and
 * words beyond ELIZA_MAX_WORD_LENGTH are cut off. */
static void tokenize_input(const char *input, TokenList *tokens)
{
    char current_word[ELIZA_WORD_BUFFER_SIZE];
    size_t current_length = 0;
    size_t input_length = strlen(input);
    size_t index;

    tokens->count = 0;
    if (input_length > ELIZA_MAX_INPUT_CHARS) {
        input_length = ELIZA_MAX_INPUT_CHARS;
    }
    for (index = 0; index < input_length; index++) {
        unsigned char character = (unsigned char)input[index];
        int next_is_alphanumeric = 0;

        if (index + 1 < input_length) {
            next_is_alphanumeric = isalnum((unsigned char)input[index + 1]) != 0;
        }
        if (isalnum(character)) {
            if (current_length < ELIZA_MAX_WORD_LENGTH) {
                current_word[current_length] = (char)toupper(character);
                current_length = current_length + 1;
            }
        } else if (character == '\'' && current_length > 0 && next_is_alphanumeric) {
            if (current_length < ELIZA_MAX_WORD_LENGTH) {
                current_word[current_length] = '\'';
                current_length = current_length + 1;
            }
        } else {
            flush_current_word(tokens, current_word, &current_length);
            if (is_delimiter_character((char)character)) {
                char delimiter_text[2];

                delimiter_text[0] = (char)character;
                delimiter_text[1] = '\0';
                token_list_add(tokens, 1, delimiter_text);
            }
        }
    }
    flush_current_word(tokens, current_word, &current_length);
}

/* ------------------------------------------------------------------ */
/* Step 2: scan for keywords, substitute, build the keystack            */
/* ------------------------------------------------------------------ */

static int keystack_contains(const KeyStack *stack, const Keyword *keyword)
{
    int entry_index;

    for (entry_index = 0; entry_index < stack->count; entry_index++) {
        if (stack->entries[entry_index] == keyword) {
            return 1;
        }
    }
    return 0;
}

/* Higher rank goes nearer the top. Among equal ranks the keyword found
 * first stays above the later ones. [1966] */
static void keystack_insert(KeyStack *stack, Keyword *keyword)
{
    int insert_position = stack->count;
    int entry_index;

    if (keystack_contains(stack, keyword) || stack->count >= ELIZA_MAX_KEYSTACK) {
        return;
    }
    for (entry_index = 0; entry_index < stack->count; entry_index++) {
        if (stack->entries[entry_index]->rank < keyword->rank) {
            insert_position = entry_index;
            break;
        }
    }
    for (entry_index = stack->count; entry_index > insert_position; entry_index--) {
        stack->entries[entry_index] = stack->entries[entry_index - 1];
    }
    stack->entries[insert_position] = keyword;
    stack->count = stack->count + 1;
}

static int token_ends_clause(const Token *token)
{
    if (token->is_delimiter) {
        return 1;
    }
    return strcmp(token->text, ELIZA_DELIMITER_WORD) == 0;
}

/* [1966] Delimiter rule: when a delimiter is reached and a keyword has
 * already been found, the rest of the input is ignored. If no keyword
 * has been found yet, the text before the delimiter is thrown away and
 * scanning goes on with what follows. */
static void scan_tokens(const ElizaEngine *engine, const TokenList *tokens, WordList *text, KeyStack *stack,
                        int keep_whole_input)
{
    int token_index;

    text->count = 0;
    stack->count = 0;
    for (token_index = 0; token_index < tokens->count; token_index++) {
        const Token *token = &tokens->tokens[token_index];
        Keyword *keyword;

        if (token_ends_clause(token)) {
            if (keep_whole_input) {
                /* ROUTER hook: the delimiter rule is off, the input stays whole. */
                continue;
            }
            if (stack->count > 0) {
                trace_message(engine, "delimiter after a keyword: rest of input ignored: ", token->text);
                return;
            }
            trace_labelled_words(engine, "delimiter before any keyword: discarded: ", text);
            text->count = 0;
            continue;
        }
        keyword = eliza_find_keyword(engine, token->text);
        if (keyword == NULL) {
            word_list_append(text, token->text);
            continue;
        }
        if (keyword->substitution != NULL) {
            word_list_append(text, keyword->substitution);
        } else {
            word_list_append(text, token->text);
        }
        if (keyword_has_rules(keyword)) {
            keystack_insert(stack, keyword);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Step 3: decomposition matching                                       */
/* ------------------------------------------------------------------ */

/* ROUTER hook: a word tagged for this reply only. */
static int word_has_turn_tag(const ElizaEngine *engine, const char *word_text, const char *tag_name)
{
    int tag_index;

    for (tag_index = 0; tag_index < engine->turn_tags.count; tag_index++) {
        int same_word = strcmp(engine->turn_tags.words[tag_index], word_text) == 0;
        int same_tag = strcmp(engine->turn_tags.tag_names[tag_index], tag_name) == 0;

        if (same_word && same_tag) {
            return 1;
        }
    }
    return 0;
}

static int word_matches_element(const ElizaEngine *engine, const PatternElement *element, const char *word_text)
{
    int choice_index;

    if (element->kind == ELEMENT_WORD_CHOICE) {
        for (choice_index = 0; choice_index < element->choice_count; choice_index++) {
            if (strcmp(element->choices[choice_index], word_text) == 0) {
                return 1;
            }
        }
        /* ROUTER hook: a word tagged with one member of a word set fits the set. */
        if (element->choice_count > 1) {
            for (choice_index = 0; choice_index < element->choice_count; choice_index++) {
                if (word_has_turn_tag(engine, word_text, element->choices[choice_index])) {
                    return 1;
                }
            }
        }
        return 0;
    }
    if (element->kind == ELEMENT_TAG) {
        Keyword *word_entry;

        if (word_has_turn_tag(engine, word_text, element->tag_name)) {
            return 1;
        }
        word_entry = eliza_find_keyword(engine, word_text);
        if (word_entry == NULL) {
            return 0;
        }
        return keyword_has_tag(word_entry, element->tag_name);
    }
    return 0;
}

static int match_from_element(const ElizaEngine *engine, const Pattern *pattern, int element_index, const WordList *text, int word_index, PartRange *ranges)
{
    const PatternElement *element;
    int remaining_words = text->count - word_index;
    int length;

    if (element_index == pattern->element_count) {
        return word_index == text->count;
    }
    element = &pattern->elements[element_index];
    ranges[element_index].first_word = word_index;

    if (element->kind == ELEMENT_ANY_WORDS) {
        /* Shortest match first, then try longer ones. */
        for (length = 0; length <= remaining_words; length++) {
            ranges[element_index].word_count = length;
            if (match_from_element(engine, pattern, element_index + 1, text, word_index + length, ranges)) {
                return 1;
            }
        }
        return 0;
    }
    if (element->kind == ELEMENT_EXACT_COUNT) {
        if (element->word_count_required > remaining_words) {
            return 0;
        }
        ranges[element_index].word_count = element->word_count_required;
        return match_from_element(engine, pattern, element_index + 1, text, word_index + element->word_count_required, ranges);
    }
    if (remaining_words < 1) {
        return 0;
    }
    if (!word_matches_element(engine, element, text->words[word_index].text)) {
        return 0;
    }
    ranges[element_index].word_count = 1;
    return match_from_element(engine, pattern, element_index + 1, text, word_index + 1, ranges);
}

static int match_pattern(const ElizaEngine *engine, const Pattern *pattern, const WordList *text, PartRange *ranges)
{
    return match_from_element(engine, pattern, 0, text, 0, ranges);
}

/* ------------------------------------------------------------------ */
/* Step 4: reassembly                                                   */
/* ------------------------------------------------------------------ */

static void reassemble_text(const ReassemblyText *recipe, const WordList *source_text, const PartRange *ranges, WordList *result)
{
    int element_index;
    int offset;

    result->count = 0;
    for (element_index = 0; element_index < recipe->element_count; element_index++) {
        const ReassemblyElement *element = &recipe->elements[element_index];

        if (!element->is_reference) {
            word_list_append(result, element->literal_word);
            continue;
        }
        {
            const PartRange *range = &ranges[element->part_number - 1];

            for (offset = 0; offset < range->word_count; offset++) {
                word_list_append(result, source_text->words[range->first_word + offset].text);
            }
        }
    }
}

/* Follows a whole-entry link such as (HOW (=WHAT)) to the keyword that
 * owns the rules. Returns NULL when links loop. */
static Keyword *find_rules_owner(Keyword *keyword)
{
    Keyword *owner = keyword;
    int depth;

    for (depth = 0; depth < ELIZA_MAX_LINK_DEPTH; depth++) {
        if (owner->decomposition_count > 0 || owner->link_target == NULL) {
            return owner;
        }
        owner = owner->link_target;
    }
    return NULL;
}

static ApplyOutcome apply_keyword(ElizaEngine *engine, Keyword *keyword, const WordList *text, WordList *reply, int link_depth);

/* ROUTER hook: asks the active filter about one decomposition. */
static int filter_allows(const ElizaEngine *engine, const Keyword *keyword, const Decomposition *decomposition)
{
    char pattern_text[ELIZA_FORCED_PATTERN_SIZE];
    TextBuffer buffer;

    text_buffer_init(&buffer, pattern_text, sizeof(pattern_text));
    append_pattern(&buffer, &decomposition->pattern);
    return engine->active_filter(keyword->word, pattern_text, engine->active_filter_data);
}

static void remember_forced_match(ElizaEngine *engine, const Keyword *keyword, const Decomposition *decomposition)
{
    TextBuffer buffer;

    if (engine->active_match == NULL) {
        return;
    }
    text_buffer_init(&buffer, engine->active_match->keyword, sizeof(engine->active_match->keyword));
    text_buffer_append(&buffer, keyword->word);
    text_buffer_init(&buffer, engine->active_match->pattern, sizeof(engine->active_match->pattern));
    append_pattern(&buffer, &decomposition->pattern);
}

static ApplyOutcome apply_chosen_rule(ElizaEngine *engine, const ReassemblyRule *rule, const WordList *text, const PartRange *ranges, WordList *reply, int link_depth)
{
    WordList rebuilt_text;

    if (rule->kind == RULE_TEXT) {
        reassemble_text(&rule->text, text, ranges, reply);
        return APPLY_REPLIED;
    }
    if (rule->kind == RULE_NEWKEY) {
        trace_message(engine, "NEWKEY: trying the next keyword on the keystack", "");
        return APPLY_NO_REPLY;
    }
    if (rule->kind == RULE_LINK) {
        trace_message(engine, "link: using the rules of ", rule->target->word);
        return apply_keyword(engine, rule->target, text, reply, link_depth + 1);
    }
    /* RULE_PRE: rebuild the text, then let another keyword answer it. */
    reassemble_text(&rule->text, text, ranges, &rebuilt_text);
    trace_labelled_words(engine, "PRE: rebuilt text: ", &rebuilt_text);
    trace_message(engine, "PRE: now using the rules of ", rule->target->word);
    return apply_keyword(engine, rule->target, &rebuilt_text, reply, link_depth + 1);
}

/* [1966] Rules for one pattern are used in order, one per use, and then
 * start again from the first. */
static ApplyOutcome apply_matched_decomposition(ElizaEngine *engine, Decomposition *decomposition, const WordList *text, const PartRange *ranges, WordList *reply, int link_depth)
{
    int rule_index = decomposition->next_rule_index;
    const ReassemblyRule *rule = &decomposition->rules[rule_index];

    trace_rule_choice(engine, rule_index + 1, decomposition, rule);
    decomposition->next_rule_index = (rule_index + 1) % decomposition->rule_count;
    return apply_chosen_rule(engine, rule, text, ranges, reply, link_depth);
}

static ApplyOutcome apply_keyword(ElizaEngine *engine, Keyword *keyword, const WordList *text, WordList *reply, int link_depth)
{
    Keyword *rules_owner;
    int decomposition_index;
    /* The filter only governs the keyword being tried, not the keywords a
     * link or PRE hands over to. */
    int filter_is_active_here = engine->active_filter != NULL && link_depth == 0;

    if (link_depth > ELIZA_MAX_LINK_DEPTH) {
        trace_message(engine, "links nest too deeply, giving up on ", keyword->word);
        return APPLY_NO_REPLY;
    }
    rules_owner = find_rules_owner(keyword);
    if (rules_owner == NULL) {
        trace_message(engine, "links loop, giving up on ", keyword->word);
        return APPLY_NO_REPLY;
    }
    if (rules_owner != keyword) {
        trace_message(engine, "entry link: using the rules of ", rules_owner->word);
    }
    for (decomposition_index = 0; decomposition_index < rules_owner->decomposition_count; decomposition_index++) {
        Decomposition *decomposition = &rules_owner->decompositions[decomposition_index];
        PartRange ranges[ELIZA_MAX_PATTERN_ELEMENTS];

        if (filter_is_active_here && !filter_allows(engine, keyword, decomposition)) {
            continue;
        }
        if (!match_pattern(engine, &decomposition->pattern, text, ranges)) {
            continue;
        }
        trace_match(engine, decomposition_index + 1, decomposition, text, ranges);
        if (filter_is_active_here) {
            remember_forced_match(engine, keyword, decomposition);
        }
        return apply_matched_decomposition(engine, decomposition, text, ranges, reply, link_depth);
    }
    trace_message(engine, "no decomposition pattern matched for ", rules_owner->word);
    return APPLY_NO_REPLY;
}

/* ------------------------------------------------------------------ */
/* Step 5: memory                                                       */
/* ------------------------------------------------------------------ */

static unsigned long hash_word(const char *word_text)
{
    unsigned long hash_value = HASH_OFFSET_BASIS;
    size_t index;

    for (index = 0; word_text[index] != '\0'; index++) {
        unsigned long character_value = (unsigned char)word_text[index];

        hash_value = hash_value ^ character_value;
        hash_value = (hash_value * HASH_PRIME) & HASH_32_BIT_MASK;
    }
    return hash_value;
}

/* [1966] While the memory keyword (MY in DOCTOR) is being answered, one
 * of the script's memory rules, picked by hashing the last word of the
 * text, is applied to the text and the result is queued for later. */
static void record_memory(ElizaEngine *engine, const Keyword *keyword, const WordList *text)
{
    unsigned long hash_value;
    int rule_slot;
    const MemoryRule *memory_rule;
    PartRange ranges[ELIZA_MAX_PATTERN_ELEMENTS];

    if (keyword != engine->memory_keyword || engine->memory_rule_count == 0 || text->count == 0) {
        return;
    }
    hash_value = hash_word(text->words[text->count - 1].text);
    rule_slot = (int)(hash_value % (unsigned long)engine->memory_rule_count);
    memory_rule = &engine->memory_rules[rule_slot];
    if (!match_pattern(engine, &memory_rule->pattern, text, ranges)) {
        trace_message(engine, "memory: the chosen memory rule does not fit this text", "");
        return;
    }
    if (engine->memory_count >= ELIZA_MEMORY_QUEUE_SIZE) {
        trace_message(engine, "memory: queue is full, nothing recorded", "");
        return;
    }
    reassemble_text(&memory_rule->text, text, ranges, &engine->memory_queue[engine->memory_count]);
    engine->memory_count = engine->memory_count + 1;
    trace_labelled_words(engine, "memory: recorded for later: ", &engine->memory_queue[engine->memory_count - 1]);
}

static void remove_oldest_memory(ElizaEngine *engine)
{
    int queue_index;

    for (queue_index = 1; queue_index < engine->memory_count; queue_index++) {
        engine->memory_queue[queue_index - 1] = engine->memory_queue[queue_index];
    }
    engine->memory_count = engine->memory_count - 1;
}

/* LIMIT cycles 1, 2, 3, 4, 1, ... once per input. [1966] */
static void advance_limit_counter(ElizaEngine *engine)
{
    if (engine->limit_counter >= ELIZA_LIMIT_MAXIMUM) {
        engine->limit_counter = 1;
    } else {
        engine->limit_counter = engine->limit_counter + 1;
    }
}

/* [1966] With no usable keyword, a queued memory is spoken when LIMIT
 * has reached its recall value; otherwise the NONE rules answer. */
static void reply_without_keyword(ElizaEngine *engine, const WordList *text, WordList *reply)
{
    char limit_text[16];

    sprintf(limit_text, "%d", engine->limit_counter);
    trace_message(engine, "no keyword gave a reply; LIMIT = ", limit_text);

    if (engine->limit_counter == ELIZA_MEMORY_RECALL_LIMIT && engine->memory_count > 0) {
        *reply = engine->memory_queue[0];
        remove_oldest_memory(engine);
        trace_labelled_words(engine, "using the oldest memory: ", reply);
        return;
    }
    if (engine->none_keyword != NULL) {
        ApplyOutcome none_outcome = apply_keyword(engine, engine->none_keyword, text, reply, 0);

        if (none_outcome == APPLY_REPLIED) {
            return;
        }
    }
    reply->count = 0;
    word_list_append_phrase(reply, ELIZA_DEFAULT_REPLY);
    trace_message(engine, "script has no usable NONE rule; using the built-in reply", "");
}

/* ------------------------------------------------------------------ */
/* Public interface                                                     */
/* ------------------------------------------------------------------ */

/* ROUTER hook: the keystack becomes the one named keyword, whether or not
 * the input holds it. An unknown keyword, or one with no rules, leaves the
 * keystack empty so that nothing answers. */
static void force_keystack(const ElizaEngine *engine, const char *keyword_name, KeyStack *stack)
{
    Keyword *keyword = eliza_find_keyword(engine, keyword_name);

    stack->count = 0;
    if (keyword == NULL || !keyword_has_rules(keyword)) {
        return;
    }
    keystack_insert(stack, keyword);
}

static int try_keystack(ElizaEngine *engine, const KeyStack *stack, const WordList *text, WordList *reply)
{
    int entry_index;

    for (entry_index = 0; entry_index < stack->count; entry_index++) {
        Keyword *keyword = stack->entries[entry_index];
        ApplyOutcome outcome;

        trace_message(engine, "trying keyword ", keyword->word);
        if (engine->active_filter == NULL) {
            record_memory(engine, keyword, text);
        }
        outcome = apply_keyword(engine, keyword, text, reply, 0);
        if (outcome == APPLY_REPLIED) {
            return 1;
        }
    }
    return 0;
}

static void join_reply(const WordList *reply, char *output, size_t output_size)
{
    TextBuffer buffer;

    text_buffer_init(&buffer, output, output_size);
    append_word_list(&buffer, reply);
}

/* The shared body of eliza_respond and eliza_respond_restricted. With a
 * filter the run is restricted. Returns 1 when a reply was produced. */
static int respond_with_filter(ElizaEngine *engine,
                               const char *input,
                               const ElizaRestrictedOptions *options,
                               ElizaDecompositionFilter filter,
                               void *filter_data,
                               char *output,
                               size_t output_size,
                               ElizaForcedMatch *match)
{
    TokenList tokens;
    WordList text;
    WordList reply;
    KeyStack stack;
    int keyword_replied;
    int restricted = filter != NULL;
    int keep_whole_input = 0;
    const char *forced_keyword_name = NULL;
    ElizaState *saved_state = NULL;

    if (engine == NULL || input == NULL || output == NULL || output_size == 0) {
        return 0;
    }
    output[0] = '\0';
    if (options != NULL) {
        keep_whole_input = options->keep_whole_input;
        forced_keyword_name = options->forced_keyword;
    }
    if (restricted) {
        saved_state = eliza_state_save(engine);
        if (saved_state == NULL) {
            return 0;
        }
        engine->active_filter = filter;
        engine->active_filter_data = filter_data;
        engine->active_match = match;
    }
    advance_limit_counter(engine);
    trace_message(engine, "input: ", input);

    tokenize_input(input, &tokens);
    scan_tokens(engine, &tokens, &text, &stack, keep_whole_input);
    if (forced_keyword_name != NULL) {
        force_keystack(engine, forced_keyword_name, &stack);
    }
    trace_labelled_words(engine, "text after substitutions: ", &text);
    trace_keystack(engine, &stack);

    reply.count = 0;
    keyword_replied = try_keystack(engine, &stack, &text, &reply);
    if (restricted) {
        engine->active_filter = NULL;
        engine->active_filter_data = NULL;
        engine->active_match = NULL;
        if (!keyword_replied) {
            eliza_state_restore(engine, saved_state);
            eliza_state_free(saved_state);
            return 0;
        }
        eliza_state_free(saved_state);
    } else if (!keyword_replied) {
        reply_without_keyword(engine, &text, &reply);
    }
    trace_labelled_words(engine, "reply: ", &reply);
    join_reply(&reply, output, output_size);
    engine->turn_tags.count = 0;
    return 1;
}

int eliza_respond(ElizaEngine *engine, const char *input, char *output, size_t output_size)
{
    return respond_with_filter(engine, input, NULL, NULL, NULL, output, output_size, NULL);
}

int eliza_respond_restricted(ElizaEngine *engine,
                             const char *input,
                             ElizaDecompositionFilter filter,
                             void *filter_data,
                             char *output,
                             size_t output_size,
                             ElizaForcedMatch *match)
{
    if (filter == NULL) {
        return 0;
    }
    return respond_with_filter(engine, input, NULL, filter, filter_data, output, output_size, match);
}

int eliza_respond_restricted_with_options(ElizaEngine *engine,
                                          const char *input,
                                          const ElizaRestrictedOptions *options,
                                          ElizaDecompositionFilter filter,
                                          void *filter_data,
                                          char *output,
                                          size_t output_size,
                                          ElizaForcedMatch *match)
{
    if (filter == NULL) {
        return 0;
    }
    return respond_with_filter(engine, input, options, filter, filter_data, output, output_size, match);
}

/* ------------------------------------------------------------------ */
/* Turn tags and saved state (ROUTER hooks)                             */
/* ------------------------------------------------------------------ */

static void copy_into_word_buffer(char *destination, size_t destination_size, const char *source)
{
    size_t copy_length = strlen(source);

    if (copy_length >= destination_size) {
        copy_length = destination_size - 1;
    }
    memcpy(destination, source, copy_length);
    destination[copy_length] = '\0';
}

int eliza_set_turn_tag(ElizaEngine *engine, const char *word, const char *tag_name)
{
    int slot;

    if (engine == NULL || word == NULL || tag_name == NULL || word[0] == '\0' || tag_name[0] == '\0') {
        return 0;
    }
    if (engine->turn_tags.count >= ELIZA_MAX_TURN_TAGS) {
        return 0;
    }
    slot = engine->turn_tags.count;
    copy_into_word_buffer(engine->turn_tags.words[slot], ELIZA_WORD_BUFFER_SIZE, word);
    copy_into_word_buffer(engine->turn_tags.tag_names[slot], ELIZA_WORD_BUFFER_SIZE, tag_name);
    uppercase_in_place(engine->turn_tags.words[slot]);
    uppercase_in_place(engine->turn_tags.tag_names[slot]);
    engine->turn_tags.count = slot + 1;
    return 1;
}

void eliza_clear_turn_tags(ElizaEngine *engine)
{
    if (engine != NULL) {
        engine->turn_tags.count = 0;
    }
}

int eliza_input_words(const ElizaEngine *engine, const char *input, ElizaInputWord *words, int capacity)
{
    TokenList tokens;
    int token_index;
    int word_count = 0;

    if (engine == NULL || input == NULL || words == NULL || capacity <= 0) {
        return 0;
    }
    tokenize_input(input, &tokens);
    for (token_index = 0; token_index < tokens.count && word_count < capacity; token_index++) {
        const Token *token = &tokens.tokens[token_index];
        const Keyword *keyword;
        ElizaInputWord *word;

        if (token->is_delimiter) {
            continue;
        }
        word = &words[word_count];
        copy_into_word_buffer(word->original, ELIZA_INPUT_WORD_SIZE, token->text);
        copy_into_word_buffer(word->matched, ELIZA_INPUT_WORD_SIZE, token->text);
        word->is_rule_keyword = 0;
        keyword = eliza_find_keyword(engine, token->text);
        if (keyword != NULL) {
            if (keyword->substitution != NULL) {
                copy_into_word_buffer(word->matched, ELIZA_INPUT_WORD_SIZE, keyword->substitution);
            }
            word->is_rule_keyword = keyword_has_rules(keyword);
        }
        word_count = word_count + 1;
    }
    return word_count;
}

void eliza_visit_decompositions(const ElizaEngine *engine, ElizaDecompositionVisitor visitor, void *user_data)
{
    int keyword_index;

    if (engine == NULL || visitor == NULL) {
        return;
    }
    for (keyword_index = 0; keyword_index < engine->keyword_count; keyword_index++) {
        const Keyword *keyword = engine->keywords[keyword_index];
        int decomposition_index;

        for (decomposition_index = 0; decomposition_index < keyword->decomposition_count; decomposition_index++) {
            char pattern_text[ELIZA_FORCED_PATTERN_SIZE];
            TextBuffer buffer;

            text_buffer_init(&buffer, pattern_text, sizeof(pattern_text));
            append_pattern(&buffer, &keyword->decompositions[decomposition_index].pattern);
            visitor(keyword->word, pattern_text, user_data);
        }
    }
}

int eliza_word_has_tag(const ElizaEngine *engine, const char *word, const char *tag_name)
{
    const Keyword *entry;

    if (engine == NULL || word == NULL || tag_name == NULL) {
        return 0;
    }
    entry = eliza_find_keyword(engine, word);
    if (entry == NULL) {
        return 0;
    }
    return keyword_has_tag(entry, tag_name);
}

struct ElizaState {
    int limit_counter;
    int memory_count;
    WordList memory_queue[ELIZA_MEMORY_QUEUE_SIZE];
    TurnTags turn_tags;
    int *next_rule_indices;
    int decomposition_count;
};

static int count_decompositions(const Keyword *keyword)
{
    if (keyword == NULL) {
        return 0;
    }
    return keyword->decomposition_count;
}

static int total_decomposition_count(const ElizaEngine *engine)
{
    int total = count_decompositions(engine->none_keyword);
    int keyword_index;

    for (keyword_index = 0; keyword_index < engine->keyword_count; keyword_index++) {
        total = total + count_decompositions(engine->keywords[keyword_index]);
    }
    return total;
}

/* Visits every decomposition in one fixed order: the keywords in script
 * order, then the NONE keyword. When to_state is 1 the indices are copied
 * from the engine into indices, otherwise back. */
static void copy_rule_indices(ElizaEngine *engine, int *indices, int to_state)
{
    int position = 0;
    int keyword_index;
    int decomposition_index;

    for (keyword_index = 0; keyword_index <= engine->keyword_count; keyword_index++) {
        Keyword *keyword = NULL;

        if (keyword_index < engine->keyword_count) {
            keyword = engine->keywords[keyword_index];
        } else {
            keyword = engine->none_keyword;
        }
        for (decomposition_index = 0; decomposition_index < count_decompositions(keyword); decomposition_index++) {
            Decomposition *decomposition = &keyword->decompositions[decomposition_index];

            if (to_state) {
                indices[position] = decomposition->next_rule_index;
            } else {
                decomposition->next_rule_index = indices[position];
            }
            position++;
        }
    }
}

ElizaState *eliza_state_save(const ElizaEngine *engine)
{
    ElizaState *state;
    int decomposition_total;
    size_t index_bytes;

    if (engine == NULL) {
        return NULL;
    }
    state = (ElizaState *)malloc(sizeof(ElizaState));
    if (state == NULL) {
        return NULL;
    }
    decomposition_total = total_decomposition_count(engine);
    index_bytes = ((size_t)decomposition_total + 1) * sizeof(int);
    state->next_rule_indices = (int *)malloc(index_bytes);
    if (state->next_rule_indices == NULL) {
        free(state);
        return NULL;
    }
    state->decomposition_count = decomposition_total;
    state->limit_counter = engine->limit_counter;
    state->memory_count = engine->memory_count;
    memcpy(state->memory_queue, engine->memory_queue, sizeof(state->memory_queue));
    state->turn_tags = engine->turn_tags;
    copy_rule_indices((ElizaEngine *)engine, state->next_rule_indices, 1);
    return state;
}

void eliza_state_restore(ElizaEngine *engine, const ElizaState *state)
{
    if (engine == NULL || state == NULL) {
        return;
    }
    if (state->decomposition_count != total_decomposition_count(engine)) {
        return;
    }
    engine->limit_counter = state->limit_counter;
    engine->memory_count = state->memory_count;
    memcpy(engine->memory_queue, state->memory_queue, sizeof(engine->memory_queue));
    engine->turn_tags = state->turn_tags;
    copy_rule_indices(engine, state->next_rule_indices, 0);
}

void eliza_state_free(ElizaState *state)
{
    if (state == NULL) {
        return;
    }
    free(state->next_rule_indices);
    free(state);
}

const char *eliza_opening_line(const ElizaEngine *engine)
{
    return engine->opening_line;
}

const char *eliza_notice(const ElizaEngine *engine)
{
    return engine->notice;
}

void eliza_free(ElizaEngine *engine)
{
    eliza_release_engine(engine);
}
