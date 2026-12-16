#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#include "file_util.h"
#include "router_crisis.h"
#include "router_reply.h"

#define TAB_CHARACTER '\t'
#define MESSAGE_SIZE 320
#define SHOWN_NAME_LENGTH 60
#define FIRST_REPLY_INDEX 0
#define ENGINE_SCRIPT_NAME "script"

#define DETAIL_ELIZA_NO_KEYWORD "no keyword replied (ELIZA's NONE or memory reply)"
#define DETAIL_CRISIS "fixed safety reply"
#define GUARD_SCRIPT_NAME "guard script"
#define CATCH_ALL_PATTERN "(0)"
#define UNDERSCORE_CHARACTER '_'
#define KEYWORD_NAME_SIZE 64

static const char *const STEP_NAMES[REPLY_STEP_COUNT] = {
    "eliza",
    "forced",
    "standin",
    "guard_script",
    "intent_reply",
    "crisis"
};

const char *reply_step_name(ReplyStep step)
{
    if ((int)step < 0 || (int)step >= REPLY_STEP_COUNT) {
        return "unknown";
    }
    return STEP_NAMES[step];
}

/* ------------------------------------------------------------------ */
/* Small helpers                                                        */
/* ------------------------------------------------------------------ */

static void copy_bounded(char *destination, size_t destination_size, const char *source)
{
    size_t copy_length = strlen(source);

    if (copy_length >= destination_size) {
        copy_length = destination_size - 1;
    }
    memcpy(destination, source, copy_length);
    destination[copy_length] = '\0';
}

static char *copy_text(const char *text)
{
    size_t length = strlen(text);
    char *copy = (char *)malloc(length + 1);

    if (copy != NULL) {
        memcpy(copy, text, length + 1);
    }
    return copy;
}

/* ------------------------------------------------------------------ */
/* Reply lists                                                          */
/* ------------------------------------------------------------------ */

static void reply_list_clear(ReplyList *list)
{
    size_t reply_index;

    for (reply_index = 0; reply_index < list->count; reply_index++) {
        free(list->texts[reply_index]);
    }
    free(list->texts);
    list->texts = NULL;
    list->count = 0;
    list->capacity = 0;
    list->next_index = 0;
}

/* Takes a copy of reply_text. Returns 0 when memory runs out. */
static int reply_list_add(ReplyList *list, const char *reply_text)
{
    char *stored_text = copy_text(reply_text);

    if (stored_text == NULL) {
        return 0;
    }
    if (list->count >= list->capacity) {
        size_t new_capacity = list->capacity == 0 ? 4 : list->capacity * 2;
        char **grown_texts = (char **)realloc(list->texts, new_capacity * sizeof(char *));

        if (grown_texts == NULL) {
            free(stored_text);
            return 0;
        }
        list->texts = grown_texts;
        list->capacity = new_capacity;
    }
    list->texts[list->count] = stored_text;
    list->count = list->count + 1;
    return 1;
}

void reply_context_free(ReplyContext *context)
{
    size_t intent_index;

    for (intent_index = 0; intent_index < ROUTER_MAX_INTENTS; intent_index++) {
        reply_list_clear(&context->lists[intent_index]);
    }
    if (context->engine != NULL) {
        eliza_free(context->engine);
        context->engine = NULL;
    }
    if (context->guard_engine != NULL) {
        eliza_free(context->guard_engine);
        context->guard_engine = NULL;
    }
    free(context->guard_script_text);
    context->guard_script_text = NULL;
}

/* ------------------------------------------------------------------ */
/* Reading the reply files                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    ReplyContext *context;
    const char *file_name;
    int is_script_file;
    /* Guard intents whose guard-file replies a script file has replaced. */
    int overridden[ROUTER_MAX_INTENTS];
} ParseState;

static void set_line_error(char *error_text, size_t error_text_size, const char *file_name, int line_number,
                           const char *message)
{
    file_util_set_error(error_text, error_text_size, file_name, line_number, message);
}

/* Checks the intent against the rules of the file it came from and adds the
 * reply. Returns 0 with a message on failure. */
static int add_reply_line(ParseState *state, int line_number, const char *intent_name, const char *reply_text,
                          char *error_text, size_t error_text_size)
{
    ReplyContext *context = state->context;
    char message[MESSAGE_SIZE];
    int intent_index = intent_table_find(context->table, intent_name);
    int intent_is_guard;
    ReplyList *list;

    if (intent_index == NOT_FOUND_INDEX) {
        sprintf(message, "unknown intent \"%.*s\"", SHOWN_NAME_LENGTH, intent_name);
        set_line_error(error_text, error_text_size, state->file_name, line_number, message);
        return 0;
    }
    intent_is_guard = context->table->intents[intent_index].origin == INTENT_ORIGIN_GUARD;
    list = &context->lists[intent_index];
    if (intent_index == context->crisis_index) {
        if (state->is_script_file) {
            set_line_error(error_text, error_text_size, state->file_name, line_number,
                           "crisis may not be in a script replies file: its one fixed reply is in the guard file");
            return 0;
        }
        if (list->count >= 1) {
            set_line_error(error_text, error_text_size, state->file_name, line_number,
                           "crisis must have exactly one reply, found a second one");
            return 0;
        }
    }
    if (!state->is_script_file && !intent_is_guard) {
        sprintf(message, "\"%.*s\" is not a guard intent; its replies belong in the script's file",
                SHOWN_NAME_LENGTH, intent_name);
        set_line_error(error_text, error_text_size, state->file_name, line_number, message);
        return 0;
    }
    if (state->is_script_file && intent_is_guard && !state->overridden[intent_index]) {
        reply_list_clear(list);
        state->overridden[intent_index] = 1;
    }
    if (!reply_list_add(list, reply_text)) {
        set_line_error(error_text, error_text_size, state->file_name, line_number, "out of memory");
        return 0;
    }
    return 1;
}

static int parse_reply_text(ParseState *state, const char *text, char *error_text, size_t error_text_size)
{
    size_t position = 0;
    int line_number = 0;
    char line[FILE_UTIL_LINE_SIZE + 1];

    while (file_util_next_line(text, &position, line, sizeof(line))) {
        char *tab;
        char *reply_text;

        line_number++;
        if (line[0] == '\0' || line[0] == '#') {
            continue;
        }
        tab = strchr(line, TAB_CHARACTER);
        if (tab == NULL) {
            set_line_error(error_text, error_text_size, state->file_name, line_number,
                           "expected intent<TAB>reply");
            return 0;
        }
        *tab = '\0';
        reply_text = tab + 1;
        if (strchr(reply_text, TAB_CHARACTER) != NULL) {
            set_line_error(error_text, error_text_size, state->file_name, line_number,
                           "expected two TAB-separated fields (intent, reply), found more");
            return 0;
        }
        if (reply_text[0] == '\0') {
            set_line_error(error_text, error_text_size, state->file_name, line_number, "the reply is empty");
            return 0;
        }
        if (!add_reply_line(state, line_number, line, reply_text, error_text, error_text_size)) {
            return 0;
        }
    }
    return 1;
}

/* Every intent needs a reply, and crisis exactly one. */
static int check_every_intent_has_a_reply(const ReplyContext *context, const char *guard_file_name,
                                          char *error_text, size_t error_text_size)
{
    size_t intent_index;
    char message[MESSAGE_SIZE];

    for (intent_index = 0; intent_index < context->table->count; intent_index++) {
        if (context->lists[intent_index].count > 0) {
            continue;
        }
        if ((int)intent_index == context->crisis_index) {
            set_line_error(error_text, error_text_size, guard_file_name, 0,
                           "crisis needs exactly one reply, found none");
        } else {
            sprintf(message, "no reply for intent \"%s\"", context->table->intents[intent_index].name);
            set_line_error(error_text, error_text_size, guard_file_name, 0, message);
        }
        return 0;
    }
    return 1;
}

static int start_engine(ReplyContext *context, char *error_text, size_t error_text_size)
{
    if (context->engine != NULL) {
        eliza_free(context->engine);
        context->engine = NULL;
    }
    if (context->baseline == NULL) {
        return 1;
    }
    context->engine = eliza_load_script_from_string(context->baseline->script_text, ENGINE_SCRIPT_NAME,
                                                    error_text, error_text_size);
    return context->engine != NULL;
}

/* The guard script's engine; nothing to do when there is no guard script. */
static int start_guard_engine(ReplyContext *context, const char *guard_script_name, char *error_text,
                              size_t error_text_size)
{
    if (context->guard_engine != NULL) {
        eliza_free(context->guard_engine);
        context->guard_engine = NULL;
    }
    if (context->guard_script_text == NULL) {
        return 1;
    }
    context->guard_engine = eliza_load_script_from_string(context->guard_script_text, guard_script_name,
                                                          error_text, error_text_size);
    return context->guard_engine != NULL;
}

int reply_context_create(ReplyContext *context,
                         const IntentTable *table,
                         const Baseline *baseline,
                         const char *guard_replies_text,
                         const char *guard_file_name,
                         const char *script_replies_text,
                         const char *script_file_name,
                         const char *guard_script_text,
                         const char *guard_script_name,
                         char *error_text,
                         size_t error_text_size)
{
    ParseState state;
    int loaded;

    memset(context, 0, sizeof(*context));
    context->table = table;
    context->baseline = baseline;
    context->crisis_index = intent_table_find(table, CRISIS_INTENT_NAME);

    memset(&state, 0, sizeof(state));
    state.context = context;
    state.file_name = guard_file_name;
    state.is_script_file = 0;
    loaded = parse_reply_text(&state, guard_replies_text, error_text, error_text_size);
    if (loaded && script_replies_text != NULL) {
        state.file_name = script_file_name;
        state.is_script_file = 1;
        loaded = parse_reply_text(&state, script_replies_text, error_text, error_text_size);
    }
    if (loaded) {
        loaded = check_every_intent_has_a_reply(context, guard_file_name, error_text, error_text_size);
    }
    if (loaded) {
        loaded = start_engine(context, error_text, error_text_size);
    }
    if (loaded && guard_script_text != NULL) {
        context->guard_script_text = copy_text(guard_script_text);
        if (context->guard_script_text == NULL) {
            set_line_error(error_text, error_text_size, guard_script_name, 0, "out of memory");
            loaded = 0;
        }
    }
    if (loaded) {
        loaded = start_guard_engine(context, guard_script_name, error_text, error_text_size);
    }
    if (!loaded) {
        reply_context_free(context);
    }
    return loaded;
}

int reply_context_load(ReplyContext *context,
                       const IntentTable *table,
                       const Baseline *baseline,
                       const char *guard_replies_path,
                       const char *script_replies_path,
                       const char *guard_script_path,
                       char *error_text,
                       size_t error_text_size)
{
    char *guard_text = file_util_read_all(guard_replies_path, error_text, error_text_size);
    char *script_text;
    char *guard_script_text = NULL;
    int created;

    if (guard_text == NULL) {
        return 0;
    }
    script_text = file_util_read_all(script_replies_path, error_text, error_text_size);
    if (script_text == NULL) {
        free(guard_text);
        return 0;
    }
    if (guard_script_path != NULL) {
        guard_script_text = file_util_read_all(guard_script_path, error_text, error_text_size);
        if (guard_script_text == NULL) {
            free(guard_text);
            free(script_text);
            return 0;
        }
    }
    created = reply_context_create(context, table, baseline, guard_text, guard_replies_path, script_text,
                                   script_replies_path, guard_script_text, guard_script_path, error_text,
                                   error_text_size);
    free(guard_text);
    free(script_text);
    free(guard_script_text);
    return created;
}

int reply_context_reset(ReplyContext *context, char *error_text, size_t error_text_size)
{
    size_t intent_index;

    for (intent_index = 0; intent_index < context->table->count; intent_index++) {
        context->lists[intent_index].next_index = FIRST_REPLY_INDEX;
    }
    if (!start_engine(context, error_text, error_text_size)) {
        return 0;
    }
    return start_guard_engine(context, GUARD_SCRIPT_NAME, error_text, error_text_size);
}

/* ------------------------------------------------------------------ */
/* The steps                                                            */
/* ------------------------------------------------------------------ */

static void fill_result(ReplyResult *result, ReplyStep step, const char *text, const char *detail)
{
    result->step = step;
    copy_bounded(result->text, sizeof(result->text), text);
    copy_bounded(result->detail, sizeof(result->detail), detail);
}

/* Step 1. Runs the engine as it is; keeps the run only when ELIZA's own
 * keyword and pattern map to the chosen intent, otherwise takes it back so
 * the engine's cycling, LIMIT and MEMORY are as they were. Returns 0 only on
 * an engine failure; *answered says whether the step produced the reply. */
static int try_eliza_as_is(ReplyContext *context, const char *turn_text, size_t intent_index,
                           ReplyResult *result, int *answered, char *error_text, size_t error_text_size)
{
    ElizaState *saved_state = eliza_state_save(context->engine);
    BaselineResult baseline_result;
    char detail[REPLY_DETAIL_SIZE];
    int classified;
    int maps_to_intent;

    *answered = 0;
    if (saved_state == NULL) {
        set_line_error(error_text, error_text_size, "reply", 0, "out of memory");
        return 0;
    }
    classified = baseline_classify_with_engine(context->baseline, context->engine, turn_text, &baseline_result,
                                               error_text, error_text_size);
    if (!classified) {
        eliza_state_restore(context->engine, saved_state);
        eliza_state_free(saved_state);
        return 0;
    }
    maps_to_intent = baseline_result.was_mapped && baseline_result.intent_index == intent_index;
    if (!maps_to_intent) {
        eliza_state_restore(context->engine, saved_state);
        eliza_state_free(saved_state);
        return 1;
    }
    eliza_state_free(saved_state);
    if (baseline_result.keyword[0] == '\0') {
        copy_bounded(detail, sizeof(detail), DETAIL_ELIZA_NO_KEYWORD);
    } else {
        sprintf(detail, "keyword %s, pattern %s", baseline_result.keyword, baseline_result.pattern);
    }
    fill_result(result, REPLY_STEP_ELIZA, baseline_result.reply, detail);
    *answered = 1;
    return 1;
}

typedef struct {
    const Baseline *baseline;
    int intent_index;
} ForcedFilterData;

/* Allows a decomposition only when the map gives it to the wanted intent. */
static int decomposition_belongs_to_intent(const char *keyword_word, const char *pattern_text, void *user_data)
{
    const ForcedFilterData *filter_data = (const ForcedFilterData *)user_data;
    int mapped_intent = baseline_intent_for(filter_data->baseline, keyword_word, pattern_text);

    return mapped_intent == filter_data->intent_index;
}

/* Step 2. Returns 1 when the restricted run produced the reply. */
static int try_forced_keyword(ReplyContext *context, const char *turn_text, size_t intent_index,
                              ReplyResult *result)
{
    ForcedFilterData filter_data;
    ElizaForcedMatch match;
    char reply_text[REPLY_TEXT_SIZE];
    char detail[REPLY_DETAIL_SIZE];
    int replied;

    filter_data.baseline = context->baseline;
    filter_data.intent_index = (int)intent_index;
    replied = eliza_respond_restricted(context->engine, turn_text, decomposition_belongs_to_intent, &filter_data,
                                       reply_text, sizeof(reply_text), &match);
    if (!replied) {
        return 0;
    }
    sprintf(detail, "forced keyword %s, pattern %s", match.keyword, match.pattern);
    fill_result(result, REPLY_STEP_FORCED, reply_text, detail);
    return 1;
}

/* Step 3, the stand-in tag: not built yet, skipped. A later step will give
 * a word that stands in for a tag (STEPDAD for FAMILY) that tag with
 * eliza_set_turn_tag(), run try_forced_keyword again, and keep the user's
 * word in the reply. Returns 1 when it produced the reply. */
static int try_stand_in_tag(ReplyContext *context, const char *turn_text, size_t intent_index, ReplyResult *result)
{
    (void)context;
    (void)turn_text;
    (void)intent_index;
    (void)result;
    return 0;
}

/* The guard script keyword of an intent: uppercase, underscores removed. */
static void guard_keyword_for_intent(const char *intent_name, char *keyword_name, size_t keyword_name_size)
{
    size_t written = 0;
    size_t position;

    for (position = 0; intent_name[position] != '\0' && written + 1 < keyword_name_size; position++) {
        char character = intent_name[position];

        if (character == UNDERSCORE_CHARACTER) {
            continue;
        }
        keyword_name[written] = (char)toupper((unsigned char)character);
        written++;
    }
    keyword_name[written] = '\0';
}

/* Only specific decomposition patterns may answer in the guard script. */
static int pattern_is_not_catch_all(const char *keyword_word, const char *pattern_text, void *user_data)
{
    (void)keyword_word;
    (void)user_data;
    return strcmp(pattern_text, CATCH_ALL_PATTERN) != 0;
}

/* Step 3b. Returns 1 when a specific pattern of the intent's guard keyword
 * produced the reply. */
static int try_guard_script(ReplyContext *context, const char *turn_text, size_t intent_index,
                            ReplyResult *result)
{
    char keyword_name[KEYWORD_NAME_SIZE];
    ElizaRestrictedOptions options;
    ElizaForcedMatch match;
    char reply_text[REPLY_TEXT_SIZE];
    char detail[REPLY_DETAIL_SIZE];
    int replied;

    if (context->guard_engine == NULL) {
        return 0;
    }
    guard_keyword_for_intent(context->table->intents[intent_index].name, keyword_name, sizeof(keyword_name));
    options.forced_keyword = keyword_name;
    options.keep_whole_input = 1;
    replied = eliza_respond_restricted_with_options(context->guard_engine, turn_text, &options,
                                                    pattern_is_not_catch_all, NULL, reply_text,
                                                    sizeof(reply_text), &match);
    if (!replied) {
        return 0;
    }
    sprintf(detail, "guard keyword %s, pattern %s", match.keyword, match.pattern);
    fill_result(result, REPLY_STEP_GUARD_SCRIPT, reply_text, detail);
    return 1;
}

/* Step 4. */
static int use_intent_reply(ReplyContext *context, size_t intent_index, ReplyResult *result)
{
    ReplyList *list = &context->lists[intent_index];
    char detail[REPLY_DETAIL_SIZE];
    size_t chosen_index;

    if (list->count == 0) {
        return 0;
    }
    chosen_index = list->next_index;
    list->next_index = (chosen_index + 1) % list->count;
    sprintf(detail, "reply %lu of %lu for intent %s", (unsigned long)(chosen_index + 1),
            (unsigned long)list->count, context->table->intents[intent_index].name);
    fill_result(result, REPLY_STEP_INTENT_REPLY, list->texts[chosen_index], detail);
    return 1;
}

int router_reply(ReplyContext *context,
                 const char *turn_text,
                 const char *intent_name,
                 ReplyResult *result,
                 char *error_text,
                 size_t error_text_size)
{
    int intent_found = intent_table_find(context->table, intent_name);
    size_t intent_index;
    int has_eliza_keywords;
    int answered = 0;

    memset(result, 0, sizeof(*result));
    if (intent_found == NOT_FOUND_INDEX) {
        char message[MESSAGE_SIZE];

        sprintf(message, "unknown intent \"%.*s\"", SHOWN_NAME_LENGTH, intent_name);
        set_line_error(error_text, error_text_size, "reply", 0, message);
        return 0;
    }
    intent_index = (size_t)intent_found;
    if (intent_found == context->crisis_index) {
        fill_result(result, REPLY_STEP_CRISIS, context->lists[intent_index].texts[FIRST_REPLY_INDEX],
                    DETAIL_CRISIS);
        return 1;
    }
    has_eliza_keywords = context->engine != NULL
                         && context->table->intents[intent_index].origin == INTENT_ORIGIN_SCRIPT;
    if (has_eliza_keywords) {
        if (!try_eliza_as_is(context, turn_text, intent_index, result, &answered, error_text, error_text_size)) {
            return 0;
        }
        if (answered) {
            return 1;
        }
        if (try_forced_keyword(context, turn_text, intent_index, result)) {
            return 1;
        }
        if (try_stand_in_tag(context, turn_text, intent_index, result)) {
            return 1;
        }
    }
    if (context->table->intents[intent_index].origin == INTENT_ORIGIN_GUARD) {
        if (try_guard_script(context, turn_text, intent_index, result)) {
            return 1;
        }
    }
    if (use_intent_reply(context, intent_index, result)) {
        return 1;
    }
    set_line_error(error_text, error_text_size, "reply", 0, "the intent has no reply");
    return 0;
}
