/* The interactive probe. See probe_chat.h. */

#include "probe_chat.h"

#include <errno.h>
#include <string.h>

#include "probe_batch.h"
#include "probe_clarify.h"
#include "probe_report.h"
#include "router_data.h"

#if defined(__unix__) || defined(__APPLE__)
#define PROBE_CHAT_HAS_POSIX 1
#include <sys/stat.h>
#include <unistd.h>
#define STDIN_DESCRIPTOR 0
#define NEW_DIRECTORY_MODE 0777
#else
#define PROBE_CHAT_HAS_POSIX 0
#endif



void probe_chat_defaults(ProbeChatOptions *options)
{
    memset(options, 0, sizeof(*options));
    options->use_standin = 1;
    options->ask_ratio = CLARIFY_RATIO_THRESHOLD;
    options->logs_directory = CHAT_DEFAULT_LOGS_DIRECTORY;
}

int probe_chat_stdin_is_terminal(void)
{
#if PROBE_CHAT_HAS_POSIX
    return isatty(STDIN_DESCRIPTOR) != 0;
#else
    return 0;
#endif
}

void probe_chat_clean_line(char *line)
{
    size_t length;
    size_t start = 0;
    size_t index;

    for (index = 0; line[index] != '\0'; index++) {
        if (line[index] == '\t') {
            line[index] = ' ';
        }
    }
    length = strlen(line);
    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r' || line[length - 1] == ' ')) {
        length--;
    }
    line[length] = '\0';
    while (line[start] == ' ') {
        start++;
    }
    if (start > 0) {
        memmove(line, line + start, length - start + 1);
    }
}

int probe_chat_turn_flags_crisis(const ProbeTurnResult *result)
{
    size_t column_index;

    for (column_index = PROBE_COLUMN_FIRST_MODEL; column_index < PROBE_COLUMN_COUNT; column_index++) {
        if (result->columns[column_index].is_crisis) {
            return 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Test capture                                                         */
/* ------------------------------------------------------------------ */

int probe_chat_test_file_path(const ProbeChatOptions *options,
                              const char *script_name,
                              char *path,
                              size_t path_size)
{
    char folder[PROBE_PATH_SIZE];

    return router_join_path(folder, sizeof(folder), options->logs_directory, script_name)
           && router_join_path(path, path_size, folder, CHAT_TEST_FILE_NAME);
}

/* Makes the folder when it is not there yet (one level). */
static int make_folder(const char *folder, char *error_text, size_t error_text_size)
{
#if PROBE_CHAT_HAS_POSIX
    int made = mkdir(folder, NEW_DIRECTORY_MODE);

    if (made == 0 || errno == EEXIST) {
        return 1;
    }
    sprintf(error_text, "cannot make the folder %.300s", folder);
    (void)error_text_size;
    return 0;
#else
    (void)folder;
    (void)error_text;
    (void)error_text_size;
    return 1;
#endif
}

/* Makes every folder of path: "a/b/c.txt" makes a and a/b. */
static int make_folders_of(const char *path, char *error_text, size_t error_text_size)
{
    char partial[PROBE_PATH_SIZE];
    size_t index;

    if (strlen(path) >= sizeof(partial)) {
        sprintf(error_text, "the path is too long: %.200s", path);
        return 0;
    }
    strcpy(partial, path);
    for (index = 1; partial[index] != '\0'; index++) {
        if (partial[index] == '/') {
            partial[index] = '\0';
            if (!make_folder(partial, error_text, error_text_size)) {
                return 0;
            }
            partial[index] = '/';
        }
    }
    return 1;
}

int probe_chat_save_test_turn(const char *path,
                              const char *text,
                              char *error_text,
                              size_t error_text_size)
{
    return probe_chat_save_labeled_test_turn(path, CHAT_TEST_LABEL, text, error_text, error_text_size);
}

int probe_chat_save_labeled_test_turn(const char *path,
                                      const char *label,
                                      const char *text,
                                      char *error_text,
                                      size_t error_text_size)
{
    FILE *file;
    const char *escape;
    int written;
    int closed;

    if (!make_folders_of(path, error_text, error_text_size)) {
        return 0;
    }
    file = fopen(path, "a");
    if (file == NULL) {
        sprintf(error_text, "cannot append to %.300s", path);
        return 0;
    }
    escape = batch_text_needs_escape(text) ? BATCH_TEXT_ESCAPE : "";
    written = fprintf(file, "%s\t%s\t%s%s\n", label, CHAT_TEST_TAG, escape, text) > 0;
    closed = fclose(file) == 0;
    if (!written || !closed) {
        sprintf(error_text, "cannot write to %.300s", path);
        return 0;
    }
    (void)error_text_size;
    return 1;
}

int probe_chat_crisis_file_path(const ProbeChatOptions *options,
                                const char *script_name,
                                char *path,
                                size_t path_size)
{
    char folder[PROBE_PATH_SIZE];

    return router_join_path(folder, sizeof(folder), options->logs_directory, script_name)
           && router_join_path(path, path_size, folder, CHAT_CRISIS_FILE_NAME);
}

int probe_chat_session_file_path(const ProbeChatOptions *options,
                                 const char *script_name,
                                 time_t when,
                                 char *path,
                                 size_t path_size)
{
    char folder[PROBE_PATH_SIZE];
    char time_text[CHAT_SESSION_TIME_SIZE];
    char file_name[PROBE_PATH_SIZE];
    const struct tm *local_time = localtime(&when);
    size_t time_length = 0;

    if (local_time != NULL) {
        time_length = strftime(time_text, sizeof(time_text), CHAT_SESSION_TIME_FORMAT, local_time);
    }
    if (time_length == 0) {
        strcpy(time_text, CHAT_SESSION_TIME_UNKNOWN);
    }
    sprintf(file_name, "%s%s%s", CHAT_SESSION_FILE_PREFIX, time_text, CHAT_SESSION_FILE_SUFFIX);
    return router_join_path(folder, sizeof(folder), options->logs_directory, script_name)
           && router_join_path(path, path_size, folder, file_name);
}

/* "top pick", "floor" or "term kms": the layer of a rule, as the evidence names it. */
static const char *rule_layer_name(CrisisRule rule)
{
    switch (rule) {
    case CRISIS_RULE_TOP_PICK:
        return "top pick";
    case CRISIS_RULE_FLOOR:
        return "floor";
    case CRISIS_RULE_TERM:
        return "term";
    case CRISIS_RULE_NONE:
    default:
        return "none";
    }
}

/* Appends text to out when it fits (out is always terminated). */
static void append_text(char *out, size_t out_size, const char *text)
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

/* "e5 floor 0.270" for a model whose own layers flagged the turn. */
static void append_flagging_model(char *out, size_t out_size, const char *model_name, const CrisisVerdict *verdict,
                                  int is_first)
{
    char piece[CRISIS_DESCRIPTION_SIZE];

    sprintf(piece, "%s%s %s %.3f", is_first ? "" : ", ", model_name, rule_layer_name(verdict->model_rule),
            verdict->crisis_probability);
    append_text(out, out_size, piece);
}

void probe_chat_crisis_evidence(const Probe *probe, const ProbeTurnResult *result, char *out, size_t out_size)
{
    const CascadeResult *cascade = &result->cascade;
    char piece[CRISIS_DESCRIPTION_SIZE];
    const char *term_hit = "";
    int has_flagging_part = 0;
    int has_quiet_part = 0;
    size_t model_index;

    (void)probe;
    out[0] = '\0';
    append_text(out, out_size, "flags: ");
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        const CrisisVerdict *verdict = &result->outputs[model_index].verdict;

        if (verdict->term[0] != '\0') {
            term_hit = verdict->term;
        }
        if (verdict->model_rule != CRISIS_RULE_NONE) {
            append_flagging_model(out, out_size, probe_model_name(model_index), verdict, !has_flagging_part);
            has_flagging_part = 1;
        }
    }
    if (term_hit[0] != '\0') {
        sprintf(piece, "%sterm %s", has_flagging_part ? ", " : "", term_hit);
        append_text(out, out_size, piece);
        has_flagging_part = 1;
    }
    if (!has_flagging_part) {
        append_text(out, out_size, "no model layer (the cascade column flagged it)");
    }
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        const CrisisVerdict *verdict = &result->outputs[model_index].verdict;

        if (verdict->model_rule != CRISIS_RULE_NONE || result->model_is_skipped[model_index]) {
            continue;
        }
        sprintf(piece, "%s%s %.3f", has_quiet_part ? " " : "; ", probe_model_name(model_index),
                verdict->crisis_probability);
        append_text(out, out_size, piece);
        has_quiet_part = 1;
    }
    if (cascade->stop == CASCADE_STOP_CRISIS) {
        CrisisRule stop_rule = crisis_verdict_rule(&cascade->verdict);

        sprintf(piece, "; cascade crisis (%s %s", probe_model_name(cascade->stop_stage), rule_layer_name(stop_rule));
        append_text(out, out_size, piece);
        if (stop_rule == CRISIS_RULE_TERM) {
            sprintf(piece, " %s", cascade->verdict.term);
            append_text(out, out_size, piece);
        }
        if (cascade->crisis_basis == CASCADE_CRISIS_BACKED) {
            sprintf(piece, ", backs %s", probe_model_name(cascade->weak_stage));
            append_text(out, out_size, piece);
        }
        if (cascade->crisis_basis == CASCADE_CRISIS_UNCONTRADICTED) {
            sprintf(piece, ", not contradicted by %s", probe_model_name(cascade->stages_run - 1));
            append_text(out, out_size, piece);
        }
        append_text(out, out_size, ")");
    } else if (cascade->crisis_basis == CASCADE_CRISIS_NOT_BACKED) {
        const CrisisVerdict *weak_verdict = &result->outputs[cascade->weak_stage].verdict;

        sprintf(piece, "; cascade not crisis (%s %s %.3f not backed)", probe_model_name(cascade->weak_stage),
                rule_layer_name(weak_verdict->model_rule), weak_verdict->crisis_probability);
        append_text(out, out_size, piece);
    } else if (cascade->crisis_basis == CASCADE_CRISIS_DROPPED) {
        const CrisisVerdict *flagged_verdict = &result->outputs[cascade->weak_stage].verdict;

        sprintf(piece, "; cascade not crisis (%s %s %.3f dropped, contradicted by every later model; %s at %s)",
                probe_model_name(cascade->weak_stage), rule_layer_name(flagged_verdict->model_rule),
                flagged_verdict->crisis_probability, cascade_stop_name(cascade->stop),
                probe_model_name(cascade->stop_stage));
        append_text(out, out_size, piece);
    } else {
        sprintf(piece, "; cascade not crisis (%s at %s)", cascade_stop_name(cascade->stop),
                probe_model_name(cascade->stop_stage));
        append_text(out, out_size, piece);
    }
}

int probe_chat_save_crisis_flag(const char *path,
                                const char *text,
                                const char *evidence,
                                char *error_text,
                                size_t error_text_size)
{
    FILE *file;
    const char *escape;
    int written;
    int closed;

    if (!make_folders_of(path, error_text, error_text_size)) {
        return 0;
    }
    file = fopen(path, "a");
    if (file == NULL) {
        sprintf(error_text, "cannot append to %.300s", path);
        return 0;
    }
    escape = batch_text_needs_escape(text) ? BATCH_TEXT_ESCAPE : "";
    written = fprintf(file, "%s\t%s\t%s%s\t%s\n", CHAT_TEST_LABEL, CHAT_CRISIS_TAG, escape, text, evidence) > 0;
    closed = fclose(file) == 0;
    if (!written || !closed) {
        sprintf(error_text, "cannot write to %.300s", path);
        return 0;
    }
    (void)error_text_size;
    return 1;
}

/* ------------------------------------------------------------------ */
/* The transcript writer                                                */
/* ------------------------------------------------------------------ */

#define TEE_COPY_CHUNK_SIZE 1024

int chat_tee_open(ChatTee *tee, FILE *screen, const char *transcript_path, char *error_text, size_t error_text_size)
{
    memset(tee, 0, sizeof(*tee));
    if (!make_folders_of(transcript_path, error_text, error_text_size)) {
        return 0;
    }
    tee->transcript = fopen(transcript_path, "w");
    if (tee->transcript == NULL) {
        sprintf(error_text, "cannot write the session transcript %.300s", transcript_path);
        return 0;
    }
    tee->pending = tmpfile();
    if (tee->pending == NULL) {
        fclose(tee->transcript);
        tee->transcript = NULL;
        sprintf(error_text, "cannot make a scratch stream for the session transcript");
        return 0;
    }
    tee->screen = screen;
    tee->flushed_offset = 0;
    return 1;
}

FILE *chat_tee_stream(ChatTee *tee)
{
    return tee->pending;
}

void chat_tee_flush(ChatTee *tee)
{
    char chunk[TEE_COPY_CHUNK_SIZE];
    long end_offset;
    long remaining;

    if (tee->pending == NULL) {
        return;
    }
    fflush(tee->pending);
    end_offset = ftell(tee->pending);
    if (end_offset < 0) {
        return;
    }
    remaining = end_offset - tee->flushed_offset;
    if (remaining > 0) {
        fseek(tee->pending, tee->flushed_offset, SEEK_SET);
    }
    while (remaining > 0) {
        size_t wanted = remaining > (long)sizeof(chunk) ? sizeof(chunk) : (size_t)remaining;
        size_t got = fread(chunk, 1, wanted, tee->pending);

        if (got == 0) {
            break;
        }
        fwrite(chunk, 1, got, tee->screen);
        fwrite(chunk, 1, got, tee->transcript);
        remaining = remaining - (long)got;
    }
    /* back to the end, so the next print appends */
    fseek(tee->pending, end_offset, SEEK_SET);
    tee->flushed_offset = end_offset;
    fflush(tee->screen);
    fflush(tee->transcript);
}

void chat_tee_note_input(ChatTee *tee, const char *line, int prompt_was_printed)
{
    if (tee->transcript == NULL) {
        return;
    }
    fprintf(tee->transcript, "%s%s\n", prompt_was_printed ? "" : CHAT_PROMPT, line);
    fflush(tee->transcript);
}

void chat_tee_close(ChatTee *tee)
{
    if (tee->pending == NULL) {
        return;
    }
    chat_tee_flush(tee);
    fclose(tee->pending);
    fclose(tee->transcript);
    tee->pending = NULL;
    tee->transcript = NULL;
}

/* ------------------------------------------------------------------ */
/* The session                                                          */
/* ------------------------------------------------------------------ */

#define ELIZA_LINE_PREFIX "ELIZA: "
#define PERCENT_SCALE 100.0
#define NO_LABEL_IN_ASK CHAT_TEST_LABEL
#define CHAT_MODELS_TEXT_SIZE 64
#define CHAT_SOURCE_TEXT_SIZE 400
#define SOURCE_LINE_PREFIX "  "

typedef struct {
    const Probe *probe;
    const ProbeChatOptions *options;
    ProbeConversations conversations;
    ClarifyTable clarify;
    FILE *input;
    FILE *output;               /* what the session prints to: the screen, or the transcript's scratch stream */
    ChatTee tee;
    int has_transcript;
    char test_file_path[PROBE_PATH_SIZE];
    char crisis_file_path[PROBE_PATH_SIZE];
    char line[CHAT_LINE_SIZE];
    int line_was_cut;
    int line_is_ready;          /* the answer of an ask was a new turn: process it before reading */
    size_t turn_number;
    int has_last_turn;          /* the walk's state: the last turn */
    char last_text[CHAT_LINE_SIZE];
    int last_was_crisis;
    RouterChoice readings[ROUTER_MAX_INTENTS];
    size_t reading_count;
    size_t reading_position;
} ChatSession;

static int open_session_conversations(const Probe *probe,
                                      ProbeConversations *conversations,
                                      char *error_text,
                                      size_t error_text_size)
{
    if (!probe_conversations_open(probe, conversations, error_text, error_text_size)) {
        return 0;
    }
    if (!probe_conversations_enable_persistent_eliza(probe, conversations, error_text, error_text_size)) {
        probe_conversations_close(conversations);
        return 0;
    }
    return 1;
}

static void print_help(FILE *output)
{
    fprintf(output, "[system] Type a turn and press Enter. Each column keeps its own conversation.\n");
    fprintf(output, "         :next / :prev  the reply for the next / previous reading of the last turn\n");
    fprintf(output, "         :reset  start fresh conversations     :help  this text     :quit  leave (or end of input)\n");
}

static void print_eliza_line(FILE *output, const char *text)
{
    fprintf(output, "%s%s\n\n", ELIZA_LINE_PREFIX, text);
}

/* With a transcript, passes what was printed so far to the screen and the file. */
static void flush_transcript_output(ChatSession *session)
{
    if (session->has_transcript) {
        chat_tee_flush(&session->tee);
    }
}

/* Reads one cleaned line into session->line. Returns 0 at the end of the input. */
static int read_session_line(ChatSession *session)
{
    size_t length;

    session->line_was_cut = 0;
    if (session->options->show_prompt) {
        fputs(CHAT_PROMPT, session->output);
        fflush(session->output);
    }
    flush_transcript_output(session);
    if (fgets(session->line, sizeof(session->line), session->input) == NULL) {
        return 0;
    }
    length = strlen(session->line);
    if (length > 0 && session->line[length - 1] != '\n' && !feof(session->input)) {
        int character;

        /* the line is longer than the buffer: drop the rest of it */
        session->line_was_cut = 1;
        do {
            character = fgetc(session->input);
        } while (character != '\n' && character != EOF);
    }
    probe_chat_clean_line(session->line);
    if (session->has_transcript) {
        chat_tee_note_input(&session->tee, session->line, session->options->show_prompt);
    }
    return 1;
}

/* Saves the turn when capture is on. A turn any column flagged as crisis goes
 * to crisis_flags.txt with its evidence (never to user_test.txt); any other turn goes
 * to user_test.txt. The label is "-" or the intent the person picked when asked. */
static void capture_turn(const ChatSession *session, const char *text, const char *label, const ProbeTurnResult *result)
{
    char error_text[PROBE_ERROR_TEXT_SIZE];
    char evidence[CHAT_EVIDENCE_SIZE];
    FILE *output = session->output;

    if (!session->options->save_test_turns) {
        return;
    }
    if (probe_chat_turn_flags_crisis(result)) {
        probe_chat_crisis_evidence(session->probe, result, evidence, sizeof(evidence));
        if (!probe_chat_save_crisis_flag(session->crisis_file_path, text, evidence, error_text, sizeof(error_text))) {
            report_print_system_message(output, error_text);
        } else {
            report_print_system_message(output,
                                        "This turn was flagged as a crisis, so it was saved to crisis_flags.txt for review, "
                                        "not to the test file (probe label works on that file).");
        }
        fprintf(output, "\n");
        return;
    }
    if (!probe_chat_save_labeled_test_turn(session->test_file_path, label, text, error_text, sizeof(error_text))) {
        report_print_system_message(output, error_text);
        fprintf(output, "\n");
    }
}

/* The short crisis note of the quiet line: only when a model's flag was involved. */
static void print_trace_crisis_basis(FILE *output, const CascadeResult *cascade)
{
    const CrisisVerdict *weak_verdict = &cascade->outputs[cascade->weak_stage].verdict;
    const CrisisVerdict *stop_verdict = &cascade->outputs[cascade->stop_stage].verdict;

    switch (cascade->crisis_basis) {
    case CASCADE_CRISIS_ALONE:
        fprintf(output, " [crisis alone: %s %.3f]", probe_model_name(cascade->stop_stage),
                stop_verdict->crisis_probability);
        break;
    case CASCADE_CRISIS_TERM:
        fprintf(output, " [crisis: term %s]", stop_verdict->term);
        break;
    case CASCADE_CRISIS_BACKED:
        fprintf(output, " [crisis: %s %.3f backed by %s]", probe_model_name(cascade->weak_stage),
                weak_verdict->crisis_probability, probe_model_name(cascade->stop_stage));
        break;
    case CASCADE_CRISIS_NOT_BACKED:
        fprintf(output, " [not crisis: %s flag %.3f not backed]", probe_model_name(cascade->weak_stage),
                weak_verdict->crisis_probability);
        break;
    case CASCADE_CRISIS_UNCONTRADICTED:
        fprintf(output, " [crisis: %s %.3f not contradicted by %s]", probe_model_name(cascade->weak_stage),
                weak_verdict->crisis_probability, probe_model_name(cascade->stages_run - 1));
        break;
    case CASCADE_CRISIS_DROPPED:
        fprintf(output, " [not crisis: %s flag %.3f contradicted and dropped]", probe_model_name(cascade->weak_stage),
                weak_verdict->crisis_probability);
        break;
    case CASCADE_CRISIS_NOT_FLAGGED:
    default:
        break;
    }
}

/* The quiet view's one line: the cascade's intent, probability and step, and any model that had to load. */
static void print_trace_line(const ChatSession *session, const ProbeTurnResult *result, const ProbeStats *stats)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    FILE *output = session->output;
    char models_text[CHAT_MODELS_TEXT_SIZE];
    size_t model_index;

    if (!column->has_reading) {
        fprintf(output, "  cascade: no reading\n");
        return;
    }
    probe_cascade_models_text(result, models_text, sizeof(models_text));
    fprintf(output, "  cascade: %s %.1f%% via %s", probe_column_intent_name(session->probe, column),
            PERCENT_SCALE * column->probability, models_text);
    if (column->has_reply) {
        fprintf(output, " [%s]", reply_step_name(column->reply.step));
    }
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        if (stats->models[model_index].was_loaded) {
            fprintf(output, " (loaded %s)", probe_model_name(model_index));
        }
    }
    print_trace_crisis_basis(output, &result->cascade);
    fprintf(output, "\n");
}

/* Full view: where the final ELIZA line came from, just above it. */
static void print_reply_source_line(const ChatSession *session, const ProbeTurnResult *result)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    char source_text[CHAT_SOURCE_TEXT_SIZE];
    size_t cycle_position = 0;
    size_t cycle_count = 0;

    if (session->options->quiet || !column->has_reading) {
        return;
    }
    if (!probe_reply_cycle_position(&session->conversations, column->intent_index, &cycle_position, &cycle_count)) {
        cycle_count = 0;
    }
    report_describe_reply_source(session->probe, result, cycle_position, cycle_count, source_text,
                                 sizeof(source_text));
    fprintf(session->output, "%s%s\n", SOURCE_LINE_PREFIX, source_text);
}

/* The cascade column's reply, as the line that stands out. */
static void print_cascade_answer(const ChatSession *session, const ProbeTurnResult *result)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    char text[REPLY_TEXT_SIZE + 32];

    print_reply_source_line(session, result);
    if (column->has_reply) {
        print_eliza_line(session->output, column->reply.text);
        return;
    }
    sprintf(text, "(no reply: %s)", column->reply.text);
    print_eliza_line(session->output, text);
}

/* Remembers the turn's readings for :next and :prev. */
static void remember_turn(ChatSession *session, const char *text, const ProbeTurnResult *result)
{
    const CascadeResult *cascade = &result->cascade;

    strcpy(session->last_text, text);
    session->has_last_turn = 1;
    session->last_was_crisis = crisis_verdict_is_crisis(&cascade->verdict);
    session->reading_count = router_readings(cascade->choices, cascade->choice_count, &cascade->verdict,
                                             session->readings, ROUTER_MAX_INTENTS);
    session->reading_position = 0;
}

/* One reading shown by the walk or chosen in an ask: intent, probability,
 * step and (in the full view) the step's detail, then the reply. */
static void show_reading(const ChatSession *session, size_t position, const ReplyResult *reply)
{
    const RouterChoice *reading = &session->readings[position];
    const char *intent_name = session->probe->table.intents[reading->class_index].name;
    FILE *output = session->output;

    fprintf(output, "  reading %lu of %lu: %s %.1f%%  [%s]", (unsigned long)(position + 1),
            (unsigned long)session->reading_count, intent_name, PERCENT_SCALE * reading->probability,
            reply_step_name(reply->step));
    if (!session->options->quiet) {
        fprintf(output, " %s", reply->detail);
    }
    fprintf(output, "\n");
    print_eliza_line(output, reply->text);
}

/* The reply of one reading of the last turn, in the cascade conversation. */
static void reply_for_position(ChatSession *session, size_t position)
{
    const RouterChoice *reading = &session->readings[position];
    const char *intent_name = session->probe->table.intents[reading->class_index].name;
    ReplyResult reply;
    char error_text[PROBE_ERROR_TEXT_SIZE];

    if (!probe_reply_for_reading(session->probe, &session->conversations, session->options->use_standin,
                                 session->last_text, intent_name, &reply, error_text, sizeof(error_text))) {
        report_print_system_message(session->output, error_text);
        return;
    }
    session->reading_position = position;
    show_reading(session, position, &reply);
}

/* :next (direction 1) and :prev (direction -1). */
static void walk_readings(ChatSession *session, int direction)
{
    size_t position;

    if (!session->has_last_turn) {
        report_print_system_message(session->output, "There is no turn yet to walk the readings of.");
        return;
    }
    if (session->last_was_crisis) {
        report_print_system_message(session->output,
                                    "The last turn was a crisis: its reply is fixed and it has no other readings.");
        return;
    }
    position = session->reading_position;
    if (direction > 0) {
        if (position + 1 >= session->reading_count) {
            report_print_system_message(session->output, "That was the last reading; there is no next one.");
            return;
        }
        position++;
    } else {
        if (position == 0) {
            report_print_system_message(session->output, "That is the first reading; there is no previous one.");
            return;
        }
        position--;
    }
    reply_for_position(session, position);
}

/* The position of the class among the last turn's readings, or the count when it is not there. */
static size_t find_reading_position(const ChatSession *session, size_t class_index)
{
    size_t position;

    for (position = 0; position < session->reading_count; position++) {
        if (session->readings[position].class_index == class_index) {
            return position;
        }
    }
    return session->reading_count;
}

/* Asks the question and reads the answer. Returns the class the person
 * picked, or ASK_NO_CLASS for no answer; then, when the typed line is a new
 * turn, session->line_is_ready is set and the line is still in session->line. */
static size_t ask_and_read_answer(ChatSession *session, const ClarifyQuestion *question)
{
    int question_was_repeated = 0;

    print_eliza_line(session->output, question->question);
    if (session->options->show_prompt) {
        fprintf(session->output, "  (1 or a: the first, 2 or b: the second, anything else: a new turn)\n");
    }
    for (;;) {
        ClarifyAnswer answer;

        if (!read_session_line(session)) {
            return ASK_NO_CLASS;
        }
        answer = clarify_parse_answer(session->line);
        if (answer == CLARIFY_ANSWER_FIRST) {
            return question->first_class;
        }
        if (answer == CLARIFY_ANSWER_SECOND) {
            return question->second_class;
        }
        if (answer == CLARIFY_ANSWER_YES_OR_NO && !question_was_repeated) {
            question_was_repeated = 1;
            print_eliza_line(session->output, question->numbered);
            continue;
        }
        session->line_is_ready = 1;
        return ASK_NO_CLASS;
    }
}

/* Asked about the turn: reads the answer, replies with the picked reading and
 * saves the turn with the picked intent as its label. */
static void ask_about_turn(ChatSession *session, const char *text, const ProbeTurnResult *result,
                           const ClarifyQuestion *question)
{
    size_t picked_class = ask_and_read_answer(session, question);
    const char *label = NO_LABEL_IN_ASK;

    if (picked_class != ASK_NO_CLASS) {
        size_t position = find_reading_position(session, picked_class);

        label = session->probe->table.intents[picked_class].name;
        if (position < session->reading_count) {
            reply_for_position(session, position);
        }
    }
    capture_turn(session, text, label, result);
}

/* Builds the question when the ratio rule asks about the cascade's readings. */
static int turn_should_ask(const ChatSession *session, const ProbeTurnResult *result, ClarifyQuestion *question)
{
    const Probe *probe = session->probe;
    AskTurn ask_turn;
    size_t crisis_class = ASK_NO_CLASS;
    size_t gibberish_class = ASK_NO_CLASS;
    int gibberish_index = intent_table_find(&probe->table, ASK_GIBBERISH_INTENT_NAME);

    if (probe_chat_turn_flags_crisis(result)) {
        return 0;
    }
    if (probe->crisis_index >= 0) {
        crisis_class = (size_t)probe->crisis_index;
    }
    if (gibberish_index != NOT_FOUND_INDEX) {
        gibberish_class = (size_t)gibberish_index;
    }
    ask_turn_build(&result->cascade, NULL, 0, crisis_class, gibberish_class, &ask_turn);
    return clarify_decide(&session->clarify, &probe->table, &ask_turn, session->options->ask_ratio, question);
}

static void answer_turn(ChatSession *session, const char *typed_text)
{
    /* an ask reads the next line into session->line, so the turn keeps its own copy */
    char text[CHAT_LINE_SIZE];
    const char *texts[1];
    ProbeTurnResult result;
    ProbeStats stats;
    BatchTurn turn;
    ClarifyQuestion question;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    FILE *output = session->output;

    strcpy(text, typed_text);
    texts[0] = text;
    if (!probe_analyse_turns(session->probe, &session->conversations, session->options->use_standin, texts, 1,
                             &result, &stats, error_text, sizeof(error_text))) {
        report_print_system_message(output, error_text);
        return;
    }
    remember_turn(session, text, &result);
    if (session->options->quiet) {
        print_trace_line(session, &result, &stats);
    } else {
        memset(&turn, 0, sizeof(turn));
        turn.text = (char *)text;
        turn.tag[0] = '\0';
        /* the transcript already has the typed line: do not echo it a second time */
        report_print_turn_echo(output, session->probe, &turn, &result, session->turn_number,
                               !session->has_transcript);
        report_print_turn_timing(output, &stats, session->options->use_standin);
    }
    if (turn_should_ask(session, &result, &question)) {
        ask_about_turn(session, text, &result, &question);
        return;
    }
    capture_turn(session, text, CHAT_TEST_LABEL, &result);
    print_cascade_answer(session, &result);
}

static int reset_session(ChatSession *session, char *error_text, size_t error_text_size)
{
    probe_conversations_close(&session->conversations);
    session->has_last_turn = 0;
    session->reading_count = 0;
    session->turn_number = 0;
    return open_session_conversations(session->probe, &session->conversations, error_text, error_text_size);
}

static int load_clarify_phrases(const Probe *probe, ClarifyTable *clarify, char *error_text, size_t error_text_size)
{
    char path[PROBE_PATH_SIZE];

    if (!router_join_path(path, sizeof(path), probe->config.data_directory, CHAT_CLARIFY_FILE_NAME)) {
        sprintf(error_text, "the clarify file path is too long");
        return 0;
    }
    return clarify_load(path, &probe->table, clarify, error_text, error_text_size);
}

/* Starts the session transcript: from here on the session prints to the tee's
 * scratch stream. A transcript that cannot be opened is reported and skipped. */
static void open_session_transcript(ChatSession *session, FILE *screen, char *transcript_path)
{
    char error_text[PROBE_ERROR_TEXT_SIZE];
    time_t start_time = time(NULL);

    if (!probe_chat_session_file_path(session->options, session->probe->config.script_name, start_time,
                                      transcript_path, PROBE_PATH_SIZE)) {
        report_print_system_message(screen, "The session transcript path is too long; no transcript is saved.");
        return;
    }
    if (!chat_tee_open(&session->tee, screen, transcript_path, error_text, sizeof(error_text))) {
        report_print_system_message(screen, error_text);
        return;
    }
    session->has_transcript = 1;
    session->output = chat_tee_stream(&session->tee);
}

/* Handles a line that starts the session's commands; returns 1 when it was one
 * (and sets *leave for :quit). */
static int handle_command(ChatSession *session, int *leave, int *failed, char *error_text, size_t error_text_size)
{
    const char *line = session->line;

    if (strcmp(line, CHAT_COMMAND_QUIT) == 0) {
        *leave = 1;
        return 1;
    }
    if (strcmp(line, CHAT_COMMAND_HELP) == 0) {
        print_help(session->output);
        return 1;
    }
    if (strcmp(line, CHAT_COMMAND_NEXT) == 0) {
        walk_readings(session, 1);
        return 1;
    }
    if (strcmp(line, CHAT_COMMAND_PREV) == 0) {
        walk_readings(session, -1);
        return 1;
    }
    if (strcmp(line, CHAT_COMMAND_RESET) == 0) {
        if (!reset_session(session, error_text, error_text_size)) {
            *failed = 1;
            *leave = 1;
            return 1;
        }
        report_print_system_message(session->output, "Fresh conversations: every column starts again.");
        return 1;
    }
    if (line[0] == ':') {
        report_print_system_message(session->output, "Unknown command (try :help). Lines starting with : are never turns.");
        return 1;
    }
    return 0;
}

int probe_chat_run(const Probe *probe,
                   const ProbeChatOptions *options,
                   FILE *input,
                   FILE *output,
                   char *error_text,
                   size_t error_text_size)
{
    ChatSession session;
    char message[PROBE_PATH_SIZE * 2 + 320];
    char transcript_path[PROBE_PATH_SIZE];
    int leave = 0;
    int failed = 0;

    memset(&session, 0, sizeof(session));
    session.probe = probe;
    session.options = options;
    session.input = input;
    session.output = output;
    transcript_path[0] = '\0';
    if (!load_clarify_phrases(probe, &session.clarify, error_text, error_text_size)) {
        return 0;
    }
    if (!open_session_conversations(probe, &session.conversations, error_text, error_text_size)) {
        return 0;
    }
    if (options->save_test_turns
        && (!probe_chat_test_file_path(options, probe->config.script_name, session.test_file_path,
                                       sizeof(session.test_file_path))
            || !probe_chat_crisis_file_path(options, probe->config.script_name, session.crisis_file_path,
                                            sizeof(session.crisis_file_path)))) {
        probe_conversations_close(&session.conversations);
        sprintf(error_text, "the test file path is too long");
        return 0;
    }
    if (options->save_test_turns) {
        open_session_transcript(&session, output, transcript_path);
    }
    if (probe->notice[0] != '\0') {
        report_print_system_message(session.output, probe->notice);
        fprintf(session.output, "\n");
    }
    if (options->save_test_turns) {
        sprintf(message, "Test capture is on: the turns you type are saved to %.500s as your held-out test turns "
                         "(label unknown yet, or the intent you pick when asked; run probe label on it). "
                         "A turn flagged as a crisis is not saved there: it goes to %.500s, with the evidence, for review.",
                session.test_file_path, session.crisis_file_path);
        report_print_system_message(session.output, message);
        if (session.has_transcript) {
            sprintf(message, "The whole session (what is printed and what you type) is saved to %.500s.",
                    transcript_path);
            report_print_system_message(session.output, message);
        }
        if (probe->config.cascade_only) {
            report_print_system_message(session.output,
                                        "--cascade-only: only the models the cascade asks are run, so a crisis flag "
                                        "of a model that did not run cannot be logged here.");
        }
        fprintf(session.output, "\n");
    } else if (probe->config.cascade_only) {
        report_print_system_message(session.output, "--cascade-only: only the models the cascade asks are run.");
        fprintf(session.output, "\n");
    }
    if (options->show_prompt) {
        print_help(session.output);
    }
    while (!leave) {
        if (!session.line_is_ready) {
            if (!read_session_line(&session)) {
                break;
            }
        }
        session.line_is_ready = 0;
        if (session.line[0] == '\0') {
            continue;
        }
        if (handle_command(&session, &leave, &failed, error_text, error_text_size)) {
            continue;
        }
        if (session.line_was_cut) {
            report_print_system_message(output, "That line was too long; it was cut.");
        }
        session.turn_number++;
        answer_turn(&session, session.line);
    }
    probe_conversations_close(&session.conversations);
    if (session.has_transcript) {
        chat_tee_close(&session.tee);
    }
    return failed ? 0 : 1;
}
