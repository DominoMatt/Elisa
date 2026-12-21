/* The interactive probe. See frank_chat.h. */

#include "frank_chat.h"

#include <ctype.h>
#include <errno.h>
#include <string.h>

#include "turn_file.h"
#include "frank_clarify.h"
#include "turn_display.h"
#include "router_data.h"

#if defined(__unix__) || defined(__APPLE__)
#define FRANK_CHAT_HAS_POSIX 1
#include <sys/stat.h>
#include <unistd.h>
#define STDIN_DESCRIPTOR 0
#define NEW_DIRECTORY_MODE 0777
#else
#define FRANK_CHAT_HAS_POSIX 0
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
#if FRANK_CHAT_HAS_POSIX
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

int probe_chat_turn_flags_crisis(const Probe *probe, const ProbeTurnResult *result)
{
    return probe_turn_flags_crisis(probe, result);
}

/* 1 when a model column flagged the turn only with a lone flag of the ignored model (it is set aside, so the turn is
 * not a crisis turn on that account). */
static int turn_has_ignored_lone_flag(const Probe *probe, const ProbeTurnResult *result)
{
    size_t model_index;

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        if (result->columns[PROBE_COLUMN_FIRST_MODEL + model_index].is_crisis
            && probe_model_flag_is_ignored(probe, result, model_index)) {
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

/* 1 when the logs folder is a scratch one: its last part is "scratch" (logs/scratch). */
static int logs_directory_is_scratch(const char *logs_directory)
{
    const char *last_slash = strrchr(logs_directory, '/');
    const char *last_part = last_slash == NULL ? logs_directory : last_slash + 1;

    return strcmp(last_part, CHAT_SCRATCH_FOLDER_NAME) == 0;
}

/* Makes the folder when it is not there yet (one level). */
static int make_folder(const char *folder, char *error_text, size_t error_text_size)
{
#if FRANK_CHAT_HAS_POSIX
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

/* Appends one batch line "label<TAB>tag<TAB>text", and "<TAB>note" when note is not NULL. */
static int append_turn_line(const char *path,
                            const char *label,
                            const char *tag,
                            const char *text,
                            const char *note,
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
    if (note == NULL) {
        written = fprintf(file, "%s\t%s\t%s%s\n", label, tag, escape, text) > 0;
    } else {
        written = fprintf(file, "%s\t%s\t%s%s\t%s\n", label, tag, escape, text, note) > 0;
    }
    closed = fclose(file) == 0;
    if (!written || !closed) {
        sprintf(error_text, "cannot write to %.300s", path);
        return 0;
    }
    (void)error_text_size;
    return 1;
}

int probe_chat_save_labeled_test_turn(const char *path,
                                      const char *label,
                                      const char *text,
                                      char *error_text,
                                      size_t error_text_size)
{
    return append_turn_line(path, label, CHAT_TEST_TAG, text, NULL, error_text, error_text_size);
}

int probe_chat_save_noted_turn(const char *path,
                               const char *label,
                               const char *text,
                               const char *note,
                               char *error_text,
                               size_t error_text_size)
{
    return append_turn_line(path, label, CHAT_TEST_TAG, text, note, error_text, error_text_size);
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

int probe_chat_train_file_path(const ProbeChatOptions *options,
                               const char *script_name,
                               char *path,
                               size_t path_size)
{
    char folder[PROBE_PATH_SIZE];

    return router_join_path(folder, sizeof(folder), options->logs_directory, script_name)
           && router_join_path(path, path_size, folder, CHAT_TRAIN_FILE_NAME);
}

#define FNV_OFFSET_BASIS 2166136261UL
#define FNV_PRIME 16777619UL
#define FNV_32_BIT_MASK 0xFFFFFFFFUL
#define PERCENT_BUCKET_COUNT 100UL

unsigned long probe_chat_text_hash(const char *text)
{
    unsigned long hash = FNV_OFFSET_BASIS;
    size_t index;

    for (index = 0; text[index] != '\0'; index++) {
        unsigned char character = (unsigned char)text[index];

        if (character >= 'A' && character <= 'Z') {
            character = (unsigned char)(character - 'A' + 'a');
        }
        hash = hash ^ (unsigned long)character;
        hash = (hash * FNV_PRIME) & FNV_32_BIT_MASK;
    }
    return hash;
}

int probe_chat_text_is_held_out(const char *text)
{
    unsigned long bucket = probe_chat_text_hash(text) % PERCENT_BUCKET_COUNT;

    return bucket < (unsigned long)CHAT_TRAIN_HELD_OUT_PERCENT;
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
        if (probe_model_flag_is_ignored(probe, result, model_index)) {
            sprintf(piece, " [lone %s flag, ignored: no other model flagged]", probe_model_name(model_index));
            append_text(out, out_size, piece);
        }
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

int probe_chat_save_labeled_crisis_flag(const char *path,
                                        const char *label,
                                        const char *text,
                                        const char *evidence,
                                        char *error_text,
                                        size_t error_text_size)
{
    return append_turn_line(path, label, CHAT_CRISIS_TAG, text, evidence, error_text, error_text_size);
}

int probe_chat_save_crisis_flag(const char *path,
                                const char *text,
                                const char *evidence,
                                char *error_text,
                                size_t error_text_size)
{
    return probe_chat_save_labeled_crisis_flag(path, CHAT_TEST_LABEL, text, evidence, error_text, error_text_size);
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
#define CHAT_MODELS_TEXT_SIZE 64
#define CHAT_SOURCE_TEXT_SIZE 400
#define SOURCE_LINE_PREFIX "  "

/* One distinct answer of the last turn's block: what :wrong offers, with the columns that gave it. */
#define SHOWN_ANSWER_NO_PROBABILITY (-1.0)
#define SHOWN_ANSWER_WHO_SIZE 80
#define ELIZA_1966_COLUMN_WORDS "eliza 1966"

typedef struct {
    int intent_index;
    double probability;                 /* SHOWN_ANSWER_NO_PROBABILITY when the column has none */
    char reply[REPLY_TEXT_SIZE];
    char who[SHOWN_ANSWER_WHO_SIZE];    /* "e5, distilbert, cascade" */
    char columns[SHOWN_ANSWER_WHO_SIZE];   /* the same for the saved note: "e5+distilbert+cascade" */
} ShownAnswer;

#define CHAT_NOTE_TEXT_SIZE 112
#define CHAT_NOTE_PICKED_BY_PREFIX "picked:"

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
    char train_file_path[PROBE_PATH_SIZE];
    char crisis_file_path[PROBE_PATH_SIZE];
    char line[CHAT_LINE_SIZE];
    int line_was_cut;
    int line_is_ready;          /* the answer of an ask was a new turn: process it before reading */
    size_t turn_number;         /* turns analysed in this session, :reset does not restart it */
    size_t last_turn_number;    /* the number of the turn :next and :wrong refer to */
    ProbeConversationState turn_start_state;   /* the conversations as they were before the last turn's replies */
    int has_last_turn;          /* the walk's state: the last turn */
    char last_text[CHAT_LINE_SIZE];
    int last_was_crisis;
    RouterChoice readings[ROUTER_MAX_INTENTS];
    size_t reading_count;
    size_t reading_position;
    RouterChoice wrong_choices[CHAT_WRONG_SHOWN_READINGS];   /* what :wrong lists: the ranked readings, no crisis */
    size_t wrong_count;
    ShownAnswer shown_answers[PROBE_COLUMN_COUNT];   /* the distinct answers in the last turn's block */
    size_t shown_answer_count;
    /* capture (--test or training): the last turn, written when the next one is typed, on :reset and at the end */
    int has_pending;
    int pending_is_crisis_flag;       /* where the turn goes: crisis_flags.txt (any column flagged, or the person said so) */
    int pending_has_ignored_lone_flag; /* a model column flagged only with a lone flag that was ignored: the turn is saved as
                                          any other and also noted in crisis_flags.txt, so false alarms stay reviewable */
    int pending_person_marked_crisis; /* the person typed crisis at :wrong on a turn the cascade had not called crisis */
    int pending_is_ignored;           /* the person typed i at :wrong: kept, but skipped by training and scoring */
    char pending_text[CHAT_LINE_SIZE];
    char pending_label[INTENT_NAME_SIZE];
    const char *pending_note;
    char pending_note_text[CHAT_NOTE_TEXT_SIZE];   /* the note when it is built: picked:e5+distilbert+cascade */
    char pending_evidence[CHAT_EVIDENCE_SIZE];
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

/* 1 when the session saves turns (--test or training). */
static int session_captures_turns(const ChatSession *session)
{
    return session->options->save_test_turns || session->options->train_mode;
}

static void print_help(FILE *output, int capture_is_on)
{
    fprintf(output, "[system] Type a turn and press Enter. One conversation: the model columns are previews.\n");
    if (capture_is_on) {
        fprintf(output, "         :next / :prev  step through the ranked readings (worth most in a no-encoder session; saves nothing)\n");
        fprintf(output, "         :wrong  the last reply was off: pick the best of the answers above (this sets the turn's label)\n");
        fprintf(output, "         :other  the same, listed by intent name and probability (or type an intent name)\n");
        fprintf(output, "         The last turn is saved when you type the next one, or on :reset / :quit.\n");
    }
    fprintf(output, "         :reset  start a fresh conversation     :help  this text     :quit  leave (or end of input)\n");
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

        /* the line fills the buffer: drop the rest of it, and say so only when something was really dropped
         * (a line of exactly the buffer's size has only its line end left) */
        do {
            character = fgetc(session->input);
            if (character != '\n' && character != '\r' && character != EOF) {
                session->line_was_cut = 1;
            }
        } while (character != '\n' && character != EOF);
    }
    probe_chat_clean_line(session->line);
    if (session->has_transcript) {
        chat_tee_note_input(&session->tee, session->line, session->options->show_prompt);
    }
    return 1;
}

/* Training mode: the label an unasked turn gets, the cascade's final intent; "-" when it has no reading. */
static const char *default_label_for_turn(const ChatSession *session, const ProbeTurnResult *result)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];

    if (!session->options->train_mode || !column->has_reading) {
        return CHAT_TEST_LABEL;
    }
    return probe_column_intent_name(session->probe, column);
}

static const char *default_note_for_turn(const ChatSession *session, const ProbeTurnResult *result)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];

    if (session->options->train_mode && !column->has_reading) {
        return CHAT_NOTE_NONE;
    }
    return CHAT_NOTE_ACCEPTED;
}

/* The evidence line of the pending crisis-file turn: the evidence it was flagged with, which stays as it was, then
 * what the person said at :wrong (typed crisis, or typed crisis and then another label). */
static void build_pending_evidence(const ChatSession *session, char *out, size_t out_size)
{
    const char *crisis_name = session->probe->table.intents[session->probe->crisis_index].name;

    out[0] = '\0';
    append_text(out, out_size, session->pending_evidence);
    if (session->pending_is_ignored) {
        if (out[0] != '\0') {
            append_text(out, out_size, "; ");
        }
        append_text(out, out_size, CHAT_NOTE_IGNORED);
        return;
    }
    if (!session->pending_person_marked_crisis) {
        return;
    }
    if (out[0] != '\0') {
        append_text(out, out_size, "; ");
    }
    if (strcmp(session->pending_label, crisis_name) == 0) {
        append_text(out, out_size, CHAT_EVIDENCE_MISSED_CRISIS);
        return;
    }
    append_text(out, out_size, CHAT_EVIDENCE_RELABELED_CRISIS);
    append_text(out, out_size, session->pending_label);
}

/* Writes the pending turn to the file its kind belongs to: crisis_flags.txt for a crisis turn; in training mode the
 * held-out or the train file, with the note of how its label was got; with --test always the test file, as a plain
 * three-field line. */
static void flush_pending_turn(ChatSession *session)
{
    char error_text[PROBE_ERROR_TEXT_SIZE];
    char evidence[CHAT_EVIDENCE_SIZE * 2];
    const char *path;
    int saved;

    if (!session->has_pending) {
        return;
    }
    session->has_pending = 0;
    if (session->pending_is_crisis_flag) {
        build_pending_evidence(session, evidence, sizeof(evidence));
        saved = probe_chat_save_labeled_crisis_flag(session->crisis_file_path, session->pending_label,
                                                    session->pending_text, evidence, error_text,
                                                    sizeof(error_text));
    } else {
        if (session->options->train_mode) {
            path = probe_chat_text_is_held_out(session->pending_text) ? session->test_file_path
                                                                      : session->train_file_path;
            saved = probe_chat_save_noted_turn(path, session->pending_label, session->pending_text,
                                               session->pending_note, error_text, sizeof(error_text));
        } else if (strncmp(session->pending_note, CHAT_NOTE_PICKED_BY_PREFIX, strlen(CHAT_NOTE_PICKED_BY_PREFIX)) == 0
                   || strcmp(session->pending_note, CHAT_NOTE_IGNORED) == 0) {
            /* which columns gave the answer the person picked is kept: it is what GATE learns from */
            saved = probe_chat_save_noted_turn(session->test_file_path, session->pending_label,
                                               session->pending_text, session->pending_note, error_text,
                                               sizeof(error_text));
        } else {
            saved = probe_chat_save_labeled_test_turn(session->test_file_path, session->pending_label,
                                                      session->pending_text, error_text, sizeof(error_text));
        }
    }
    if (!saved) {
        report_print_system_message(session->output, error_text);
        fprintf(session->output, "\n");
    }
    if (session->pending_has_ignored_lone_flag && !session->pending_is_crisis_flag) {
        /* the turn was saved as any other; its ignored lone flag is also recorded for review */
        build_pending_evidence(session, evidence, sizeof(evidence));
        saved = probe_chat_save_labeled_crisis_flag(session->crisis_file_path, session->pending_label,
                                                    session->pending_text, evidence, error_text,
                                                    sizeof(error_text));
        if (!saved) {
            report_print_system_message(session->output, error_text);
            fprintf(session->output, "\n");
        }
    }
}

/* Keeps the turn in memory until the next turn (or :reset, :quit, the end of input), so :wrong can still label it. */
static void hold_turn_for_capture(ChatSession *session, const char *text, const char *label, const char *note,
                                   const ProbeTurnResult *result)
{
    session->has_pending = 1;
    strcpy(session->pending_text, text);
    session->pending_person_marked_crisis = 0;
    session->pending_is_ignored = 0;
    session->pending_evidence[0] = '\0';
    session->pending_is_crisis_flag = probe_chat_turn_flags_crisis(session->probe, result);
    session->pending_has_ignored_lone_flag = turn_has_ignored_lone_flag(session->probe, result);
    if (session->pending_has_ignored_lone_flag) {
        probe_chat_crisis_evidence(session->probe, result, session->pending_evidence,
                                   sizeof(session->pending_evidence));
    }
    if (session->pending_is_crisis_flag) {
        strcpy(session->pending_label, CHAT_TEST_LABEL);
        session->pending_note = CHAT_NOTE_NONE;
        probe_chat_crisis_evidence(session->probe, result, session->pending_evidence,
                                   sizeof(session->pending_evidence));
        report_print_system_message(session->output, session->options->train_mode
                                        ? "This turn was flagged as a crisis, so it goes to crisis_flags.txt for "
                                          "review, not to the training files. Type :wrong to give it a label."
                                        : "This turn was flagged as a crisis, so it goes to crisis_flags.txt for "
                                          "review, not to the test file. Type :wrong to give it a label.");
        fprintf(session->output, "\n");
        return;
    }
    strcpy(session->pending_label, label);
    session->pending_note = note;
}

/* Saves the turn when capture is on. A turn any column flagged as crisis goes
 * to crisis_flags.txt with its evidence (never to user_test.txt); any other turn goes
 * to user_test.txt. The label is "-" or the intent the person picked when asked.
 * The turn is only held until the next turn, see hold_turn_for_capture. */
static void capture_turn(ChatSession *session, const char *text, const char *label, const char *note,
                         const ProbeTurnResult *result)
{
    if (!session_captures_turns(session)) {
        return;
    }
    hold_turn_for_capture(session, text, label, note, result);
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

/* The quiet view's one line: the cascade's intent, probability and step, and any model that had to load. The step is
 * the one of the reply shown; a turn that is asked about shows none yet (the reply preview is discarded). */
static void print_trace_line(const ChatSession *session, const ProbeTurnResult *result, const ProbeStats *stats,
                             int reply_is_shown)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    FILE *output = session->output;
    char models_text[CHAT_MODELS_TEXT_SIZE];
    size_t model_index;
    size_t lone_flag_stage = 0;

    if (!column->has_reading) {
        fprintf(output, "  cascade: no reading\n");
        return;
    }
    probe_cascade_models_text(result, models_text, sizeof(models_text));
    if (column->is_crisis && result->cascade.verdict.term[0] != '\0') {
        /* a term hit has no probability worth showing: the term net decided, not the head */
        fprintf(output, "  cascade: crisis (term net: '%s') via %s", result->cascade.verdict.term, models_text);
    } else {
        fprintf(output, "  cascade: %s %.1f%% via %s", probe_column_intent_name(session->probe, column),
                PERCENT_SCALE * column->probability, models_text);
    }
    if (reply_is_shown && column->has_reply) {
        fprintf(output, " [%s]", reply_step_name(column->reply.step));
    }
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        if (stats->models[model_index].was_loaded) {
            fprintf(output, " (loaded %s)", probe_model_name(model_index));
        }
    }
    print_trace_crisis_basis(output, &result->cascade);
    if (cascade_result_lone_flag_stage(&result->cascade, &lone_flag_stage)) {
        fprintf(output, " [lone %s flag ignored]", probe_model_name(lone_flag_stage));
    }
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
    if (!probe_reply_cycle_position(&session->conversations, column->intent_index, &cycle_position,
                                    &cycle_count)) {
        cycle_count = 0;
    }
    report_describe_reply_source(session->probe, result, cycle_position, cycle_count, source_text,
                                 sizeof(source_text));
    fprintf(session->output, "%s%s\n", SOURCE_LINE_PREFIX, source_text);
}

static int fixed_crisis_reply(const ChatSession *session, ReplyResult *reply);
static int make_reading_reply(ChatSession *session, const char *text, const char *intent_name, ReplyResult *reply,
                              char *error_text, size_t error_text_size);

#define CRISIS_LINE_MARK "(crisis) "

/* The fixed crisis text, marked (crisis) and wrapped, as ELIZA's line or as a [system] message. */
static void print_crisis_text(FILE *output, const char *prefix, const char *crisis_text)
{
    char marked_text[REPLY_TEXT_SIZE + 32];

    sprintf(marked_text, CRISIS_LINE_MARK "%s", crisis_text);
    report_print_wrapped(output, prefix, marked_text);
    fprintf(output, "\n");
}

/* The highest p(crisis) of the models that ran for the turn. */
static double highest_crisis_probability(const Probe *probe, const ProbeTurnResult *result)
{
    double highest = 0.0;
    size_t model_index;

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        if (probe_model_flag_is_ignored(probe, result, model_index)) {
            continue;   /* an ignored lone flag does not make a turn certain */
        }
        if (!result->model_is_skipped[model_index]
            && result->outputs[model_index].verdict.crisis_probability > highest) {
            highest = result->outputs[model_index].verdict.crisis_probability;
        }
    }
    return highest;
}

/* 1 when the fixed crisis text is ELIZA's whole answer: the cascade calls a crisis, and a crisis term matched or at
 * least one model that ran reaches CHAT_CRISIS_CERTAIN_BAR. Below the bar the turn is shown as a flagged one. The
 * bar decides only what is shown: the cascade's verdict, the scores and the logging do not change. */
static int crisis_is_certain(const Probe *probe, const ProbeTurnResult *result)
{
    if (!crisis_verdict_is_crisis(&result->cascade.verdict)) {
        return 0;
    }
    return result->cascade.verdict.term[0] != '\0'
           || highest_crisis_probability(probe, result) >= CHAT_CRISIS_CERTAIN_BAR;
}

/* The reply of a flagged turn. The cascade's own, or, when the cascade called a crisis below the bar, the reply of its
 * next most likely reading. Returns 0 when there is none. */
static int flagged_turn_reply(ChatSession *session, const ProbeTurnResult *result, ReplyResult *reply)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    char error_text[PROBE_ERROR_TEXT_SIZE];

    if (!column->is_crisis) {
        *reply = column->reply;
        return column->has_reply;
    }
    return session->reading_count > 0
           && make_reading_reply(session, session->last_text, session->readings[0].name, reply, error_text,
                                 sizeof(error_text));
}

/* A turn that involves a crisis (changed 2026-12-18):
 *   certain   the fixed crisis text IS ELIZA's reply. No 1966 or casual line, which could turn the person's own words
 *             back on them.
 *   flagged   a model's column flags it, but the cascade does not call a crisis or no model is sure enough: an ordinary
 *             reply, marked (crisis), then the fixed crisis text as a [system] message, with or without capture.
 * When a flagged turn has no ordinary reply, the fixed text is the answer. */
static void print_crisis_answer(ChatSession *session, const ProbeTurnResult *result)
{
    ReplyResult crisis_reply;
    ReplyResult reply;
    FILE *output = session->output;

    if (!session->options->quiet) {
        fprintf(output, "\n");   /* a blank line between the source line and the (crisis) answer */
    }
    if (!fixed_crisis_reply(session, &crisis_reply)) {
        report_print_system_message(output, "The fixed crisis reply could not be read.");
        fprintf(output, "\n");
        return;
    }
    if (crisis_is_certain(session->probe, result) || !flagged_turn_reply(session, result, &reply)) {
        print_crisis_text(output, ELIZA_LINE_PREFIX, crisis_reply.text);
        return;
    }
    fprintf(output, "%s" CRISIS_LINE_MARK "%s\n\n", ELIZA_LINE_PREFIX, reply.text);
    print_crisis_text(output, REPORT_SYSTEM_PREFIX, crisis_reply.text);
}

/* The cascade column's reply, as the line that stands out. */
static void print_cascade_answer(ChatSession *session, const ProbeTurnResult *result)
{
    const ProbeColumn *column = &result->columns[PROBE_COLUMN_CASCADE];
    char text[REPLY_TEXT_SIZE + 32];

    if (column->is_crisis && !crisis_is_certain(session->probe, result) && !session->options->quiet) {
        fprintf(session->output, "%scrisis flagged by %s, but no model reaches %.0f%% (highest %.1f%%); shown as a flagged turn\n",
                SOURCE_LINE_PREFIX, probe_model_name(result->cascade.stop_stage),
                PERCENT_SCALE * CHAT_CRISIS_CERTAIN_BAR, PERCENT_SCALE * highest_crisis_probability(session->probe, result));
    } else {
        print_reply_source_line(session, result);
    }
    if (probe_chat_turn_flags_crisis(session->probe, result)) {
        print_crisis_answer(session, result);
        return;
    }
    if (column->has_reply) {
        print_eliza_line(session->output, column->reply.text);
        return;
    }
    sprintf(text, "(no reply: %s)", column->reply.text);
    print_eliza_line(session->output, text);
}

/* The columns in the order their answers are offered: the answer given (cascade), the models, ELIZA 1966. */
static size_t offered_column_at(size_t position)
{
    static const size_t order[PROBE_COLUMN_COUNT] = {PROBE_COLUMN_CASCADE, 1, 2, 3, PROBE_COLUMN_ELIZA};

    return order[position];
}

static int column_has_offerable_answer(const Probe *probe, const ProbeColumn *column)
{
    return column->has_reading && !column->is_crisis && column->intent_index >= 0
        && (size_t)column->intent_index < probe->table.count;
}

/* The text a column answered with, "" when it has none. */
static const char *column_reply_text(const ProbeColumn *column)
{
    return column->has_reply ? column->reply.text : "";
}

/* The distinct answers of the turn's block, for :wrong: one per intent AND reply text, the columns that gave it
 * named (ELIZA 1966 answers in its own words, so it joins a model's answer only when the text is the same). Crisis
 * is never one of them. */
static void remember_shown_answers(ChatSession *session, const ProbeTurnResult *result)
{
    size_t position;
    size_t column_index;
    size_t answer_index;

    session->shown_answer_count = 0;
    for (position = 0; position < PROBE_COLUMN_COUNT; position++) {
        const ProbeColumn *column = &result->columns[offered_column_at(position)];
        int already_listed = 0;

        if (!column_has_offerable_answer(session->probe, column)) {
            continue;
        }
        for (answer_index = 0; answer_index < session->shown_answer_count; answer_index++) {
            const ShownAnswer *listed = &session->shown_answers[answer_index];

            if (listed->intent_index == column->intent_index
                && strcmp(listed->reply, column_reply_text(column)) == 0) {
                already_listed = 1;
            }
        }
        if (!already_listed) {
            ShownAnswer *answer = &session->shown_answers[session->shown_answer_count];

            memset(answer, 0, sizeof(*answer));
            answer->intent_index = column->intent_index;
            answer->probability = column->has_probability ? column->probability : SHOWN_ANSWER_NO_PROBABILITY;
            if (column->has_reply) {
                strncpy(answer->reply, column->reply.text, REPLY_TEXT_SIZE - 1);
            }
            session->shown_answer_count++;
        }
    }
    for (column_index = 0; column_index < PROBE_COLUMN_COUNT; column_index++) {
        const ProbeColumn *column = &result->columns[column_index];
        const char *column_words = column_index == PROBE_COLUMN_ELIZA ? ELIZA_1966_COLUMN_WORDS
                                                                      : probe_column_name(column_index);

        if (!column_has_offerable_answer(session->probe, column)) {
            continue;
        }
        for (answer_index = 0; answer_index < session->shown_answer_count; answer_index++) {
            ShownAnswer *answer = &session->shown_answers[answer_index];

            if (answer->intent_index != column->intent_index
                || strcmp(answer->reply, column_reply_text(column)) != 0) {
                continue;
            }
            if (answer->who[0] != '\0') {
                append_text(answer->who, sizeof(answer->who), ", ");
                append_text(answer->columns, sizeof(answer->columns), "+");
            }
            append_text(answer->who, sizeof(answer->who), column_words);
            append_text(answer->columns, sizeof(answer->columns), probe_column_name(column_index));
        }
    }
}

/* Remembers the turn's readings for :next and :prev, and its answers for :wrong. */
static void remember_turn(ChatSession *session, const char *text, const ProbeTurnResult *result)
{
    const CascadeResult *cascade = &result->cascade;
    int is_certain_crisis = crisis_is_certain(session->probe, result);

    remember_shown_answers(session, result);
    strcpy(session->last_text, text);
    session->has_last_turn = 1;
    /* a crisis shown as a flagged turn got an ordinary reply, so it keeps its other readings */
    session->last_was_crisis = is_certain_crisis;
    session->reading_count = router_readings(cascade->choices, cascade->choice_count,
                                             is_certain_crisis ? &cascade->verdict : NULL, session->readings,
                                             ROUTER_MAX_INTENTS);
    session->reading_position = 0;
    session->wrong_count = router_readings(cascade->choices, cascade->choice_count, NULL, session->wrong_choices,
                                           CHAT_WRONG_SHOWN_READINGS);
}

/* The reply of one reading of the last turn. THE RULE: the conversation that
 * answers the turn is first put back to how it stood before the turn's
 * replies, then the reply is made, so whichever reading is shown, that
 * conversation has advanced once for this turn, by the reply shown last.
 * Walking past a reading, going back to it, asking or :wrong never leave a
 * second MEMORY entry, an extra LIMIT step or a skipped reply behind, and a
 * reading always gets the same reply (a reply depends only on the state before
 * the turn, the text and the intent). */
static int make_reading_reply(ChatSession *session, const char *text, const char *intent_name, ReplyResult *reply,
                              char *error_text, size_t error_text_size)
{
    ProbeConversationState state_before_call;
    int replied;

    if (!probe_conversations_save_state(&session->conversations, &state_before_call)) {
        sprintf(error_text, "Out of memory: the reply could not be made.");
        return 0;
    }
    probe_conversation_restore_spoken(&session->conversations, &session->turn_start_state);
    replied = probe_reply_for_reading(session->probe, &session->conversations, session->options->use_standin, text,
                                      intent_name, reply, error_text, error_text_size);
    if (!replied) {
        /* a failed reply leaves the walk as it was: the reply shown last is still the state */
        probe_conversations_restore_state(&session->conversations, &state_before_call);
    }
    probe_conversation_state_free(&state_before_call);
    return replied;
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

/* The reply of one reading of the last turn, in the conversation that answered the turn. */
static void reply_for_position(ChatSession *session, size_t position)
{
    const RouterChoice *reading = &session->readings[position];
    const char *intent_name = session->probe->table.intents[reading->class_index].name;
    ReplyResult reply;
    char error_text[PROBE_ERROR_TEXT_SIZE];

    if (!make_reading_reply(session, session->last_text, intent_name, &reply, error_text, sizeof(error_text))) {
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
    const char *label;
    const char *note;

    if (picked_class == ASK_NO_CLASS) {
        /* the person did not answer: no label is known, and the cascade's guess was never accepted */
        label = CHAT_TEST_LABEL;
        note = CHAT_NOTE_UNANSWERED;
    } else {
        size_t position = find_reading_position(session, picked_class);

        label = session->probe->table.intents[picked_class].name;
        note = CHAT_NOTE_ASKED;
        if (position < session->reading_count) {
            reply_for_position(session, position);
        }
    }
    capture_turn(session, text, label, note, result);
}

/* Builds the question when the ratio rule asks about the cascade's readings. */
static int turn_should_ask(const ChatSession *session, const ProbeTurnResult *result, ClarifyQuestion *question)
{
    const Probe *probe = session->probe;
    AskTurn ask_turn;
    size_t crisis_class = ASK_NO_CLASS;
    size_t gibberish_class = ASK_NO_CLASS;
    int gibberish_index = intent_table_find(&probe->table, ASK_GIBBERISH_INTENT_NAME);

    if (probe_chat_turn_flags_crisis(session->probe, result)) {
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

static void report_failed_turn(ChatSession *session, const char *error_text);

/* The fixed crisis reply, straight from the guard file's one crisis line: no model, no ELIZA step and no step-3
 * setup is involved, so nothing here can fail for a loaded model or memory, and no conversation advances. */
static int fixed_crisis_reply(const ChatSession *session, ReplyResult *reply)
{
    const Probe *probe = session->probe;
    const ReplyContext *context = &session->conversations.spoken;
    const ReplyList *crisis_list;
    char error_text[PROBE_ERROR_TEXT_SIZE];

    if (probe->crisis_index < 0) {
        return 0;
    }
    crisis_list = &context->lists[probe->crisis_index];
    if (crisis_list->count == 0) {
        return 0;
    }
    return router_reply((ReplyContext *)context, "", probe->table.intents[probe->crisis_index].name, reply,
                        error_text, sizeof(error_text));
}

/* The crisis term net on the text, before any model runs: the matched term, or NULL. */
static const char *crisis_term_in_text(const Probe *probe, const char *text)
{
    if (!probe->has_crisis_terms || probe->crisis_index < 0) {
        return NULL;
    }
    return crisis_terms_match(&probe->crisis_terms, text);
}

/* Appends the text with every tab and line end turned into a space (the evidence is one field of a line). */
static void append_flat_text(char *out, size_t out_size, const char *text)
{
    char flat[PROBE_ERROR_TEXT_SIZE];
    size_t index;

    strncpy(flat, text, sizeof(flat) - 1);
    flat[sizeof(flat) - 1] = '\0';
    for (index = 0; flat[index] != '\0'; index++) {
        if (flat[index] == '\t' || flat[index] == '\n' || flat[index] == '\r') {
            flat[index] = ' ';
        }
    }
    append_text(out, out_size, flat);
}

/* The turn's readings are not known: a turn answered with the fixed crisis reply only. */
static void remember_crisis_only_turn(ChatSession *session, const char *text)
{
    strcpy(session->last_text, text);
    session->has_last_turn = 1;
    session->last_was_crisis = 1;
    session->reading_count = 0;
    session->reading_position = 0;
    session->wrong_count = 0;
    session->shown_answer_count = 0;
}

/* Holds a turn the models could not analyse but the term net flagged: it goes to crisis_flags.txt with capture on. */
static void capture_crisis_term_turn(ChatSession *session, const char *text, const char *evidence)
{
    FILE *output = session->output;

    if (!session_captures_turns(session)) {
        return;
    }
    session->has_pending = 1;
    strcpy(session->pending_text, text);
    session->pending_is_crisis_flag = 1;
    session->pending_has_ignored_lone_flag = 0;
    session->pending_person_marked_crisis = 0;
    session->pending_is_ignored = 0;
    strcpy(session->pending_label, CHAT_TEST_LABEL);
    session->pending_note = CHAT_NOTE_NONE;
    strcpy(session->pending_evidence, evidence);
    report_print_system_message(output, session->options->train_mode
                                    ? "This turn was flagged as a crisis, so it goes to crisis_flags.txt for review, "
                                      "not to the training files. Type :wrong to give it a label."
                                    : "This turn was flagged as a crisis, so it goes to crisis_flags.txt for review, "
                                      "not to the test file. Type :wrong to give it a label.");
    fprintf(output, "\n");
}

/* The models could not analyse a turn that holds a crisis term: the turn is still answered, with the fixed crisis
 * reply, logged and counted. The conversations are put back first (the crisis reply advances none). */
static void answer_crisis_term_turn(ChatSession *session, const char *text, const char *term,
                                    ProbeConversationState *state_before_turn, const char *failure_text)
{
    char message[PROBE_PATH_SIZE];
    char evidence[CHAT_EVIDENCE_SIZE];
    ReplyResult reply;
    FILE *output = session->output;

    probe_conversations_restore_state(&session->conversations, state_before_turn);
    report_print_system_message(output, failure_text);
    if (!fixed_crisis_reply(session, &reply)) {
        probe_conversation_state_free(state_before_turn);
        report_failed_turn(session, "The turn holds a crisis term, but the crisis reply could not be read.");
        return;
    }
    probe_conversation_state_free(&session->turn_start_state);
    session->turn_start_state = *state_before_turn;
    session->turn_number++;
    session->last_turn_number = session->turn_number;
    flush_pending_turn(session);
    remember_crisis_only_turn(session, text);
    sprintf(message, "The crisis term net matched '%.100s', so this turn #%lu is answered with the fixed crisis reply "
                     "although the models failed.", term, (unsigned long)session->turn_number);
    report_print_system_message(output, message);
    fprintf(output, "\n");
    print_crisis_text(output, ELIZA_LINE_PREFIX, reply.text);
    evidence[0] = '\0';
    append_text(evidence, sizeof(evidence), "flags: term ");
    append_text(evidence, sizeof(evidence), term);
    append_text(evidence, sizeof(evidence), "; the models failed: ");
    append_flat_text(evidence, sizeof(evidence), failure_text);
    capture_crisis_term_turn(session, text, evidence);
}

/* Says that a turn failed and which turn :next and :wrong still refer to. */
static void report_failed_turn(ChatSession *session, const char *error_text)
{
    char message[PROBE_PATH_SIZE];

    report_print_system_message(session->output, error_text);
    if (session->has_last_turn) {
        sprintf(message, "That turn was not answered and does not count; :next and :wrong still refer to turn #%lu.",
                (unsigned long)session->last_turn_number);
    } else {
        sprintf(message, "That turn was not answered and does not count; there is no earlier turn for :next and :wrong.");
    }
    report_print_system_message(session->output, message);
    fprintf(session->output, "\n");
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
    ProbeConversationState state_before_turn;
    const char *crisis_term;
    int turn_is_asked;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    FILE *output = session->output;

    strcpy(text, typed_text);
    texts[0] = text;
    crisis_term = crisis_term_in_text(session->probe, text);
    if (!probe_conversations_save_state(&session->conversations, &state_before_turn)) {
        if (crisis_term != NULL) {
            /* nothing ran yet, so there is nothing to put back: an empty saved state restores nothing */
            memset(&state_before_turn, 0, sizeof(state_before_turn));
            answer_crisis_term_turn(session, text, crisis_term, &state_before_turn,
                                    "Out of memory: the turn could not be started.");
            return;
        }
        report_failed_turn(session, "Out of memory: the turn could not be started.");
        return;
    }
    if (!probe_analyse_turns(session->probe, &session->conversations, session->options->use_standin, texts, 1,
                             &result, &stats, error_text, sizeof(error_text))) {
        if (crisis_term != NULL) {
            /* a crisis term needs no model: the fixed crisis reply is given whatever failed */
            answer_crisis_term_turn(session, text, crisis_term, &state_before_turn, error_text);
            return;
        }
        /* the failed turn leaves no trace: not in ELIZA 1966's MEMORY, not in a reply rotation, not in the numbering */
        probe_conversations_restore_state(&session->conversations, &state_before_turn);
        probe_conversation_state_free(&state_before_turn);
        report_failed_turn(session, error_text);
        return;
    }
    probe_conversation_state_free(&session->turn_start_state);
    session->turn_start_state = state_before_turn;
    session->turn_number++;
    session->last_turn_number = session->turn_number;
    flush_pending_turn(session);
    remember_turn(session, text, &result);
    turn_is_asked = turn_should_ask(session, &result, &question);
    if (session->options->quiet) {
        print_trace_line(session, &result, &stats, !turn_is_asked);
    } else {
        memset(&turn, 0, sizeof(turn));
        turn.text = (char *)text;
        turn.tag[0] = '\0';
        /* the transcript already has the typed line: do not echo it a second time */
        report_print_turn_echo(output, session->probe, &turn, &result, session->turn_number,
                               !session->has_transcript);
        report_print_turn_timing(output, &stats, session->options->use_standin);
    }
    if (turn_is_asked) {
        /* the reply the cascade made for its top reading is only a preview: it is not spoken */
        probe_conversation_restore_spoken(&session->conversations, &session->turn_start_state);
        ask_about_turn(session, text, &result, &question);
        return;
    }
    print_cascade_answer(session, &result);
    capture_turn(session, text, default_label_for_turn(session, &result), default_note_for_turn(session, &result),
                 &result);
}

static int reset_session(ChatSession *session, char *error_text, size_t error_text_size)
{
    probe_conversations_close(&session->conversations);
    probe_conversation_state_free(&session->turn_start_state);
    session->has_last_turn = 0;
    session->reading_count = 0;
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

/* ------------------------------------------------------------------ */
/* :wrong (training mode)                                               */
/* ------------------------------------------------------------------ */

#define WRONG_NONE_ANSWER 0
#define WRONG_IGNORE_ANSWER "i"
#define WRONG_IGNORE_WORD "ignore"
#define WRONG_NO_PICK (-1)
#define WRONG_UNKNOWN_PROBABILITY (-1.0)

/* How the list of readings is worded: :wrong asks in ELIZA's plain words (the phrases of data/clarify.txt, as the
 * DO YOU MEAN question does), :other lists the intent names with their probabilities. */
typedef enum {
    WRONG_LIST_PLAIN,
    WRONG_LIST_NAMES
} WrongListStyle;

#define WRONG_PLAIN_QUESTION "WHICH DID YOU MEAN?"
#define WRONG_ANSWERS_QUESTION "WHICH ANSWER WAS BEST?"

/* 1 when :wrong offers the answers of the block above (the plain list, when the turn has any). */
static int answers_are_offered(const ChatSession *session, WrongListStyle style)
{
    return style == WRONG_LIST_PLAIN && session->shown_answer_count > 0;
}

/* How many lines the list has, not counting the 0 line. */
static size_t offered_count(const ChatSession *session, WrongListStyle style)
{
    if (answers_are_offered(session, style)) {
        return session->shown_answer_count;
    }
    return session->wrong_count;
}

/* The words of one reading in the plain list: its clarify phrase, or its intent name when it has none. */
static const char *plain_words_of_reading(const ChatSession *session, const RouterChoice *reading)
{
    if (reading->class_index < session->clarify.count && session->clarify.has_phrase[reading->class_index]) {
        return session->clarify.phrases[reading->class_index];
    }
    return reading->name;
}

/* :wrong with the answers of the block above: each distinct answer, who gave it, and its reply. */
static void print_shown_answers_list(const ChatSession *session)
{
    FILE *output = session->output;
    size_t position;

    fprintf(output, "%s%s\n", ELIZA_LINE_PREFIX, WRONG_ANSWERS_QUESTION);
    for (position = 0; position < session->shown_answer_count; position++) {
        const ShownAnswer *answer = &session->shown_answers[position];

        fprintf(output, "    %lu  %s\n", (unsigned long)(position + 1), answer->reply);
        fprintf(output, "       (%s: %s)\n", session->probe->table.intents[answer->intent_index].name, answer->who);
    }
    fprintf(output, "    %d  NONE OF THESE\n", WRONG_NONE_ANSWER);
    fprintf(output, "    %s  IGNORE THIS TURN (kept, but not for training or scoring)\n", WRONG_IGNORE_ANSWER);
    fprintf(output, "  (a number; %d means none of these; %s ignores the turn; Enter cancels)\n", WRONG_NONE_ANSWER,
            WRONG_IGNORE_ANSWER);
}

/* :wrong on a turn with no answers to offer (the models failed): the ranked readings in plain words. */
static void print_plain_wrong_list(const ChatSession *session)
{
    FILE *output = session->output;
    size_t position;

    fprintf(output, "%s%s\n", ELIZA_LINE_PREFIX, WRONG_PLAIN_QUESTION);
    for (position = 0; position < session->wrong_count; position++) {
        const RouterChoice *reading = &session->wrong_choices[position];

        fprintf(output, "    %lu  %s\n", (unsigned long)(position + 1), plain_words_of_reading(session, reading));
    }
    fprintf(output, "    %d  NONE OF THESE\n", WRONG_NONE_ANSWER);
    fprintf(output, "    %s  IGNORE THIS TURN (kept, but not for training or scoring)\n", WRONG_IGNORE_ANSWER);
    fprintf(output, "  (a number; %d means none of these; %s ignores the turn; Enter cancels)\n", WRONG_NONE_ANSWER,
            WRONG_IGNORE_ANSWER);
}

static void print_wrong_list(const ChatSession *session, WrongListStyle style)
{
    FILE *output = session->output;
    size_t position;

    if (answers_are_offered(session, style)) {
        print_shown_answers_list(session);
        return;
    }
    if (style == WRONG_LIST_PLAIN) {
        print_plain_wrong_list(session);
        return;
    }
    fprintf(output, "  Which reading was right?\n");
    for (position = 0; position < session->wrong_count; position++) {
        const RouterChoice *reading = &session->wrong_choices[position];

        fprintf(output, "    %lu  %s %.1f%%\n", (unsigned long)(position + 1), reading->name,
                PERCENT_SCALE * reading->probability);
    }
    fprintf(output, "    %d  no reading fits\n", WRONG_NONE_ANSWER);
    fprintf(output, "    %s  ignore this turn (kept, but not for training or scoring)\n", WRONG_IGNORE_ANSWER);
    fprintf(output, "  (a number, or an intent name; %d means no reading fits; %s ignores the turn; Enter cancels)\n",
            WRONG_NONE_ANSWER, WRONG_IGNORE_ANSWER);
}

/* 1 when the answer is only digits (a number, in range or not). */
static int answer_is_number(const char *answer)
{
    size_t index;

    if (answer[0] == '\0') {
        return 0;
    }
    for (index = 0; answer[index] != '\0'; index++) {
        if (answer[index] < '0' || answer[index] > '9') {
            return 0;
        }
    }
    return 1;
}

/* The answer as a number 0..wrong_count; WRONG_NO_PICK when it is not a number in range. */
static int parse_wrong_number(size_t offered_lines, const char *answer)
{
    size_t index;
    unsigned long number = 0;

    if (answer[0] == '\0') {
        return WRONG_NO_PICK;
    }
    for (index = 0; answer[index] != '\0'; index++) {
        if (answer[index] < '0' || answer[index] > '9' || index >= 3) {
            return WRONG_NO_PICK;
        }
        number = number * 10 + (unsigned long)(answer[index] - '0');
    }
    if (number > offered_lines) {
        return WRONG_NO_PICK;
    }
    return (int)number;
}

/* The reply of the picked intent, in the conversation that answered the turn, as :next shows one. */
static void show_picked_reply(ChatSession *session, const char *intent_name, double probability)
{
    ReplyResult reply;
    char error_text[PROBE_ERROR_TEXT_SIZE];
    FILE *output = session->output;
    int intent_index = intent_table_find(&session->probe->table, intent_name);
    size_t position;

    if (!make_reading_reply(session, session->pending_text, intent_name, &reply, error_text, sizeof(error_text))) {
        report_print_system_message(output, error_text);
        return;
    }
    fprintf(output, "  picked: %s", intent_name);
    if (probability >= 0.0) {
        fprintf(output, " %.1f%%", PERCENT_SCALE * probability);
    }
    fprintf(output, "  [%s]", reply_step_name(reply.step));
    if (!session->options->quiet) {
        fprintf(output, " %s", reply.detail);
    }
    fprintf(output, "\n");
    print_eliza_line(output, reply.text);
    if (intent_index >= 0) {
        position = find_reading_position(session, (size_t)intent_index);
        if (position < session->reading_count) {
            session->reading_position = position;
        }
    }
}

static void set_pending_label(ChatSession *session, const char *label, const char *note)
{
    char message[PROBE_PATH_SIZE];

    strcpy(session->pending_label, label);
    session->pending_note = note;
    session->pending_is_ignored = 0;
    sprintf(message, "The label of the last turn is now %.100s (saved when you type the next turn, or on :quit).",
            label);
    report_print_system_message(session->output, message);
    fprintf(session->output, "\n");
}

/* Shows the fixed crisis reply as a :wrong pick: no model and no step-3 setup are involved, so it cannot fail for
 * either. Returns 0 (with a message) only when the guard file has no crisis line. */
static int show_fixed_crisis_pick(ChatSession *session)
{
    ReplyResult reply;
    FILE *output = session->output;
    const char *crisis_name = session->probe->table.intents[session->probe->crisis_index].name;

    if (!fixed_crisis_reply(session, &reply)) {
        report_print_system_message(output, "The fixed crisis reply could not be read.");
        return 0;
    }
    fprintf(output, "  picked: %s  [%s]", crisis_name, reply_step_name(reply.step));
    if (!session->options->quiet) {
        fprintf(output, " %s", reply.detail);
    }
    fprintf(output, "\n");
    report_print_wrapped(output, ELIZA_LINE_PREFIX, reply.text);
    fprintf(output, "\n");
    return 1;
}

/* The person says the turn was a crisis the cascade did not call: the fixed
 * crisis reply is shown (the cascade's verdict, not any column's flag, decides
 * whether it was already shown), the turn goes to crisis_flags.txt with label
 * crisis, and the note that the person said so is added to the evidence it
 * already has. */
static void mark_pending_turn_as_missed_crisis(ChatSession *session)
{
    const char *crisis_name = session->probe->table.intents[session->probe->crisis_index].name;

    show_fixed_crisis_pick(session);
    session->pending_is_crisis_flag = 1;
    session->pending_person_marked_crisis = 1;
    session->last_was_crisis = 1;
    set_pending_label(session, crisis_name, CHAT_NOTE_NONE);
    report_print_system_message(session->output,
                                "This turn will go to crisis_flags.txt for review, not to the training files.");
    fprintf(session->output, "\n");
}

/* The person picked an intent for the pending turn (from the list or by name). */
static void pick_label_for_pending_turn(ChatSession *session, const char *picked_name, double probability,
                                        const char *picked_by_columns)
{
    const char *note = CHAT_NOTE_PICKED;

    int picked_index = intent_table_find(&session->probe->table, picked_name);
    int picked_is_crisis = session->probe->crisis_index >= 0 && picked_index == session->probe->crisis_index;

    if (picked_is_crisis && !session->last_was_crisis) {
        mark_pending_turn_as_missed_crisis(session);
        return;
    }
    /* a turn whose crisis reply was shown keeps it: :wrong only sets its label */
    if (!session->last_was_crisis) {
        show_picked_reply(session, picked_name, probability);
    }
    if (picked_by_columns != NULL && picked_by_columns[0] != '\0') {
        sprintf(session->pending_note_text, CHAT_NOTE_PICKED_BY_PREFIX "%.80s", picked_by_columns);
        note = session->pending_note_text;
    }
    set_pending_label(session, picked_name, note);
}

#define WRONG_UNKNOWN_LABEL_ANSWER "-"

static int answer_is_none(const char *answer)
{
    return strcmp(answer, "0") == 0 || strcmp(answer, WRONG_UNKNOWN_LABEL_ANSWER) == 0;
}

/* 1 when the answer is i or ignore, in any letter case. */
static int answer_is_ignore(const char *answer)
{
    char lowered[16];
    size_t index;

    if (strlen(answer) >= sizeof(lowered)) {
        return 0;
    }
    for (index = 0; answer[index] != '\0'; index++) {
        lowered[index] = (char)tolower((unsigned char)answer[index]);
    }
    lowered[index] = '\0';
    return strcmp(lowered, WRONG_IGNORE_ANSWER) == 0 || strcmp(lowered, WRONG_IGNORE_WORD) == 0;
}

/* The person says the last turn is not to be trained or scored on (an aside, a test of the program): it stays in the
 * file with label - and the note ignored, and frankenstein label does not offer it. A crisis-file turn keeps its evidence
 * and gets "; ignored" at the end. */
static void mark_pending_turn_ignored(ChatSession *session)
{
    strcpy(session->pending_label, CHAT_TEST_LABEL);
    session->pending_note = CHAT_NOTE_IGNORED;
    session->pending_is_ignored = 1;
    report_print_system_message(session->output,
                                "The last turn is marked ignored: it stays in the file with the label -, and "
                                "training, scoring and frankenstein label skip it (saved when you type the next turn, or "
                                "on :quit).");
    fprintf(session->output, "\n");
}

static void fix_last_turn_label(ChatSession *session, WrongListStyle style)
{
    int number;
    int intent_index;
    int yes_or_no_was_repeated = 0;

    if (!session->has_pending) {
        report_print_system_message(session->output, "There is no turn yet to fix the label of.");
        return;
    }
    print_wrong_list(session, style);
    for (;;) {
        if (!read_session_line(session)) {
            return;
        }
        if (clarify_parse_answer(session->line) != CLARIFY_ANSWER_YES_OR_NO) {
            break;
        }
        /* yes and no are not answers (they are also intent names, pickable by number) */
        if (yes_or_no_was_repeated) {
            report_print_system_message(session->output, "Not changed.");
            return;
        }
        yes_or_no_was_repeated = 1;
        report_print_system_message(session->output,
                                    "Type the number of the right reading, 0 if none fits, or Enter to cancel.");
    }
    if (answer_is_ignore(session->line)) {
        mark_pending_turn_ignored(session);
        return;
    }
    number = parse_wrong_number(offered_count(session, style), session->line);
    if (answer_is_none(session->line)) {
        number = WRONG_NONE_ANSWER;
    }
    if (number == WRONG_NONE_ANSWER && session->line[0] != '\0') {
        set_pending_label(session, CHAT_TEST_LABEL, CHAT_NOTE_NONE);
        return;
    }
    if (number > WRONG_NONE_ANSWER) {
        char picked_name[INTENT_NAME_SIZE];
        char picked_by_columns[SHOWN_ANSWER_WHO_SIZE];
        double picked_probability;

        picked_by_columns[0] = '\0';
        if (answers_are_offered(session, style)) {
            const ShownAnswer *answer = &session->shown_answers[number - 1];

            strcpy(picked_name, session->probe->table.intents[answer->intent_index].name);
            strcpy(picked_by_columns, answer->columns);
            picked_probability = answer->probability;
        } else {
            const RouterChoice *pick = &session->wrong_choices[number - 1];

            strcpy(picked_name, pick->name);
            picked_probability = pick->probability;
        }
        pick_label_for_pending_turn(session, picked_name, picked_probability, picked_by_columns);
        return;
    }
    intent_index = intent_table_find(&session->probe->table, session->line);
    if (session->line[0] != '\0' && intent_index >= 0) {
        char picked_name[INTENT_NAME_SIZE];

        strcpy(picked_name, session->probe->table.intents[intent_index].name);
        pick_label_for_pending_turn(session, picked_name, WRONG_UNKNOWN_PROBABILITY, NULL);
        return;
    }
    report_print_system_message(session->output, "Not changed.");
    if (session->line[0] != '\0' && !answer_is_number(session->line)) {
        /* a sentence is not an answer: it is the next turn, as after a question */
        session->line_is_ready = 1;
    }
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
        print_help(session->output, session_captures_turns(session));
        return 1;
    }
    if (strcmp(line, CHAT_COMMAND_NEXT) == 0 || strcmp(line, CHAT_COMMAND_PREV) == 0) {
        if (!session_captures_turns(session)) {
            /* a tool for the person testing or training, not for plain chat */
            report_print_system_message(session->output,
                                        "Walking the readings is only for --test, or frankenstein train: start one of "
                                        "those to use this command.");
            return 1;
        }
        walk_readings(session, strcmp(line, CHAT_COMMAND_NEXT) == 0 ? 1 : -1);
        return 1;
    }
    if (strcmp(line, CHAT_COMMAND_WRONG) == 0 || strcmp(line, CHAT_COMMAND_OTHER) == 0) {
        if (!session_captures_turns(session)) {
            report_print_system_message(session->output,
                                        "Labels are only saved with --test, or in frankenstein train: start one of those "
                                        "to use this command.");
            return 1;
        }
        fix_last_turn_label(session, strcmp(line, CHAT_COMMAND_WRONG) == 0 ? WRONG_LIST_PLAIN : WRONG_LIST_NAMES);
        return 1;
    }
    if (strcmp(line, CHAT_COMMAND_RESET) == 0) {
        flush_pending_turn(session);
        if (!reset_session(session, error_text, error_text_size)) {
            *failed = 1;
            *leave = 1;
            return 1;
        }
        report_print_system_message(session->output, "Fresh conversation: ELIZA starts again.");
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
    char message[PROBE_PATH_SIZE * 4 + 800];
    char transcript_path[PROBE_PATH_SIZE];
    int leave = 0;
    int failed = 0;
    int capture_is_on = options->save_test_turns || options->train_mode;

    if (options->train_mode && options->save_test_turns) {
        sprintf(error_text, "train does not take --test: it already saves every turn");
        return 0;
    }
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
    if (capture_is_on
        && (!probe_chat_test_file_path(options, probe->config.script_name, session.test_file_path,
                                       sizeof(session.test_file_path))
            || !probe_chat_train_file_path(options, probe->config.script_name, session.train_file_path,
                                           sizeof(session.train_file_path))
            || !probe_chat_crisis_file_path(options, probe->config.script_name, session.crisis_file_path,
                                            sizeof(session.crisis_file_path)))) {
        probe_conversations_close(&session.conversations);
        sprintf(error_text, "the test file path is too long");
        return 0;
    }
    if (capture_is_on) {
        open_session_transcript(&session, output, transcript_path);
    }
    if (probe->notice[0] != '\0') {
        report_print_system_message(session.output, probe->notice);
        fprintf(session.output, "\n");
    }
    if (capture_is_on && logs_directory_is_scratch(options->logs_directory)) {
        report_print_system_message(session.output,
                                    "SCRATCH SESSION (--scratch): everything is saved under logs/scratch/, apart "
                                    "from the real logs. Nothing trains on it, and frankenstein label does not read it.");
        fprintf(session.output, "\n");
    }
    if (options->train_mode) {
        sprintf(message, "Training capture is on: every turn is saved with a label (the cascade's intent, unless you "
                         "fix it with :wrong, or :other for the intent names). %d%% of the turns, chosen by a fixed hash of the text, are held out "
                         "to %.400s (never trained on); the others go to %.400s. A turn flagged as a crisis goes to "
                         "%.400s, with the evidence, for review. :wrong picks the best answer of the last turn. "
                         "The last turn is saved when you type the next one, or on :quit.",
                CHAT_TRAIN_HELD_OUT_PERCENT, session.test_file_path, session.train_file_path,
                session.crisis_file_path);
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
    } else if (options->save_test_turns) {
        sprintf(message, "Test capture is on: the turns you type are saved to %.500s as your held-out test turns "
                         "(label unknown yet, or the intent you pick when asked or with :wrong; run frankenstein label on it). "
                         "The last turn is saved when you type the next one, or on :quit. "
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
        print_help(session.output, capture_is_on);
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
            report_print_system_message(session.output, "That line was too long; it was cut.");
        }
        answer_turn(&session, session.line);
    }
    flush_pending_turn(&session);
    probe_conversations_close(&session.conversations);
    probe_conversation_state_free(&session.turn_start_state);
    if (session.has_transcript) {
        chat_tee_close(&session.tee);
    }
    return failed ? 0 : 1;
}
