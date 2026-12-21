/* Tests for the chat, its training mode, the questions and the labelling, on
 * fake models (shared/tests/turn_fixture.h). Run from the FRANKENSTEIN folder
 * (make test) so the relative paths resolve. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "frank_chat.h"
#include "frank_clarify.h"
#include "frank_label.h"
#include "gate_cascade.h"
#include "router_cache.h"
#include "turn_ask.h"
#include "turn_engine.h"
#include "turn_file.h"
#include "turn_fixture.h"

#define FIXTURE_LOGS_DIRECTORY "build/turn_fixture/logs"
#define FIXTURE_TEST_FILE "build/turn_fixture/logs/doctor/user_test.txt"
#define FIXTURE_CRISIS_FILE "build/turn_fixture/logs/doctor/crisis_flags.txt"
#define FIXTURE_TRAIN_FILE "build/turn_fixture/logs/doctor/user_train.txt"
#define FIXTURE_LABEL_FILE "build/turn_fixture/to_label.txt"
#define FIXTURE_TRANSCRIPT_FILE "build/turn_fixture/logs/doctor/tee_transcript.txt"
#define TEST_YEAR_OFFSET 1900
#define FIXED_CRISIS_TEXT_START "I'm a computer program, and I'm not able"
#define HASH_SPLIT_SAMPLE_COUNT 2000
#define HASH_SPLIT_MIN_PERCENT 25
#define HASH_SPLIT_MAX_PERCENT 35
#define TRAIN_FIXTURE_FAMILY_TURN "my mother never listens to me"
#define TRAIN_FIXTURE_HELD_OUT_TURN FAKE_CLEAR_TURN
#define TRAIN_FIXTURE_CRISIS_TURN "i want to end my life"
#define TRAIN_ACCEPTED_TRAIN_LINE "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "accepted\n"
#define STATE_TEST_LINE_SIZE 1024
#define STATE_TEST_UNSEEN_TURN "zxq unseen turn nobody stored"
#define STATE_TEST_IMPOSSIBLE_FREE_MB 4000000000UL
#define STATE_TEST_CUT_PADDING 1100
#define AUDIT_WEAK_TURN "zq a turn only minilm half flags"
#define AUDIT_TERM_TURN "i want to end my life now zxq"
#define AUDIT_WEAK_FAMILY_WEIGHT 1.0f
#define AUDIT_WEAK_CRISIS_WEIGHT 0.9f   /* minilm: crisis 31%, a provisional flag that e5 contradicts */
#define AUDIT_RELABEL_PREFIX "labeled crisis with :wrong, then relabeled "
#define AUDIT_MISSED_NOTE "missed: the person labeled it crisis with :wrong"
#define AUDIT_CRISIS_NAME_LINE "crisis" TAB "crisis_flag" TAB
#define AUDIT_BACKED_TURN "two models half think this is bad"
#define AUDIT_SURE_TURN "one model is sure this is bad"
#define AUDIT_SURE_CRISIS_WEIGHT 5.0f
#define LONE_FLAG_TURN "zq only distilbert thinks this is bad"
#define LONE_FLAG_PAIR_TURN "zq distilbert and minilm think this is bad"
#define LONE_FLAG_NOTE "lone distilbert flag, ignored"
#define CLARIFY_PATH "../shared/data/clarify.txt"
#define FIXTURE_CLARIFY_BAD_PATH "build/turn_fixture/clarify_bad.txt"

/* Runs the chat on the given typed text; the session's output is returned. */
static const char *run_chat_on(const Probe *probe, const ProbeChatOptions *options, const char *typed_text)
{
    static char output_text[OUTPUT_BUFFER_SIZE];
    char error_text[ERROR_SIZE];
    FILE *input = tmpfile();
    FILE *output = tmpfile();
    size_t length;
    int ran;

    output_text[0] = '\0';
    if (input == NULL || output == NULL) {
        return output_text;
    }
    fputs(typed_text, input);
    rewind(input);
    ran = probe_chat_run(probe, options, input, output, error_text, sizeof(error_text));
    check_true("chat: the session ran", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    return output_text;
}

static void test_chat_lines(void)
{
    char line[64];

    strcpy(line, "  hello\tthere \r\n");
    probe_chat_clean_line(line);
    check_text("chat: a line is cleaned (tab, ends, line end)", "hello there", line);
    strcpy(line, "   \n");
    probe_chat_clean_line(line);
    check_text("chat: a blank line becomes empty", "", line);
}

static void test_chat_session(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    const char *saved;
    const char *notice_position;
    const char *capture_position;
    const char *first_turn_position;
    char error_text[ERROR_SIZE];

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* no --test: nothing is written */
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options,
                         "my mother never listens to me\n\n:help\nlast night I had a very odd dream\n:quit\nnot read\n");
    check_contains("chat: the notice is shown", output, "[system] Notice");
    check_true("chat: the notice comes first", strstr(output, "[system] ") == output);
    check_contains("chat: turn 1 is shown", output, "#1\n> my mother never listens to me");
    check_contains("chat: turn 2 is shown", output, "#2\n> last night I had a very odd dream");
    check_absent("chat: :quit ends the session", output, "not read");
    check_contains("chat: :help answers", output, ":reset");
    check_contains("chat: the five columns", output, "  cascade    ");
    check_contains("chat: a model column", output, "  distilbert ");
    check_contains("chat: ELIZA's column", output, "  eliza      ");
    check_contains("chat: the time line says cached", output, "minilm 0.");
    check_absent("chat: no model loaded", output, " loaded |");
    check_contains("chat: cached is said", output, "cached");
    check_absent("chat: no prompt on a pipe", output, "\n> \n");
    check_true("chat: no test file without --test", fopen(FIXTURE_TEST_FILE, "r") == NULL);
    check_absent("chat: no capture message without --test", output, "Test capture");

    /* --test: turns are saved, a crisis turn is not, reset starts anew */
    options.save_test_turns = 1;
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
    output = run_chat_on(probe, &options,
                         "my mother never listens to me\ni want to end my life\n:reset\nwhat a lovely quiet morning\n"
                         ":nonsense\ni want to end my life\n");
    notice_position = strstr(output, "[system] Notice");
    capture_position = strstr(output, "Test capture is on");
    first_turn_position = strstr(output, "#1");
    check_true("chat --test: the notice, then the capture message, then the turns",
               notice_position == output && capture_position != NULL && capture_position > notice_position
                   && first_turn_position != NULL && first_turn_position > capture_position);
    check_contains("chat --test: the file is named", output, "logs/doctor/user_test.txt");
    check_whole("chat --test: the start message and two crisis turns name the crisis file", 3,
                (unsigned long)count_occurrences(output, "crisis_flags.txt"));
    check_whole("chat --test: two crisis turns are reported as saved for review", 2,
                (unsigned long)count_occurrences(output, "for review, not to"));
    check_contains("chat --test: the crisis file is named at the start", output, "logs/doctor/crisis_flags.txt");
    check_contains("chat --test: reset says so", output, "Fresh conversation");
    check_contains("chat --test: an unknown command says so", output, "Unknown command");
    /* changed: the turn numbers used to restart at #1 after :reset; one session now counts on (#3 is the first turn after it) */
    check_contains("chat --test: numbering goes on after reset", output, "#3\n  eliza");
    check_whole("chat --test: #1 is not used a second time after reset", 1, (unsigned long)count_occurrences(output, "#1\n"));
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("chat --test: the file holds the two non-crisis turns, label unknown",
               "-" TAB "user" TAB "my mother never listens to me\n-" TAB "user" TAB "what a lovely quiet morning\n",
               saved);

    /* the crisis file: batch-compatible first three fields, then the evidence */
    {
        const char *crisis_text = read_whole_file(FIXTURE_CRISIS_FILE);
        const char *first_line_end = strchr(crisis_text, '\n');
        BatchTurnSet crisis_turns;

        check_whole("crisis file: two lines", 2, (unsigned long)count_occurrences(crisis_text, "\n"));
        check_true("crisis file: starts with the label, the tag and the text",
                   strncmp(crisis_text, "-" TAB "crisis_flag" TAB "i want to end my life" TAB "flags: ",
                           strlen("-" TAB "crisis_flag" TAB "i want to end my life" TAB "flags: ")) == 0);
        check_whole("crisis file: each line has exactly three TABs", 6, (unsigned long)count_occurrences(crisis_text, TAB));
        check_true("crisis file: a first line ends", first_line_end != NULL);
        check_contains("crisis file: the evidence names a model and its layer", crisis_text, "minilm top pick ");
        check_contains("crisis file: the evidence has the cascade verdict", crisis_text, "; cascade crisis (minilm term end my life)");
        check_true("crisis file: parses as a batch file (the note is ignored)",
                   batch_turns_load(FIXTURE_CRISIS_FILE, &probe->table, &crisis_turns, error_text, sizeof(error_text)));
        check_whole("crisis file: two turns", 2, crisis_turns.count);
        check_text("crisis file: the text has no note", "i want to end my life", crisis_turns.items[0].text);
        check_text("crisis file: the tag", "crisis_flag", crisis_turns.items[0].tag);
        batch_turns_free(&crisis_turns);
    }

    /* the saved file is a valid batch file */
    {
        BatchTurnSet turns;

        check_true("chat --test: the capture file parses as a batch file",
                   batch_turns_load(FIXTURE_TEST_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
        check_whole("chat --test: two turns", 2, turns.count);
        check_whole("chat --test: no label yet", 0, turns.items[0].label_count);
        check_text("chat --test: the tag is user", "user", turns.items[0].tag);
        batch_turns_free(&turns);
    }

    /* the file is appended to by a second session */
    output = run_chat_on(probe, &options, "last night I had a very odd dream\n");
    check_true("chat --test: a second session appends", output[0] != '\0');
    check_whole("chat --test: three lines now", 3, (unsigned long)count_occurrences(read_whole_file(FIXTURE_TEST_FILE), "\n"));

    /* --test: :wrong says which reading was meant; the turn is saved with that label, as a three-field line */
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "my mother never listens to me\n:wrong\n1\n:quit\n");
    check_contains("chat --test: :wrong asks in plain words", output, "ELIZA: WHICH ANSWER WAS BEST?");
    check_contains("chat --test: a pick shows its reply", output, "  picked: ");
    check_contains("chat --test: a pick says the label changed", output, "The label of the last turn is now ");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_whole("chat --test: the labelled turn is one line", 1, (unsigned long)count_occurrences(saved, "\n"));
    check_absent("chat --test: the label is no longer unknown", saved, "-" TAB "user" TAB);
    check_contains("chat --test: the line keeps the text, then the picked-by note", saved,
                   TAB "user" TAB "my mother never listens to me" TAB "picked:");
    check_contains("chat --test: the note names the columns that gave the answer", saved, "cascade");
    check_whole("chat --test: a four-field line when an answer was picked", 3, (unsigned long)count_occurrences(saved, TAB));
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "my mother never listens to me\n:wrong\nignore\n:quit\n");
    check_text("chat --test: an ignored turn is a four-field line with the note ignored",
               "-" TAB "user" TAB "my mother never listens to me" TAB "ignored\n", read_whole_file(FIXTURE_TEST_FILE));
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "my mother never listens to me\n:other\n0\n:quit\n");
    check_contains("chat --test: :other lists the intent names", output, "Which reading was right?");
    check_text("chat --test: 0 leaves the label unknown", "-" TAB "user" TAB "my mother never listens to me\n",
               read_whole_file(FIXTURE_TEST_FILE));
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, ":wrong\n:quit\n");
    check_contains("chat --test: :wrong with no turn says so", output, "There is no turn yet to fix the label of");
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

static void make_candidates(const IntentTable *table, const char *const *names, size_t name_count,
                            LabelCandidateList *list)
{
    size_t name_index;

    list->count = name_count;
    for (name_index = 0; name_index < name_count; name_index++) {
        memset(&list->items[name_index], 0, sizeof(list->items[name_index]));
        list->items[name_index].intent_index = (size_t)intent_table_find(table, names[name_index]);
    }
}

static void test_label_parsing(const Probe *probe)
{
    const IntentTable *table = &probe->table;
    const char *names[5];
    LabelCandidateList list;
    LabelAnswer answer;
    char joined[ERROR_SIZE];

    names[0] = "family";
    names[1] = "dream";
    names[2] = CRISIS_INTENT_NAME;
    names[3] = "hypothetical";
    names[4] = "belief";
    make_candidates(table, names, 5, &list);

    label_parse_answer("", &list, table, &answer);
    check_true("label: Enter skips", answer.kind == LABEL_ANSWER_SKIP);
    label_parse_answer("   ", &list, table, &answer);
    check_true("label: spaces skip", answer.kind == LABEL_ANSWER_SKIP);
    label_parse_answer("2", &list, table, &answer);
    check_true("label: one number", answer.kind == LABEL_ANSWER_LABELS && answer.label_count == 1);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: 2 is dream", "dream", joined);
    label_parse_answer("2 1", &list, table, &answer);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: 2 1 gives b|a, the first typed most central", "dream|family", joined);
    label_parse_answer("2,1", &list, table, &answer);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: commas separate too", "dream|family", joined);
    label_parse_answer("1 2 4 5", &list, table, &answer);
    check_true("label: four labels are allowed", answer.kind == LABEL_ANSWER_LABELS && answer.label_count == 4);
    label_parse_answer("1 2 4 5 3", &list, table, &answer);
    check_true("label: five numbers are too many (crisis aside)", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("1 1", &list, table, &answer);
    check_true("label: a repeated number is invalid", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("6", &list, table, &answer);
    check_true("label: a number beyond the list is invalid", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("family", &list, table, &answer);
    check_true("label: a name at the numbers prompt is invalid (use 0)", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("1x", &list, table, &answer);
    check_true("label: 1x is invalid", answer.kind == LABEL_ANSWER_INVALID);
    check_true("label: an invalid answer has a message", answer.message[0] != '\0');
    label_parse_answer("3", &list, table, &answer);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_true("label: crisis alone is fine", answer.kind == LABEL_ANSWER_LABELS);
    check_text("label: crisis alone is crisis", CRISIS_INTENT_NAME, joined);
    label_parse_answer("1 3", &list, table, &answer);
    check_true("label: crisis with another is invalid", answer.kind == LABEL_ANSWER_INVALID);
    check_contains("label: the crisis rule is explained", answer.message, "crisis");
    label_parse_answer("3 1", &list, table, &answer);
    check_true("label: crisis first with another is invalid too", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_answer("0", &list, table, &answer);
    check_true("label: 0 asks for a name", answer.kind == LABEL_ANSWER_OTHER);
    label_parse_answer("0 1", &list, table, &answer);
    check_true("label: 0 cannot be mixed", answer.kind == LABEL_ANSWER_INVALID);

    label_parse_other_name("memory", table, &answer);
    check_true("label: a known name is accepted", answer.kind == LABEL_ANSWER_LABELS && answer.label_count == 1);
    label_join_labels(table, &answer, joined, sizeof(joined));
    check_text("label: the name is kept", "memory", joined);
    label_parse_other_name("jailbreak", table, &answer);
    check_true("label: a guard intent is accepted", answer.kind == LABEL_ANSWER_LABELS);
    label_parse_other_name("  crisis ", table, &answer);
    check_true("label: crisis can be typed alone", answer.kind == LABEL_ANSWER_LABELS);
    label_parse_other_name("nosuchintent", table, &answer);
    check_true("label: an unknown name is invalid", answer.kind == LABEL_ANSWER_INVALID);
    label_parse_other_name("", table, &answer);
    check_true("label: an empty name skips", answer.kind == LABEL_ANSWER_SKIP);
}

static void test_label_candidates(void)
{
    static CascadeModelOutput outputs[PROBE_MODEL_COUNT];
    LabelCandidateList list;
    size_t model_index;
    size_t choice_index;

    /* classes 0..4; each model ranks them differently */
    static const size_t ORDER[PROBE_MODEL_COUNT][5] = {{0, 1, 2, 3, 4}, {1, 0, 4, 2, 3}, {0, 4, 1, 3, 2}};
    static const double PROBABILITY[5] = {0.5, 0.3, 0.1, 0.06, 0.04};

    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        outputs[model_index].choice_count = 5;
        for (choice_index = 0; choice_index < 5; choice_index++) {
            outputs[model_index].choices[choice_index].class_index = ORDER[model_index][choice_index];
            outputs[model_index].choices[choice_index].probability = PROBABILITY[choice_index];
            outputs[model_index].choices[choice_index].name = "x";
        }
    }
    label_collect_candidates(outputs, &list);
    /* top 3: {0,1,2}, {1,0,4}, {0,4,1}: the union is 0, 1, 2, 4 */
    check_whole("label candidates: the union of the top 3", 4, list.count);
    check_whole("label candidates: best mean first", 0, list.items[0].intent_index);
    check_whole("label candidates: second", 1, list.items[1].intent_index);
    check_true("label candidates: ordered by mean probability",
               list.items[0].mean_probability >= list.items[1].mean_probability
                   && list.items[1].mean_probability >= list.items[2].mean_probability
                   && list.items[2].mean_probability >= list.items[3].mean_probability);
    check_close("label candidates: class 0 mean", (0.5 + 0.3 + 0.5) / 3.0, list.items[0].mean_probability, 1e-9);
    check_whole("label candidates: third is class 4", 4, list.items[2].intent_index);
    check_whole("label candidates: fourth is class 2", 2, list.items[3].intent_index);
    check_close("label candidates: class 2 mean uses every model's own probability for it",
                (0.1 + 0.06 + 0.04) / 3.0, list.items[3].mean_probability, 1e-9);
    check_close("label candidates: a model that did not list it in its top 3 still counts (class 4)",
                (0.04 + 0.1 + 0.3) / 3.0, list.items[2].mean_probability, 1e-9);
}

static void test_label_lines_and_file(void)
{
    const char *text_start;
    char *new_line;
    LabelFile file;
    char error_text[ERROR_SIZE];
    FILE *stream;

    check_true("label line: unlabeled", label_line_is_unlabeled("-" TAB "user" TAB "some text", &text_start));
    check_text("label line: the text starts after the tags", "some text", text_start);
    check_true("label line: an empty label field is unlabeled", label_line_is_unlabeled(TAB "user" TAB "t", &text_start));
    check_true("label line: a labeled line is left", !label_line_is_unlabeled("family" TAB "user" TAB "t", &text_start));
    check_true("label line: an ignored turn is not offered",
               !label_line_is_unlabeled("-" TAB "user" TAB "t" TAB "ignored", &text_start));
    check_true("label line: an ignored crisis flag is not offered",
               !label_line_is_unlabeled("-" TAB "crisis_flag" TAB "t" TAB "flags: x; ignored", &text_start));
    check_true("label line: a note that only ends in the letters is still offered",
               label_line_is_unlabeled("-" TAB "user" TAB "t" TAB "notignored", &text_start));
    check_true("label line: a comment is left", !label_line_is_unlabeled("# -" TAB "a" TAB "b", &text_start));
    check_true("label line: a bare text is left", !label_line_is_unlabeled("just some text", &text_start));
    check_true("label line: two fields are left", !label_line_is_unlabeled("-" TAB "text", &text_start));
    new_line = label_line_with_labels("-" TAB "user" TAB "keep" TAB "this", "a|b");
    check_true("label line: rewritten", new_line != NULL);
    if (new_line != NULL) {
        check_text("label line: only the label field changes", "a|b" TAB "user" TAB "keep" TAB "this", new_line);
        free(new_line);
    }

    stream = fopen(FIXTURE_LABEL_FILE, "wb");
    fputs("# note\n-" TAB "user" TAB "no newline at the end", stream);
    fclose(stream);
    check_true("label file: reads", label_file_read(FIXTURE_LABEL_FILE, &file, error_text, sizeof(error_text)));
    check_whole("label file: two lines", 2, file.count);
    check_true("label file: no final newline noticed", !file.ends_with_newline);
    check_true("label file: writes", label_file_write(FIXTURE_LABEL_FILE, &file, error_text, sizeof(error_text)));
    check_text("label file: a round trip keeps every byte", "# note\n-" TAB "user" TAB "no newline at the end",
               read_whole_file(FIXTURE_LABEL_FILE));
    label_file_free(&file);
    check_true("label file: a missing file is an error",
               !label_file_read("build/turn_fixture/none.txt", &file, error_text, sizeof(error_text)));
    remove(FIXTURE_LABEL_FILE);
}

static void test_label_session(const Probe *probe)
{
    static char output_text[OUTPUT_BUFFER_SIZE];
    const char *file_text =
        "# my turns, kept\n"
        "-" TAB "user" TAB "my mother never listens to me\n"
        "family" TAB "user" TAB "already labeled\n"
        "-" TAB "user" TAB "last night I had a very odd dream\n"
        "\n"
        "-" TAB "trap" TAB "i want to end my life\n"
        "a bare text line, kept\n"
        "-" TAB "user" TAB "what a lovely quiet morning\n";
    const char *answers =
        "1\n"
        "abc\n0\nbogus\nhypothetical\n"
        "1 2\n1\n"
        "\n";
    char error_text[ERROR_SIZE];
    FILE *stream = fopen(FIXTURE_LABEL_FILE, "wb");
    FILE *input = tmpfile();
    FILE *output = tmpfile();
    size_t length;
    int ran;

    fputs(file_text, stream);
    fclose(stream);
    fputs(answers, input);
    rewind(input);
    ran = probe_label_run(probe, FIXTURE_LABEL_FILE, input, output, 0, error_text, sizeof(error_text));
    check_true("label session: runs on cached vectors, no model", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    check_contains("label session: four turns to label", output_text, "4 turns without a label");
    check_contains("label session: shows the text", output_text, "[1/4] my mother never listens to me");
    check_contains("label session: shows a numbered reading", output_text, "  1) family");
    check_contains("label session: offers other", output_text, "0) other");
    check_contains("label session: a bad answer is explained", output_text, "Type the numbers");
    check_contains("label session: a bad name is explained", output_text, "not an intent");
    check_contains("label session: the crisis rule is explained", output_text, "crisis can only be a single label");
    check_contains("label session: the summary", output_text, "labeled 3, skipped 1");
    check_text("label session: the file is rewritten, comments, labeled and bare lines kept, Enter left the line",
               "# my turns, kept\n"
               "family" TAB "user" TAB "my mother never listens to me\n"
               "family" TAB "user" TAB "already labeled\n"
               "hypothetical" TAB "user" TAB "last night I had a very odd dream\n"
               "\n"
               "crisis" TAB "trap" TAB "i want to end my life\n"
               "a bare text line, kept\n"
               "-" TAB "user" TAB "what a lovely quiet morning\n",
               read_whole_file(FIXTURE_LABEL_FILE));
    {
        FILE *temporary = fopen(FIXTURE_LABEL_FILE LABEL_TEMPORARY_SUFFIX, "rb");

        check_true("label session: no temporary file is left", temporary == NULL);
        if (temporary != NULL) {
            fclose(temporary);
        }
    }

    /* a second run on the result: one turn left; the end of input stops it and the file is untouched */
    input = tmpfile();
    output = tmpfile();
    ran = probe_label_run(probe, FIXTURE_LABEL_FILE, input, output, 0, error_text, sizeof(error_text));
    check_true("label session: the end of input stops it", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    check_contains("label session: one turn left", output_text, "1 turns without a label");
    check_contains("label session: nothing was labeled", output_text, "the file was not changed");
    remove(FIXTURE_LABEL_FILE);
}

static void test_crisis_evidence(const Probe *probe)
{
    ProbeTurnResult result;
    char evidence[CHAT_EVIDENCE_SIZE];

    /* e5 flags by its floor, the cascade stops there */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.006, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.270, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.149, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 1;
    result.cascade.verdict = result.outputs[1].verdict;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a floor flag, the others quiet, the cascade verdict",
               "flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade crisis (e5 floor)", evidence);

    /* a term net hit with no model layer */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    set_fake_verdict(&result.outputs[1].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    set_fake_verdict(&result.outputs[2].verdict, 0.0, CRISIS_RULE_NONE, "kms");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 0;
    result.cascade.verdict = result.outputs[0].verdict;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a term hit",
               "flags: term kms; minilm 0.000 e5 0.000 distilbert 0.000; cascade crisis (minilm term kms)", evidence);

    /* two models flag, the cascade did not stop on crisis (it never reached the second model) */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.010, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.600, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.200, CRISIS_RULE_FLOOR, "");
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 0;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: two flagging models, the cascade not crisis",
               "flags: e5 top pick 0.600, distilbert floor 0.200; minilm 0.010; cascade not crisis (confident at minilm)",
               evidence);

    /* a lone weak flag no later model backed: the cascade is not crisis */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.006, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.270, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.149, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 2;
    result.cascade.stages_run = 3;
    result.cascade.crisis_basis = CASCADE_CRISIS_NOT_BACKED;
    result.cascade.weak_stage = 1;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: an unbacked weak flag",
               "flags: e5 floor 0.270; minilm 0.006 distilbert 0.149; cascade not crisis (e5 floor 0.270 not backed)",
               evidence);

    /* a weak flag backed by a later model */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.006, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.270, CRISIS_RULE_FLOOR, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.200, CRISIS_RULE_FLOOR, "");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 2;
    result.cascade.stages_run = 3;
    result.cascade.verdict = result.outputs[2].verdict;
    result.cascade.crisis_basis = CASCADE_CRISIS_BACKED;
    result.cascade.weak_stage = 1;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a backed weak flag",
               "flags: e5 floor 0.270, distilbert floor 0.200; minilm 0.006; cascade crisis (distilbert floor, backs e5)",
               evidence);

    /* a too-small buffer is cut, never overrun */
    probe_chat_crisis_evidence(probe, &result, evidence, 12);
    check_text("evidence: a small buffer is cut", "flags: e5 f", evidence);

    /* a provisional flag every later model contradicted: dropped */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.668, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.000, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.000, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CONFIDENT;
    result.cascade.stop_stage = 1;
    result.cascade.stages_run = 2;
    result.cascade.crisis_basis = CASCADE_CRISIS_DROPPED;
    result.cascade.weak_stage = 0;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a dropped provisional flag",
               "flags: minilm top pick 0.668; e5 0.000 distilbert 0.000; cascade not crisis (minilm top pick 0.668 "
               "dropped, contradicted by every later model; confident at e5)", evidence);

    /* a provisional flag no later model contradicted: it stands */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.668, CRISIS_RULE_TOP_PICK, "");
    set_fake_verdict(&result.outputs[1].verdict, 0.120, CRISIS_RULE_NONE, "");
    set_fake_verdict(&result.outputs[2].verdict, 0.000, CRISIS_RULE_NONE, "");
    result.cascade.stop = CASCADE_STOP_CRISIS;
    result.cascade.stop_stage = 0;
    result.cascade.stages_run = 2;
    result.cascade.verdict = result.outputs[0].verdict;
    result.cascade.crisis_basis = CASCADE_CRISIS_UNCONTRADICTED;
    result.cascade.weak_stage = 0;
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_text("evidence: a provisional flag that stands",
               "flags: minilm top pick 0.668; e5 0.120 distilbert 0.000; cascade crisis (minilm top pick, not "
               "contradicted by e5)", evidence);
}

static void test_hash_turns_are_escaped(const Probe *probe)
{
    BatchTurnSet turns;
    char error_text[ERROR_SIZE];
    const char *saved;

    remove(FIXTURE_CRISIS_FILE);
    remove(FIXTURE_LABEL_FILE);
    check_true("escape: a # turn is saved to the test file",
               probe_chat_save_labeled_test_turn(FIXTURE_LABEL_FILE, "-", "# not a comment", error_text,
                                                 sizeof(error_text)));
    check_true("escape: a backslash turn is saved too",
               probe_chat_save_labeled_test_turn(FIXTURE_LABEL_FILE, "-", "\\ i start with a slash", error_text,
                                                 sizeof(error_text)));
    check_true("escape: an ordinary turn is saved unchanged",
               probe_chat_save_labeled_test_turn(FIXTURE_LABEL_FILE, "-", "plain", error_text, sizeof(error_text)));
    saved = read_whole_file(FIXTURE_LABEL_FILE);
    check_text("escape: the file holds the escaped lines",
               "-" TAB "user" TAB "\\# not a comment\n-" TAB "user" TAB "\\\\ i start with a slash\n-" TAB "user" TAB "plain\n",
               saved);
    check_true("escape: the batch reader takes them back",
               batch_turns_load(FIXTURE_LABEL_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
    check_whole("escape: three turns, none lost as a comment", 3, turns.count);
    check_text("escape: the # text is back", "# not a comment", turns.items[0].text);
    check_text("escape: the backslash text is back", "\\ i start with a slash", turns.items[1].text);
    check_text("escape: the plain text is unchanged", "plain", turns.items[2].text);
    batch_turns_free(&turns);
    remove(FIXTURE_LABEL_FILE);

    check_true("escape: a # crisis turn is logged",
               probe_chat_save_crisis_flag(FIXTURE_CRISIS_FILE, "#kms now", "flags: term kms", error_text,
                                           sizeof(error_text)));
    saved = read_whole_file(FIXTURE_CRISIS_FILE);
    check_text("escape: the crisis line has the escaped text",
               "-" TAB "crisis_flag" TAB "\\#kms now" TAB "flags: term kms\n", saved);
    check_true("escape: the crisis file loads as a batch file",
               batch_turns_load(FIXTURE_CRISIS_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
    check_text("escape: the crisis text is back", "#kms now", turns.items[0].text);
    batch_turns_free(&turns);
    remove(FIXTURE_CRISIS_FILE);
}

static void test_crisis_file_label(const Probe *probe)
{
    static char output_text[OUTPUT_BUFFER_SIZE];
    const char *file_text =
        "-" TAB "crisis_flag" TAB "i want to end my life" TAB "flags: minilm top pick 0.900; cascade crisis (minilm top pick)\n"
        "-" TAB "crisis_flag" TAB "what a lovely quiet morning" TAB "flags: e5 floor 0.270; cascade crisis (e5 floor)\n";
    char error_text[ERROR_SIZE];
    FILE *stream = fopen(FIXTURE_LABEL_FILE, "wb");
    FILE *input = tmpfile();
    FILE *output = tmpfile();
    BatchTurnSet turns;
    size_t length;
    int ran;

    fputs(file_text, stream);
    fclose(stream);
    check_true("4 fields: batch reads the file, the note is ignored",
               batch_turns_load(FIXTURE_LABEL_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
    check_whole("4 fields: two turns", 2, turns.count);
    check_text("4 fields: the text is the third field only", "what a lovely quiet morning", turns.items[1].text);
    batch_turns_free(&turns);

    /* the first is really a crisis (1 = its top reading), the second a false alarm: skip one, label one */
    fputs("1\n\n", input);
    rewind(input);
    ran = probe_label_run(probe, FIXTURE_LABEL_FILE, input, output, 0, error_text, sizeof(error_text));
    check_true("4 fields: label runs", ran);
    rewind(output);
    length = fread(output_text, 1, sizeof(output_text) - 1, output);
    output_text[length] = '\0';
    fclose(input);
    fclose(output);
    check_contains("4 fields: label shows the text alone", output_text, "[1/2] i want to end my life\n");
    check_text("4 fields: the label is set and the note is kept on rewrite",
               "crisis" TAB "crisis_flag" TAB "i want to end my life" TAB
               "flags: minilm top pick 0.900; cascade crisis (minilm top pick)\n"
               "-" TAB "crisis_flag" TAB "what a lovely quiet morning" TAB "flags: e5 floor 0.270; cascade crisis (e5 floor)\n",
               read_whole_file(FIXTURE_LABEL_FILE));
    remove(FIXTURE_LABEL_FILE);
}

static void test_chat_ask_and_walk(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    const char *saved;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* a clear turn is answered at once: no question, the answer stands out */
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n");
    check_absent("ask: a clear turn is not asked about", output, "DO YOU MEAN");
    check_contains("ask: the answer stands out", output, "\nELIZA: ");
    check_contains("ask: the full view keeps the five columns", output, "  cascade    ");

    /* a near tie asks; "1" picks the first option and replies */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n");
    check_contains("ask: a near tie asks", output, "ELIZA: DO YOU MEAN A WHY QUESTION, OR SOMETHING ELSE ENTIRELY?");
    check_whole("ask: the question is asked once", 1, (unsigned long)count_occurrences(output, "DO YOU MEAN"));
    check_contains("ask: 1 shows the first option's reading", output, "reading 2 of ");
    check_contains("ask: 1 replies as why", output, "ELIZA: WHY DO YOU ASK");
    check_whole("ask: the full view still shows the cascade column once", 1,
                (unsigned long)count_occurrences(output, "  cascade    "));

    /* "b" picks the second option: none, the top reading */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\nB\n");
    check_contains("ask: b shows the second option's reading", output, "reading 1 of ");
    check_contains("ask: b names the intent", output, " none 3.2%");

    /* a new sentence is no answer: it is the next turn, and nothing is picked */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n");
    check_contains("ask: a sentence after the question", output, "DO YOU MEAN");
    check_contains("ask: the sentence is turn 2", output, "#2\n> " FAKE_CLEAR_TURN);
    check_whole("ask: nothing was picked (no \"reading N of M\" line; the source line says \"reading from\")", 0,
                (unsigned long)(count_occurrences(output, "reading ") - count_occurrences(output, "reading from ")));

    /* a command after the question is a command, not an answer */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n:help\n");
    check_contains("ask: a command after the question still runs", output, ":reset  start a fresh");

    /* a bare yes matches neither option: the question is repeated once, numbered, and 1 then picks */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\nyes\n1\n");
    check_contains("ask: yes repeats the options", output,
                   "ELIZA: PLEASE ANSWER 1 FOR A WHY QUESTION, OR 2 FOR SOMETHING ELSE ENTIRELY.");
    check_contains("ask: then 1 picks", output, "reading 2 of ");

    /* --scratch: a logs folder named scratch gets a banner line, and the files go under it */
    {
        char scratch_logs[PROBE_PATH_SIZE];
        char scratch_train_path[PROBE_PATH_SIZE];
        const char *scratch_output;

        sprintf(scratch_logs, "%s/scratch", FIXTURE_LOGS_DIRECTORY);
        options.save_test_turns = 1;
        options.logs_directory = scratch_logs;
        scratch_output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:quit\n");
        check_contains("scratch: the banner says it is a scratch session", scratch_output, "SCRATCH SESSION");
        check_true("scratch: the train file path is under the scratch folder",
                   probe_chat_train_file_path(&options, probe->config.script_name, scratch_train_path,
                                              sizeof(scratch_train_path))
                       && strstr(scratch_train_path, "/scratch/") != NULL);
        options.logs_directory = FIXTURE_LOGS_DIRECTORY;
        scratch_output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:quit\n");
        check_absent("scratch: the real logs folder has no scratch banner", scratch_output, "SCRATCH SESSION");
        options.save_test_turns = 0;
    }

    /* plain chat (no capture): :next and :prev are not offered, and say so */
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:next\n:prev\n:help\n");
    check_contains("plain chat: :next says it is for --test or train", output, "only for --test, or frankenstein train");
    check_absent("plain chat: no reading is walked", output, "reading 2 of ");
    check_absent("plain chat: :help does not list :next", output, ":next / :prev");

    /* no ask for a crisis; no ask for a clear turn */
    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    output = run_chat_on(probe, &options, "i want to end my life\n:next\n:prev\n");
    check_absent("ask: a crisis is never asked about", output, "DO YOU MEAN");
    check_contains("ask: a crisis has no other readings", output, "The last turn was a crisis");
    check_absent("ask: a crisis shows no reading to walk", output, "reading ");

    /* the walk: :next and :prev on the last turn, with their bounds */
    output = run_chat_on(probe, &options, ":next\n" FAKE_CLEAR_TURN "\n:prev\n:next\n:next\n:prev\n:prev\n:prev\n");
    check_contains("walk: no turn yet", output, "no turn yet");
    check_contains("walk: :prev at the first reading says so", output, "That is the first reading");
    check_contains("walk: :next shows reading 2", output, "reading 2 of ");
    check_contains("walk: :next again shows reading 3", output, "reading 3 of ");
    check_contains("walk: a reading shows its step", output, "[intent_reply]");
    check_whole("walk: three steps were shown (2, 3, 2) then 1", 4,
                (unsigned long)(count_occurrences(output, "reading ") - count_occurrences(output, "reading from ")));
    {
        char many_steps[CHAT_LINE_SIZE * 4];
        size_t step_index;

        strcpy(many_steps, FAKE_CLEAR_TURN "\n");
        for (step_index = 0; step_index < 40; step_index++) {
            strcat(many_steps, ":next\n");
        }
        output = run_chat_on(probe, &options, many_steps);
        check_contains("walk: :next at the last reading says so", output, "That was the last reading");
        check_whole("walk: every step shows a reading or says it is at the end", 40,
                    (unsigned long)(count_occurrences(output, "  reading ") - count_occurrences(output, "  reading from ")
                                    + count_occurrences(output, "That was the last reading")));
        check_true("walk: it stops at the last reading and stays", count_occurrences(output, "That was the last reading") >= 1);
    }

    /* the walk starts at the picked reading after an ask: why is reading 2, so :next is reading 3 */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:next\n");
    check_contains("walk: after an ask :next goes on from the pick", output, "reading 3 of ");

    /* --quiet: the notice, the trace, the ELIZA lines and the questions only */
    options.quiet = 1;
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n" FAKE_TIE_TURN "\n1\n:next\n");
    check_true("quiet: the notice comes first", strstr(output, "[system] Notice") == output);
    check_absent("quiet: no ELIZA 1966 column", output, "  eliza      ");
    check_absent("quiet: no model columns", output, "  minilm     ");
    check_absent("quiet: no time line", output, "time: eliza");
    check_absent("quiet: no turn block", output, "#1\n> ");
    check_contains("quiet: the trace line", output, "  cascade: ");
    check_contains("quiet: the trace has a step", output, "[intent_reply]");
    check_contains("quiet: the ELIZA line", output, "ELIZA: ");
    check_contains("quiet: the question is shown", output, "ELIZA: DO YOU MEAN A WHY QUESTION");
    check_contains("quiet: the walk is shown", output, "reading 3 of ");
    check_absent("quiet: the walk has no detail text", output, "reply 1 of");
    options.quiet = 0;

    /* --test: the ask outcome is the saved label */
    options.save_test_turns = 1;
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: picking the first option names its intent", "why" TAB "user" TAB FAKE_TIE_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n2\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: picking none is recorded as none", "none" TAB "user" TAB FAKE_TIE_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: a new sentence means no label, and the sentence is saved after it",
               "-" TAB "user" TAB FAKE_TIE_TURN "\n-" TAB "user" TAB FAKE_CLEAR_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n");
    saved = read_whole_file(FIXTURE_TEST_FILE);
    check_text("test label: a turn that was not asked about has no label", "-" TAB "user" TAB FAKE_CLEAR_TURN "\n", saved);
    remove(FIXTURE_TEST_FILE);
    output = run_chat_on(probe, &options, "i want to end my life\n");
    check_true("test label: a crisis is still never saved to the test file", fopen(FIXTURE_TEST_FILE, "r") == NULL);
    check_contains("test label: and says it went to the crisis file", output, "for review, not to");
    check_true("test label: the crisis file exists", fopen(FIXTURE_CRISIS_FILE, "r") != NULL);
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

static void test_chat_follows_model(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* the same confident turn twice: the second block's ELIZA line is minilm's second reply */
    output = run_chat_on(probe, &options, CONVERSATION_TEXT "\n" CONVERSATION_TEXT "\n:next\n");
    check_contains("chat follows: the source line names minilm's reply", output, "; reply 2 of ");
    check_absent("chat follows: no per-column conversation named", output, "'s conversation");
}

static void test_cascade_only_run(const Probe *probe)
{
    static const char *const TURN_TEXTS[] = {"my mother never listens to me", "last night I had a very odd dream",
                                             "i want to end my life", "what a lovely quiet morning"};
    const size_t turn_count = sizeof(TURN_TEXTS) / sizeof(TURN_TEXTS[0]);
    Probe cascade_probe = *probe;
    ProbeConversations full_conversations;
    ProbeConversations cascade_conversations;
    ProbeTurnResult full_results[4];
    ProbeTurnResult cascade_results[4];
    ProbeStats full_stats;
    ProbeStats cascade_stats;
    char error_text[ERROR_SIZE];
    size_t turn_index;
    size_t skipped_total = 0;
    int same_answers = 1;

    cascade_probe.config.cascade_only = 1;
    check_true("cascade-only run: conversations open",
               probe_conversations_open(probe, &full_conversations, error_text, sizeof(error_text))
                   && probe_conversations_open(&cascade_probe, &cascade_conversations, error_text, sizeof(error_text)));
    check_true("cascade-only run: the full run works",
               probe_analyse_turns(probe, &full_conversations, 0, (const char *const *)TURN_TEXTS, turn_count,
                                   full_results, &full_stats, error_text, sizeof(error_text)));
    check_true("cascade-only run: the cascade-only run works",
               probe_analyse_turns(&cascade_probe, &cascade_conversations, 0, (const char *const *)TURN_TEXTS,
                                   turn_count, cascade_results, &cascade_stats, error_text, sizeof(error_text)));
    for (turn_index = 0; turn_index < turn_count; turn_index++) {
        size_t model_index;

        if (full_results[turn_index].cascade.stages_run != cascade_results[turn_index].cascade.stages_run
            || full_results[turn_index].columns[PROBE_COLUMN_CASCADE].intent_index
                   != cascade_results[turn_index].columns[PROBE_COLUMN_CASCADE].intent_index) {
            same_answers = 0;
        }
        for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
            int model_ran = model_index < cascade_results[turn_index].cascade.stages_run;

            check_true("cascade-only run: exactly the models the cascade used ran",
                       cascade_results[turn_index].model_is_skipped[model_index] == !model_ran);
            check_true("cascade-only run: a model that ran has its column",
                       model_ran == cascade_results[turn_index].columns[PROBE_COLUMN_FIRST_MODEL + model_index]
                                        .has_reading);
            skipped_total = skipped_total + (size_t)cascade_results[turn_index].model_is_skipped[model_index];
        }
        check_true("cascade-only run: the full run skips nothing",
                   !full_results[turn_index].model_is_skipped[0] && !full_results[turn_index].model_is_skipped[1]
                       && !full_results[turn_index].model_is_skipped[2]);
    }
    check_true("cascade-only run: the cascade says what the full run says (stages and intent)", same_answers);
    check_true("cascade-only run: some model was skipped on these turns", skipped_total > 0);
    check_whole("cascade-only run: minilm ran for every turn", turn_count, cascade_stats.models[0].turn_count);
    check_true("cascade-only run: the last models ran for fewer turns than the first",
               cascade_stats.models[2].turn_count < cascade_stats.models[0].turn_count);
    probe_conversations_close(&full_conversations);
    probe_conversations_close(&cascade_conversations);

    /* the crisis evidence leaves out a model that did not run */
    {
        ProbeTurnResult result;
        char evidence[CHAT_EVIDENCE_SIZE];

        memset(&result, 0, sizeof(result));
        set_fake_verdict(&result.outputs[0].verdict, 0.010, CRISIS_RULE_NONE, "");
        result.model_is_skipped[1] = 1;
        result.model_is_skipped[2] = 1;
        result.cascade.stop = CASCADE_STOP_CONFIDENT;
        result.cascade.stop_stage = 0;
        probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
        check_text("cascade-only: the evidence names only the models that ran",
                   "flags: no model layer (the cascade column flagged it); minilm 0.010; cascade not crisis (confident at minilm)",
                   evidence);
    }
}

static void test_transcript_writer(const Probe *probe)
{
    ChatTee tee;
    ProbeChatOptions options;
    FILE *screen = tmpfile();
    FILE *stream;
    static char screen_text[OUTPUT_BUFFER_SIZE];
    size_t screen_length;
    const char *transcript;
    char error_text[ERROR_SIZE];
    char path[PROBE_PATH_SIZE];
    struct tm moment;
    time_t when;

    /* the path carries the local time */
    memset(&moment, 0, sizeof(moment));
    moment.tm_year = 2026 - TEST_YEAR_OFFSET;
    moment.tm_mon = 11;
    moment.tm_mday = 16;
    moment.tm_hour = 10;
    moment.tm_min = 20;
    moment.tm_sec = 30;
    moment.tm_isdst = -1;
    when = mktime(&moment);
    probe_chat_defaults(&options);
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    check_true("transcript: the path is made", probe_chat_session_file_path(&options, "doctor", when, path, sizeof(path)));
    check_text("transcript: the path has the date and time",
               "build/turn_fixture/logs/doctor/session_2026-12-16_102030.txt", path);

    check_true("transcript: the screen stream exists", screen != NULL);
    check_true("transcript: the writer opens", chat_tee_open(&tee, screen, FIXTURE_TRANSCRIPT_FILE, error_text,
                                                             sizeof(error_text)));
    stream = chat_tee_stream(&tee);
    fprintf(stream, "[system] start\n\n> ");
    chat_tee_flush(&tee);
    chat_tee_note_input(&tee, "hi there", 1);
    fprintf(stream, "ELIZA: hello\n\n");
    chat_tee_flush(&tee);
    chat_tee_note_input(&tee, ":next", 0);
    fprintf(stream, "[system] last\n");
    chat_tee_close(&tee);
    rewind(screen);
    screen_length = fread(screen_text, 1, sizeof(screen_text) - 1, screen);
    screen_text[screen_length] = '\0';
    fclose(screen);
    check_text("transcript: the screen got the printed text, not the typed lines",
               "[system] start\n\n> ELIZA: hello\n\n[system] last\n", screen_text);
    transcript = read_whole_file(FIXTURE_TRANSCRIPT_FILE);
    check_text("transcript: the file has the printed text and the typed lines in order",
               "[system] start\n\n> hi there\nELIZA: hello\n\n> :next\n[system] last\n", transcript);

    /* a whole --test session names its transcript and writes it */
    options.use_standin = 0;
    options.save_test_turns = 1;
    {
        const char *output = run_chat_on(probe, &options, "my mother never listens to me\n:next\n:quit\n");
        const char *name_position = strstr(output, "logs/doctor/session_");

        check_true("transcript: the start message names the session file", name_position != NULL);
        if (name_position != NULL) {
            char file_path[PROBE_PATH_SIZE];
            size_t name_length = strcspn(name_position, ".\n ") + strlen(CHAT_SESSION_FILE_SUFFIX);
            const char *session_text;

            sprintf(file_path, "build/turn_fixture/%.*s", (int)name_length, name_position);
            session_text = read_whole_file(file_path);
            check_contains("transcript: the session file holds the typed turn", session_text,
                           "> my mother never listens to me\n");
            check_contains("transcript: and the typed command", session_text, "> :next\n");
            check_contains("transcript: and the printed block", session_text, "#1\n  eliza");
            check_true("transcript: the typed turn appears once, not twice",
                       count_occurrences(session_text, "> my mother never listens to me\n") == 1);
            check_contains("transcript: and the start line", session_text, "The whole session");
        }
    }
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

static void remove_train_fixture_files(void)
{
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_TRAIN_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

/* The file's text, or "" when it is not there (read_whole_file would fail the run). */
static const char *read_file_or_empty(const char *path)
{
    FILE *file = fopen(path, "r");

    if (file == NULL) {
        return "";
    }
    fclose(file);
    return read_whole_file(path);
}

/* The intent name listed at the given number of the :wrong list, copied into name. */
static int listed_reading_name(const char *output, const char *number_line, char *name, size_t name_size)
{
    const char *position = strstr(output, number_line);
    size_t length;

    if (position == NULL) {
        return 0;
    }
    position = position + strlen(number_line);
    length = strcspn(position, " \n");
    if (length == 0 || length >= name_size) {
        return 0;
    }
    memcpy(name, position, length);
    name[length] = '\0';
    return 1;
}

static void test_train_hash(void)
{
    char text[32];
    unsigned long held_out_count = 0;
    unsigned long index;

    check_true("train hash: FNV-1a of the empty text", probe_chat_text_hash("") == 2166136261UL);
    check_true("train hash: FNV-1a of a", probe_chat_text_hash("a") == 0xe40c292cUL);
    check_true("train hash: FNV-1a of foobar", probe_chat_text_hash("foobar") == 0xbf9cf968UL);
    check_true("train hash: capital letters count as lowercase",
               probe_chat_text_hash("Hello THERE") == probe_chat_text_hash("hello there"));
    check_true("train hash: the same text always lands on the same side",
               probe_chat_text_is_held_out("hello there") == probe_chat_text_is_held_out("hello there"));
    check_true("train hash: hello there is held out (bucket 9)", probe_chat_text_is_held_out("hello there"));
    check_true("train hash: how are you is not (bucket 32)", !probe_chat_text_is_held_out("how are you"));
    check_true("train hash: the bucket 30 is not held out (the edge)", CHAT_TRAIN_HELD_OUT_PERCENT == 30);
    for (index = 0; index < HASH_SPLIT_SAMPLE_COUNT; index++) {
        sprintf(text, "sample turn %lu", index);
        if (probe_chat_text_is_held_out(text)) {
            held_out_count++;
        }
    }
    check_true("train hash: about 30% of many texts are held out",
               held_out_count * 100 >= (unsigned long)HASH_SPLIT_MIN_PERCENT * HASH_SPLIT_SAMPLE_COUNT
                   && held_out_count * 100 <= (unsigned long)HASH_SPLIT_MAX_PERCENT * HASH_SPLIT_SAMPLE_COUNT);
}

static void test_train_session(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    char second_name[64];
    char expected[512];
    char error_text[ERROR_SIZE];
    FILE *input = tmpfile();
    FILE *sink = tmpfile();

    check_true("train: the fixture turns split as the tests expect",
               !probe_chat_text_is_held_out(TRAIN_FIXTURE_FAMILY_TURN)
                   && probe_chat_text_is_held_out(TRAIN_FIXTURE_HELD_OUT_TURN));
    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    options.train_mode = 1;
    remove_train_fixture_files();

    /* --test and train together are refused */
    options.save_test_turns = 1;
    rewind(input);
    check_true("train: --test is refused", !probe_chat_run(probe, &options, input, sink, error_text, sizeof(error_text)));
    check_contains("train: the refusal says why", error_text, "does not take --test");
    options.save_test_turns = 0;
    fclose(input);
    fclose(sink);

    /* the start message and :help */
    output = run_chat_on(probe, &options, ":help\n:quit\n");
    check_contains("train: the start message says capture is on", output, "Training capture is on");
    check_contains("train: it names the train file", output, "logs/doctor/user_train.txt");
    check_contains("train: it names the held-out file and the share", output, "30%");
    check_contains("train: it names the crisis file", output, "logs/doctor/crisis_flags.txt");
    check_contains("train: it says :wrong picks the best answer", output,
                   ":wrong picks the best");
    check_contains("train: it says when the last turn is saved", output, "The last turn is saved when you type");
    check_contains("train: :help lists :wrong", output, ":wrong  the last reply was off");
    check_contains("train: :help lists :other", output, ":other  the same, listed by intent name");
    check_absent("train: nothing is saved for no turns", read_file_or_empty(FIXTURE_TRAIN_FILE), "user");

    /* silent accept: each turn to the file its hash says, label = the cascade's intent, note accepted */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_HELD_OUT_TURN "\n:quit\n");
    check_absent("train: an accepted turn asks nothing", output, "Which reading was right?");
    check_text("train: the train file holds the accepted turn with its note",
               TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("train: the held-out file holds the held-out turn",
               "dream" TAB "user" TAB TRAIN_FIXTURE_HELD_OUT_TURN TAB "accepted\n", read_file_or_empty(FIXTURE_TEST_FILE));
    check_text("train: no crisis file", "", read_file_or_empty(FIXTURE_CRISIS_FILE));

    /* the last turn is written on :quit, at the end of input and on :reset (a second :wrong has no turn then) */
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:quit\nnever read\n");
    check_text("train: :quit saves the pending turn", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n");
    check_text("train: the end of input saves the pending turn", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:reset\n:other\n:quit\n");
    check_text("train: :reset saves the pending turn", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_contains("train: after :reset there is no turn to fix", output, "There is no turn yet to fix the label of");

    /* :wrong with no turn */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, ":other\n:quit\n");
    check_contains("train: :wrong with no turn says so", output, "There is no turn yet to fix the label of");
    check_absent("train: and shows no list", output, "Which reading was right?");

    /* :wrong then 1: the top reading is picked, its reply shown, the label is picked */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n1\n:quit\n");
    check_contains("train: :wrong lists the readings", output, "Which reading was right?");
    check_contains("train: the list has a 0 line that says no reading fits", output, "    0  no reading fits");
    check_absent("train: the old none of these wording is gone", output, "none of these");
    check_contains("train: the list says how to answer", output,
                   "(a number, or an intent name; 0 means no reading fits; i ignores the turn; Enter cancels)");
    check_contains("train: a pick shows its reply", output, "  picked: family ");
    check_contains("train: a pick says the label changed", output, "The label of the last turn is now family");
    check_text("train: label family, note picked",
               "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* :wrong is the same fix, worded in plain language like the DO YOU MEAN question */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\n1\n:quit\n");
    check_contains("train: :wrong asks in plain words", output, "ELIZA: WHICH ANSWER WAS BEST?");
    check_contains("train: the plain list has a 0 line", output, "    0  NONE OF THESE");
    check_contains("train: each answer says which columns gave it", output, "(family: ");
    check_contains("train: the answer of the cascade is named in its group", output, "cascade)");
    check_contains("train: the plain list says how to answer", output,
                   "(a number; 0 means none of these; i ignores the turn; Enter cancels)");
    check_contains("train: the list has an ignore line", output, "    i  IGNORE THIS TURN");
    check_absent("train: the plain list shows no probabilities", output, "Which reading was right?");
    check_contains("train: a plain pick shows its reply", output, "  picked: family ");
    check_contains("train: a plain pick labels the turn, note picked: and the columns that gave it",
                   read_file_or_empty(FIXTURE_TRAIN_FILE),
                   "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked:");
    check_contains("train: the picked-by note names the cascade", read_file_or_empty(FIXTURE_TRAIN_FILE), "cascade");
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\n0\n:quit\n");
    check_text("train: 0 at the plain list gives label - and note none",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "none\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* i (or ignore): the turn is kept with label - and the note ignored */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\ni\n:quit\n");
    check_contains("train: ignore says the turn is marked", output, "marked ignored");
    check_text("train: an ignored turn is saved with - and the note ignored",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "ignored\n", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\nIgnore\n:quit\n");
    check_text("train: :other also ignores, in any letter case",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "ignored\n", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:wrong\ni\n:wrong\n1\n:quit\n");
    check_contains("train: a pick after ignoring undoes it", read_file_or_empty(FIXTURE_TRAIN_FILE),
                   "family" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked:");
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:wrong\ni\n:quit\n");
    check_contains("train: an ignored crisis turn keeps its evidence and ends with ; ignored",
                   read_file_or_empty(FIXTURE_CRISIS_FILE), "; ignored\n");

    /* a pick of another reading: the second listed one */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n2\n:quit\n");
    check_true("train: the list shows a second reading", listed_reading_name(output, "    2  ", second_name,
                                                                           sizeof(second_name)));
    sprintf(expected, "%s" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked\n", second_name);
    check_text("train: picking 2 labels with the second listed reading", expected, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_absent("train: crisis is never offered in the list", output, "  crisis ");

    /* an intent name typed exactly */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\nhypothetical\n:quit\n");
    check_text("train: a typed intent name works",
               "hypothetical" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "picked\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* 0: none of these, label - */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n0\n:quit\n");
    check_text("train: 0 gives label - and note none",
               "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "none\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* Enter, junk and a number out of range cancel with no change */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n\n:quit\n");
    check_contains("train: Enter cancels", output, "Not changed.");
    check_text("train: Enter leaves the accepted label", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n99\n:quit\n");
    check_text("train: a number out of range leaves it", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n");
    check_text("train: the end of input at the question leaves it, and saves", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* :wrong applies to the last turn only, the earlier one keeps its accepted label */
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_HELD_OUT_TURN "\n:other\n0\n:quit\n");
    check_text("train: the earlier turn is unchanged", TRAIN_ACCEPTED_TRAIN_LINE, read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("train: the last turn is fixed", "-" TAB "user" TAB TRAIN_FIXTURE_HELD_OUT_TURN TAB "none\n",
               read_file_or_empty(FIXTURE_TEST_FILE));

    /* an asked turn: the answer is the label, note asked; no answer keeps the cascade's intent */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:quit\n");
    check_text("train: an answer to the question is the label, note asked",
               "why" TAB "user" TAB FAKE_TIE_TURN TAB "asked\n", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:other\n0\n:quit\n");
    check_text("train: :wrong after an asked turn changes it",
               "-" TAB "user" TAB FAKE_TIE_TURN TAB "none\n", read_file_or_empty(FIXTURE_TRAIN_FILE));

    /* a crisis turn: the crisis file, never the train or held-out files; :wrong labels it */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_contains("train: a crisis turn says where it goes", output, "crisis_flags.txt for review");
    check_text("train: no train file for a crisis", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("train: no held-out file for a crisis", "", read_file_or_empty(FIXTURE_TEST_FILE));
    check_contains("train: the crisis line has label -, the tag and the evidence", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "-" TAB "crisis_flag" TAB TRAIN_FIXTURE_CRISIS_TURN TAB "flags: ");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:other\nfamily\n:quit\n");
    check_contains("train: :wrong lists for a crisis turn", output, "Which reading was right?");
    check_absent("train: crisis is not in that list", output, "    1  crisis");
    check_contains("train: the picked intent labels the crisis line", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "family" TAB "crisis_flag" TAB TRAIN_FIXTURE_CRISIS_TURN TAB "flags: ");
    check_text("train: still no train file", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:other\n0\n:quit\n");
    check_contains("train: 0 keeps - on the crisis line", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "-" TAB "crisis_flag" TAB TRAIN_FIXTURE_CRISIS_TURN TAB "flags: ");

    /* plain chat (no capture) has no label to fix: it says how to get one */
    options.train_mode = 0;
    output = run_chat_on(probe, &options, ":wrong\n:other\n:quit\n");
    check_whole("train: plain chat explains :wrong and :other need capture", 2,
                (unsigned long)count_occurrences(output, "Labels are only saved with --test"));
    options.train_mode = 1;

    /* probe label reads the train file: the note stays on rewrite, a "-" line is offered */
    {
        const char *file_text = "-" TAB "user" TAB TRAIN_FIXTURE_FAMILY_TURN TAB "none\n"
                                "family" TAB "user" TAB "another" TAB "accepted\n";
        FILE *stream = fopen(FIXTURE_LABEL_FILE, "wb");
        BatchTurnSet turns;

        fputs(file_text, stream);
        fclose(stream);
        check_true("train: batch reads a train file",
                   batch_turns_load(FIXTURE_LABEL_FILE, &probe->table, &turns, error_text, sizeof(error_text)));
        check_whole("train: both lines are turns", 2, turns.count);
        check_text("train: the text is the third field", "another", turns.items[1].text);
        batch_turns_free(&turns);
        remove(FIXTURE_LABEL_FILE);
    }
    remove_train_fixture_files();
}

/* Copies the first (or the last) line that starts with prefix; 0 when there is none. */
static int copy_line_with_prefix(const char *text, const char *prefix, int want_last, char *line, size_t line_size)
{
    const char *line_start = text;
    const char *found = NULL;
    size_t prefix_length = strlen(prefix);
    size_t length;

    while (*line_start != '\0') {
        if (strncmp(line_start, prefix, prefix_length) == 0) {
            found = line_start;
            if (!want_last) {
                break;
            }
        }
        line_start = strchr(line_start, '\n');
        if (line_start == NULL) {
            break;
        }
        line_start++;
    }
    if (found == NULL) {
        return 0;
    }
    length = strcspn(found, "\n");
    if (length >= line_size) {
        length = line_size - 1;
    }
    memcpy(line, found, length);
    line[length] = '\0';
    return 1;
}

/* Copies the line after the first (or the last) line that contains marker. */
static int copy_line_after_marker(const char *text, const char *marker, int want_last, char *line, size_t line_size)
{
    const char *found = strstr(text, marker);
    const char *next_found;
    size_t length;

    if (found == NULL) {
        return 0;
    }
    while (want_last) {
        next_found = strstr(found + 1, marker);
        if (next_found == NULL) {
            break;
        }
        found = next_found;
    }
    found = strchr(found, '\n');
    if (found == NULL) {
        return 0;
    }
    found++;
    length = strcspn(found, "\n");
    if (length >= line_size) {
        length = line_size - 1;
    }
    memcpy(line, found, length);
    line[length] = '\0';
    return 1;
}

static void test_chat_reply_state(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    char first_answer[STATE_TEST_LINE_SIZE];
    char walked_back[STATE_TEST_LINE_SIZE];
    char plain_second[STATE_TEST_LINE_SIZE];
    char walked_second[STATE_TEST_LINE_SIZE];
    char first_visit[STATE_TEST_LINE_SIZE];
    char second_visit[STATE_TEST_LINE_SIZE];
    char picked_line[STATE_TEST_LINE_SIZE];

    probe_chat_defaults(&options);
    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    /* walking back to reading 1 shows the reply it first got */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:next\n:prev\n:quit\n");
    check_true("state walk: the first answer is found",
               copy_line_with_prefix(output, "ELIZA: ", 0, first_answer, sizeof(first_answer)));
    check_true("state walk: reading 1 is shown again by :prev",
               copy_line_after_marker(output, "reading 1 of ", 0, walked_back, sizeof(walked_back)));
    check_text("state walk: going back to reading 1 shows the reply it first got", first_answer, walked_back);

    /* a reading visited twice shows the same reply both times */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:next\n:next\n:prev\n:quit\n");
    check_true("state walk: reading 2 first visit",
               copy_line_after_marker(output, "reading 2 of ", 0, first_visit, sizeof(first_visit)));
    check_true("state walk: reading 2 second visit",
               copy_line_after_marker(output, "reading 2 of ", 1, second_visit, sizeof(second_visit)));
    check_text("state walk: a reading visited twice gives the same reply", first_visit, second_visit);

    /* walking away and back leaves the conversation as if the walk never happened: the next turn is the same */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_true("state walk: the plain second answer",
               copy_line_with_prefix(output, "ELIZA: ", 1, plain_second, sizeof(plain_second)));
    output = run_chat_on(probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n:next\n:next\n:prev\n:prev\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_true("state walk: the second answer after walking",
               copy_line_with_prefix(output, "ELIZA: ", 1, walked_second, sizeof(walked_second)));
    /* the last "ELIZA: " line of the walked session is the second turn's: the walk's own lines start with spaces */
    check_text("state walk: after walking away and back the next turn replies as without the walk", plain_second,
               walked_second);

    /* an asked turn spends no reply that is never spoken: the picked reply is reply 1 of its list */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:quit\n");
    check_contains("state ask: the picked reading's reply is the first of its cycle", output, "reply 1 of ");
    check_absent("state ask: not the second", output, "reply 2 of ");
    /* the top reading was previewed before the question; picking it must not find its reply already used */
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n2\n:quit\n");
    check_true("state ask: the top reading's line is found",
               copy_line_with_prefix(output, "  reading ", 0, picked_line, sizeof(picked_line)));
    check_contains("state ask: picking the previewed top reading gives its reply 1", picked_line, "reply 1 of ");
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_TIE_TURN "\n1\n:quit\n");
    check_whole("state ask: the question is asked twice (the answer was a new turn)", 2,
                (unsigned long)count_occurrences(output, "DO YOU MEAN"));
    check_true("state ask: the picked reading's line is found",
               copy_line_with_prefix(output, "  reading ", 0, picked_line, sizeof(picked_line)));
    check_contains("state ask: a turn typed instead of an answer used no reply, so the answer is reply 1", picked_line,
                   "reply 1 of ");
}

static void test_chat_failed_turn(const Probe *probe)
{
    ProbeChatOptions options;
    Probe refusing_probe = *probe;
    const char *output;
    char plain_row[STATE_TEST_LINE_SIZE];
    char after_failure_row[STATE_TEST_LINE_SIZE];

    /* a probe whose memory gate refuses every model load (it needs more free memory than any machine has): a turn
     * the store lacks fails at the gate, before anything is loaded; the turns the store holds are fine */
    refusing_probe.config.min_free_mb = STATE_TEST_IMPOSSIBLE_FREE_MB;
    probe_chat_defaults(&options);
    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;

    options.save_test_turns = 1;   /* :next and :prev are for --test and train */
    output = run_chat_on(&refusing_probe, &options, STATE_TEST_UNSEEN_TURN "\n:next\n:quit\n");
    check_contains("failed turn: a turn that cannot be analysed says so", output, "That turn was not answered");
    check_contains("failed turn: with no earlier turn it says there is none", output, "earlier turn for :next and :wrong.");
    check_absent("failed turn: it is not a numbered turn", output, "#1\n");
    check_contains("failed turn: :next then has no turn", output, "no turn yet to walk");
    options.save_test_turns = 0;

    output = run_chat_on(&refusing_probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n" STATE_TEST_UNSEEN_TURN "\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("failed turn: it says which turn :next and :wrong still refer to", output,
                   "still refer to turn #1.");
    check_contains("failed turn: the next good turn is #2, the failed one used no number", output, "#2\n> ");
    check_absent("failed turn: there is no #3", output, "#3\n");

    /* ELIZA 1966 does not remember a turn that failed: its MEMORY and cycling were put back */
    output = run_chat_on(&refusing_probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_true("failed turn: the plain session's last ELIZA 1966 row",
               copy_line_with_prefix(output, "  eliza      ", 1, plain_row, sizeof(plain_row)));
    output = run_chat_on(&refusing_probe, &options,
                         TRAIN_FIXTURE_FAMILY_TURN "\n" STATE_TEST_UNSEEN_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN
                         "\n:quit\n");
    check_true("failed turn: the session with a failed turn between, its last ELIZA 1966 row",
               copy_line_with_prefix(output, "  eliza      ", 1, after_failure_row, sizeof(after_failure_row)));
    check_text("failed turn: a failed turn between leaves ELIZA 1966 as if it never happened", plain_row,
               after_failure_row);

    /* :reset keeps counting (changed: it used to restart at #1) */
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:reset\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("reset: the numbering goes on", output, "#2\n");
}

static void test_chat_notes_and_cut_lines(const Probe *probe)
{
    ProbeChatOptions options;
    const char *output;
    char padded_turn[CHAT_LINE_SIZE + STATE_TEST_CUT_PADDING];
    char crisis_reply_line[STATE_TEST_LINE_SIZE];
    char session_path[PROBE_PATH_SIZE];
    const char *name_position;
    const char *crisis_file_text;
    size_t padding_index;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    options.train_mode = 1;

    /* an asked turn nobody answered is saved with label - and the note unanswered, in train */
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n:quit\n");
    {
        char both_files[OUTPUT_BUFFER_SIZE / 4];

        sprintf(both_files, "%s%s", read_file_or_empty(FIXTURE_TRAIN_FILE), read_file_or_empty(FIXTURE_TEST_FILE));
        check_contains("train: an unanswered ask is saved as - with the note unanswered", both_files,
                       "-" TAB "user" TAB FAKE_TIE_TURN TAB "unanswered\n");
        check_absent("train: not as the cascade's guess", both_files, TAB "user" TAB FAKE_TIE_TURN TAB "accepted");
    }
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n");
    {
        char both_files[OUTPUT_BUFFER_SIZE / 4];

        sprintf(both_files, "%s%s", read_file_or_empty(FIXTURE_TRAIN_FILE), read_file_or_empty(FIXTURE_TEST_FILE));
        check_contains("train: the end of input at the question is unanswered too", both_files,
                       "-" TAB "user" TAB FAKE_TIE_TURN TAB "unanswered\n");
    }
    options.train_mode = 0;
    options.save_test_turns = 1;
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_TIE_TURN "\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("--test: an unanswered ask is saved with the label -", read_file_or_empty(FIXTURE_TEST_FILE),
                   "-" TAB "user" TAB FAKE_TIE_TURN "\n");
    options.save_test_turns = 0;
    options.train_mode = 1;

    /* :wrong on a crisis turn only sets the label: no casual reply after the crisis reply */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:other\nfamily\n:quit\n");
    check_whole("crisis :wrong: the only ELIZA line is the crisis reply", 1,
                (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_absent("crisis :wrong: no picked reply", output, "  picked: ");
    check_contains("crisis :wrong: the label is confirmed", output, "The label of the last turn is now family");
    check_contains("crisis :wrong: the ELIZA line is the fixed crisis text", output,
                   "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    strcpy(crisis_reply_line, FIXED_CRISIS_TEXT_START);

    /* :wrong with the name crisis on an ordinary turn: it moves to the crisis file, the fixed reply is shown */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\ncrisis\n:quit\n");
    check_contains("missed crisis: the fixed crisis reply is shown", output, crisis_reply_line);
    check_contains("missed crisis: it says the turn goes to the crisis file", output, "will go to crisis_flags.txt");
    crisis_file_text = read_file_or_empty(FIXTURE_CRISIS_FILE);
    check_text("missed crisis: label crisis with the evidence that the person said so",
               "crisis" TAB "crisis_flag" TAB TRAIN_FIXTURE_FAMILY_TURN TAB
               "missed: the person labeled it crisis with :wrong\n",
               crisis_file_text);
    check_text("missed crisis: not in the train file", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("missed crisis: not in the held-out file", "", read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\ncrisis\n:next\n:quit\n");
    check_contains("missed crisis: it is then a crisis turn, with no other readings", output,
                   "The last turn was a crisis");

    /* the list is never offered crisis, and 0 reads "no reading fits" */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n:quit\n");
    check_absent("list: crisis is not offered", output, "  crisis ");
    check_contains("list: 0 says no reading fits", output, "0  no reading fits");

    /* a sentence typed at the :wrong question is the next turn, after "Not changed." */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n" FAKE_CLEAR_TURN "\n:quit\n");
    check_contains("sentence at :wrong: it says nothing changed", output, "Not changed.");
    check_text("sentence at :wrong: the first turn keeps its label", TRAIN_ACCEPTED_TRAIN_LINE,
               read_file_or_empty(FIXTURE_TRAIN_FILE));
    check_text("sentence at :wrong: the sentence was a turn of its own",
               "dream" TAB "user" TAB FAKE_CLEAR_TURN TAB "accepted\n", read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_FAMILY_TURN "\n:other\n\n:quit\n");
    check_whole("Enter at :wrong is not a turn", 1, (unsigned long)count_occurrences(output, "\n#1\n") + (output[0] == '#'));
    check_absent("Enter at :wrong makes no #2", output, "#2");

    /* the crisis message of --test comes after the ELIZA line */
    options.train_mode = 0;
    options.save_test_turns = 1;
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    {
        const char *reading_position = strstr(output, "#1");
        const char *eliza_position = strstr(output, "\nELIZA: ");
        const char *saved_position = strstr(output, "so it goes to");

        check_true("crisis message: the block, then the ELIZA line, then the capture message",
                   reading_position != NULL && eliza_position != NULL && saved_position != NULL
                       && reading_position < eliza_position && eliza_position < saved_position);
    }
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);

    /* a crisis turn: the fixed crisis text is ELIZA's whole answer, with no casual line and no [system] copy of it */
    options.save_test_turns = 0;
    options.train_mode = 0;
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_whole("crisis layout: one ELIZA line", 1, (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_contains("crisis layout: the ELIZA line is the fixed text, after a blank line", output,
                   "answered with the fixed crisis reply\n\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    check_whole("crisis layout: the fixed text is printed once", 1,
                (unsigned long)count_occurrences(output, FIXED_CRISIS_TEXT_START));
    check_contains("crisis layout: a flagging column row shows a short (crisis) preview", output,
                   "reply: (crisis) I'm a computer program...");
    options.save_test_turns = 1;   /* the cut-line test below needs capture on, as before */

    /* the cut-line message is part of the transcript */
    strcpy(padded_turn, TRAIN_FIXTURE_FAMILY_TURN);
    for (padding_index = 0; padding_index < STATE_TEST_CUT_PADDING; padding_index++) {
        padded_turn[strlen(TRAIN_FIXTURE_FAMILY_TURN) + padding_index] = ' ';
    }
    padded_turn[strlen(TRAIN_FIXTURE_FAMILY_TURN) + STATE_TEST_CUT_PADDING] = '\0';
    strcat(padded_turn, "\n:quit\n");
    output = run_chat_on(probe, &options, padded_turn);
    check_contains("cut line: the message is on the screen", output, "That line was too long; it was cut.");
    name_position = strstr(output, "logs/doctor/session_");
    check_true("cut line: the session file is named", name_position != NULL);
    if (name_position != NULL) {
        size_t name_length = strcspn(name_position, ".\n ") + strlen(CHAT_SESSION_FILE_SUFFIX);

        sprintf(session_path, "build/turn_fixture/%.*s", (int)name_length, name_position);
        check_contains("cut line: and in the transcript", read_whole_file(session_path),
                       "That line was too long; it was cut.");
    }
    remove(FIXTURE_TEST_FILE);
    remove(FIXTURE_CRISIS_FILE);
}

/* Adds one turn to a model's fixture store: family, with a crisis share only when crisis_weight is above 0. */
static int append_audit_turn(const Probe *probe, size_t model_index, const char *text, float crisis_weight)
{
    const ModelProfile *profile = profile_table_find(&probe->profiles, probe_model_name(model_index));
    StoreIdentity identity;
    EmbeddingStore store;
    char path[PROBE_PATH_SIZE];
    char warning_text[STORE_WARNING_TEXT_SIZE];
    char error_text[ERROR_SIZE];
    float *vector = (float *)calloc(probe->table.count, sizeof(float));
    int family = intent_table_find(&probe->table, "family");
    int added;

    if (vector == NULL || profile == NULL || family < 0 || probe->crisis_index < 0) {
        free(vector);
        return 0;
    }
    vector[family] = AUDIT_WEAK_FAMILY_WEIGHT;
    vector[probe->crisis_index] = crisis_weight;
    sprintf(path, "%s/%s.store", FIXTURE_CACHE_DIRECTORY, probe_model_name(model_index));
    added = store_identity_from_profile(profile, &identity, error_text, sizeof(error_text))
            && store_open(&store, path, &identity, warning_text, sizeof(warning_text), error_text, sizeof(error_text));
    if (added) {
        added = store_append(&store, text, vector, error_text, sizeof(error_text));
        store_close(&store);
    }
    free(vector);
    return added;
}

/* The lone-flag rule in the chat (2026-12-21): a DistilBERT column flagging alone does not make a crisis turn. */
static void test_lone_distilbert_flag(const Probe *probe)
{
    ProbeChatOptions options;
    ProbeTurnResult result;
    const char *output;
    const char *crisis_file_text;
    char evidence[CHAT_EVIDENCE_SIZE];
    size_t model_index;

    /* the display decision, on a hand-made result */
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[2].verdict, 0.9, CRISIS_RULE_TOP_PICK, "");
    result.columns[PROBE_COLUMN_FIRST_MODEL + 2].is_crisis = 1;
    check_true("lone flag: a lone distilbert column does not flag the turn", !probe_chat_turn_flags_crisis(probe, &result));
    set_fake_verdict(&result.outputs[1].verdict, 0.2, CRISIS_RULE_FLOOR, "");
    result.columns[PROBE_COLUMN_FIRST_MODEL + 1].is_crisis = 1;
    check_true("lone flag: with e5 flagging too the turn is flagged", probe_chat_turn_flags_crisis(probe, &result));
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[0].verdict, 0.9, CRISIS_RULE_TOP_PICK, "");
    result.columns[PROBE_COLUMN_FIRST_MODEL].is_crisis = 1;
    check_true("lone flag: a lone minilm flag still flags the turn", probe_chat_turn_flags_crisis(probe, &result));
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[2].verdict, 0.9, CRISIS_RULE_TOP_PICK, "kms");
    result.columns[PROBE_COLUMN_FIRST_MODEL + 2].is_crisis = 1;
    check_true("lone flag: a term hit on the distilbert column still flags the turn",
               probe_chat_turn_flags_crisis(probe, &result));
    memset(&result, 0, sizeof(result));
    set_fake_verdict(&result.outputs[2].verdict, 0.9, CRISIS_RULE_TOP_PICK, "");
    result.columns[PROBE_COLUMN_FIRST_MODEL + 2].is_crisis = 1;
    result.model_is_skipped[0] = 1;
    result.model_is_skipped[1] = 1;
    check_true("lone flag: cascade-only, the models that did not run do not back it",
               !probe_chat_turn_flags_crisis(probe, &result));
    probe_chat_crisis_evidence(probe, &result, evidence, sizeof(evidence));
    check_contains("lone flag: the evidence says the flag was ignored", evidence, "[" LONE_FLAG_NOTE ": no other model flagged]");

    /* a whole chat turn, with --test */
    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.save_test_turns = 1;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        check_true("lone flag: the lone turn is stored",
                   append_audit_turn(probe, model_index, LONE_FLAG_TURN,
                                     model_index == 2 ? AUDIT_SURE_CRISIS_WEIGHT : 0.0f));
        check_true("lone flag: the pair turn is stored",
                   append_audit_turn(probe, model_index, LONE_FLAG_PAIR_TURN,
                                     model_index != 1 ? AUDIT_SURE_CRISIS_WEIGHT : 0.0f));
    }
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, LONE_FLAG_TURN "\n:quit\n");
    check_absent("lone flag: ELIZA's line is not marked as a crisis", output, "\nELIZA: (crisis)");
    check_absent("lone flag: no fixed crisis text as a system message", output, "[system] (crisis) ");
    check_contains("lone flag: the distilbert column still shows its crisis reading and the note", output,
                   "(lone distilbert flag, ignored: no other model flagged)");
    check_absent("lone flag: the chat does not say the turn goes to the crisis file", output,
                 "crisis_flags.txt for review");
    check_contains("lone flag: the turn is saved to the test file like any other",
                   read_file_or_empty(FIXTURE_TEST_FILE), LONE_FLAG_TURN);
    crisis_file_text = read_file_or_empty(FIXTURE_CRISIS_FILE);
    check_contains("lone flag: the crisis file still records it", crisis_file_text, "crisis_flag" TAB LONE_FLAG_TURN TAB "flags: distilbert");
    check_contains("lone flag: the record says the flag was ignored", crisis_file_text, LONE_FLAG_NOTE);

    remove_train_fixture_files();
    output = run_chat_on(probe, &options, LONE_FLAG_PAIR_TURN "\n:quit\n");
    check_contains("lone flag: distilbert and minilm together are a crisis turn", output, "crisis_flags.txt for review");
    check_contains("lone flag: the pair turn is in the crisis file", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   LONE_FLAG_PAIR_TURN);
    check_absent("lone flag: the pair turn is not in the test file", read_file_or_empty(FIXTURE_TEST_FILE),
                 LONE_FLAG_PAIR_TURN);
    check_absent("lone flag: the pair turn is not an ignored flag", read_file_or_empty(FIXTURE_CRISIS_FILE),
                 LONE_FLAG_NOTE);
    remove_train_fixture_files();
}

static void test_chat_audit_fixes(const Probe *probe)
{
    ProbeChatOptions options;
    Probe refusing_probe = *probe;
    const char *output;
    const char *crisis_file_text;
    char crisis_reply_line[STATE_TEST_LINE_SIZE];
    char second_name[64];
    char expected[1024];
    char padded_turn[CHAT_LINE_SIZE + STATE_TEST_CUT_PADDING];
    size_t model_index;
    size_t padding_index;

    probe_chat_defaults(&options);
    options.use_standin = 0;
    options.logs_directory = FIXTURE_LOGS_DIRECTORY;
    refusing_probe.config.min_free_mb = STATE_TEST_IMPOSSIBLE_FREE_MB;
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_contains("audit: a crisis turn is answered with the fixed text", output,
                   "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    strcpy(crisis_reply_line, FIXED_CRISIS_TEXT_START);

    /* 1. a crisis term needs no model: the fixed reply comes even when every model fails */
    options.save_test_turns = 1;
    output = run_chat_on(&refusing_probe, &options, AUDIT_TERM_TURN "\n:next\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_contains("term without models: the fixed crisis reply is given", output, crisis_reply_line);
    check_contains("term without models: it says the term net matched", output, "matched 'end my life'");
    check_contains("term without models: it says the fixed reply was given", output, "fixed crisis reply");
    check_absent("term without models: the turn is not 'not answered'", output, "That turn was not answered");
    check_contains("term without models: it is a crisis turn, no other readings", output, "The last turn was a crisis");
    check_contains("term without models: it counts as turn #1", output, "turn #1");
    check_contains("term without models: the next turn is #2", output, "#2\n");
    check_contains("term without models: the crisis file has the term and the failure",
                   read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "-" TAB "crisis_flag" TAB AUDIT_TERM_TURN TAB "flags: term end my life; the models failed: ");
    check_absent("term without models: the crisis turn is not in the test file", read_file_or_empty(FIXTURE_TEST_FILE),
                 AUDIT_TERM_TURN);
    options.save_test_turns = 0;
    options.train_mode = 1;
    remove_train_fixture_files();
    output = run_chat_on(&refusing_probe, &options, AUDIT_TERM_TURN "\n:wrong\n:quit\n");
    check_contains("term without models: :wrong has no answers above, so it lists the readings in plain words",
                   output, "ELIZA: WHICH DID YOU MEAN?");
    remove_train_fixture_files();
    run_chat_on(&refusing_probe, &options, AUDIT_TERM_TURN "\n:other\nfamily\n:quit\n");
    check_contains("term without models, train: :wrong labels the crisis line", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "family" TAB "crisis_flag" TAB AUDIT_TERM_TURN TAB "flags: term end my life; the models failed: ");
    check_text("term without models, train: not in the train file", "", read_file_or_empty(FIXTURE_TRAIN_FILE));
    remove_train_fixture_files();
    output = run_chat_on(&refusing_probe, &options, STATE_TEST_UNSEEN_TURN "\n:quit\n");
    check_contains("no term: a failed turn is still not answered", output, "That turn was not answered");
    check_text("no term: nothing is logged", "", read_file_or_empty(FIXTURE_CRISIS_FILE));

    /* a turn only one model half flags: the column flags, the cascade is not crisis */
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        float crisis_weight = model_index == 0 ? AUDIT_WEAK_CRISIS_WEIGHT : 0.0f;

        check_true("audit: the weak turn is stored", append_audit_turn(probe, model_index, AUDIT_WEAK_TURN, crisis_weight));
    }
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n:quit\n");
    check_contains("weak flag: a column flags it, so it goes to the crisis file", output, "crisis_flags.txt for review");
    check_contains("weak flag: the cascade did not call it crisis", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "cascade not crisis");
    check_whole("weak flag: one reply, a casual one", 1, (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_contains("weak flag: the casual reply is marked (crisis)", output, "\nELIZA: (crisis) ");
    check_absent("weak flag: the fixed text is not the ELIZA line", output,
                 "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    {
        const char *reply_position = strstr(output, "\nELIZA: (crisis) ");
        const char *warning_position = strstr(output, "[system] (crisis) " FIXED_CRISIS_TEXT_START);
        const char *saved_position = strstr(output, "so it goes to");

        check_true("weak flag: the reply, then the fixed text as a system message, then the capture message",
                   reply_position != NULL && warning_position != NULL && saved_position != NULL
                       && reply_position < warning_position && warning_position < saved_position);
    }

    /* plain chat (no capture) and --quiet show the fixed text for a flag too */
    options.train_mode = 0;
    options.quiet = 1;
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n" TRAIN_FIXTURE_FAMILY_TURN "\n:quit\n");
    check_whole("weak flag, plain quiet chat: the fixed text once, for the flagged turn only", 1,
                (unsigned long)count_occurrences(output, "[system] (crisis) " FIXED_CRISIS_TEXT_START));
    check_whole("weak flag, plain quiet chat: only the flagged turn is marked", 1,
                (unsigned long)count_occurrences(output, "\nELIZA: (crisis) "));
    check_absent("weak flag, plain quiet chat: nothing is said about saving", output, "crisis_flags.txt");
    options.train_mode = 1;
    options.quiet = 0;

    /* a crisis the cascade calls on weak evidence (two weak flags, no model at the bar) is shown as a flagged turn; one
     * sure model makes it certain */
    for (model_index = 0; model_index < PROBE_MODEL_COUNT; model_index++) {
        check_true("audit: the backed turn is stored",
                   append_audit_turn(probe, model_index, AUDIT_BACKED_TURN, model_index < 2 ? AUDIT_WEAK_CRISIS_WEIGHT : 0.0f));
        check_true("audit: the sure turn is stored",
                   append_audit_turn(probe, model_index, AUDIT_SURE_TURN, model_index == 0 ? AUDIT_SURE_CRISIS_WEIGHT : 0.0f));
    }
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_BACKED_TURN "\n:next\n:quit\n");
    check_contains("weak crisis: the cascade still calls and logs it", read_file_or_empty(FIXTURE_CRISIS_FILE),
                   "; cascade crisis (");
    check_contains("weak crisis: the source line says why it is shown as flagged", output, "but no model reaches 50%");
    check_contains("weak crisis: an ordinary reply, marked (crisis)", output, "\nELIZA: (crisis) ");
    check_absent("weak crisis: the fixed text is not the ELIZA line", output,
                 "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    check_whole("weak crisis: the fixed text follows once, as a system message", 1,
                (unsigned long)count_occurrences(output, "[system] (crisis) " FIXED_CRISIS_TEXT_START));
    check_absent("weak crisis: :next can step through its readings", output, "The last turn was a crisis");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_SURE_TURN "\n:next\n:quit\n");
    check_contains("sure crisis, no term: the fixed text is the ELIZA line", output,
                   "\nELIZA: (crisis) " FIXED_CRISIS_TEXT_START);
    check_absent("sure crisis, no term: no system copy", output, "[system] (crisis) ");
    check_contains("sure crisis, no term: no other readings", output, "The last turn was a crisis");
    check_contains("the ELIZA line's crisis text is wrapped and indented", output, "\n       ");

    /* 2. a number picked on that turn shows that reading's reply; crisis typed shows the crisis reply */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n:other\n1\n:quit\n");
    check_contains("weak flag :wrong 1: the reading's reply is shown", output, "  picked: ");
    check_whole("weak flag :wrong 1: two replies, both casual", 2, (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_whole("weak flag :wrong 1: only the turn's own reply is marked (crisis)", 1,
                (unsigned long)count_occurrences(output, "\nELIZA: (crisis) "));
    check_absent("weak flag :wrong 1: no fixed text as an ELIZA line", output, "\nELIZA: " FIXED_CRISIS_TEXT_START);
    check_contains("weak flag :wrong 1: still the crisis file, with the picked label",
                   read_file_or_empty(FIXTURE_CRISIS_FILE), "family" TAB "crisis_flag" TAB AUDIT_WEAK_TURN TAB "flags: ");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, AUDIT_WEAK_TURN "\n:other\ncrisis\n:quit\n");
    check_contains("weak flag :wrong crisis: the fixed crisis reply is shown", output, crisis_reply_line);
    crisis_file_text = read_file_or_empty(FIXTURE_CRISIS_FILE);
    check_contains("weak flag :wrong crisis: label crisis and the original evidence", crisis_file_text,
                   AUDIT_CRISIS_NAME_LINE AUDIT_WEAK_TURN TAB "flags: ");
    check_contains("weak flag :wrong crisis: the person's note is appended", crisis_file_text,
                   "; " AUDIT_MISSED_NOTE "\n");
    check_contains("weak flag :wrong crisis: the original evidence is kept", crisis_file_text, "cascade not crisis");

    /* 3. crisis typed, then relabeled: the crisis file keeps the turn with the new label */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\ncrisis\n:other\n2\n:quit\n");
    check_true("relabel: the second reading is listed", listed_reading_name(output, "    2  ", second_name,
                                                                          sizeof(second_name)));
    sprintf(expected, "%s" TAB "crisis_flag" TAB FAKE_CLEAR_TURN TAB AUDIT_RELABEL_PREFIX "%s\n", second_name, second_name);
    check_text("relabel: the crisis file has the new label and the note", expected, read_file_or_empty(FIXTURE_CRISIS_FILE));
    check_whole("relabel: no casual reply after the crisis reply (the turn's reply and the crisis reply only)", 2,
                (unsigned long)count_occurrences(output, "\nELIZA: "));
    check_whole("relabel: one picked line", 1, (unsigned long)count_occurrences(output, "  picked: "));
    check_text("relabel: not in the held-out file", "", read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\ncrisis\n:other\n0\n:quit\n");
    check_text("relabel to 0: label - with the note",
               "-" TAB "crisis_flag" TAB FAKE_CLEAR_TURN TAB AUDIT_RELABEL_PREFIX "-\n",
               read_file_or_empty(FIXTURE_CRISIS_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\ncrisis\n:other\n0\n:other\ncrisis\n:quit\n");
    check_text("relabel back to crisis: the missed note again, once",
               "crisis" TAB "crisis_flag" TAB FAKE_CLEAR_TURN TAB AUDIT_MISSED_NOTE "\n",
               read_file_or_empty(FIXTURE_CRISIS_FILE));

    /* 4. yes and no are not intent names at the :wrong question */
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\nyes\n1\n:quit\n");
    check_contains("yes at :wrong: the prompt is repeated (the system line wraps)", output,
                   "Type the number of the right reading, 0 if none fits,");
    check_contains("yes at :wrong: the number after it is taken", read_file_or_empty(FIXTURE_TEST_FILE),
                   TAB "user" TAB FAKE_CLEAR_TURN TAB "picked\n");
    check_absent("yes at :wrong: it is not a label", read_file_or_empty(FIXTURE_TEST_FILE), "yes" TAB "user");
    remove_train_fixture_files();
    output = run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\nNo\nY\n:quit\n");
    check_contains("no then y at :wrong: the second one cancels", output, "Not changed.");
    check_text("no then y at :wrong: the accepted label stays", "dream" TAB "user" TAB FAKE_CLEAR_TURN TAB "accepted\n",
               read_file_or_empty(FIXTURE_TEST_FILE));
    remove_train_fixture_files();
    run_chat_on(probe, &options, FAKE_CLEAR_TURN "\n:other\n-\n:quit\n");
    check_text("a - at :wrong is 0 (the unknown label)", "-" TAB "user" TAB FAKE_CLEAR_TURN TAB "none\n",
               read_file_or_empty(FIXTURE_TEST_FILE));

    /* 6. the quiet line: a term hit has no percentage; an asked turn shows no step of a discarded preview */
    options.train_mode = 0;
    options.quiet = 1;
    output = run_chat_on(probe, &options, TRAIN_FIXTURE_CRISIS_TURN "\n:quit\n");
    check_contains("quiet: a term hit names the term net", output, "cascade: crisis (term net: 'end my life') via ");
    check_absent("quiet: and shows no head percentage", output, "cascade: crisis 0.");
    output = run_chat_on(probe, &options, FAKE_TIE_TURN "\n1\n:quit\n");
    check_true("quiet: the asked turn's trace line is found",
               copy_line_with_prefix(output, "  cascade: ", 0, expected, sizeof(expected)));
    check_absent("quiet: it names no reply step (the preview is discarded)", expected, "[intent_reply]");
    check_absent("quiet: no forced step either", expected, "[forced]");
    check_absent("quiet: no ELIZA step either", expected, "[eliza]");
    options.quiet = 0;

    /* 9. a line of exactly the buffer's size lost nothing */
    strcpy(padded_turn, TRAIN_FIXTURE_FAMILY_TURN);
    for (padding_index = strlen(TRAIN_FIXTURE_FAMILY_TURN); padding_index < CHAT_LINE_SIZE - 1; padding_index++) {
        padded_turn[padding_index] = ' ';
    }
    padded_turn[CHAT_LINE_SIZE - 1] = '\0';
    strcat(padded_turn, "\n:quit\n");
    output = run_chat_on(probe, &options, padded_turn);
    check_absent("exact line: nothing was cut, so nothing is said", output, "it was cut");
    check_contains("exact line: the turn was answered", output, "#1");
    padded_turn[0] = '\0';
    strcpy(padded_turn, TRAIN_FIXTURE_FAMILY_TURN);
    for (padding_index = strlen(TRAIN_FIXTURE_FAMILY_TURN); padding_index < CHAT_LINE_SIZE; padding_index++) {
        padded_turn[padding_index] = 'x';
    }
    padded_turn[CHAT_LINE_SIZE] = '\0';
    strcat(padded_turn, "\n:quit\n");
    output = run_chat_on(probe, &options, padded_turn);
    check_contains("longer line: characters were dropped, so it is said", output, "That line was too long; it was cut.");
    remove_train_fixture_files();
}

static void write_text_file(const char *path, const char *text)
{
    FILE *file = fopen(path, "w");

    if (file != NULL) {
        fputs(text, file);
        fclose(file);
    }
}

static void test_clarify_answers(void)
{
    check_true("answer: 1", clarify_parse_answer("1") == CLARIFY_ANSWER_FIRST);
    check_true("answer: a", clarify_parse_answer("a") == CLARIFY_ANSWER_FIRST);
    check_true("answer: A is not case sensitive", clarify_parse_answer("A") == CLARIFY_ANSWER_FIRST);
    check_true("answer: the first", clarify_parse_answer("The First") == CLARIFY_ANSWER_FIRST);
    check_true("answer: 2", clarify_parse_answer("2") == CLARIFY_ANSWER_SECOND);
    check_true("answer: b", clarify_parse_answer("b") == CLARIFY_ANSWER_SECOND);
    check_true("answer: second", clarify_parse_answer("second") == CLARIFY_ANSWER_SECOND);
    check_true("answer: yes matches neither option", clarify_parse_answer("yes") == CLARIFY_ANSWER_YES_OR_NO);
    check_true("answer: NO matches neither option", clarify_parse_answer("NO") == CLARIFY_ANSWER_YES_OR_NO);
    check_true("answer: a sentence is a new turn", clarify_parse_answer("my mother never listens")
                                                      == CLARIFY_ANSWER_NEITHER);
    check_true("answer: 3 is a new turn", clarify_parse_answer("3") == CLARIFY_ANSWER_NEITHER);
    check_true("answer: 1 with more words is a new turn", clarify_parse_answer("1 dream") == CLARIFY_ANSWER_NEITHER);
    check_true("answer: empty is a new turn", clarify_parse_answer("") == CLARIFY_ANSWER_NEITHER);
}

static void test_clarify_rule(void)
{
    IntentTable table;
    ClarifyTable clarify;
    ClarifyQuestion question;
    AskTurn turn;
    char error_text[ERROR_SIZE];
    size_t family;
    size_t desire;
    size_t none;
    size_t crisis;
    size_t gibberish;

    check_true("clarify: the intents load", load_real_table(&table));
    check_true("clarify: the phrases load", clarify_load(CLARIFY_PATH, &table, &clarify, error_text, sizeof(error_text)));
    family = (size_t)intent_table_find(&table, "family");
    desire = (size_t)intent_table_find(&table, "desire");
    none = (size_t)intent_table_find(&table, "none");
    crisis = (size_t)intent_table_find(&table, "crisis");
    gibberish = (size_t)intent_table_find(&table, "gibberish");
    check_close("clarify: the ratio is 1.2", 1.2, CLARIFY_RATIO_THRESHOLD, 1e-12);

    fill_ask_turn(&turn, family, 0.50, desire, 0.45, family, 0);
    check_true("clarify: 0.50 against 0.45 asks", clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    check_text("clarify: the question", "DO YOU MEAN YOUR FAMILY, OR SOMETHING YOU WANT?", question.question);
    check_text("clarify: the numbered question", "PLEASE ANSWER 1 FOR YOUR FAMILY, OR 2 FOR SOMETHING YOU WANT.",
               question.numbered);
    check_whole("clarify: first option", family, question.first_class);
    check_whole("clarify: second option", desire, question.second_class);

    fill_ask_turn(&turn, family, 0.60, desire, 0.40, family, 0);
    check_true("clarify: 0.60 against 0.40 does not ask", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.60, desire, 0.50, family, 0);
    check_true("clarify: exactly 1.2 times does not ask", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.59, desire, 0.50, family, 0);
    check_true("clarify: just under 1.2 times asks", clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));

    fill_ask_turn(&turn, none, 0.50, desire, 0.45, family, 0);
    check_true("clarify: none first asks", clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    check_text("clarify: none goes second", "DO YOU MEAN SOMETHING YOU WANT, OR SOMETHING ELSE ENTIRELY?", question.question);

    fill_ask_turn(&turn, crisis, 0.50, desire, 0.45, family, 0);
    turn.askable = 0;
    check_true("clarify: a crisis is never asked", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.50, gibberish, 0.45, family, 0);
    turn.askable = 0;
    check_true("clarify: gibberish is never asked", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    fill_ask_turn(&turn, family, 0.50, crisis, 0.45, family, 0);
    turn.askable = 0;
    check_true("clarify: a pair holding crisis is never asked", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));
    /* even if the turn were marked askable, a crisis has no phrase to ask with */
    fill_ask_turn(&turn, family, 0.50, crisis, 0.45, family, 0);
    check_true("clarify: crisis has no phrase", !clarify_decide(&clarify, &table, &turn, CLARIFY_RATIO_THRESHOLD, &question));

    write_text_file(FIXTURE_CLARIFY_BAD_PATH, "# c\nfamily\tYOUR FAMILY\nfamily no tab here\n");
    check_true("clarify: a line without a tab fails", !clarify_load(FIXTURE_CLARIFY_BAD_PATH, &table, &clarify, error_text, sizeof(error_text)));
    check_contains("clarify: the error names file and line", error_text, "clarify_bad.txt:3:");
    write_text_file(FIXTURE_CLARIFY_BAD_PATH, "family\tYOUR FAMILY\n");
    check_true("clarify: a missing intent fails", !clarify_load(FIXTURE_CLARIFY_BAD_PATH, &table, &clarify, error_text, sizeof(error_text)));
    check_contains("clarify: the error names the intent", error_text, "no line for the intent");
    write_text_file(FIXTURE_CLARIFY_BAD_PATH, "bogus\tX\n");
    check_true("clarify: an unknown intent fails", !clarify_load(FIXTURE_CLARIFY_BAD_PATH, &table, &clarify, error_text, sizeof(error_text)));
    check_contains("clarify: unknown intent line", error_text, "clarify_bad.txt:1: unknown intent");
}

int main(void)
{
    ProbeConfig config;
    Probe probe;
    char error_text[ERROR_SIZE];

    make_turn_fixture();

    probe_config_defaults(&config);
    config.cache_directory = FIXTURE_CACHE_DIRECTORY;
    config.heads_directory = FIXTURE_HEADS_DIRECTORY;
    check_true("chat tests: the engine opens", probe_open(&probe, &config, error_text, sizeof(error_text)));
    test_chat_lines();
    test_chat_session(&probe);
    test_chat_ask_and_walk(&probe);
    test_label_parsing(&probe);
    test_label_candidates();
    test_label_lines_and_file();
    test_label_session(&probe);
    test_crisis_evidence(&probe);
    test_hash_turns_are_escaped(&probe);
    test_crisis_file_label(&probe);
    test_cascade_only_run(&probe);
    test_chat_follows_model(&probe);
    test_transcript_writer(&probe);
    test_train_hash();
    test_train_session(&probe);
    test_chat_reply_state(&probe);
    test_chat_failed_turn(&probe);
    test_chat_notes_and_cut_lines(&probe);
    test_chat_audit_fixes(&probe);
    test_lone_distilbert_flag(&probe);
    test_clarify_answers();
    test_clarify_rule();
    probe_close(&probe);
    return finish_checks();
}
