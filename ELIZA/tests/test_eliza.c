/* Self-contained tests for the ELIZA engine. No framework: each check
 * prints PASS or FAIL, and the exit status is non-zero if any failed. */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "eliza.h"

#define REPLY_BUFFER_SIZE 4096
#define DOCTOR_SCRIPT_PATH "scripts/doctor.txt"
#define MAX_TRACE_LINES 256
#define LONG_INPUT_LENGTH 5000
#define LONG_WORD_LENGTH 300
#define TINY_OUTPUT_SIZE 8

static int passed_check_count = 0;
static int failed_check_count = 0;

/* ------------------------------------------------------------------ */
/* Reporting helpers                                                    */
/* ------------------------------------------------------------------ */

static void report_check(const char *test_name, int check_passed, const char *expected, const char *actual)
{
    if (check_passed) {
        passed_check_count = passed_check_count + 1;
        printf("PASS  %s\n", test_name);
        return;
    }
    failed_check_count = failed_check_count + 1;
    printf("FAIL  %s\n", test_name);
    if (expected != NULL && actual != NULL) {
        printf("        expected: %s\n", expected);
        printf("        actual:   %s\n", actual);
    }
}

static void check_text(const char *test_name, const char *expected, const char *actual)
{
    int texts_match = strcmp(expected, actual) == 0;
    report_check(test_name, texts_match, expected, actual);
}

static void check_true(const char *test_name, int condition)
{
    report_check(test_name, condition, NULL, NULL);
}

static int text_contains(const char *text, const char *part)
{
    return strstr(text, part) != NULL;
}

/* Keeps only letters and digits, uppercased, so that punctuation and
 * spacing differences do not matter. */
static void normalize_for_comparison(const char *text, char *normalized, size_t normalized_size)
{
    size_t read_index;
    size_t write_index = 0;

    for (read_index = 0; text[read_index] != '\0'; read_index++) {
        unsigned char character = (unsigned char)text[read_index];

        if (isalnum(character) && write_index + 1 < normalized_size) {
            normalized[write_index] = (char)toupper(character);
            write_index = write_index + 1;
        }
    }
    normalized[write_index] = '\0';
}

/* ------------------------------------------------------------------ */
/* Engine helpers                                                       */
/* ------------------------------------------------------------------ */

static ElizaEngine *load_test_script(const char *script_text)
{
    char error_text[ELIZA_ERROR_TEXT_SIZE];
    ElizaEngine *engine = eliza_load_script_from_string(script_text, "test-script", error_text, sizeof(error_text));

    if (engine == NULL) {
        printf("FAIL  could not load test script: %s\n", error_text);
        failed_check_count = failed_check_count + 1;
    }
    return engine;
}

/* Returns a pointer to a static buffer that the next call overwrites. */
static const char *reply_to(ElizaEngine *engine, const char *input)
{
    static char reply[REPLY_BUFFER_SIZE];

    eliza_respond(engine, input, reply, sizeof(reply));
    return reply;
}

static void expect_reply(const char *test_name, ElizaEngine *engine, const char *input, const char *expected_reply)
{
    const char *actual_reply = reply_to(engine, input);
    check_text(test_name, expected_reply, actual_reply);
}

/* ------------------------------------------------------------------ */
/* Tests                                                                */
/* ------------------------------------------------------------------ */

static void test_opening_line_and_comments(void)
{
    const char *script_text =
        "; a comment line\n"
        "(HELLO THERE.  FRIEND) ; trailing comment\n"
        "(NONE ((0) (PLEASE GO ON))) ; another\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    check_text("opening line keeps its spacing", "HELLO THERE.  FRIEND", eliza_opening_line(engine));
    eliza_free(engine);
}

static void test_substitutions(void)
{
    const char *script_text =
        "(HI)\n"
        "(MY = YOUR 1 ((0 YOUR 0) (GOT (3))))\n"
        "(ME = YOU)\n"
        "(AM = ARE)\n"
        "(NONE ((0) (NOTHING)))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("MY and ME are substituted", engine, "my dog likes me", "GOT DOG LIKES YOU");
    expect_reply("substituted word without rules is not a keyword", engine, "i am here", "NOTHING");
    eliza_free(engine);
}

static void test_keystack_ranking(void)
{
    const char *script_text =
        "(HI)\n"
        "(LOW 1 ((0) (LOW REPLY)))\n"
        "(HIGH 5 ((0) (HIGH REPLY)))\n"
        "(MIDDLE 3 ((0) (MIDDLE REPLY)))\n"
        "(TIEA 2 ((0) (TIE A)))\n"
        "(TIEB 2 ((0) (TIE B)))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("highest rank is answered first", engine, "low high middle", "HIGH REPLY");
    expect_reply("rank beats position", engine, "middle low", "MIDDLE REPLY");
    expect_reply("equal ranks: first found wins", engine, "tieb tiea", "TIE B");
    eliza_free(engine);
}

static void test_delimiter_rule(void)
{
    const char *script_text =
        "(HI)\n"
        "(ONE 1 ((0) (ONE REPLY)))\n"
        "(TWO 9 ((0) (TWO REPLY)))\n"
        "(NONE ((0) (NOTHING)))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("keyword before comma: rest is ignored", engine, "one, two", "ONE REPLY");
    expect_reply("no keyword before period: text is discarded", engine, "nothing here. one two", "TWO REPLY");
    expect_reply("the word BUT acts as a delimiter", engine, "one but two", "ONE REPLY");
    expect_reply("question mark is a delimiter", engine, "one? two", "ONE REPLY");
    expect_reply("discarded text before delimiter hides keyword", engine, "nothing, nothing. zzz", "NOTHING");
    eliza_free(engine);
}

static void test_matching(void)
{
    const char *script_text =
        "(HI)\n"
        "(COLOR DLIST(/COLOR))\n"
        "(RED DLIST(/COLOR))\n"
        "(K 1\n"
        "  ((0 X 2 Y 0) (TWO WORDS (3)))\n"
        "  ((0 (* P Q) 0) (ALTERNATIVE (2) AFTER (3)))\n"
        "  ((0 (/COLOR) 0) (TAGGED (2)))\n"
        "  ((K 1) (EXACT (2)))\n"
        "  ((0) (NO PATTERN)))\n"
        "(P 1 (=K))\n"
        "(Q 1 (=K))\n"
        "(X 1 (=K))\n"
        "(Y 1 (=K))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("0 and n match: exactly n words", engine, "k a x b c y d", "TWO WORDS B C");
    expect_reply("n does not match a different count", engine, "k a x b y d", "NO PATTERN");
    expect_reply("alternatives match one of the words", engine, "k a q b c", "ALTERNATIVE Q AFTER B C");
    expect_reply("tag matches a tagged word", engine, "k see red now", "TAGGED RED");
    expect_reply("literal words and n together", engine, "k tail", "EXACT TAIL");
    expect_reply("untagged words fall through to (0)", engine, "k green blue", "NO PATTERN");
    eliza_free(engine);
}

static void test_reassembly_cycling(void)
{
    const char *script_text =
        "(HI)\n"
        "(CYCLE ((0) (FIRST) (SECOND) (THIRD)))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("rule 1", engine, "cycle", "FIRST");
    expect_reply("rule 2", engine, "cycle", "SECOND");
    expect_reply("rule 3", engine, "cycle", "THIRD");
    expect_reply("rules start over", engine, "cycle", "FIRST");
    eliza_free(engine);
}

static void test_links(void)
{
    const char *script_text =
        "(HI)\n"
        "(TARGET ((0) (TARGET ONE) (TARGET TWO)))\n"
        "(ENTRYLINK (=TARGET))\n"
        "(RULELINK ((0) (=TARGET) (OWN RULE)))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("whole-entry link uses the target's rules", engine, "entrylink", "TARGET ONE");
    expect_reply("link rule uses the target's rules (shared cycle)", engine, "rulelink", "TARGET TWO");
    expect_reply("own rules follow the link rule", engine, "rulelink", "OWN RULE");
    eliza_free(engine);
}

static void test_newkey(void)
{
    const char *script_text =
        "(HI)\n"
        "(UPPER 5 ((0) (NEWKEY)))\n"
        "(LOWER 1 ((0) (LOWER REPLY)))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("NEWKEY moves on to the next keyword", engine, "upper lower", "LOWER REPLY");
    eliza_free(engine);
}

static void test_pre(void)
{
    const char *script_text =
        "(HI)\n"
        "(YOUR = MY)\n"
        "(IM = YOURE ((0 YOURE 0) (PRE (YOU ARE (3)) (=I))))\n"
        "(I ((0 YOU ARE 0) (FINAL (4))))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    expect_reply("PRE rebuilds the text and applies another keyword", engine, "im happy today", "FINAL HAPPY TODAY");
    eliza_free(engine);
}

static void test_memory_and_none(void)
{
    const char *script_text =
        "(HI)\n"
        "(MY = YOUR 2 ((0 YOUR 0) (OK (3))))\n"
        "(MEMORY MY\n"
        "  (0 YOUR 0 = REMEMBER YOUR 3)\n"
        "  (0 YOUR 0 = REMEMBER YOUR 3)\n"
        "  (0 YOUR 0 = REMEMBER YOUR 3)\n"
        "  (0 YOUR 0 = REMEMBER YOUR 3))\n"
        "(NONE ((0) (NONE ONE) (NONE TWO) (NONE THREE) (NONE FOUR)))\n";
    ElizaEngine *engine = load_test_script(script_text);

    if (engine == NULL) {
        return;
    }
    /* LIMIT is 2, 3, 4, 1, 2, 3, 4 on turns 1 to 7. */
    expect_reply("turn 1: keyword reply, memory is stored", engine, "my cat", "OK CAT");
    expect_reply("turn 2: LIMIT 3, NONE rule 1", engine, "zzz", "NONE ONE");
    expect_reply("turn 3: LIMIT 4, the memory is spoken", engine, "zzz", "REMEMBER YOUR CAT");
    expect_reply("turn 4: LIMIT 1, NONE rule 2", engine, "zzz", "NONE TWO");
    expect_reply("turn 5: LIMIT 2, NONE rule 3", engine, "zzz", "NONE THREE");
    expect_reply("turn 6: LIMIT 3, NONE rule 4", engine, "zzz", "NONE FOUR");
    expect_reply("turn 7: LIMIT 4 but queue is empty, NONE rules start over", engine, "zzz", "NONE ONE");
    eliza_free(engine);
}

static void test_default_reply_without_none(void)
{
    ElizaEngine *engine = load_test_script("(HI)\n");

    if (engine == NULL) {
        return;
    }
    expect_reply("script without NONE still answers", engine, "anything", "PLEASE GO ON");
    eliza_free(engine);
}

static void test_overlong_input(void)
{
    const char *script_text =
        "(HI)\n"
        "(A 1 ((0) (GOT A)))\n"
        "(NONE ((0) (NOTHING)))\n";
    ElizaEngine *engine = load_test_script(script_text);
    char *long_input;
    char tiny_output[TINY_OUTPUT_SIZE];
    char one_byte_output[1];
    int index;
    int respond_result;

    if (engine == NULL) {
        return;
    }
    long_input = (char *)malloc(LONG_INPUT_LENGTH + 1);
    if (long_input == NULL) {
        check_true("allocate long input", 0);
        eliza_free(engine);
        return;
    }
    for (index = 0; index < LONG_INPUT_LENGTH; index++) {
        long_input[index] = (index % 2 == 0) ? 'a' : ' ';
    }
    long_input[LONG_INPUT_LENGTH] = '\0';
    check_text("5000-character input is truncated, not rejected", "GOT A", reply_to(engine, long_input));

    for (index = 0; index < LONG_WORD_LENGTH; index++) {
        long_input[index] = 'z';
    }
    long_input[LONG_WORD_LENGTH] = '\0';
    check_text("a 300-letter word is cut off", "NOTHING", reply_to(engine, long_input));

    respond_result = eliza_respond(engine, "a", tiny_output, sizeof(tiny_output));
    check_true("a small output buffer is accepted", respond_result == 1);
    check_true("a small output buffer is never overrun", strlen(tiny_output) < TINY_OUTPUT_SIZE);
    check_text("a small output buffer holds the start of the reply", "GOT A", tiny_output);

    respond_result = eliza_respond(engine, "a", one_byte_output, sizeof(one_byte_output));
    check_true("a one-byte output buffer holds just the terminator", respond_result == 1 && one_byte_output[0] == '\0');
    respond_result = eliza_respond(engine, "a", one_byte_output, 0);
    check_true("a zero-size output buffer is refused", respond_result == 0);

    free(long_input);
    eliza_free(engine);
}

static void expect_load_error(const char *test_name, const char *script_text, const char *expected_error_part)
{
    char error_text[ELIZA_ERROR_TEXT_SIZE];
    ElizaEngine *engine = eliza_load_script_from_string(script_text, "bad.txt", error_text, sizeof(error_text));
    int error_matches;

    if (engine != NULL) {
        eliza_free(engine);
        report_check(test_name, 0, expected_error_part, "(script loaded)");
        return;
    }
    error_matches = text_contains(error_text, expected_error_part);
    report_check(test_name, error_matches, expected_error_part, error_text);
}

static void test_malformed_scripts(void)
{
    expect_load_error("missing closing parenthesis", "(HI)\n(A ((0) (X))\n", "bad.txt:2: expected ')'");
    expect_load_error("extra closing parenthesis", "(HI)\n)\n", "bad.txt:2: unexpected ')'");
    expect_load_error("unknown link target", "(HI)\n(A (=NOWHERE))\n", "NOWHERE");
    expect_load_error("part number out of range", "(HI)\n(A ((0) (GOT (3))))\n", "bad.txt:2: part number");
    expect_load_error("rule without reassembly", "(HI)\n(A ((0)))\n", "expected a pattern followed by at least one reassembly rule");
    expect_load_error("bad group in pattern", "(HI)\n(A ((0 (WHAT)) (X)))\n", "expected (* WORD ...) or (/TAG)");
    expect_load_error("missing opening line", "START\n", "no opening line");
    expect_load_error("stray word at top level", "(HI)\nSTRAY\n", "bad.txt:2: expected '(' or START");
    expect_load_error("duplicate keyword", "(HI)\n(A ((0) (X)))\n(A ((0) (Y)))\n", "keyword is defined twice");
    expect_load_error("memory rule without '='", "(HI)\n(MY ((0) (X)))\n(MEMORY MY (0 YOUR 0))\n", "expected '='");
}

static void test_missing_script_file(void)
{
    char error_text[ELIZA_ERROR_TEXT_SIZE];
    ElizaEngine *engine = eliza_load_script("no/such/script.txt", error_text, sizeof(error_text));

    check_true("a missing script file returns NULL", engine == NULL);
    check_true("a missing script file is named in the error", text_contains(error_text, "no/such/script.txt"));
}

typedef struct TraceCollector {
    char lines[MAX_TRACE_LINES][ELIZA_ERROR_TEXT_SIZE];
    int line_count;
} TraceCollector;

static void collect_trace_line(const char *trace_line, void *user_data)
{
    TraceCollector *collector = (TraceCollector *)user_data;
    size_t copy_length;

    if (collector->line_count >= MAX_TRACE_LINES) {
        return;
    }
    copy_length = strlen(trace_line);
    if (copy_length >= ELIZA_ERROR_TEXT_SIZE) {
        copy_length = ELIZA_ERROR_TEXT_SIZE - 1;
    }
    memcpy(collector->lines[collector->line_count], trace_line, copy_length);
    collector->lines[collector->line_count][copy_length] = '\0';
    collector->line_count = collector->line_count + 1;
}

static int trace_has_line_containing(const TraceCollector *collector, const char *part)
{
    int line_index;

    for (line_index = 0; line_index < collector->line_count; line_index++) {
        if (text_contains(collector->lines[line_index], part)) {
            return 1;
        }
    }
    return 0;
}

static void test_trace(void)
{
    static TraceCollector collector;
    ElizaEngine *engine = load_test_script("(HI)\n(A 3 ((0 A 0) (GOT (3))))\n");

    if (engine == NULL) {
        return;
    }
    eliza_set_trace(engine, collect_trace_line, &collector);
    reply_to(engine, "see a dog");
    check_true("trace shows the keystack with ranks", trace_has_line_containing(&collector, "A (rank 3)"));
    check_true("trace shows the matched pattern", trace_has_line_containing(&collector, "(0 A 0)"));
    check_true("trace shows the numbered parts", trace_has_line_containing(&collector, "3=\"DOG\""));
    check_true("trace shows the reassembly rule", trace_has_line_containing(&collector, "reassembly rule 1 of 1"));

    collector.line_count = 0;
    eliza_set_trace(engine, NULL, NULL);
    reply_to(engine, "see a dog");
    check_true("tracing can be switched off", collector.line_count == 0);
    eliza_free(engine);
}

/* ------------------------------------------------------------------ */
/* The 1966 conversation                                                */
/* ------------------------------------------------------------------ */

typedef struct ExchangeLine {
    const char *user_text;
    const char *expected_reply;
} ExchangeLine;

static const ExchangeLine PAPER_TRANSCRIPT[] = {
    { "Men are all alike.", "IN WHAT WAY" },
    { "They're always bugging us about something or other.", "CAN YOU THINK OF A SPECIFIC EXAMPLE" },
    { "Well, my boyfriend made me come here.", "YOUR BOYFRIEND MADE YOU COME HERE" },
    { "He says I'm depressed much of the time.", "I AM SORRY TO HEAR YOU ARE DEPRESSED" },
    { "It's true. I am unhappy.", "DO YOU THINK COMING HERE WILL HELP YOU NOT TO BE UNHAPPY" },
    { "I need some help, that much seems certain.", "WHAT WOULD IT MEAN TO YOU IF YOU GOT SOME HELP" },
    { "Perhaps I could learn to get along with my mother.", "TELL ME MORE ABOUT YOUR FAMILY" },
    { "My mother takes care of me.", "WHO ELSE IN YOUR FAMILY TAKES CARE OF YOU" },
    { "My father.", "YOUR FATHER" },
    { "You are like my father in some ways.", "WHAT RESEMBLANCE DO YOU SEE" },
    { "You are not very aggressive but I think you don't want me to notice that.", "WHAT MAKES YOU THINK I AM NOT VERY AGGRESSIVE" },
    { "You don't argue with me.", "WHY DO YOU THINK I DON'T ARGUE WITH YOU" },
    { "You are afraid of me.", "DOES IT PLEASE YOU TO BELIEVE I AM AFRAID OF YOU" },
    { "My father is afraid of everybody.", "WHAT ELSE COMES TO MIND WHEN YOU THINK OF YOUR FATHER" },
    { "Bullies.", "DOES THAT HAVE ANYTHING TO DO WITH THE FACT THAT YOUR BOYFRIEND MADE YOU COME HERE" }
};
#define PAPER_TRANSCRIPT_LENGTH 15

static void test_paper_transcript(void)
{
    char error_text[ELIZA_ERROR_TEXT_SIZE];
    ElizaEngine *engine = eliza_load_script(DOCTOR_SCRIPT_PATH, error_text, sizeof(error_text));
    int line_index;

    if (engine == NULL) {
        printf("FAIL  could not load %s: %s\n", DOCTOR_SCRIPT_PATH, error_text);
        failed_check_count = failed_check_count + 1;
        return;
    }
    check_true("DOCTOR has a notice", strlen(eliza_notice(engine)) > 0);
    check_true("DOCTOR notice starts as written", strncmp(eliza_notice(engine), "Notice: this is a demonstration of ELIZA, a computer program from 1966.", 70) == 0);
    check_true("DOCTOR notice mentions a qualified professional", text_contains(eliza_notice(engine), "consult a qualified professional."));
    check_true("DOCTOR notice ends with the crisis line site", text_contains(eliza_notice(engine), "findahelpline.com."));
    check_text("DOCTOR opening line", "HOW DO YOU DO.  PLEASE TELL ME YOUR PROBLEM", eliza_opening_line(engine));
    for (line_index = 0; line_index < PAPER_TRANSCRIPT_LENGTH; line_index++) {
        const ExchangeLine *exchange = &PAPER_TRANSCRIPT[line_index];
        char test_name[ELIZA_ERROR_TEXT_SIZE];
        char expected_normalized[REPLY_BUFFER_SIZE];
        char actual_normalized[REPLY_BUFFER_SIZE];
        const char *actual_reply = reply_to(engine, exchange->user_text);
        int replies_match;

        sprintf(test_name, "1966 transcript line %d: %.60s", line_index + 1, exchange->user_text);
        normalize_for_comparison(exchange->expected_reply, expected_normalized, sizeof(expected_normalized));
        normalize_for_comparison(actual_reply, actual_normalized, sizeof(actual_normalized));
        replies_match = strcmp(expected_normalized, actual_normalized) == 0;
        report_check(test_name, replies_match, exchange->expected_reply, actual_reply);
    }
    eliza_free(engine);
}

/* ------------------------------------------------------------------ */
/* NOTICE                                                               */
/* ------------------------------------------------------------------ */

#define LONG_NOTICE_WORD_COUNT 400
#define LONG_NOTICE_SCRIPT_SIZE 4096

static void test_notice(void)
{
    const char *notice_script =
        "; the notice comes first\n"
        "(NOTICE Notice: this is a Demo,\n"
        "      not   advice.  Ask Dr. O'Neil!)\n"
        "(HELLO THERE)\n"
        "(NONE ((0) (PLEASE GO ON)))\n";
    const char *keyword_named_notice_script =
        "(HELLO THERE)\n"
        "(NOTICE ((0) (YOU NOTICE A LOT)))\n"
        "(NONE ((0) (PLEASE GO ON)))\n";
    char long_script[LONG_NOTICE_SCRIPT_SIZE];
    int word_index;
    ElizaEngine *engine = load_test_script(notice_script);

    if (engine != NULL) {
        check_text("notice keeps case and punctuation, collapses spaces",
                   "Notice: this is a Demo, not advice. Ask Dr. O'Neil!",
                   eliza_notice(engine));
        check_text("opening line still follows the notice", "HELLO THERE", eliza_opening_line(engine));
        eliza_free(engine);
    }

    engine = load_test_script("(HELLO THERE)\n(NONE ((0) (PLEASE GO ON)))\n");
    if (engine != NULL) {
        check_text("no notice gives an empty string", "", eliza_notice(engine));
        eliza_free(engine);
    }

    expect_load_error("NOTICE after the opening line",
                      "(HELLO THERE)\n(NOTICE Not a doctor)\n",
                      "bad.txt:2: NOTICE must come before the opening line");
    expect_load_error("second NOTICE",
                      "(NOTICE One)\n(NOTICE Two)\n(HELLO THERE)\n",
                      "bad.txt:2: only one NOTICE");
    expect_load_error("NOTICE with a nested list",
                      "(NOTICE Look (here) now)\n(HELLO THERE)\n",
                      "bad.txt:1: NOTICE must hold plain text");
    expect_load_error("NOTICE without text",
                      "(NOTICE)\n(HELLO THERE)\n",
                      "NOTICE needs some text");

    strcpy(long_script, "(NOTICE");
    for (word_index = 0; word_index < LONG_NOTICE_WORD_COUNT; word_index++) {
        strcat(long_script, " word");
    }
    strcat(long_script, ")\n(HELLO THERE)\n");
    expect_load_error("over-long NOTICE", long_script, "NOTICE text is too long");

    engine = load_test_script(keyword_named_notice_script);
    if (engine != NULL) {
        check_text("keyword named NOTICE has no notice text", "", eliza_notice(engine));
        expect_reply("keyword named NOTICE still works", engine, "I notice it", "YOU NOTICE A LOT");
        eliza_free(engine);
    }
}

/* ------------------------------------------------------------------ */

int main(void)
{
    test_opening_line_and_comments();
    test_substitutions();
    test_keystack_ranking();
    test_delimiter_rule();
    test_matching();
    test_reassembly_cycling();
    test_links();
    test_newkey();
    test_pre();
    test_memory_and_none();
    test_default_reply_without_none();
    test_overlong_input();
    test_malformed_scripts();
    test_missing_script_file();
    test_trace();
    test_notice();
    test_paper_transcript();

    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    if (failed_check_count > 0) {
        return 1;
    }
    return 0;
}
