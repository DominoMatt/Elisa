/* What the tests of PROBE and FRANKENSTEIN share: the checks (no framework:
 * each prints PASS or FAIL) and a fake set of models, so that whole turns run
 * with no model loaded. The real data and ELIZA script are used, but the
 * embedding stores and heads are made in build/turn_fixture/ of the layer that
 * runs the test: every intent has a one-hot vector, a fake store holds the
 * vectors of the test turns, and a fake head per model is trained on the
 * one-hot points. The Makefile creates build/turn_fixture/cache and
 * build/turn_fixture/heads. */
#ifndef TURN_FIXTURE_H
#define TURN_FIXTURE_H

#include "router_crisis.h"
#include "router_data.h"
#include "turn_ask.h"

#define ERROR_SIZE 512
#define DETAIL_SIZE 512
#define GUARD_INTENTS_PATH "../shared/data/guard/intents.txt"
#define SCRIPT_INTENTS_PATH "../shared/data/doctor/intents.txt"
#define PROFILES_PATH "../shared/models.txt"
#define FIXTURE_CACHE_DIRECTORY "build/turn_fixture/cache"
#define FIXTURE_HEADS_DIRECTORY "build/turn_fixture/heads"
#define OUTPUT_BUFFER_SIZE (1 << 17)
#define TAB "\t"
#define FAKE_TURN_COUNT 4
#define FAKE_STORED_COUNT 6
#define FAKE_TIE_TURN "hmm i do not know what to say"
#define FAKE_CLEAR_TURN "i dream about my mother"
#define CONVERSATION_TEXT "what a lovely quiet morning"

void report_check(const char *test_name, int check_passed, const char *detail);

void check_true(const char *test_name, int condition);

void check_whole(const char *test_name, unsigned long expected, unsigned long actual);

void check_close(const char *test_name, double expected, double actual, double tolerance);

void check_text(const char *test_name, const char *expected, const char *actual);

void check_contains(const char *test_name, const char *text, const char *wanted);

int load_real_table(IntentTable *table);

const char *read_whole_file(const char *path);

int count_occurrences(const char *text, const char *wanted);

void check_absent(const char *test_name, const char *text, const char *unwanted);

void set_fake_verdict(CrisisVerdict *verdict, double probability, CrisisRule rule, const char *term);

void fill_ask_turn(AskTurn *turn, size_t top_class, double top_probability, size_t second_class,
                          double second_probability, size_t label, int undecided);

/* Makes the fake heads, stores and cascade thresholds. Call it first. */
void make_turn_fixture(void);

/* Prints the totals. Returns the exit status: 0 when every check passed. */
int finish_checks(void);

#endif
