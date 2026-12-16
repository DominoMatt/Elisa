/* "Ask when unsure": the question "DO YOU MEAN <A>, OR <B>?" and its answer.
 *
 * No model is involved. From the cascade's readings of a turn, the rule
 * decides whether to ask (probe_ask.h measures it), the phrases of
 * data/clarify.txt fill the one fixed frame, and the typed answer is read.
 *
 * The rule (user decision, 2026-12-16): ask when the cascade's top reading
 * probability is below CLARIFY_RATIO_THRESHOLD times the second one. Never
 * for a crisis verdict, a pair holding crisis, or gibberish as either
 * reading (probe_ask.c: AskTurn.askable).
 *
 * Phrase file, one line per intent: intent<TAB>phrase (see data/clarify.txt;
 * "crisis<TAB>-" has no phrase). Errors read "file:LINE: message".
 *
 * The pair: the cascade's top two readings in that order, except that
 * "none" always goes second ("DO YOU MEAN X, OR SOMETHING ELSE ENTIRELY?").
 *
 * The answer, one typed line, read case-insensitively:
 *   1, a, first, the first      -> the first option
 *   2, b, second, the second    -> the second option
 *   yes, no, y, n               -> a bare yes or no matches neither option:
 *                                  the question is repeated ONCE with the
 *                                  options numbered, nothing is recorded
 *   anything else               -> neither: the line is a new turn */
#ifndef PROBE_CLARIFY_H
#define PROBE_CLARIFY_H

#include <stddef.h>

#include "probe_ask.h"
#include "router_data.h"

/* top < CLARIFY_RATIO_THRESHOLD * second asks (1.2: the ratio rule of
 * `probe askeval --rule ratio --value 1.2`). */
#define CLARIFY_RATIO_THRESHOLD 1.2
#define CLARIFY_PHRASE_SIZE 96
#define CLARIFY_QUESTION_SIZE 256
#define CLARIFY_NONE_INTENT_NAME "none"
#define CLARIFY_NO_PHRASE "-"

typedef struct {
    char phrases[ROUTER_MAX_INTENTS][CLARIFY_PHRASE_SIZE];
    int has_phrase[ROUTER_MAX_INTENTS];   /* 0 for crisis, whose line is "-" */
    size_t count;                         /* the intent count of the table */
} ClarifyTable;

typedef struct {
    size_t first_class;    /* option 1 */
    size_t second_class;   /* option 2 */
    char question[CLARIFY_QUESTION_SIZE];     /* "DO YOU MEAN A, OR B?" */
    char numbered[CLARIFY_QUESTION_SIZE];     /* "PLEASE ANSWER 1 FOR A, OR 2 FOR B." */
} ClarifyQuestion;

typedef enum {
    CLARIFY_ANSWER_FIRST,
    CLARIFY_ANSWER_SECOND,
    CLARIFY_ANSWER_YES_OR_NO,   /* matches neither option: repeat once */
    CLARIFY_ANSWER_NEITHER      /* a new turn */
} ClarifyAnswer;

/* Reads the file; every intent of the table must have a line. Returns 0 with
 * a "file:LINE: ..." message. */
int clarify_load(const char *path,
                 const IntentTable *table,
                 ClarifyTable *clarify,
                 char *error_text,
                 size_t error_text_size);

/* 1 and fills question when the ratio rule asks about the turn (the turn from
 * ask_turn_build) and both options have a phrase. */
int clarify_decide(const ClarifyTable *clarify,
                   const IntentTable *table,
                   const AskTurn *turn,
                   double ratio,
                   ClarifyQuestion *question);

/* Reads one cleaned typed line (see the header). */
ClarifyAnswer clarify_parse_answer(const char *line);

#endif
