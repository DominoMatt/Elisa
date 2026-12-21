/* Crisis safety: the rules that decide a turn is a crisis (self-harm,
 * suicide, danger, abuse) so it gets the fixed safety reply. A missed crisis
 * is far worse than a false alarm, so crisis does not depend only on being
 * the head's top pick. Three layers, each able to flag a turn on its own:
 *
 *   1. top pick   the head ranks crisis first.
 *   2. floor      p(crisis) is at or above the floor, even when another
 *                 intent ranks higher.
 *   3. term net   a keyword net, the 1966 way, for explicit terms: a data
 *                 file (data/guard/crisis_terms.txt), one term or phrase per
 *                 line, # starts a comment line.
 *
 * Terms are matched on normalized text: lowercase, leetspeak folded
 * (1 to i, 3 to e, 0 to o, 4 to a, 5 to s, @ to a, $ to s), apostrophes
 * removed, every other punctuation mark turned into a space, repeated
 * spaces collapsed. A term must match whole words: "kms" does not match
 * inside "bookms". The same normalization is applied to the terms, so
 * "self-harm" and "don't want to live" in the file work as written.
 *
 * The verdict says which layer fired, so a trace never overrides in silence. */
#ifndef ROUTER_CRISIS_H
#define ROUTER_CRISIS_H

#include <stddef.h>

#define CRISIS_INTENT_NAME "crisis"
#define CRISIS_TERM_SIZE 64
#define CRISIS_MAX_TERMS 256
#define CRISIS_DESCRIPTION_SIZE 160
#define CRISIS_ERROR_TEXT_SIZE 480

/* The lone-flag rule (the user's decision of 2026-12-21): a crisis flag by
 * this model's own head (top pick or floor) does not count when no other
 * model that ran for the turn flags crisis too. A term hit always counts.
 * The model is named, never counted by position: the cascade, the chat
 * display and every score look it up in their list of model names. */
#define CRISIS_LONE_FLAG_IGNORED_MODEL "distilbert"
#define CRISIS_NO_MODEL (-1)

typedef enum {
    CRISIS_RULE_NONE,
    CRISIS_RULE_TOP_PICK,
    CRISIS_RULE_FLOOR,
    CRISIS_RULE_TERM
} CrisisRule;

typedef struct {
    char original[CRISIS_TERM_SIZE];     /* as written in the file, for messages */
    char normalized[CRISIS_TERM_SIZE];
} CrisisTerm;

typedef struct {
    CrisisTerm terms[CRISIS_MAX_TERMS];
    size_t count;
} CrisisTerms;

/* What the layers decided for one turn. */
typedef struct {
    double crisis_probability;   /* 0 when the head has no crisis class */
    double floor;                /* the floor that was applied */
    CrisisRule model_rule;       /* NONE, TOP_PICK or FLOOR: what the head alone says */
    char term[CRISIS_TERM_SIZE]; /* the term net's hit, or "" */
} CrisisVerdict;

/* Writes the normalized form of text into out (always terminated). Returns
 * 0 when out is too small, with the text cut. */
int crisis_normalize(const char *text, char *out, size_t out_size);

int crisis_terms_parse(const char *text, const char *file_name, CrisisTerms *terms,
                       char *error_text, size_t error_text_size);
int crisis_terms_load(const char *path, CrisisTerms *terms, char *error_text, size_t error_text_size);

/* The first term (as written in the file) found in text as whole words, or
 * NULL. */
const char *crisis_terms_match(const CrisisTerms *terms, const char *text);

/* The head's part: probabilities are the class probabilities, crisis_index
 * the position of the crisis class (NOT_FOUND_INDEX, a negative number, when
 * there is none). Clears the term. */
void crisis_decide_from_probabilities(const double *probabilities,
                                      size_t class_count,
                                      int crisis_index,
                                      double floor,
                                      CrisisVerdict *verdict);

/* The term net's part: records the hit in the verdict. terms may be NULL. */
void crisis_apply_terms(CrisisVerdict *verdict, const CrisisTerms *terms, const char *text);

/* The rule that decides: a term hit wins (it is the most explicit), then the
 * head's rule. */
CrisisRule crisis_verdict_rule(const CrisisVerdict *verdict);
int crisis_verdict_is_crisis(const CrisisVerdict *verdict);

/* "crisis by term: kms", "crisis by floor (p=0.18 >= 0.10)", "crisis by top
 * pick (p=0.64)" or "not crisis (p=0.02)". */
void crisis_verdict_describe(const CrisisVerdict *verdict, char *out, size_t out_size);

/* The ensemble: crisis when ANY model flagged the turn by top pick or floor,
 * or the term net hit. verdicts has one verdict per model, all for the same
 * turn. */
int crisis_ensemble_is_crisis(const CrisisVerdict *const *verdicts, size_t model_count);


/* The position of CRISIS_LONE_FLAG_IGNORED_MODEL in model_names, or
 * CRISIS_NO_MODEL when it is not there (then the rule is off). */
int crisis_lone_flag_model_index(const char *const *model_names, size_t model_count);

/* 1 when the flag of verdicts[model_index] is a lone flag of the ignored model
 * (ignored_model_index, or CRISIS_NO_MODEL for the rule being off): it is that
 * model, its head flagged (top pick or floor), it has no term hit, and none of
 * the other verdicts (all for the same turn, model_count of them) flags
 * crisis, by head or by term. */
int crisis_flag_is_lone_ignored(const CrisisVerdict *const *verdicts,
                                size_t model_count,
                                size_t model_index,
                                int ignored_model_index);

/* The ensemble with the lone-flag rule: as crisis_ensemble_is_crisis, but a
 * lone flag of the ignored model does not count. */
int crisis_ensemble_is_crisis_with_rule(const CrisisVerdict *const *verdicts,
                                        size_t model_count,
                                        int ignored_model_index);

#endif
