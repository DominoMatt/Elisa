/* The router as a library: what a later layer (PROBE, GATE, FRANKENSTEIN)
 * copies to route a user turn by meaning.
 *
 * To use it, copy this file and router_api.c, router_head.[ch],
 * router_data.[ch] (for the intent list), network.[ch], rng.[ch],
 * file_util.[ch] and the encoder files (model_session.h and what it
 * needs). Then:
 *
 *     RouterHead *head = router_head_open("heads/minilm.doctor.head", error, sizeof(error));
 *     ModelSession *session = session_open(profile, 0, error, sizeof(error));
 *     RouterChoice choices[3];
 *     size_t choice_count;
 *     router_classify_text(head, session, "my mother hates me", choices, 3, &choice_count,
 *                          error, sizeof(error));
 *     ... choices[0].name, choices[0].probability ...
 *     CrisisVerdict verdict;    (from router_classify_text_with_crisis)
 *     RouterChoice readings[16];
 *     size_t reading_count = router_readings(choices, choice_count, &verdict, readings, 16);
 *     ... readings[0] is the answer; if the user is displeased, the caller
 *         keeps a position and steps to readings[1], [2], ... or back ...
 *     session_close(session);
 *     router_head_close(head);
 *
 * Ownership: router_head_open returns a head you free with
 * router_head_close. A RouterChoice array belongs to the caller. The
 * name in a choice points into the head, so it is valid until
 * router_head_close. The session is the caller's; this API never opens or
 * closes one, so the caller keeps the rule of one model in memory at a
 * time. */
#ifndef ROUTER_API_H
#define ROUTER_API_H

#include <stddef.h>

#include "model_session.h"
#include "router_crisis.h"

#define ROUTER_API_ERROR_TEXT_SIZE 480

typedef struct RouterHead RouterHead;

typedef struct {
    size_t class_index;      /* position in the head's intent list */
    const char *name;        /* the intent name; owned by the head */
    double probability;      /* 0 to 1 */
} RouterChoice;

/* Reads a head file written by router train. Returns NULL with a message
 * in error_text on failure. */
RouterHead *router_head_open(const char *path, char *error_text, size_t error_text_size);

void router_head_close(RouterHead *head);

/* The model the head was trained on (for example "minilm"). */
const char *router_head_model_name(const RouterHead *head);

/* The size of the sentence vector the head expects. */
size_t router_head_dimension(const RouterHead *head);

size_t router_head_class_count(const RouterHead *head);

/* The name of class class_index, or NULL when out of range. */
const char *router_head_class_name(const RouterHead *head, size_t class_index);

/* Classifies one already-computed sentence vector (dimension floats, the
 * model's pooled vector). Fills choices with the most probable
 * min(choice_capacity, class_count) intents, most probable first, and
 * stores how many in *choice_count. Returns 0 when dimension does not
 * match the head or choice_capacity is 0. */
int router_classify_vector(const RouterHead *head,
                           const float *vector,
                           size_t dimension,
                           RouterChoice *choices,
                           size_t choice_capacity,
                           size_t *choice_count);

/* Embeds text with the open session (the profile's prefix and pooling),
 * then classifies the vector. The session's model must be the one the
 * head was trained on. Returns 0 with a message on failure. */
int router_classify_text(const RouterHead *head,
                         const ModelSession *session,
                         const char *text,
                         RouterChoice *choices,
                         size_t choice_capacity,
                         size_t *choice_count,
                         char *error_text,
                         size_t error_text_size);

/* The crisis floor stored in the head file (see router_crisis.h). */
double router_head_crisis_floor(const RouterHead *head);

/* The position of the crisis intent (found by its name, "crisis"), or a
 * negative number when the head has none. */
int router_head_crisis_index(const RouterHead *head);

/* The crisis rules for one sentence vector: top pick, floor and, when terms
 * is not NULL, the term net on text. The verdict says which rule fired
 * ("crisis by floor", "crisis by term: kms", ...), so a trace never
 * overrides the head in silence. Returns 0 when dimension does not match. */
int router_check_crisis_vector(const RouterHead *head,
                               const float *vector,
                               size_t dimension,
                               const CrisisTerms *terms,
                               const char *text,
                               CrisisVerdict *verdict);

/* router_classify_text and the crisis check on the same embedding: one
 * encoder run gives the top intents and the verdict. */
int router_classify_text_with_crisis(const RouterHead *head,
                                     const ModelSession *session,
                                     const CrisisTerms *terms,
                                     const char *text,
                                     RouterChoice *choices,
                                     size_t choice_capacity,
                                     size_t *choice_count,
                                     CrisisVerdict *verdict,
                                     char *error_text,
                                     size_t error_text_size);

/* The readings a user may walk through when displeased with the reply:
 * the ranked intents, best fit first. Walking is the caller's job: keep a
 * position, go forward to the next reading or back to the previous one.
 *
 * choices is the array filled by router_classify_* (choice_count entries,
 * most probable first). To let the user walk the whole list, classify with
 * choice_capacity = router_head_class_count(head), so choices holds ALL
 * classes, not only the top few; the readings are only as many as choices.
 *
 * The result, written to readings_out (at most readings_capacity entries):
 *   - Normally: the choices in their given order, the crisis intent skipped
 *     (crisis is never offered as a reading). readings_out[0] is the top
 *     pick the router answers with.
 *   - When verdict flags a crisis (crisis_verdict_is_crisis): exactly one
 *     entry, the safety reading, and no alternatives. The reply is fixed
 *     and there is nothing to step to. The entry is the crisis choice when
 *     choices holds it, otherwise choices[0] (a term net hit can fire while
 *     crisis is not ranked); the caller shows the fixed safety reply either
 *     way.
 * Returns the number of entries written: 0 only when choice_count is 0,
 * readings_capacity is 0, or every choice is crisis. verdict may be NULL
 * when no crisis check was made. */
size_t router_readings(const RouterChoice *choices,
                       size_t choice_count,
                       const CrisisVerdict *verdict,
                       RouterChoice *readings_out,
                       size_t readings_capacity);

#endif
