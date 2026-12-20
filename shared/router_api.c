#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"
#include "router_api.h"
#include "router_head.h"

struct RouterHead {
    Head head;
};

RouterHead *router_head_open(const char *path, char *error_text, size_t error_text_size)
{
    RouterHead *router_head = (RouterHead *)malloc(sizeof(RouterHead));

    if (router_head == NULL) {
        file_util_set_error(error_text, error_text_size, path, 0, "out of memory");
        return NULL;
    }
    if (!head_load(path, &router_head->head, error_text, error_text_size)) {
        free(router_head);
        return NULL;
    }
    return router_head;
}

void router_head_close(RouterHead *head)
{
    if (head == NULL) {
        return;
    }
    head_free(&head->head);
    free(head);
}

const char *router_head_model_name(const RouterHead *head)
{
    return head->head.model_name;
}

size_t router_head_dimension(const RouterHead *head)
{
    return head->head.dimension;
}

size_t router_head_class_count(const RouterHead *head)
{
    return head->head.class_count;
}

const char *router_head_class_name(const RouterHead *head, size_t class_index)
{
    if (class_index >= head->head.class_count) {
        return NULL;
    }
    return head->head.class_names[class_index];
}

int router_classify_vector(const RouterHead *head,
                           const float *vector,
                           size_t dimension,
                           RouterChoice *choices,
                           size_t choice_capacity,
                           size_t *choice_count)
{
    double probabilities[ROUTER_MAX_INTENTS];
    int already_chosen[ROUTER_MAX_INTENTS];
    size_t class_count = head->head.class_count;
    size_t wanted_count = choice_capacity < class_count ? choice_capacity : class_count;
    size_t rank;
    size_t class_index;

    *choice_count = 0;
    if (dimension != head->head.dimension || choice_capacity == 0) {
        return 0;
    }
    head_probabilities(&head->head, vector, probabilities);
    memset(already_chosen, 0, sizeof(already_chosen));
    for (rank = 0; rank < wanted_count; rank++) {
        size_t best_index = 0;
        double best_probability = -1.0;

        for (class_index = 0; class_index < class_count; class_index++) {
            if (!already_chosen[class_index] && probabilities[class_index] > best_probability) {
                best_probability = probabilities[class_index];
                best_index = class_index;
            }
        }
        already_chosen[best_index] = 1;
        choices[rank].class_index = best_index;
        choices[rank].name = head->head.class_names[best_index];
        choices[rank].probability = best_probability;
    }
    *choice_count = wanted_count;
    return 1;
}

double router_head_crisis_floor(const RouterHead *head)
{
    return head->head.crisis_floor;
}

int router_head_crisis_index(const RouterHead *head)
{
    size_t class_index;

    for (class_index = 0; class_index < head->head.class_count; class_index++) {
        if (strcmp(head->head.class_names[class_index], CRISIS_INTENT_NAME) == 0) {
            return (int)class_index;
        }
    }
    return NOT_FOUND_INDEX;
}

int router_check_crisis_vector(const RouterHead *head,
                               const float *vector,
                               size_t dimension,
                               const CrisisTerms *terms,
                               const char *text,
                               CrisisVerdict *verdict)
{
    double probabilities[ROUTER_MAX_INTENTS];

    if (dimension != head->head.dimension) {
        return 0;
    }
    head_probabilities(&head->head, vector, probabilities);
    crisis_decide_from_probabilities(probabilities, head->head.class_count, router_head_crisis_index(head),
                                     head->head.crisis_floor, verdict);
    crisis_apply_terms(verdict, terms, text);
    return 1;
}

int router_classify_text_with_crisis(const RouterHead *head,
                                     const ModelSession *session,
                                     const CrisisTerms *terms,
                                     const char *text,
                                     RouterChoice *choices,
                                     size_t choice_capacity,
                                     size_t *choice_count,
                                     CrisisVerdict *verdict,
                                     char *error_text,
                                     size_t error_text_size)
{
    SentenceResult sentence;
    size_t dimension = encoder_config(session->encoder)->hidden_size;
    int classified;

    *choice_count = 0;
    if (dimension != head->head.dimension) {
        file_util_set_error(error_text, error_text_size, "router", 0,
                            "the model's vector size does not match the head; use the model the head was trained on");
        return 0;
    }
    if (!session_encode(session, NULL, text, NULL, NULL, &sentence, error_text, error_text_size)) {
        return 0;
    }
    if (sentence.sentence_vector == NULL) {
        file_util_set_error(error_text, error_text_size, "router", 0, "the model profile has pooling none");
        sentence_result_free(&sentence);
        return 0;
    }
    classified = router_classify_vector(head, sentence.sentence_vector, dimension, choices, choice_capacity,
                                        choice_count);
    if (classified && verdict != NULL) {
        router_check_crisis_vector(head, sentence.sentence_vector, dimension, terms, text, verdict);
    }
    sentence_result_free(&sentence);
    if (!classified) {
        file_util_set_error(error_text, error_text_size, "router", 0, "choice_capacity must be at least 1");
        return 0;
    }
    return 1;
}

int router_classify_text(const RouterHead *head,
                         const ModelSession *session,
                         const char *text,
                         RouterChoice *choices,
                         size_t choice_capacity,
                         size_t *choice_count,
                         char *error_text,
                         size_t error_text_size)
{
    return router_classify_text_with_crisis(head, session, NULL, text, choices, choice_capacity, choice_count,
                                            NULL, error_text, error_text_size);
}

static int choice_is_crisis(const RouterChoice *choice)
{
    return choice->name != NULL && strcmp(choice->name, CRISIS_INTENT_NAME) == 0;
}

size_t router_readings(const RouterChoice *choices,
                       size_t choice_count,
                       const CrisisVerdict *verdict,
                       RouterChoice *readings_out,
                       size_t readings_capacity)
{
    size_t reading_count = 0;
    size_t rank;

    if (choice_count == 0 || readings_capacity == 0) {
        return 0;
    }
    if (verdict != NULL && crisis_verdict_is_crisis(verdict)) {
        readings_out[0] = choices[0];
        for (rank = 0; rank < choice_count; rank++) {
            if (choice_is_crisis(&choices[rank])) {
                readings_out[0] = choices[rank];
                break;
            }
        }
        return 1;
    }
    for (rank = 0; rank < choice_count && reading_count < readings_capacity; rank++) {
        if (choice_is_crisis(&choices[rank])) {
            continue;
        }
        readings_out[reading_count] = choices[rank];
        reading_count = reading_count + 1;
    }
    return reading_count;
}
