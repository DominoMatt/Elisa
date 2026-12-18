/* The logistic-regression head: one linear layer and a softmax on top of
 * a sentence vector (multinomial logistic regression; Cox, 1958, for the
 * two-class case). It is trained with BACKPROP's network with no hidden
 * layer and a softmax output, on vectors read from the cache.
 *
 * Every dimension of the input is first standardized with the training
 * set's mean and standard deviation: (x - mean) / std. The weights then
 * live in that standardized space.
 *
 * Head file (plain text, whitespace-separated words and numbers):
 *     router-head 1
 *     model minilm
 *     dimension 384
 *     classes 32
 *     class apology        (one line per class, in intent order)
 *     mean  ... dimension numbers
 *     std   ... dimension numbers
 *     weights ... classes x dimension numbers (one class after the other)
 *     biases  ... classes numbers
 *     crisis_floor X        (optional last line; see HEAD_DEFAULT_CRISIS_FLOOR)
 * Numbers use %.17g, so a save and a load give identical probabilities. */
#ifndef ROUTER_HEAD_H
#define ROUTER_HEAD_H

#include <stddef.h>

#include "router_data.h"

#define HEAD_ERROR_TEXT_SIZE 480
#define HEAD_MODEL_NAME_SIZE 32
#define HEAD_FORMAT_NAME "router-head"
#define HEAD_FORMAT_VERSION 1

/* A standard deviation below this is replaced by 1 so a dimension that
 * never changes does not blow up. */
#define HEAD_MIN_STANDARD_DEVIATION 1e-6

/* Training defaults. The step size is the learning rate times the squared
 * length of a standardized vector (about the dimension), so the learning
 * rate is HEAD_STEP_SIZE / dimension: the same speed for every model. */
#define HEAD_DEFAULT_SEED 1958UL
#define HEAD_DEFAULT_EPOCHS 150
#define HEAD_DEFAULT_PROGRESS_EVERY 10
#define HEAD_STEP_SIZE 0.2
#define HEAD_MOMENTUM 0.5
#define HEAD_INIT_RANGE 0.01
#define HEAD_STOP_MIN_IMPROVEMENT 1e-7
#define HEAD_STOP_PATIENCE_EPOCHS 15

/* The crisis floor: when the probability of the crisis intent is at or above
 * it, the turn is crisis even if another intent ranks higher. This default is
 * the one chosen by 5-fold cross-validation on the training set
 * (router tune); the head file carries the value in use. */
#define HEAD_DEFAULT_CRISIS_FLOOR 0.20
#define HEAD_CRISIS_FLOOR_WORD "crisis_floor"

typedef struct {
    char model_name[HEAD_MODEL_NAME_SIZE];
    size_t dimension;
    size_t class_count;
    char class_names[ROUTER_MAX_INTENTS][INTENT_NAME_SIZE];
    double *mean;       /* dimension */
    double *standard_deviation;   /* dimension */
    double *weights;    /* class_count x dimension */
    double *biases;     /* class_count */
    double crisis_floor;   /* 0 to 1; read and written with the head file */
} Head;

typedef struct {
    unsigned long seed;
    size_t epochs;
    size_t progress_every;
} HeadTrainSettings;

typedef struct {
    size_t epochs_run;
    double final_mean_squared_error;
    const char *stop_reason;
} HeadTrainOutcome;

/* Called every progress_every epochs with the accuracy on the training set. */
typedef void (*HeadProgressFunction)(size_t epoch, double mean_squared_error, double accuracy, void *user_data);

void head_default_train_settings(HeadTrainSettings *settings);

/* Mean and standard deviation of every dimension of count vectors. */
void head_compute_standardization(const float *vectors,
                                  size_t count,
                                  size_t dimension,
                                  double *mean,
                                  double *standard_deviation);

/* Trains a new head on the vectors (set->count rows). Free it with
 * head_free. Returns 0 with a message on bad input or out of memory. */
int head_train(Head *head,
               const char *model_name,
               const IntentTable *table,
               const ExampleSet *set,
               const float *vectors,
               size_t dimension,
               const HeadTrainSettings *settings,
               HeadProgressFunction progress,
               void *progress_user_data,
               HeadTrainOutcome *outcome,
               char *error_text,
               size_t error_text_size);

/* The class probabilities (class_count numbers that add up to 1) for one
 * raw (not standardized) vector. */
void head_probabilities(const Head *head, const float *vector, double *probabilities);

/* The most probable class; its probability goes to *top_probability. */
size_t head_classify(const Head *head, const float *vector, double *top_probability);

int head_save(const Head *head, const char *path, char *error_text, size_t error_text_size);
int head_load(const char *path, Head *head, char *error_text, size_t error_text_size);
void head_free(Head *head);

#endif
