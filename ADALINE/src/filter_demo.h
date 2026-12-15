/* Adaptive noise cancellation with ADALINE: the job it was really
 * famous for (echo and noise cancellers on phone lines, still in modems
 * and phones today).
 *
 * The setup:
 *   wanted        a slow sine wave: the signal we want to keep.
 *   reference     white noise from a source we can also measure (think
 *                 of a second microphone next to the noise).
 *   interference  the reference noise after it travels through an
 *                 unknown path (a few delayed, scaled copies of it).
 *   corrupted     wanted + interference (+ a little sensor noise): all
 *                 that we can hear.
 *
 * ADALINE sees a tapped delay line of the reference noise: its inputs
 * are the reference now, one sample ago, two samples ago, and so on
 * (FILTER_DEMO_TAP_COUNT taps). Its target is the corrupted signal. It
 * learns to predict the part of the corrupted signal that the reference
 * can explain: the interference. It cannot predict the sine, because the
 * sine has nothing to do with the reference. So the leftover, the ERROR
 * (target - net), is the cleaned signal.
 *
 * Learning goes sample by sample (the delta rule on each new sample).
 * Everything is generated in code with the portable generator, so a
 * given seed always gives the same signals.
 */
#ifndef FILTER_DEMO_H
#define FILTER_DEMO_H

#include <stddef.h>

#include "adaline.h"

#define FILTER_DEMO_SAMPLE_COUNT 3000
#define FILTER_DEMO_TAP_COUNT 6
#define FILTER_DEMO_TRUE_PATH_LENGTH 4
#define FILTER_DEMO_DEFAULT_RATE 0.005
#define FILTER_DEMO_TRACE_SAMPLE_COUNT 3

typedef struct {
    double learning_rate;                    /* greater than 0 */
    unsigned long seed;
    AdalineTraceFunction trace_function;     /* may be NULL; used for the first samples only */
    void *trace_user_data;
} FilterDemoSettings;

typedef struct {
    size_t sample_count;
    double *wanted;
    double *reference;
    double *interference;
    double *corrupted;
    double *cleaned;                         /* the ADALINE's error, sample by sample */
    Adaline *adaline;                        /* the learned taps (and bias) */
    double learning_rate;
    int diverged;                            /* 1: the learning rate was too high, learning stopped */
    size_t samples_learned;
} FilterDemo;

/* Generates the signals and runs the learning. Returns NULL on bad
 * settings or when memory runs out. */
FilterDemo *filter_demo_run(const FilterDemoSettings *settings);

void filter_demo_free(FilterDemo *demo);

/* The true interference path: how much of the reference, delayed by
 * index samples, reaches the corrupted signal. 0 beyond the path. */
double filter_demo_true_tap(size_t index);

/* Root mean square of (signal - wanted) over count samples from start.
 * Returns 0 when the range is empty or outside the arrays. */
double filter_demo_rms_difference(const FilterDemo *demo,
                                  const double *signal,
                                  size_t start,
                                  size_t count);

/* Prints the whole demo: plots, error table and learned taps. */
void filter_demo_print_report(const FilterDemo *demo);

#endif
