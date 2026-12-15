#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "filter_demo.h"
#include "rng.h"

#define PI 3.14159265358979323846
#define WANTED_AMPLITUDE 0.5
#define WANTED_PERIOD_SAMPLES 50.0
#define REFERENCE_AMPLITUDE 1.0
#define SENSOR_NOISE_AMPLITUDE 0.05
#define MAX_ABSOLUTE_ERROR 1000000.0

static const double TRUE_PATH[FILTER_DEMO_TRUE_PATH_LENGTH] = { 0.9, -0.6, 0.4, 0.2 };

#define PLOT_WINDOW_SAMPLES 100
#define PLOT_ROWS 15
#define PLOT_LIMIT 2.5
#define PLOT_POINT_CHARACTER '*'
#define PLOT_ZERO_CHARACTER '-'
#define PLOT_LABEL_WIDTH 6
#define BLOCK_SAMPLE_COUNT 300
#define FINAL_WINDOW_START (FILTER_DEMO_SAMPLE_COUNT - PLOT_WINDOW_SAMPLES)
#define SUMMARY_SAMPLE_COUNT 500
#define SUMMARY_WINDOW_START (FILTER_DEMO_SAMPLE_COUNT - SUMMARY_SAMPLE_COUNT)

/* ------------------------------------------------------------------ */
/* Signals                                                              */
/* ------------------------------------------------------------------ */

double filter_demo_true_tap(size_t index)
{
    if (index >= FILTER_DEMO_TRUE_PATH_LENGTH) {
        return 0.0;
    }
    return TRUE_PATH[index];
}

static double interference_at(const double *reference, size_t sample_index)
{
    double sum = 0.0;
    size_t tap_index;

    for (tap_index = 0; tap_index < FILTER_DEMO_TRUE_PATH_LENGTH; tap_index++) {
        double delayed_reference;

        if (tap_index > sample_index) {
            break;
        }
        delayed_reference = reference[sample_index - tap_index];
        sum = sum + TRUE_PATH[tap_index] * delayed_reference;
    }
    return sum;
}

static void generate_signals(FilterDemo *demo, Rng *rng)
{
    size_t sample_index;

    for (sample_index = 0; sample_index < demo->sample_count; sample_index++) {
        double angle = 2.0 * PI * (double)sample_index / WANTED_PERIOD_SAMPLES;

        demo->wanted[sample_index] = WANTED_AMPLITUDE * sin(angle);
        demo->reference[sample_index] = rng_next_range(rng, -REFERENCE_AMPLITUDE, REFERENCE_AMPLITUDE);
    }
    for (sample_index = 0; sample_index < demo->sample_count; sample_index++) {
        double sensor_noise = rng_next_range(rng, -SENSOR_NOISE_AMPLITUDE, SENSOR_NOISE_AMPLITUDE);

        demo->interference[sample_index] = interference_at(demo->reference, sample_index);
        demo->corrupted[sample_index] = demo->wanted[sample_index] + demo->interference[sample_index] + sensor_noise;
    }
}

/* The inputs of the ADALINE at one moment: the reference now and in the
 * past (before the start there was silence). */
static void fill_delay_line(const FilterDemo *demo, size_t sample_index, double *tap_inputs)
{
    size_t tap_index;

    for (tap_index = 0; tap_index < FILTER_DEMO_TAP_COUNT; tap_index++) {
        if (tap_index > sample_index) {
            tap_inputs[tap_index] = 0.0;
        } else {
            tap_inputs[tap_index] = demo->reference[sample_index - tap_index];
        }
    }
}

static void learn_all_samples(FilterDemo *demo, const FilterDemoSettings *settings)
{
    double tap_inputs[FILTER_DEMO_TAP_COUNT];
    size_t sample_index;

    for (sample_index = 0; sample_index < demo->sample_count; sample_index++) {
        double error_value = 0.0;
        int learned;

        if (sample_index == 0 && settings->trace_function != NULL) {
            adaline_set_trace(demo->adaline, settings->trace_function, settings->trace_user_data);
        }
        if (sample_index == FILTER_DEMO_TRACE_SAMPLE_COUNT) {
            adaline_set_trace(demo->adaline, NULL, NULL);
        }
        fill_delay_line(demo, sample_index, tap_inputs);
        learned = adaline_train_example(demo->adaline, tap_inputs, FILTER_DEMO_TAP_COUNT,
                                        demo->corrupted[sample_index], settings->learning_rate, &error_value);
        if (!learned || error_value > MAX_ABSOLUTE_ERROR || error_value < -MAX_ABSOLUTE_ERROR
            || error_value != error_value) {
            demo->diverged = 1;
            break;
        }
        demo->cleaned[sample_index] = error_value;
        demo->samples_learned = sample_index + 1;
    }
    adaline_set_trace(demo->adaline, NULL, NULL);
}

void filter_demo_free(FilterDemo *demo)
{
    if (demo == NULL) {
        return;
    }
    free(demo->wanted);
    free(demo->reference);
    free(demo->interference);
    free(demo->corrupted);
    free(demo->cleaned);
    adaline_free(demo->adaline);
    free(demo);
}

static double *new_zeroed_signal(size_t sample_count)
{
    return (double *)calloc(sample_count, sizeof(double));
}

FilterDemo *filter_demo_run(const FilterDemoSettings *settings)
{
    FilterDemo *demo;
    Rng rng;

    if (settings == NULL || settings->learning_rate <= 0.0) {
        return NULL;
    }
    demo = (FilterDemo *)calloc(1, sizeof(FilterDemo));
    if (demo == NULL) {
        return NULL;
    }
    demo->sample_count = FILTER_DEMO_SAMPLE_COUNT;
    demo->learning_rate = settings->learning_rate;
    demo->wanted = new_zeroed_signal(demo->sample_count);
    demo->reference = new_zeroed_signal(demo->sample_count);
    demo->interference = new_zeroed_signal(demo->sample_count);
    demo->corrupted = new_zeroed_signal(demo->sample_count);
    demo->cleaned = new_zeroed_signal(demo->sample_count);
    demo->adaline = adaline_create(FILTER_DEMO_TAP_COUNT);
    if (demo->wanted == NULL || demo->reference == NULL || demo->interference == NULL
        || demo->corrupted == NULL || demo->cleaned == NULL || demo->adaline == NULL) {
        filter_demo_free(demo);
        return NULL;
    }
    rng_seed(&rng, settings->seed);
    generate_signals(demo, &rng);
    learn_all_samples(demo, settings);
    return demo;
}

double filter_demo_rms_difference(const FilterDemo *demo,
                                  const double *signal,
                                  size_t start,
                                  size_t count)
{
    double sum_of_squares = 0.0;
    size_t sample_index;

    if (count == 0 || start + count > demo->sample_count) {
        return 0.0;
    }
    for (sample_index = start; sample_index < start + count; sample_index++) {
        double difference = signal[sample_index] - demo->wanted[sample_index];

        sum_of_squares = sum_of_squares + difference * difference;
    }
    return sqrt(sum_of_squares / (double)count);
}

/* ------------------------------------------------------------------ */
/* Report                                                               */
/* ------------------------------------------------------------------ */

static int plot_row_for_value(double value)
{
    double row_step = 2.0 * PLOT_LIMIT / (double)(PLOT_ROWS - 1);
    double clipped_value = value;
    double row_position;

    if (clipped_value > PLOT_LIMIT) {
        clipped_value = PLOT_LIMIT;
    }
    if (clipped_value < -PLOT_LIMIT) {
        clipped_value = -PLOT_LIMIT;
    }
    row_position = (PLOT_LIMIT - clipped_value) / row_step;
    return (int)(row_position + 0.5);
}

static void print_plot_label(int row_index)
{
    int zero_row = plot_row_for_value(0.0);

    if (row_index == 0) {
        printf("  %+*.1f |", PLOT_LABEL_WIDTH, PLOT_LIMIT);
    } else if (row_index == zero_row) {
        printf("  %*d |", PLOT_LABEL_WIDTH, 0);
    } else if (row_index == PLOT_ROWS - 1) {
        printf("  %+*.1f |", PLOT_LABEL_WIDTH, -PLOT_LIMIT);
    } else {
        printf("  %*s |", PLOT_LABEL_WIDTH, "");
    }
}

/* Draws PLOT_WINDOW_SAMPLES samples of a signal, one column per sample. */
static void print_signal_plot(const char *title, const double *signal, size_t first_sample)
{
    char plot[PLOT_ROWS][PLOT_WINDOW_SAMPLES + 1];
    int row_index;
    int zero_row = plot_row_for_value(0.0);
    size_t column_index;

    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        char background = ' ';

        if (row_index == zero_row) {
            background = PLOT_ZERO_CHARACTER;
        }
        for (column_index = 0; column_index < PLOT_WINDOW_SAMPLES; column_index++) {
            plot[row_index][column_index] = background;
        }
        plot[row_index][PLOT_WINDOW_SAMPLES] = '\0';
    }
    for (column_index = 0; column_index < PLOT_WINDOW_SAMPLES; column_index++) {
        double value = signal[first_sample + column_index];
        int value_row = plot_row_for_value(value);

        plot[value_row][column_index] = PLOT_POINT_CHARACTER;
    }
    printf("%s\n", title);
    for (row_index = 0; row_index < PLOT_ROWS; row_index++) {
        print_plot_label(row_index);
        printf("%s\n", plot[row_index]);
    }
    printf("  %*s  samples %lu to %lu\n", PLOT_LABEL_WIDTH + 1, "", (unsigned long)first_sample,
           (unsigned long)(first_sample + PLOT_WINDOW_SAMPLES - 1));
}

static void print_block_table(const FilterDemo *demo)
{
    size_t block_start;

    printf("Error against the true wanted signal, root mean square per block of %d samples:\n",
           BLOCK_SAMPLE_COUNT);
    printf("  %-16s %-12s %s\n", "samples", "corrupted", "cleaned");
    for (block_start = 0; block_start + BLOCK_SAMPLE_COUNT <= demo->sample_count; block_start += BLOCK_SAMPLE_COUNT) {
        double corrupted_error = filter_demo_rms_difference(demo, demo->corrupted, block_start, BLOCK_SAMPLE_COUNT);
        double cleaned_error = filter_demo_rms_difference(demo, demo->cleaned, block_start, BLOCK_SAMPLE_COUNT);

        printf("  %4lu to %-8lu %-12.4f %.4f\n", (unsigned long)block_start,
               (unsigned long)(block_start + BLOCK_SAMPLE_COUNT - 1), corrupted_error, cleaned_error);
    }
}

static void print_tap_table(const FilterDemo *demo)
{
    size_t tap_index;

    printf("Learned taps against the true interference path:\n");
    printf("  %-6s %-12s %s\n", "tap", "true", "learned");
    for (tap_index = 0; tap_index < FILTER_DEMO_TAP_COUNT; tap_index++) {
        printf("  %-6lu %-12.4f %.4f\n", (unsigned long)tap_index, filter_demo_true_tap(tap_index),
               adaline_weight(demo->adaline, tap_index));
    }
    printf("  bias   %-12.4f %.4f\n", 0.0, adaline_bias(demo->adaline));
}

static void print_setup(const FilterDemo *demo)
{
    size_t tap_index;

    printf("ADALINE adaptive filter: cancelling noise\n");
    printf("  %d samples, learning rate %g, %d taps (a delay line of the reference noise)\n",
           FILTER_DEMO_SAMPLE_COUNT, demo->learning_rate, FILTER_DEMO_TAP_COUNT);
    printf("  wanted signal: a slow sine, period %g samples, amplitude %g\n", WANTED_PERIOD_SAMPLES, WANTED_AMPLITUDE);
    printf("  interference: the reference noise through an unknown path, true taps [");
    for (tap_index = 0; tap_index < FILTER_DEMO_TRUE_PATH_LENGTH; tap_index++) {
        if (tap_index > 0) {
            printf(" ");
        }
        printf("%g", TRUE_PATH[tap_index]);
    }
    printf("]\n");
    printf("  ADALINE never sees the wanted signal. Its target is the corrupted signal, and its\n");
    printf("  inputs are the reference noise now and %d samples back. Whatever it cannot predict\n",
           FILTER_DEMO_TAP_COUNT - 1);
    printf("  (its error) is the cleaned signal.\n");
}

static void print_summary(const FilterDemo *demo)
{
    double corrupted_error = filter_demo_rms_difference(demo, demo->corrupted, SUMMARY_WINDOW_START, SUMMARY_SAMPLE_COUNT);
    double cleaned_error = filter_demo_rms_difference(demo, demo->cleaned, SUMMARY_WINDOW_START, SUMMARY_SAMPLE_COUNT);

    if (demo->diverged) {
        printf("The learning rate %g is too high: the filter's error blew up after %lu samples, so learning\n",
               demo->learning_rate, (unsigned long)demo->samples_learned);
        printf("was stopped. Each correction overshoots, the error grows, and the next correction is\n");
        printf("even bigger. Try a smaller --rate (the default is %g).\n", FILTER_DEMO_DEFAULT_RATE);
        return;
    }
    if (cleaned_error <= 0.0) {
        return;
    }
    printf("In the last %d samples the interference is cut by a factor of %.1f (error %.4f -> %.4f).\n",
           SUMMARY_SAMPLE_COUNT, corrupted_error / cleaned_error, corrupted_error, cleaned_error);
    printf("What is left is mostly the small sensor noise, which no filter of the reference can predict.\n");
    printf("This is what ADALINE was really used for: echo and noise cancellers on phone lines,\n");
    printf("and the same LMS rule is still inside modems and phones today.\n");
}

void filter_demo_print_report(const FilterDemo *demo)
{
    print_setup(demo);
    printf("\n");
    if (demo->diverged) {
        print_summary(demo);
        return;
    }
    print_signal_plot("The wanted signal (ADALINE never sees this):", demo->wanted, 0);
    printf("\n");
    print_signal_plot("The corrupted signal (wanted + interference), what we hear:", demo->corrupted, 0);
    printf("\n");
    print_signal_plot("Cleaned signal at the START of learning (the weights begin at 0, so the error\n"
                      "  begins as the whole corrupted signal and shrinks as the taps are learned):",
                      demo->cleaned, 0);
    printf("\n");
    print_signal_plot("Cleaned signal AFTER learning (learning goes on sample by sample, but the taps have settled):",
                      demo->cleaned, FINAL_WINDOW_START);
    printf("\n");
    print_block_table(demo);
    printf("\n");
    print_tap_table(demo);
    printf("\n");
    print_summary(demo);
}
