/* Numeric building blocks. See tensor_ops.h. */

#include <math.h>

#include "tensor_ops.h"

#define TWO_OVER_SQRT_PI 1.1283791670955126
#define ONE_OVER_SQRT_PI 0.5641895835477563
#define SQRT_TWO 1.4142135623730951
#define ERF_SERIES_LIMIT 3.0
#define ERF_SATURATION_LIMIT 6.0
#define ERF_SERIES_MAX_TERMS 200
#define ERF_SERIES_TOLERANCE 1e-17
#define ERFC_FRACTION_DEPTH 60
#define HALF 0.5
#define DOT_PRODUCT_LANES 4

/* ------------------------------------------------------------------ */
/* erf                                                                  */
/* ------------------------------------------------------------------ */

/* For |x| < 3: the series
 *   erf(x) = 2/sqrt(pi) * exp(-x^2) * sum_{n>=0} 2^n x^(2n+1) / (1*3*5*...*(2n+1))
 * Every term is positive, so nothing cancels. Each term is the previous
 * one times 2x^2/(2n+1). The loop stops when a term is negligible. */
static double erf_by_series(double x)
{
    double term = x;
    double sum = x;
    double x_squared = x * x;
    int n;

    for (n = 1; n < ERF_SERIES_MAX_TERMS; n++) {
        double odd_number = 2.0 * (double)n + 1.0;

        term = term * 2.0 * x_squared / odd_number;
        sum = sum + term;
        if (term < ERF_SERIES_TOLERANCE * sum) {
            break;
        }
    }
    return TWO_OVER_SQRT_PI * exp(-x_squared) * sum;
}

/* For x >= 3: the continued fraction
 *   erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...)))))
 * evaluated from the tail (60 levels is far more than needed at x >= 3).
 * erf(x) = 1 - erfc(x). */
static double erf_by_continued_fraction(double x)
{
    double tail = x;
    double erfc_value;
    int level;

    for (level = ERFC_FRACTION_DEPTH; level >= 1; level--) {
        double numerator = (double)level * HALF;

        tail = x + numerator / tail;
    }
    erfc_value = exp(-x * x) * ONE_OVER_SQRT_PI / tail;
    return 1.0 - erfc_value;
}

/* Accuracy: absolute error below 1e-14 everywhere (checked against
 * Python's math.erf in the tests, which require 1e-12). */
double erf_accurate(double x)
{
    double magnitude = fabs(x);
    double result;

    if (magnitude >= ERF_SATURATION_LIMIT) {
        result = 1.0;
    } else if (magnitude < ERF_SERIES_LIMIT) {
        result = erf_by_series(magnitude);
    } else {
        result = erf_by_continued_fraction(magnitude);
    }
    if (x < 0.0) {
        return -result;
    }
    return result;
}

double gelu_exact(double x)
{
    double scaled = x / SQRT_TWO;
    double cumulative = 1.0 + erf_accurate(scaled);

    return HALF * x * cumulative;
}

void gelu_in_place(float *values, size_t count)
{
    size_t index;

    for (index = 0; index < count; index++) {
        double activated = gelu_exact((double)values[index]);

        values[index] = (float)activated;
    }
}

/* ------------------------------------------------------------------ */
/* Linear algebra                                                       */
/* ------------------------------------------------------------------ */

/* Four independent running sums let the processor overlap the additions;
 * they are added together at the end. */
double dot_product(const float *a, const float *b, size_t count)
{
    double lane_0 = 0.0;
    double lane_1 = 0.0;
    double lane_2 = 0.0;
    double lane_3 = 0.0;
    size_t index = 0;
    size_t whole_blocks = count - (count % DOT_PRODUCT_LANES);

    for (index = 0; index < whole_blocks; index = index + DOT_PRODUCT_LANES) {
        lane_0 = lane_0 + (double)a[index] * (double)b[index];
        lane_1 = lane_1 + (double)a[index + 1] * (double)b[index + 1];
        lane_2 = lane_2 + (double)a[index + 2] * (double)b[index + 2];
        lane_3 = lane_3 + (double)a[index + 3] * (double)b[index + 3];
    }
    for (index = whole_blocks; index < count; index++) {
        lane_0 = lane_0 + (double)a[index] * (double)b[index];
    }
    return (lane_0 + lane_1) + (lane_2 + lane_3);
}

void linear_layer(const float *input,
                  size_t rows,
                  size_t in_dim,
                  const float *weight,
                  const float *bias,
                  size_t out_dim,
                  float *output)
{
    size_t row;

    for (row = 0; row < rows; row++) {
        const float *input_row = input + row * in_dim;
        float *output_row = output + row * out_dim;
        size_t out_index;

        for (out_index = 0; out_index < out_dim; out_index++) {
            const float *weight_row = weight + out_index * in_dim;
            double total = dot_product(input_row, weight_row, in_dim);

            total = total + (double)bias[out_index];
            output_row[out_index] = (float)total;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Softmax, LayerNorm, pooling                                          */
/* ------------------------------------------------------------------ */

void softmax_in_place(float *values, size_t count)
{
    double largest;
    double total = 0.0;
    size_t index;

    if (count == 0) {
        return;
    }
    largest = (double)values[0];
    for (index = 1; index < count; index++) {
        if ((double)values[index] > largest) {
            largest = (double)values[index];
        }
    }
    for (index = 0; index < count; index++) {
        double shifted = (double)values[index] - largest;
        double exponential = exp(shifted);

        values[index] = (float)exponential;
        total = total + exponential;
    }
    for (index = 0; index < count; index++) {
        double probability = (double)values[index] / total;

        values[index] = (float)probability;
    }
}

void layer_norm(const float *input,
                float *output,
                size_t count,
                const float *gain,
                const float *bias,
                double epsilon)
{
    double sum = 0.0;
    double squared_sum = 0.0;
    double mean;
    double variance;
    double inverse_spread;
    size_t index;

    for (index = 0; index < count; index++) {
        sum = sum + (double)input[index];
    }
    mean = sum / (double)count;

    for (index = 0; index < count; index++) {
        double centered = (double)input[index] - mean;

        squared_sum = squared_sum + centered * centered;
    }
    variance = squared_sum / (double)count;
    inverse_spread = 1.0 / sqrt(variance + epsilon);

    for (index = 0; index < count; index++) {
        double centered = (double)input[index] - mean;
        double normalized = centered * inverse_spread;
        double scaled = normalized * (double)gain[index] + (double)bias[index];

        output[index] = (float)scaled;
    }
}

void add_in_place(float *values, const float *other, size_t count)
{
    size_t index;

    for (index = 0; index < count; index++) {
        double total = (double)values[index] + (double)other[index];

        values[index] = (float)total;
    }
}

double l2_normalize(float *values, size_t count)
{
    double squared_sum = 0.0;
    double length;
    size_t index;

    for (index = 0; index < count; index++) {
        squared_sum = squared_sum + (double)values[index] * (double)values[index];
    }
    length = sqrt(squared_sum);
    if (length == 0.0) {
        return 0.0;
    }
    for (index = 0; index < count; index++) {
        double scaled = (double)values[index] / length;

        values[index] = (float)scaled;
    }
    return length;
}

void mean_over_rows(const float *matrix, size_t rows, size_t dim, float *out)
{
    size_t column;

    for (column = 0; column < dim; column++) {
        double total = 0.0;
        size_t row;

        for (row = 0; row < rows; row++) {
            total = total + (double)matrix[row * dim + column];
        }
        out[column] = (float)(total / (double)rows);
    }
}

double cosine_similarity(const float *a, const float *b, size_t count)
{
    double along = dot_product(a, b, count);
    double length_a = sqrt(dot_product(a, a, count));
    double length_b = sqrt(dot_product(b, b, count));

    if (length_a == 0.0 || length_b == 0.0) {
        return 0.0;
    }
    return along / (length_a * length_b);
}
