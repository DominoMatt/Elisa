/* The small numeric building blocks of a transformer encoder.
 *
 * Rule used everywhere: activations are stored as float, but every sum
 * (dot products, means, variances, softmax denominators) is accumulated in
 * double, so rounding error does not pile up over a 1536-term sum. */
#ifndef TENSOR_OPS_H
#define TENSOR_OPS_H

#include <stddef.h>

/* erf(x) to about 1e-15 (see tensor_ops.c). C89 has no erf. */
double erf_accurate(double x);

/* Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))). */
double gelu_exact(double x);

/* Sum of a[i] * b[i] for i < count, accumulated in double. */
double dot_product(const float *a, const float *b, size_t count);

/* output[row][o] = sum_i input[row][i] * weight[o][i] + bias[o]
 * input is rows x in_dim, weight is out_dim x in_dim (stored [out, in], as
 * in the safetensors files), output is rows x out_dim. */
void linear_layer(const float *input,
                  size_t rows,
                  size_t in_dim,
                  const float *weight,
                  const float *bias,
                  size_t out_dim,
                  float *output);

/* Turns scores into probabilities that sum to 1. The largest score is
 * subtracted first so exp never overflows. */
void softmax_in_place(float *values, size_t count);

/* Normalizes one vector to mean 0 and variance 1, then scales and shifts:
 * out[i] = (x[i] - mean) / sqrt(variance + epsilon) * gain[i] + bias[i].
 * The variance is the biased one (divide by count), like PyTorch. input
 * and output may be the same array. */
void layer_norm(const float *input,
                float *output,
                size_t count,
                const float *gain,
                const float *bias,
                double epsilon);

/* values[i] = values[i] + other[i]; the residual connection. */
void add_in_place(float *values, const float *other, size_t count);

/* Applies gelu_exact to every value. */
void gelu_in_place(float *values, size_t count);

/* Scales the vector to length 1. A zero vector is left alone. Returns the
 * length it had before. */
double l2_normalize(float *values, size_t count);

/* Mean over rows (tokens) of a rows x dim matrix, into out[dim]. */
void mean_over_rows(const float *matrix, size_t rows, size_t dim, float *out);

double cosine_similarity(const float *a, const float *b, size_t count);

#endif
