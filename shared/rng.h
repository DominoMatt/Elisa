/* A small pseudo-random generator that gives the same numbers on every
 * platform and compiler.
 *
 * Why not rand()? The C standard does not say which algorithm rand() uses,
 * and RAND_MAX differs between systems. The same seed would give different
 * weights on Linux, macOS and Windows, so a demo's output could not be
 * compared or tested. This generator is fully specified (xorshift32 by
 * George Marsaglia, shifts 13, 17, 5), so a given seed always gives the
 * same sequence.
 */
#ifndef RNG_H
#define RNG_H

#include <stddef.h>

/* Used when --seed is not given. 1958 is the year of Rosenblatt's paper. */
#define RNG_DEFAULT_SEED 1958UL

typedef struct {
    unsigned long state;
} Rng;

/* Only the low 32 bits of the seed count. A seed of 0 would lock
 * xorshift at 0 forever, so it is replaced by a fixed non-zero value. */
void rng_seed(Rng *rng, unsigned long seed);

/* The next 32-bit value (0 is never returned). */
unsigned long rng_next(Rng *rng);

/* A number in [0, 1). */
double rng_next_unit(Rng *rng);

/* A number in [low, high). */
double rng_next_range(Rng *rng, double low, double high);

/* A whole number in [0, bound). Uses a plain modulo, so tiny bias is
 * possible for huge bounds; fine for shuffling. Returns 0 if bound is 0. */
size_t rng_next_below(Rng *rng, size_t bound);

#endif
