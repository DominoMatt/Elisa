/* xorshift32 generator. See rng.h for why it exists. */

#include "rng.h"

#define RNG_MASK_32_BITS 0xFFFFFFFFUL
#define RNG_FALLBACK_STATE 0x2545F491UL
#define RNG_SHIFT_LEFT_FIRST 13
#define RNG_SHIFT_RIGHT 17
#define RNG_SHIFT_LEFT_SECOND 5
/* 2 to the power 32: the number of different 32-bit values. */
#define RNG_VALUE_COUNT 4294967296.0

void rng_seed(Rng *rng, unsigned long seed)
{
    unsigned long seed_low_bits = seed & RNG_MASK_32_BITS;

    if (seed_low_bits == 0) {
        seed_low_bits = RNG_FALLBACK_STATE;
    }
    rng->state = seed_low_bits;
}

unsigned long rng_next(Rng *rng)
{
    unsigned long state = rng->state;
    unsigned long shifted;

    shifted = (state << RNG_SHIFT_LEFT_FIRST) & RNG_MASK_32_BITS;
    state = state ^ shifted;
    shifted = state >> RNG_SHIFT_RIGHT;
    state = state ^ shifted;
    shifted = (state << RNG_SHIFT_LEFT_SECOND) & RNG_MASK_32_BITS;
    state = state ^ shifted;
    rng->state = state;
    return state;
}

double rng_next_unit(Rng *rng)
{
    unsigned long value = rng_next(rng);
    double value_as_double = (double)value;

    return value_as_double / RNG_VALUE_COUNT;
}

double rng_next_range(Rng *rng, double low, double high)
{
    double unit_value = rng_next_unit(rng);
    double span = high - low;

    return low + unit_value * span;
}

size_t rng_next_below(Rng *rng, size_t bound)
{
    unsigned long value;

    if (bound == 0) {
        return 0;
    }
    value = rng_next(rng);
    return (size_t)(value % (unsigned long)bound);
}
