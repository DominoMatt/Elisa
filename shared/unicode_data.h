/* Shape of the generated tables in unicode_data.c. Only unicode_tables.c
 * should need this header. */
#ifndef UNICODE_DATA_H
#define UNICODE_DATA_H

#include <stddef.h>

typedef struct {
    unsigned long first;
    unsigned long last;
} UnicodeRange;

/* Maps first, first + stride, first + 2 * stride, ... up to last by adding delta. */
typedef struct {
    unsigned long first;
    unsigned long last;
    unsigned long stride;
    long delta;
} UnicodeLowercaseRun;

/* The replacement is pool[pool_start .. pool_start + length - 1]. */
typedef struct {
    unsigned long code_point;
    unsigned short pool_start;
    unsigned char length;
} UnicodeDecomposition;

extern const char *const unicode_data_version;

extern const UnicodeRange unicode_other_ranges[];
extern const size_t unicode_other_ranges_count;
extern const UnicodeRange unicode_punctuation_ranges[];
extern const size_t unicode_punctuation_ranges_count;
extern const UnicodeRange unicode_mark_ranges[];
extern const size_t unicode_mark_ranges_count;

extern const UnicodeLowercaseRun unicode_lowercase_runs[];
extern const size_t unicode_lowercase_run_count;

extern const UnicodeDecomposition unicode_decompositions[];
extern const size_t unicode_decomposition_count;
extern const unsigned long unicode_decomposition_pool[];
extern const size_t unicode_decomposition_pool_count;

#endif
