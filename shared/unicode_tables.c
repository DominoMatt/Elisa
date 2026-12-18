/* Lookups over the generated tables. See unicode_tables.h. */

#include "unicode_tables.h"

#include "unicode_data.h"

#define ASCII_PUNCTUATION_FIRST_A 33
#define ASCII_PUNCTUATION_LAST_A 47
#define ASCII_PUNCTUATION_FIRST_B 58
#define ASCII_PUNCTUATION_LAST_B 64
#define ASCII_PUNCTUATION_FIRST_C 91
#define ASCII_PUNCTUATION_LAST_C 96
#define ASCII_PUNCTUATION_FIRST_D 123
#define ASCII_PUNCTUATION_LAST_D 126

#define HANGUL_SYLLABLE_FIRST 0xAC00UL
#define HANGUL_SYLLABLE_LAST 0xD7A3UL
#define HANGUL_LEADING_BASE 0x1100UL
#define HANGUL_VOWEL_BASE 0x1161UL
#define HANGUL_TRAILING_BASE 0x11A7UL
#define HANGUL_TRAILING_COUNT 28UL
#define HANGUL_SYLLABLES_PER_LEADING 588UL

typedef struct {
    unsigned long first;
    unsigned long last;
} FixedRange;

static const FixedRange WHITESPACE_RANGES[] = {
    {0x9, 0xD}, {0x20, 0x20}, {0x85, 0x85}, {0xA0, 0xA0},
    {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029},
    {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000}
};

/* BERT's _is_chinese_char ranges. */
static const FixedRange CHINESE_RANGES[] = {
    {0x4E00, 0x9FFF}, {0x3400, 0x4DBF}, {0x20000, 0x2A6DF},
    {0x2A700, 0x2B73F}, {0x2B740, 0x2B81F}, {0x2B820, 0x2CEAF},
    {0xF900, 0xFAFF}, {0x2F800, 0x2FA1F}
};

static int in_fixed_ranges(const FixedRange *ranges, size_t range_count, unsigned long code_point)
{
    size_t index;

    for (index = 0; index < range_count; index++) {
        if (code_point >= ranges[index].first && code_point <= ranges[index].last) {
            return 1;
        }
    }
    return 0;
}

/* Binary search over sorted, non-overlapping ranges. */
static int in_table_ranges(const UnicodeRange *ranges, size_t range_count, unsigned long code_point)
{
    size_t low = 0;
    size_t high = range_count;

    while (low < high) {
        size_t middle = low + (high - low) / 2;

        if (code_point < ranges[middle].first) {
            high = middle;
        } else if (code_point > ranges[middle].last) {
            low = middle + 1;
        } else {
            return 1;
        }
    }
    return 0;
}

const char *unicode_version(void)
{
    return unicode_data_version;
}

int unicode_is_other(unsigned long code_point)
{
    return in_table_ranges(unicode_other_ranges, unicode_other_ranges_count, code_point);
}

int unicode_is_whitespace(unsigned long code_point)
{
    size_t range_count = sizeof(WHITESPACE_RANGES) / sizeof(WHITESPACE_RANGES[0]);

    return in_fixed_ranges(WHITESPACE_RANGES, range_count, code_point);
}

static int is_ascii_punctuation(unsigned long code_point)
{
    if (code_point >= ASCII_PUNCTUATION_FIRST_A && code_point <= ASCII_PUNCTUATION_LAST_A) {
        return 1;
    }
    if (code_point >= ASCII_PUNCTUATION_FIRST_B && code_point <= ASCII_PUNCTUATION_LAST_B) {
        return 1;
    }
    if (code_point >= ASCII_PUNCTUATION_FIRST_C && code_point <= ASCII_PUNCTUATION_LAST_C) {
        return 1;
    }
    if (code_point >= ASCII_PUNCTUATION_FIRST_D && code_point <= ASCII_PUNCTUATION_LAST_D) {
        return 1;
    }
    return 0;
}

int unicode_is_bert_punctuation(unsigned long code_point)
{
    if (is_ascii_punctuation(code_point)) {
        return 1;
    }
    return in_table_ranges(unicode_punctuation_ranges, unicode_punctuation_ranges_count, code_point);
}

int unicode_is_nonspacing_mark(unsigned long code_point)
{
    return in_table_ranges(unicode_mark_ranges, unicode_mark_ranges_count, code_point);
}

int unicode_is_chinese(unsigned long code_point)
{
    size_t range_count = sizeof(CHINESE_RANGES) / sizeof(CHINESE_RANGES[0]);

    return in_fixed_ranges(CHINESE_RANGES, range_count, code_point);
}

unsigned long unicode_to_lowercase(unsigned long code_point)
{
    size_t low = 0;
    size_t high = unicode_lowercase_run_count;

    while (low < high) {
        size_t middle = low + (high - low) / 2;
        const UnicodeLowercaseRun *run = &unicode_lowercase_runs[middle];

        if (code_point < run->first) {
            high = middle;
        } else if (code_point > run->last) {
            low = middle + 1;
        } else {
            unsigned long distance = code_point - run->first;

            if (distance % run->stride != 0) {
                return code_point;
            }
            return (unsigned long)((long)code_point + run->delta);
        }
    }
    return code_point;
}

static int is_hangul_syllable(unsigned long code_point)
{
    return code_point >= HANGUL_SYLLABLE_FIRST && code_point <= HANGUL_SYLLABLE_LAST;
}

/* Hangul syllables decompose by arithmetic into 2 or 3 jamo. */
static size_t decompose_hangul(unsigned long code_point, unsigned long *out)
{
    unsigned long syllable_index = code_point - HANGUL_SYLLABLE_FIRST;
    unsigned long leading_index = syllable_index / HANGUL_SYLLABLES_PER_LEADING;
    unsigned long vowel_and_trailing = syllable_index % HANGUL_SYLLABLES_PER_LEADING;
    unsigned long vowel_index = vowel_and_trailing / HANGUL_TRAILING_COUNT;
    unsigned long trailing_index = vowel_and_trailing % HANGUL_TRAILING_COUNT;

    out[0] = HANGUL_LEADING_BASE + leading_index;
    out[1] = HANGUL_VOWEL_BASE + vowel_index;
    if (trailing_index == 0) {
        return 2;
    }
    out[2] = HANGUL_TRAILING_BASE + trailing_index;
    return 3;
}

static const UnicodeDecomposition *find_decomposition(unsigned long code_point)
{
    size_t low = 0;
    size_t high = unicode_decomposition_count;

    while (low < high) {
        size_t middle = low + (high - low) / 2;
        const UnicodeDecomposition *entry = &unicode_decompositions[middle];

        if (code_point < entry->code_point) {
            high = middle;
        } else if (code_point > entry->code_point) {
            low = middle + 1;
        } else {
            return entry;
        }
    }
    return NULL;
}

size_t unicode_decompose(unsigned long code_point, unsigned long out[UNICODE_MAX_DECOMPOSITION])
{
    const UnicodeDecomposition *entry;
    size_t index;

    if (is_hangul_syllable(code_point)) {
        return decompose_hangul(code_point, out);
    }
    entry = find_decomposition(code_point);
    if (entry == NULL) {
        out[0] = code_point;
        return 1;
    }
    for (index = 0; index < entry->length; index++) {
        out[index] = unicode_decomposition_pool[entry->pool_start + index];
    }
    return entry->length;
}
