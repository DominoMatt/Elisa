/* The few Unicode facts BERT's normalizer needs, answered from the
 * generated tables in unicode_data.c (see tools/gen_unicode_tables.py).
 * C89 has no Unicode support of its own, so this is all there is. */
#ifndef UNICODE_TABLES_H
#define UNICODE_TABLES_H

#include <stddef.h>

/* Room for the longest result of unicode_decompose (3 today; one spare). */
#define UNICODE_MAX_DECOMPOSITION 4

/* The Unicode version the tables were generated from, e.g. "15.1.0". */
const char *unicode_version(void);

/* Categories Cc, Cf, Cs, Co, Cn: what BERT's clean_text removes (tab,
 * newline and carriage return are included here; the caller exempts them). */
int unicode_is_other(unsigned long code_point);

/* Unicode White_Space property. */
int unicode_is_whitespace(unsigned long code_point);

/* BERT's test: ASCII 33-47, 58-64, 91-96, 123-126, or category P*. */
int unicode_is_bert_punctuation(unsigned long code_point);

/* Category Mn: the accents that get stripped. */
int unicode_is_nonspacing_mark(unsigned long code_point);

/* The CJK ideograph ranges BERT puts spaces around. */
int unicode_is_chinese(unsigned long code_point);

/* Simple one-to-one lowercase mapping (the code point itself if none). */
unsigned long unicode_to_lowercase(unsigned long code_point);

/* Writes the canonical decomposition (NFD) of code_point with every Mn
 * mark left out into out and returns how many code points that is
 * (possibly 0). A code point with no decomposition gives itself. */
size_t unicode_decompose(unsigned long code_point, unsigned long out[UNICODE_MAX_DECOMPOSITION]);

#endif
