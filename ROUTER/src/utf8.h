/* UTF-8 decoding and encoding, strict.
 *
 * Choice for bad input: every byte that is not part of a well-formed
 * sequence (stray continuation byte, truncated sequence, overlong form,
 * surrogate U+D800..U+DFFF, value above U+10FFFF, bytes 0xC0, 0xC1 and
 * 0xF5..0xFF) decodes to U+FFFD, one U+FFFD per bad byte, and decoding
 * carries on with the next byte. BERT's clean_text removes U+FFFD, so
 * bad bytes simply vanish from the text, which is what Hugging Face
 * does with Python's "replace" error handler. Nothing here can fail or
 * read past the end of the input. */
#ifndef UTF8_H
#define UTF8_H

#include <stddef.h>

#define UTF8_REPLACEMENT_CHARACTER 0xFFFDUL
#define UTF8_MAX_ENCODED_LENGTH 4

/* Decodes the character at bytes[*position] (position < length) and moves
 * *position past it. Returns 1 for a well-formed character, 0 when the
 * byte was bad (code_point is then U+FFFD and one byte was used). */
int utf8_decode_next(const unsigned char *bytes,
                     size_t length,
                     size_t *position,
                     unsigned long *code_point);

/* Writes the UTF-8 form of code_point into out (room for
 * UTF8_MAX_ENCODED_LENGTH bytes, no NUL added) and returns the number of
 * bytes written. A surrogate or a value above U+10FFFF writes U+FFFD. */
size_t utf8_encode(unsigned long code_point, char *out);

#endif
