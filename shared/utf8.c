/* Strict UTF-8 decoding and encoding. See utf8.h. */

#include "utf8.h"

#define ASCII_LIMIT 0x80
#define CONTINUATION_MASK 0xC0
#define CONTINUATION_TAG 0x80
#define CONTINUATION_PAYLOAD_MASK 0x3F
#define CONTINUATION_BITS 6

#define TWO_BYTE_MASK 0xE0
#define TWO_BYTE_TAG 0xC0
#define TWO_BYTE_PAYLOAD_MASK 0x1F
#define THREE_BYTE_MASK 0xF0
#define THREE_BYTE_TAG 0xE0
#define THREE_BYTE_PAYLOAD_MASK 0x0F
#define FOUR_BYTE_MASK 0xF8
#define FOUR_BYTE_TAG 0xF0
#define FOUR_BYTE_PAYLOAD_MASK 0x07

#define TWO_BYTE_MINIMUM 0x80UL
#define THREE_BYTE_MINIMUM 0x800UL
#define FOUR_BYTE_MINIMUM 0x10000UL
#define MAXIMUM_CODE_POINT 0x10FFFFUL
#define SURROGATE_FIRST 0xD800UL
#define SURROGATE_LAST 0xDFFFUL

static int is_continuation_byte(unsigned char byte)
{
    return (byte & CONTINUATION_MASK) == CONTINUATION_TAG;
}

static int is_valid_scalar_value(unsigned long code_point)
{
    if (code_point > MAXIMUM_CODE_POINT) {
        return 0;
    }
    if (code_point >= SURROGATE_FIRST && code_point <= SURROGATE_LAST) {
        return 0;
    }
    return 1;
}

/* Works out how long the sequence starting with lead_byte is and the
 * payload bits it carries. Returns 0 for a byte that cannot start one. */
static size_t sequence_length_for(unsigned char lead_byte,
                                  unsigned long *first_payload,
                                  unsigned long *minimum_value)
{
    if ((lead_byte & TWO_BYTE_MASK) == TWO_BYTE_TAG) {
        *first_payload = lead_byte & TWO_BYTE_PAYLOAD_MASK;
        *minimum_value = TWO_BYTE_MINIMUM;
        return 2;
    }
    if ((lead_byte & THREE_BYTE_MASK) == THREE_BYTE_TAG) {
        *first_payload = lead_byte & THREE_BYTE_PAYLOAD_MASK;
        *minimum_value = THREE_BYTE_MINIMUM;
        return 3;
    }
    if ((lead_byte & FOUR_BYTE_MASK) == FOUR_BYTE_TAG) {
        *first_payload = lead_byte & FOUR_BYTE_PAYLOAD_MASK;
        *minimum_value = FOUR_BYTE_MINIMUM;
        return 4;
    }
    return 0;
}

int utf8_decode_next(const unsigned char *bytes,
                     size_t length,
                     size_t *position,
                     unsigned long *code_point)
{
    unsigned char lead_byte = bytes[*position];
    unsigned long value = 0;
    unsigned long minimum_value = 0;
    size_t sequence_length;
    size_t offset;

    if (lead_byte < ASCII_LIMIT) {
        *code_point = lead_byte;
        *position = *position + 1;
        return 1;
    }

    sequence_length = sequence_length_for(lead_byte, &value, &minimum_value);
    *code_point = UTF8_REPLACEMENT_CHARACTER;
    *position = *position + 1;
    if (sequence_length == 0) {
        return 0;
    }
    if (*position - 1 + sequence_length > length) {
        return 0;
    }

    for (offset = 1; offset < sequence_length; offset++) {
        unsigned char next_byte = bytes[*position - 1 + offset];

        if (!is_continuation_byte(next_byte)) {
            return 0;
        }
        value = (value << CONTINUATION_BITS) | (next_byte & CONTINUATION_PAYLOAD_MASK);
    }
    if (value < minimum_value) {
        return 0;
    }
    if (!is_valid_scalar_value(value)) {
        return 0;
    }

    *code_point = value;
    *position = *position - 1 + sequence_length;
    return 1;
}

size_t utf8_encode(unsigned long code_point, char *out)
{
    if (!is_valid_scalar_value(code_point)) {
        code_point = UTF8_REPLACEMENT_CHARACTER;
    }
    if (code_point < TWO_BYTE_MINIMUM) {
        out[0] = (char)code_point;
        return 1;
    }
    if (code_point < THREE_BYTE_MINIMUM) {
        out[0] = (char)(TWO_BYTE_TAG | (code_point >> CONTINUATION_BITS));
        out[1] = (char)(CONTINUATION_TAG | (code_point & CONTINUATION_PAYLOAD_MASK));
        return 2;
    }
    if (code_point < FOUR_BYTE_MINIMUM) {
        out[0] = (char)(THREE_BYTE_TAG | (code_point >> (2 * CONTINUATION_BITS)));
        out[1] = (char)(CONTINUATION_TAG | ((code_point >> CONTINUATION_BITS) & CONTINUATION_PAYLOAD_MASK));
        out[2] = (char)(CONTINUATION_TAG | (code_point & CONTINUATION_PAYLOAD_MASK));
        return 3;
    }
    out[0] = (char)(FOUR_BYTE_TAG | (code_point >> (3 * CONTINUATION_BITS)));
    out[1] = (char)(CONTINUATION_TAG | ((code_point >> (2 * CONTINUATION_BITS)) & CONTINUATION_PAYLOAD_MASK));
    out[2] = (char)(CONTINUATION_TAG | ((code_point >> CONTINUATION_BITS) & CONTINUATION_PAYLOAD_MASK));
    out[3] = (char)(CONTINUATION_TAG | (code_point & CONTINUATION_PAYLOAD_MASK));
    return 4;
}
