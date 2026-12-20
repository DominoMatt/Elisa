/* A portable reader for the safetensors file format.
 *
 * File layout:
 *   bytes 0..7    N, the length of the JSON header, 8 bytes little-endian
 *   bytes 8..8+N  the JSON header: { "tensor name": {"dtype": "F32",
 *                 "shape": [rows, cols], "data_offsets": [begin, end]}, ...,
 *                 "__metadata__": {...} }
 *   the rest      raw tensor data; data_offsets count from the first byte
 *                 after the header
 *
 * Portability. Every integer and every F32 value is rebuilt from single
 * bytes with arithmetic, so the reader gives the same answer on little-
 * and big-endian machines and does not depend on the layout of float in
 * memory (only on float being able to hold a 32-bit IEEE value, which it
 * can on every machine that has a C compiler).
 *
 * C89 has no 64-bit integer, so sizes and offsets are unsigned long, which
 * is at least 32 bits. The 8-byte header length and every offset must fit
 * in 32 bits (below 4,294,967,296); a larger value is rejected with a clear
 * message rather than silently wrapped. Our files are at most 268 MB.
 *
 * Validation: the header length must fit inside the file; every tensor
 * needs a known dtype, a shape of non-negative integers whose product does
 * not overflow, and data_offsets with begin <= end <= data size whose
 * length equals shape product times dtype size. Duplicate tensor names are
 * refused. Errors read "file: expected ..." (JSON errors add line:column).
 *
 * Only the header is read at open time. Tensors are read on request, one
 * at a time, so a caller can skip what it does not need. */
#ifndef SAFETENSORS_H
#define SAFETENSORS_H

#include <stddef.h>
#include <stdio.h>

#define SAFETENSORS_ERROR_TEXT_SIZE 320
#define SAFETENSORS_MAX_DIMENSIONS 4
#define SAFETENSORS_MAX_HEADER_BYTES (64UL * 1024UL * 1024UL)
#define SAFETENSORS_MAX_OFFSET 0xFFFFFFFFUL
#define SAFETENSORS_HEADER_LENGTH_BYTES 8

typedef enum {
    SAFETENSORS_F32,
    SAFETENSORS_F16,
    SAFETENSORS_I64,
    SAFETENSORS_I32,
    SAFETENSORS_OTHER_DTYPE
} SafetensorsDtype;

typedef struct {
    char *name;
    SafetensorsDtype dtype;
    unsigned long element_count;
    unsigned long dimension_count;
    unsigned long dimensions[SAFETENSORS_MAX_DIMENSIONS];
    unsigned long begin_offset;   /* from the start of the data area */
    unsigned long end_offset;
} SafetensorsTensor;

typedef struct Safetensors Safetensors;

/* Opens the file and checks its header. Returns NULL and fills error_text on failure. */
Safetensors *safetensors_open(const char *path, char *error_text, size_t error_text_size);

void safetensors_close(Safetensors *file);

size_t safetensors_tensor_count(const Safetensors *file);
const SafetensorsTensor *safetensors_tensor_at(const Safetensors *file, size_t index);

/* The tensor with exactly this name, or NULL. */
const SafetensorsTensor *safetensors_find(const Safetensors *file, const char *name);

/* Reads an F32 tensor into out (room for tensor->element_count floats).
 * Returns 1, or 0 with a message (wrong dtype, short read, NaN or
 * infinity found). */
int safetensors_read_f32(Safetensors *file,
                         const SafetensorsTensor *tensor,
                         float *out,
                         char *error_text,
                         size_t error_text_size);

/* The building blocks, exposed for tests. Bytes are always unsigned char. */

/* 4 little-endian bytes to an unsigned long (0 to 2^32 - 1). */
unsigned long safetensors_decode_u32_le(const unsigned char *bytes);

/* 8 little-endian bytes to an unsigned long. Returns 0 when the value is
 * above 2^32 - 1 (does not fit); otherwise returns 1 and stores the value. */
int safetensors_decode_u64_le(const unsigned char *bytes, unsigned long *value);

/* 4 little-endian bytes holding an IEEE 754 binary32 value to a float.
 * Returns 0 for NaN and infinity (stored as 0), else 1. */
int safetensors_decode_f32_le(const unsigned char *bytes, float *value);

#endif
