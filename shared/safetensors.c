/* A portable safetensors reader. See safetensors.h. */

#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "safetensors.h"

#define BITS_PER_BYTE_SHIFT_8 8
#define BITS_PER_BYTE_SHIFT_16 16
#define BITS_PER_BYTE_SHIFT_24 24
#define F32_BYTES 4
#define F16_BYTES 2
#define I64_BYTES 8
#define I32_BYTES 4
#define F32_EXPONENT_MASK 0xFFUL
#define F32_EXPONENT_SHIFT 23
#define F32_MANTISSA_MASK 0x7FFFFFUL
#define F32_IMPLICIT_ONE 0x800000UL
#define F32_SIGN_BIT 0x80000000UL
#define F32_EXPONENT_COUNT 256
#define F32_EXPONENT_BIAS_WITH_MANTISSA 150
#define READ_CHUNK_FLOATS 16384
#define METADATA_KEY "__metadata__"
#define TWO 2.0

struct Safetensors {
    FILE *stream;
    char *path;
    unsigned long file_size;
    unsigned long data_start;     /* byte offset of the data area in the file */
    unsigned long data_size;
    size_t tensor_count;
    SafetensorsTensor *tensors;
};

/* ------------------------------------------------------------------ */
/* Messages                                                             */
/* ------------------------------------------------------------------ */

static void set_error(char *error_text, size_t error_text_size, const char *path, const char *message)
{
    size_t room;

    if (error_text_size == 0) {
        return;
    }
    room = error_text_size - 1;
    error_text[0] = '\0';
    strncat(error_text, path, room / 2);
    strncat(error_text, ": ", room - strlen(error_text));
    strncat(error_text, message, room - strlen(error_text));
}

/* For messages that mention a tensor name. */
static void set_tensor_error(char *error_text,
                             size_t error_text_size,
                             const char *path,
                             const char *tensor_name,
                             const char *message)
{
    char combined[SAFETENSORS_ERROR_TEXT_SIZE];
    size_t room = sizeof(combined) - 1;

    combined[0] = '\0';
    strncat(combined, "tensor \"", room);
    strncat(combined, tensor_name, 80);
    strncat(combined, "\": ", room - strlen(combined));
    strncat(combined, message, room - strlen(combined));
    set_error(error_text, error_text_size, path, combined);
}

/* ------------------------------------------------------------------ */
/* Byte decoding                                                        */
/* ------------------------------------------------------------------ */

unsigned long safetensors_decode_u32_le(const unsigned char *bytes)
{
    unsigned long value = (unsigned long)bytes[0];

    value = value | ((unsigned long)bytes[1] << BITS_PER_BYTE_SHIFT_8);
    value = value | ((unsigned long)bytes[2] << BITS_PER_BYTE_SHIFT_16);
    value = value | ((unsigned long)bytes[3] << BITS_PER_BYTE_SHIFT_24);
    return value;
}

int safetensors_decode_u64_le(const unsigned char *bytes, unsigned long *value)
{
    int index;

    for (index = F32_BYTES; index < I64_BYTES; index++) {
        if (bytes[index] != 0) {
            return 0;
        }
    }
    *value = safetensors_decode_u32_le(bytes);
    return 1;
}

/* powers_of_two[e] is 2^(e - 150): the weight of one mantissa unit for a
 * float with stored exponent e. Built once by repeated multiplication,
 * which is exact for powers of two. */
static double powers_of_two[F32_EXPONENT_COUNT];
static int powers_of_two_ready = 0;

static void prepare_powers_of_two(void)
{
    int exponent;
    double power = 1.0;

    if (powers_of_two_ready) {
        return;
    }
    for (exponent = F32_EXPONENT_BIAS_WITH_MANTISSA; exponent >= 0; exponent--) {
        powers_of_two[exponent] = power;
        power = power / TWO;
    }
    power = TWO;
    for (exponent = F32_EXPONENT_BIAS_WITH_MANTISSA + 1; exponent < F32_EXPONENT_COUNT; exponent++) {
        powers_of_two[exponent] = power;
        power = power * TWO;
    }
    powers_of_two_ready = 1;
}

/* A binary32 number is: sign, 8 exponent bits, 23 mantissa bits.
 * Normal numbers (exponent 1..254): (2^23 + mantissa) * 2^(exponent - 150).
 * Subnormals (exponent 0):          mantissa * 2^-149.
 * Exponent 255 is NaN or infinity. */
int safetensors_decode_f32_le(const unsigned char *bytes, float *value)
{
    unsigned long bits = safetensors_decode_u32_le(bytes);
    unsigned long exponent = (bits >> F32_EXPONENT_SHIFT) & F32_EXPONENT_MASK;
    unsigned long mantissa = bits & F32_MANTISSA_MASK;
    int is_negative = (bits & F32_SIGN_BIT) != 0;
    double magnitude;

    prepare_powers_of_two();
    if (exponent == F32_EXPONENT_MASK) {
        *value = 0.0f;
        return 0;
    }
    if (exponent == 0) {
        magnitude = (double)mantissa * powers_of_two[1];
    } else {
        magnitude = (double)(mantissa + F32_IMPLICIT_ONE) * powers_of_two[exponent];
    }
    if (is_negative) {
        magnitude = -magnitude;
    }
    *value = (float)magnitude;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Header validation                                                    */
/* ------------------------------------------------------------------ */

static unsigned long dtype_size(SafetensorsDtype dtype)
{
    switch (dtype) {
    case SAFETENSORS_F32:
        return F32_BYTES;
    case SAFETENSORS_F16:
        return F16_BYTES;
    case SAFETENSORS_I64:
        return I64_BYTES;
    case SAFETENSORS_I32:
        return I32_BYTES;
    default:
        return 0;
    }
}

static SafetensorsDtype dtype_from_name(const char *name)
{
    if (strcmp(name, "F32") == 0) {
        return SAFETENSORS_F32;
    }
    if (strcmp(name, "F16") == 0) {
        return SAFETENSORS_F16;
    }
    if (strcmp(name, "I64") == 0) {
        return SAFETENSORS_I64;
    }
    if (strcmp(name, "I32") == 0) {
        return SAFETENSORS_I32;
    }
    return SAFETENSORS_OTHER_DTYPE;
}

/* A JSON number that is a whole number from 0 to SAFETENSORS_MAX_OFFSET. */
static int number_to_offset(const JsonValue *value, unsigned long *offset)
{
    double number;

    if (value == NULL || value->type != JSON_NUMBER) {
        return 0;
    }
    number = value->number;
    if (number < 0.0 || number > (double)SAFETENSORS_MAX_OFFSET) {
        return 0;
    }
    if (number != (double)(unsigned long)number) {
        return 0;
    }
    *offset = (unsigned long)number;
    return 1;
}

static int read_shape(const JsonValue *shape,
                      SafetensorsTensor *tensor,
                      char *error_text,
                      size_t error_text_size,
                      const char *path)
{
    size_t index;
    unsigned long product = 1;

    if (shape == NULL || shape->type != JSON_ARRAY) {
        set_tensor_error(error_text, error_text_size, path, tensor->name, "expected \"shape\" to be an array");
        return 0;
    }
    if (shape->count > SAFETENSORS_MAX_DIMENSIONS) {
        set_tensor_error(error_text, error_text_size, path, tensor->name, "expected at most 4 dimensions");
        return 0;
    }
    tensor->dimension_count = (unsigned long)shape->count;
    for (index = 0; index < shape->count; index++) {
        unsigned long dimension;

        if (!number_to_offset(&shape->items[index], &dimension)) {
            set_tensor_error(error_text, error_text_size, path, tensor->name,
                             "expected every dimension to be a whole number below 2^32");
            return 0;
        }
        if (dimension != 0 && product > SAFETENSORS_MAX_OFFSET / dimension) {
            set_tensor_error(error_text, error_text_size, path, tensor->name,
                             "expected a shape whose element count fits in 32 bits");
            return 0;
        }
        product = product * dimension;
        tensor->dimensions[index] = dimension;
    }
    tensor->element_count = product;
    return 1;
}

static int read_offsets(const JsonValue *offsets,
                        SafetensorsTensor *tensor,
                        unsigned long data_size,
                        char *error_text,
                        size_t error_text_size,
                        const char *path)
{
    if (offsets == NULL || offsets->type != JSON_ARRAY || offsets->count != 2) {
        set_tensor_error(error_text, error_text_size, path, tensor->name,
                         "expected \"data_offsets\" to be [begin, end]");
        return 0;
    }
    if (!number_to_offset(&offsets->items[0], &tensor->begin_offset)
        || !number_to_offset(&offsets->items[1], &tensor->end_offset)) {
        set_tensor_error(error_text, error_text_size, path, tensor->name,
                         "expected data_offsets to be whole numbers below 2^32 (larger files are not supported)");
        return 0;
    }
    if (tensor->begin_offset > tensor->end_offset) {
        set_tensor_error(error_text, error_text_size, path, tensor->name,
                         "expected data_offsets begin <= end");
        return 0;
    }
    if (tensor->end_offset > data_size) {
        set_tensor_error(error_text, error_text_size, path, tensor->name,
                         "expected data_offsets to end inside the file (the file is truncated or the offsets are wrong)");
        return 0;
    }
    return 1;
}

static int read_one_tensor(const char *name,
                           const JsonValue *entry,
                           SafetensorsTensor *tensor,
                           unsigned long data_size,
                           char *error_text,
                           size_t error_text_size,
                           const char *path)
{
    const JsonValue *dtype_value = json_object_get(entry, "dtype");
    unsigned long bytes_per_element;
    unsigned long expected_bytes;

    memset(tensor, 0, sizeof(*tensor));
    tensor->name = (char *)malloc(strlen(name) + 1);
    if (tensor->name == NULL) {
        set_error(error_text, error_text_size, path, "expected enough memory");
        return 0;
    }
    strcpy(tensor->name, name);

    if (entry->type != JSON_OBJECT) {
        set_tensor_error(error_text, error_text_size, path, name, "expected an object");
        return 0;
    }
    if (dtype_value == NULL || dtype_value->type != JSON_STRING) {
        set_tensor_error(error_text, error_text_size, path, name, "expected a \"dtype\" string");
        return 0;
    }
    tensor->dtype = dtype_from_name(dtype_value->string);
    bytes_per_element = dtype_size(tensor->dtype);
    if (bytes_per_element == 0) {
        set_tensor_error(error_text, error_text_size, path, name, "expected dtype F32, F16, I64 or I32");
        return 0;
    }
    if (!read_shape(json_object_get(entry, "shape"), tensor, error_text, error_text_size, path)) {
        return 0;
    }
    if (!read_offsets(json_object_get(entry, "data_offsets"), tensor, data_size,
                      error_text, error_text_size, path)) {
        return 0;
    }
    if (tensor->element_count > SAFETENSORS_MAX_OFFSET / bytes_per_element) {
        set_tensor_error(error_text, error_text_size, path, name, "expected a tensor smaller than 4 GB");
        return 0;
    }
    expected_bytes = tensor->element_count * bytes_per_element;
    if (tensor->end_offset - tensor->begin_offset != expected_bytes) {
        set_tensor_error(error_text, error_text_size, path, name,
                         "expected the data_offsets length to equal shape product times dtype size");
        return 0;
    }
    return 1;
}

static int name_is_taken(const SafetensorsTensor *tensors, size_t count, const char *name)
{
    size_t index;

    for (index = 0; index < count; index++) {
        if (strcmp(tensors[index].name, name) == 0) {
            return 1;
        }
    }
    return 0;
}

static int read_all_tensors(Safetensors *file,
                            const JsonValue *header,
                            char *error_text,
                            size_t error_text_size)
{
    size_t index;

    file->tensors = (SafetensorsTensor *)calloc(header->count + 1, sizeof(SafetensorsTensor));
    if (file->tensors == NULL) {
        set_error(error_text, error_text_size, file->path, "expected enough memory");
        return 0;
    }
    for (index = 0; index < header->count; index++) {
        const char *name = header->keys[index];
        SafetensorsTensor *slot = &file->tensors[file->tensor_count];
        int slot_filled;

        if (strcmp(name, METADATA_KEY) == 0) {
            continue;
        }
        if (name_is_taken(file->tensors, file->tensor_count, name)) {
            set_tensor_error(error_text, error_text_size, file->path, name, "expected a unique name");
            return 0;
        }
        slot_filled = read_one_tensor(name, &header->items[index], slot, file->data_size,
                                      error_text, error_text_size, file->path);
        file->tensor_count = file->tensor_count + 1;
        if (!slot_filled) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Opening                                                              */
/* ------------------------------------------------------------------ */

static int measure_file(Safetensors *file)
{
    long size;

    if (fseek(file->stream, 0L, SEEK_END) != 0) {
        return 0;
    }
    size = ftell(file->stream);
    if (size < 0) {
        return 0;
    }
    file->file_size = (unsigned long)size;
    return fseek(file->stream, 0L, SEEK_SET) == 0;
}

/* Reads the 8-byte length and the JSON text. Returns the text (free it) or NULL. */
static char *read_header_text(Safetensors *file,
                              unsigned long *header_length,
                              char *error_text,
                              size_t error_text_size)
{
    unsigned char length_bytes[SAFETENSORS_HEADER_LENGTH_BYTES];
    char *text;
    size_t got;

    if (file->file_size < SAFETENSORS_HEADER_LENGTH_BYTES) {
        set_error(error_text, error_text_size, file->path,
                  "expected at least 8 bytes (the header length); the file is too short");
        return NULL;
    }
    got = fread(length_bytes, 1, sizeof(length_bytes), file->stream);
    if (got != sizeof(length_bytes)) {
        set_error(error_text, error_text_size, file->path, "expected to read the header length");
        return NULL;
    }
    if (!safetensors_decode_u64_le(length_bytes, header_length)) {
        set_error(error_text, error_text_size, file->path,
                  "expected a header length below 2^32 (it does not fit in unsigned long)");
        return NULL;
    }
    if (*header_length > SAFETENSORS_MAX_HEADER_BYTES) {
        set_error(error_text, error_text_size, file->path, "expected a header of at most 64 MB");
        return NULL;
    }
    if (*header_length > file->file_size - SAFETENSORS_HEADER_LENGTH_BYTES) {
        set_error(error_text, error_text_size, file->path,
                  "expected the header to fit in the file (the file is truncated)");
        return NULL;
    }
    text = (char *)malloc(*header_length + 1);
    if (text == NULL) {
        set_error(error_text, error_text_size, file->path, "expected enough memory for the header");
        return NULL;
    }
    got = fread(text, 1, *header_length, file->stream);
    if (got != *header_length) {
        set_error(error_text, error_text_size, file->path, "expected to read the whole header");
        free(text);
        return NULL;
    }
    text[*header_length] = '\0';
    return text;
}

Safetensors *safetensors_open(const char *path, char *error_text, size_t error_text_size)
{
    Safetensors *file = (Safetensors *)calloc(1, sizeof(Safetensors));
    unsigned long header_length = 0;
    char *header_text;
    JsonValue *header;
    int tensors_ok;

    if (file == NULL) {
        set_error(error_text, error_text_size, path, "expected enough memory");
        return NULL;
    }
    file->path = (char *)malloc(strlen(path) + 1);
    if (file->path == NULL) {
        free(file);
        set_error(error_text, error_text_size, path, "expected enough memory");
        return NULL;
    }
    strcpy(file->path, path);
    file->stream = fopen(path, "rb");
    if (file->stream == NULL) {
        set_error(error_text, error_text_size, path, "cannot open the file");
        safetensors_close(file);
        return NULL;
    }
    if (!measure_file(file)) {
        set_error(error_text, error_text_size, path, "cannot find the size of the file");
        safetensors_close(file);
        return NULL;
    }
    header_text = read_header_text(file, &header_length, error_text, error_text_size);
    if (header_text == NULL) {
        safetensors_close(file);
        return NULL;
    }
    header = json_parse(header_text, header_length, path, error_text, error_text_size);
    free(header_text);
    if (header == NULL) {
        safetensors_close(file);
        return NULL;
    }
    if (header->type != JSON_OBJECT) {
        set_error(error_text, error_text_size, path, "expected the header to be a JSON object");
        json_free(header);
        safetensors_close(file);
        return NULL;
    }

    file->data_start = SAFETENSORS_HEADER_LENGTH_BYTES + header_length;
    file->data_size = file->file_size - file->data_start;
    tensors_ok = read_all_tensors(file, header, error_text, error_text_size);
    json_free(header);
    if (!tensors_ok) {
        safetensors_close(file);
        return NULL;
    }
    return file;
}

void safetensors_close(Safetensors *file)
{
    size_t index;

    if (file == NULL) {
        return;
    }
    for (index = 0; index < file->tensor_count; index++) {
        free(file->tensors[index].name);
    }
    free(file->tensors);
    free(file->path);
    if (file->stream != NULL) {
        fclose(file->stream);
    }
    free(file);
}

/* ------------------------------------------------------------------ */
/* Lookup and reading                                                   */
/* ------------------------------------------------------------------ */

size_t safetensors_tensor_count(const Safetensors *file)
{
    return file->tensor_count;
}

const SafetensorsTensor *safetensors_tensor_at(const Safetensors *file, size_t index)
{
    if (index >= file->tensor_count) {
        return NULL;
    }
    return &file->tensors[index];
}

const SafetensorsTensor *safetensors_find(const Safetensors *file, const char *name)
{
    size_t index;

    for (index = 0; index < file->tensor_count; index++) {
        if (strcmp(file->tensors[index].name, name) == 0) {
            return &file->tensors[index];
        }
    }
    return NULL;
}

int safetensors_read_f32(Safetensors *file,
                         const SafetensorsTensor *tensor,
                         float *out,
                         char *error_text,
                         size_t error_text_size)
{
    unsigned char chunk[READ_CHUNK_FLOATS * F32_BYTES];
    unsigned long floats_done = 0;
    unsigned long file_position;

    if (tensor->dtype != SAFETENSORS_F32) {
        set_tensor_error(error_text, error_text_size, file->path, tensor->name, "expected dtype F32");
        return 0;
    }
    file_position = file->data_start + tensor->begin_offset;
    if (fseek(file->stream, (long)file_position, SEEK_SET) != 0) {
        set_tensor_error(error_text, error_text_size, file->path, tensor->name, "expected to seek to the data");
        return 0;
    }
    while (floats_done < tensor->element_count) {
        unsigned long floats_left = tensor->element_count - floats_done;
        size_t floats_now = floats_left < READ_CHUNK_FLOATS ? (size_t)floats_left : READ_CHUNK_FLOATS;
        size_t bytes_now = floats_now * F32_BYTES;
        size_t index;

        if (fread(chunk, 1, bytes_now, file->stream) != bytes_now) {
            set_tensor_error(error_text, error_text_size, file->path, tensor->name,
                             "expected the data to be in the file (short read)");
            return 0;
        }
        for (index = 0; index < floats_now; index++) {
            float decoded;
            int finite = safetensors_decode_f32_le(chunk + index * F32_BYTES, &decoded);

            if (!finite) {
                set_tensor_error(error_text, error_text_size, file->path, tensor->name,
                                 "expected finite numbers (found NaN or infinity)");
                return 0;
            }
            out[floats_done + index] = decoded;
        }
        floats_done = floats_done + floats_now;
    }
    return 1;
}
