/* Self-contained tests for the transformer encoder. No framework: each
 * check prints PASS or FAIL, and the exit status is non-zero if any
 * failed. Run from the ENCODER folder (make test) so the ../models paths
 * resolve.
 *
 * Part 1 are unit tests on small inputs. Part 2 runs each pretrained
 * model against the PyTorch reference files, one model at a time: the
 * model is loaded, checked and freed before the next is loaded.
 *
 *   --skip-long   leave out the two very long sentences (s29, s30); used
 *                 by "make check", which runs under the sanitizers. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "json.h"
#include "memory_gate.h"
#include "model_config.h"
#include "model_profile.h"
#include "model_session.h"
#include "safetensors.h"
#include "sensebench.h"
#include "standin_calibration.h"
#include "standin_stats.h"
#include "tensor_ops.h"
#include "utf8.h"

#define PROFILES_PATH "models.txt"
#define SENTENCES_PATH "../models/reference/sentences.txt"
#define TOKENS_PATH "../models/reference/tokens.txt"
#define REFERENCE_DIRECTORY "../models/reference/"
#define FETCH_HINT "run: sh ../models/fetch_models.sh"
#define SCRATCH_FILE "build/scratch.safetensors"

#define DETAIL_SIZE 512
#define ERROR_SIZE 512
#define MAX_SENTENCES 64
#define SENTENCE_ID_SIZE 16
#define EXPECTED_SENTENCE_COUNT 30
#define LONG_SENTENCE_FIRST "s29"
#define LONG_SENTENCE_SECOND "s30"
#define LAYERS_SENTENCE_ID "s01"
#define MAX_TOKEN_LINE_IDS 1024

#define ERF_TOLERANCE 1e-12
#define SENTENCE_VECTOR_TOLERANCE 1e-4
#define DISTILBERT_VECTOR_TOLERANCE 1e-3
#define LAYER_STATE_TOLERANCE 1e-4
#define FLOAT_TOLERANCE 1e-6

static int passed_check_count = 0;
static int failed_check_count = 0;
static int skip_long_sentences = 0;

/* ------------------------------------------------------------------ */
/* Reporting helpers                                                    */
/* ------------------------------------------------------------------ */

static void report_check(const char *test_name, int check_passed, const char *detail)
{
    if (check_passed) {
        passed_check_count = passed_check_count + 1;
        printf("PASS  %s", test_name);
    } else {
        failed_check_count = failed_check_count + 1;
        printf("FAIL  %s", test_name);
    }
    if (detail != NULL && detail[0] != '\0') {
        printf("  (%s)", detail);
    }
    printf("\n");
}

static void check_true(const char *test_name, int condition)
{
    report_check(test_name, condition, NULL);
}

static void check_whole(const char *test_name, unsigned long expected, unsigned long actual)
{
    char detail[DETAIL_SIZE];

    sprintf(detail, "expected %lu, actual %lu", expected, actual);
    report_check(test_name, expected == actual, expected == actual ? NULL : detail);
}

static void check_close(const char *test_name, double expected, double actual, double tolerance)
{
    char detail[DETAIL_SIZE];
    double difference = fabs(expected - actual);

    sprintf(detail, "expected %.12g, actual %.12g", expected, actual);
    report_check(test_name, difference <= tolerance, difference <= tolerance ? NULL : detail);
}

static void check_contains(const char *test_name, const char *text, const char *wanted)
{
    char detail[DETAIL_SIZE];
    int found = strstr(text, wanted) != NULL;

    sprintf(detail, "message \"%.200s\" should contain \"%.100s\"", text, wanted);
    report_check(test_name, found, found ? NULL : detail);
}

static void check_text(const char *test_name, const char *expected, const char *actual)
{
    char detail[DETAIL_SIZE];
    int same = strcmp(expected, actual) == 0;

    sprintf(detail, "expected \"%.200s\", actual \"%.200s\"", expected, actual);
    report_check(test_name, same, same ? NULL : detail);
}

/* ------------------------------------------------------------------ */
/* Unit tests: erf, GELU and the other numeric helpers                  */
/* ------------------------------------------------------------------ */

typedef struct {
    double x;
    double erf_of_x;
} ErfSample;

/* Values of erf from Python's math.erf (correctly rounded libm). */
static const ErfSample ERF_SAMPLES[] = {
    {0.0, 0.0}, {0.001, 0.0011283787909692365}, {0.1, 0.1124629160182849}, {0.5, 0.5204998778130465},
    {1.0, 0.8427007929497149}, {1.5, 0.9661051464753108}, {2.0, 0.9953222650189527},
    {2.5, 0.999593047982555}, {2.9999, 0.9999778955735178}, {3.0, 0.9999779095030014},
    {3.0001, 0.9999779234241298}, {3.5, 0.9999992569016276}, {4.0, 0.9999999845827421},
    {4.5, 0.9999999998033839}, {5.0, 0.9999999999984626}, {5.9, 0.9999999999999999}, {6.5, 1.0},
    {-0.3, -0.3286267594591274}, {-1.2, -0.9103139782296353}, {-2.7, -0.9998656672600594},
    {-3.3, -0.9999969422902035}, {-4.2, -0.9999999971445058}
};

#define ERF_SAMPLE_COUNT (sizeof(ERF_SAMPLES) / sizeof(ERF_SAMPLES[0]))

static void test_erf_and_gelu(void)
{
    size_t index;
    double worst_error = 0.0;
    char detail[DETAIL_SIZE];

    for (index = 0; index < ERF_SAMPLE_COUNT; index++) {
        double error = fabs(erf_accurate(ERF_SAMPLES[index].x) - ERF_SAMPLES[index].erf_of_x);

        if (error > worst_error) {
            worst_error = error;
        }
    }
    sprintf(detail, "max error %.3e over %lu points, limit %.0e", worst_error,
            (unsigned long)ERF_SAMPLE_COUNT, ERF_TOLERANCE);
    report_check("erf matches Python's math.erf", worst_error < ERF_TOLERANCE, detail);

    check_close("gelu(1)", 0.8413447460685429, gelu_exact(1.0), ERF_TOLERANCE);
    check_close("gelu(-1)", -0.15865525393145707, gelu_exact(-1.0), ERF_TOLERANCE);
    check_close("gelu(0.5)", 0.34573123063700656, gelu_exact(0.5), ERF_TOLERANCE);
    check_close("gelu(-2)", -0.04550026389635842, gelu_exact(-2.0), ERF_TOLERANCE);
    check_close("gelu(3)", 2.99595030590511, gelu_exact(3.0), ERF_TOLERANCE);
    check_close("gelu(0) is 0", 0.0, gelu_exact(0.0), ERF_TOLERANCE);
}

static void test_softmax(void)
{
    float simple[3] = {1.0f, 2.0f, 3.0f};
    float huge[2] = {1000.0f, 1001.0f};
    float total = 0.0f;

    softmax_in_place(simple, 3);
    check_close("softmax([1,2,3])[0]", 0.09003057317038046, simple[0], FLOAT_TOLERANCE);
    check_close("softmax([1,2,3])[2]", 0.6652409557748219, simple[2], FLOAT_TOLERANCE);
    total = simple[0] + simple[1] + simple[2];
    check_close("softmax sums to 1", 1.0, total, FLOAT_TOLERANCE);

    softmax_in_place(huge, 2);
    check_close("softmax of large scores does not overflow", 0.2689414213699951, huge[0], FLOAT_TOLERANCE);
}

static void test_layer_norm(void)
{
    float input[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float gain_one[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float bias_zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float gain_two[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    float bias_one[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float output[4];
    double spread = sqrt(1.25);

    layer_norm(input, output, 4, gain_one, bias_zero, 0.0);
    check_close("layer_norm first value", -1.5 / spread, output[0], FLOAT_TOLERANCE);
    check_close("layer_norm last value", 1.5 / spread, output[3], FLOAT_TOLERANCE);

    layer_norm(input, output, 4, gain_two, bias_one, 0.0);
    check_close("layer_norm with gain 2 and bias 1", 2.0 * (-0.5 / spread) + 1.0, output[1], FLOAT_TOLERANCE);

    layer_norm(input, input, 4, gain_one, bias_zero, 0.0);
    check_close("layer_norm works in place", 0.5 / spread, input[2], FLOAT_TOLERANCE);
}

static void test_vector_helpers(void)
{
    float first[7] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
    float second[7] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f};
    float input[2] = {1.0f, 2.0f};
    float weight[4] = {1.0f, 0.0f, 0.5f, -1.0f};
    float bias[2] = {10.0f, 20.0f};
    float output[2];
    float to_normalize[2] = {3.0f, 4.0f};
    float matrix[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float mean[2];
    float same_direction[2] = {6.0f, 8.0f};
    float orthogonal[2] = {-4.0f, 3.0f};
    float residual[2] = {1.0f, 2.0f};
    float added[2] = {10.0f, 20.0f};
    double old_length;

    check_close("dot_product with a length that is not a multiple of 4", 35.0, dot_product(first, second, 7),
                FLOAT_TOLERANCE);

    linear_layer(input, 1, 2, weight, bias, 2, output);
    check_close("linear_layer output 0 (weights stored [out, in])", 11.0, output[0], FLOAT_TOLERANCE);
    check_close("linear_layer output 1", 18.5, output[1], FLOAT_TOLERANCE);

    old_length = l2_normalize(to_normalize, 2);
    check_close("l2_normalize returns the old length", 5.0, old_length, FLOAT_TOLERANCE);
    check_close("l2_normalize x", 0.6, to_normalize[0], FLOAT_TOLERANCE);
    check_close("l2_normalize y", 0.8, to_normalize[1], FLOAT_TOLERANCE);

    mean_over_rows(matrix, 3, 2, mean);
    check_close("mean_over_rows column 0", 3.0, mean[0], FLOAT_TOLERANCE);
    check_close("mean_over_rows column 1", 4.0, mean[1], FLOAT_TOLERANCE);

    check_close("cosine of parallel vectors", 1.0, cosine_similarity(to_normalize, same_direction, 2),
                FLOAT_TOLERANCE);
    check_close("cosine of perpendicular vectors", 0.0, cosine_similarity(to_normalize, orthogonal, 2),
                FLOAT_TOLERANCE);

    add_in_place(residual, added, 2);
    check_close("add_in_place (the residual connection)", 22.0, residual[1], FLOAT_TOLERANCE);
}

/* ------------------------------------------------------------------ */
/* Unit tests: JSON                                                     */
/* ------------------------------------------------------------------ */

static JsonValue *parse_json_text(const char *text, char *error_text)
{
    error_text[0] = '\0';
    return json_parse(text, strlen(text), "test.json", error_text, ERROR_SIZE);
}

static void check_json_fails(const char *test_name, const char *text, const char *expected_message)
{
    char error_text[ERROR_SIZE];
    JsonValue *value = parse_json_text(text, error_text);

    if (value != NULL) {
        json_free(value);
        report_check(test_name, 0, "parsing should have failed");
        return;
    }
    check_contains(test_name, error_text, expected_message);
}

static void test_json_parser(void)
{
    char error_text[ERROR_SIZE];
    JsonValue *root = parse_json_text(
        "{ \"name\": \"bert\", \"size\": 384, \"eps\": 1e-12, \"neg\": -1.5E2, \"flag\": true, "
        "\"none\": null, \"list\": [1, [2, 3], {\"k\": \"v\"}], \"empty\": {}, \"nothing\": [] }",
        error_text);
    const JsonValue *entry;

    check_true("json parses an object", root != NULL);
    if (root == NULL) {
        printf("        %s\n", error_text);
        return;
    }
    check_text("json string value", "bert", json_object_get(root, "name")->string);
    check_close("json integer", 384.0, json_object_get(root, "size")->number, 0.0);
    check_close("json exponent", 1e-12, json_object_get(root, "eps")->number, 1e-24);
    check_close("json negative with exponent", -150.0, json_object_get(root, "neg")->number, 0.0);
    check_true("json true", json_object_get(root, "flag")->boolean == 1);
    check_true("json null", json_object_get(root, "none")->type == JSON_NULL);
    entry = json_object_get(root, "list");
    check_whole("json array length", 3, (unsigned long)entry->count);
    check_close("json nested array", 3.0, entry->items[1].items[1].number, 0.0);
    check_text("json object inside an array", "v", json_object_get(&entry->items[2], "k")->string);
    check_whole("json empty object", 0, (unsigned long)json_object_get(root, "empty")->count);
    check_whole("json empty array", 0, (unsigned long)json_object_get(root, "nothing")->count);
    check_true("json missing key gives NULL", json_object_get(root, "absent") == NULL);
    json_free(root);

    root = parse_json_text("{\"a\": \"line\\nbreak \\\"q\\\" \\\\ \\/ \\u00e9 \\ud83d\\ude00\"}", error_text);
    check_true("json parses escapes", root != NULL);
    if (root != NULL) {
        check_text("json escapes decode to UTF-8", "line\nbreak \"q\" \\ / \xC3\xA9 \xF0\x9F\x98\x80",
                   json_object_get(root, "a")->string);
        json_free(root);
    }

    check_json_fails("json rejects a trailing comma", "{\"a\": 1,}", "test.json:1:9: expected a quoted key");
    check_json_fails("json rejects an unterminated string", "{\"a\": \"abc", "a closing quote");
    check_json_fails("json rejects text after the value", "{} x", "the end of the text");
    check_json_fails("json rejects a bad escape", "\"\\q\"", "a valid escape");
    check_json_fails("json rejects a missing colon", "{\"a\" 1}", "a colon");
    check_json_fails("json rejects a lone surrogate", "\"\\ud83d\"", "low surrogate");
    check_json_fails("json rejects a leading zero number", "[01]", "a comma or a closing ]");
    check_json_fails("json rejects an empty text", "", "a JSON value");
    check_json_fails("json rejects a bare word", "nope", "a JSON value");
    check_json_fails("json error reports the line number", "{\n\"a\":\n  tru }", "test.json:3:3");
    check_json_fails("json rejects unclosed array", "[1, 2", "a comma or a closing ]");
}

static void test_json_depth_limit(void)
{
    char deep[JSON_MAX_DEPTH * 2 + 64];
    size_t index;
    size_t length = 0;
    char error_text[ERROR_SIZE];
    JsonValue *value;

    for (index = 0; index < JSON_MAX_DEPTH + 5; index++) {
        deep[length] = '[';
        length = length + 1;
    }
    deep[length] = '\0';
    value = json_parse(deep, length, "deep.json", error_text, sizeof(error_text));
    check_true("json refuses nesting deeper than the limit", value == NULL);
    check_contains("json depth error text", error_text, "less nesting");
}

/* ------------------------------------------------------------------ */
/* Unit tests: safetensors                                              */
/* ------------------------------------------------------------------ */

#define SAFETENSORS_DATA_SIZE 24

/* Four floats 1.0, -2.5, 0.5, 0.0 as little-endian bytes, then 8 bytes of an int64. */
static const unsigned char TINY_DATA[SAFETENSORS_DATA_SIZE] = {
    0x00, 0x00, 0x80, 0x3F,
    0x00, 0x00, 0x20, 0xC0,
    0x00, 0x00, 0x00, 0x3F,
    0x00, 0x00, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

#define TINY_VALID_HEADER \
    "{\"__metadata__\":{\"format\":\"pt\"}," \
    "\"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}," \
    "\"b\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[16,24]}}"

/* Writes length bytes of header_length (8 bytes, little-endian, any value
 * given as 8 bytes), the header text, then data_size bytes of data. */
static void write_safetensors_file(const unsigned char *length_bytes,
                                   const char *header,
                                   const unsigned char *data,
                                   size_t data_size)
{
    FILE *stream = fopen(SCRATCH_FILE, "wb");

    if (stream == NULL) {
        printf("cannot write %s (is the build folder there?)\n", SCRATCH_FILE);
        exit(2);
    }
    fwrite(length_bytes, 1, 8, stream);
    fwrite(header, 1, strlen(header), stream);
    fwrite(data, 1, data_size, stream);
    fclose(stream);
}

static void make_length_bytes(unsigned long header_length, unsigned char *bytes)
{
    int index;

    for (index = 0; index < 8; index++) {
        bytes[index] = 0;
    }
    bytes[0] = (unsigned char)(header_length & 0xFFUL);
    bytes[1] = (unsigned char)((header_length >> 8) & 0xFFUL);
    bytes[2] = (unsigned char)((header_length >> 16) & 0xFFUL);
    bytes[3] = (unsigned char)((header_length >> 24) & 0xFFUL);
}

/* Writes a file with the honest header length, then tries to open it. */
static Safetensors *open_made_file(const char *header,
                                   const unsigned char *data,
                                   size_t data_size,
                                   char *error_text)
{
    unsigned char length_bytes[8];

    make_length_bytes((unsigned long)strlen(header), length_bytes);
    write_safetensors_file(length_bytes, header, data, data_size);
    error_text[0] = '\0';
    return safetensors_open(SCRATCH_FILE, error_text, ERROR_SIZE);
}

static void check_safetensors_rejects(const char *test_name,
                                      const char *header,
                                      size_t data_size,
                                      const char *expected_message)
{
    char error_text[ERROR_SIZE];
    Safetensors *file = open_made_file(header, TINY_DATA, data_size, error_text);

    if (file != NULL) {
        safetensors_close(file);
        report_check(test_name, 0, "the file should have been rejected");
        return;
    }
    check_contains(test_name, error_text, expected_message);
}

static void test_byte_decoding(void)
{
    const unsigned char one[4] = {0x00, 0x00, 0x80, 0x3F};
    const unsigned char minus_two_and_a_half[4] = {0x00, 0x00, 0x20, 0xC0};
    const unsigned char smallest_subnormal[4] = {0x01, 0x00, 0x00, 0x00};
    const unsigned char largest_normal[4] = {0xFF, 0xFF, 0x7F, 0x7F};
    const unsigned char smallest_normal[4] = {0x00, 0x00, 0x80, 0x00};
    const unsigned char infinity[4] = {0x00, 0x00, 0x80, 0x7F};
    const unsigned char not_a_number[4] = {0x01, 0x00, 0xC0, 0x7F};
    const unsigned char small_length[8] = {0x39, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    const unsigned char largest_length[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00};
    const unsigned char too_big_length[8] = {0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00};
    float value = 0.0f;
    unsigned long length = 0;

    check_whole("decode_u32_le", 0x04030201UL, safetensors_decode_u32_le((const unsigned char *)"\x01\x02\x03\x04"));
    check_true("decode_u64_le small", safetensors_decode_u64_le(small_length, &length) && length == 12345UL);
    check_true("decode_u64_le largest accepted", safetensors_decode_u64_le(largest_length, &length)
                                                 && length == 0xFFFFFFFFUL);
    check_true("decode_u64_le rejects 2^32", !safetensors_decode_u64_le(too_big_length, &length));

    check_true("f32 1.0", safetensors_decode_f32_le(one, &value) && value == 1.0f);
    check_true("f32 -2.5", safetensors_decode_f32_le(minus_two_and_a_half, &value) && value == -2.5f);
    check_true("f32 smallest subnormal", safetensors_decode_f32_le(smallest_subnormal, &value)
                                         && value == (float)ldexp(1.0, -149));
    check_true("f32 largest normal", safetensors_decode_f32_le(largest_normal, &value)
                                     && value == (float)3.4028234663852886e38);
    check_true("f32 smallest normal", safetensors_decode_f32_le(smallest_normal, &value)
                                      && value == (float)ldexp(1.0, -126));
    check_true("f32 infinity is rejected", !safetensors_decode_f32_le(infinity, &value));
    check_true("f32 NaN is rejected", !safetensors_decode_f32_le(not_a_number, &value));
}

static void test_safetensors_reader(void)
{
    char error_text[ERROR_SIZE];
    Safetensors *file = open_made_file(TINY_VALID_HEADER, TINY_DATA, SAFETENSORS_DATA_SIZE, error_text);
    const SafetensorsTensor *tensor_a;
    const SafetensorsTensor *tensor_b;
    float values[4];

    check_true("safetensors opens a valid file", file != NULL);
    if (file == NULL) {
        printf("        %s\n", error_text);
        return;
    }
    check_whole("safetensors skips __metadata__", 2, (unsigned long)safetensors_tensor_count(file));
    tensor_a = safetensors_find(file, "a");
    tensor_b = safetensors_find(file, "b");
    check_true("safetensors finds tensors by name", tensor_a != NULL && tensor_b != NULL
                                                   && safetensors_find(file, "zzz") == NULL);
    if (tensor_a != NULL) {
        check_whole("safetensors shape rows", 2, tensor_a->dimensions[0]);
        check_whole("safetensors shape columns", 2, tensor_a->dimensions[1]);
        check_whole("safetensors element count", 4, tensor_a->element_count);
        check_true("safetensors reads F32 values",
                   safetensors_read_f32(file, tensor_a, values, error_text, ERROR_SIZE)
                   && values[0] == 1.0f && values[1] == -2.5f && values[2] == 0.5f && values[3] == 0.0f);
    }
    if (tensor_b != NULL) {
        check_true("safetensors refuses to read I64 as F32",
                   !safetensors_read_f32(file, tensor_b, values, error_text, ERROR_SIZE));
    }
    safetensors_close(file);
}

static void test_safetensors_rejects_bad_files(void)
{
    char error_text[ERROR_SIZE];
    unsigned char length_bytes[8];
    FILE *stream;
    Safetensors *file;
    unsigned char nan_data[4] = {0x00, 0x00, 0xC0, 0x7F};

    check_safetensors_rejects("safetensors rejects a truncated data area", TINY_VALID_HEADER, 20,
                              "data_offsets to end inside the file");
    check_safetensors_rejects("safetensors rejects reversed offsets",
                              "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}", 24,
                              "begin <= end");
    check_safetensors_rejects("safetensors rejects offsets that do not match the shape",
                              "{\"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,12]}}", 24,
                              "shape product times dtype size");
    check_safetensors_rejects("safetensors rejects an unknown dtype",
                              "{\"a\":{\"dtype\":\"BF99\",\"shape\":[1],\"data_offsets\":[0,4]}}", 24,
                              "dtype F32, F16, I64 or I32");
    check_safetensors_rejects("safetensors rejects a negative offset",
                              "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-4,0]}}", 24,
                              "whole numbers below 2^32");
    check_safetensors_rejects("safetensors rejects an offset that is too big for 32 bits",
                              "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,8589934592]}}", 24,
                              "whole numbers below 2^32");
    check_safetensors_rejects("safetensors rejects a missing shape",
                              "{\"a\":{\"dtype\":\"F32\",\"data_offsets\":[0,4]}}", 24, "\"shape\"");
    check_safetensors_rejects("safetensors rejects a shape whose size overflows",
                              "{\"a\":{\"dtype\":\"F32\",\"shape\":[65536,65536,65536],\"data_offsets\":[0,4]}}", 24,
                              "fits in 32 bits");
    check_safetensors_rejects("safetensors rejects a duplicate tensor name",
                              "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                              "\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", 24,
                              "a unique name");
    check_safetensors_rejects("safetensors rejects a broken JSON header",
                              "{\"a\":{\"dtype\":\"F32\",", 24, "scratch.safetensors:1:");
    check_safetensors_rejects("safetensors rejects a header that is not an object", "[1,2]", 24,
                              "header to be a JSON object");

    make_length_bytes(100000UL, length_bytes);
    write_safetensors_file(length_bytes, TINY_VALID_HEADER, TINY_DATA, SAFETENSORS_DATA_SIZE);
    file = safetensors_open(SCRATCH_FILE, error_text, ERROR_SIZE);
    check_true("safetensors rejects a header length beyond the file", file == NULL);
    check_contains("safetensors header length message", error_text, "the file is truncated");
    safetensors_close(file);

    make_length_bytes(10UL, length_bytes);
    length_bytes[5] = 1;
    write_safetensors_file(length_bytes, TINY_VALID_HEADER, TINY_DATA, SAFETENSORS_DATA_SIZE);
    file = safetensors_open(SCRATCH_FILE, error_text, ERROR_SIZE);
    check_true("safetensors rejects a header length of 2^32 or more", file == NULL);
    check_contains("safetensors 64-bit length message", error_text, "below 2^32");
    safetensors_close(file);

    stream = fopen(SCRATCH_FILE, "wb");
    fwrite("abc", 1, 3, stream);
    fclose(stream);
    file = safetensors_open(SCRATCH_FILE, error_text, ERROR_SIZE);
    check_true("safetensors rejects a file under 8 bytes", file == NULL);
    check_contains("safetensors short file message", error_text, "too short");
    safetensors_close(file);

    file = safetensors_open("build/does-not-exist.safetensors", error_text, ERROR_SIZE);
    check_true("safetensors reports a missing file", file == NULL);
    check_contains("safetensors missing file message", error_text, "cannot open");

    file = open_made_file("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", nan_data, 4, error_text);
    check_true("safetensors opens a file holding a NaN", file != NULL);
    if (file != NULL) {
        float value;

        check_true("safetensors refuses to read a NaN",
                   !safetensors_read_f32(file, safetensors_find(file, "a"), &value, error_text, ERROR_SIZE));
        check_contains("safetensors NaN message", error_text, "finite numbers");
        safetensors_close(file);
    }
}

/* ------------------------------------------------------------------ */
/* Unit tests: memory gate, profiles, config                            */
/* ------------------------------------------------------------------ */

static void test_memory_gate(void)
{
    static const char SAMPLE_MEMINFO[] =
        "MemTotal:        3915192 kB\nMemFree:          451520 kB\nMemAvailable:    2170752 kB\nBuffers: 1 kB\n";
    static const char SAMPLE_STATUS[] = "Name:\tencoder\nVmPeak:\t  300000 kB\nVmHWM:\t  263168 kB\nVmRSS:\t 1 kB\n";
    char message[MEMORY_GATE_MESSAGE_SIZE];
    unsigned long value = 0;

    check_true("meminfo parse finds MemAvailable", memory_gate_parse_available_kb(SAMPLE_MEMINFO, &value)
                                                  && value == 2170752UL);
    check_true("meminfo parse fails without the line", !memory_gate_parse_available_kb("MemTotal: 5 kB\n", &value));
    check_true("meminfo parse rejects a missing unit", !memory_gate_parse_available_kb("MemAvailable: 55\n", &value));
    check_true("status parse finds VmHWM", memory_gate_parse_status_kb(SAMPLE_STATUS, "VmHWM", &value)
                                           && value == 263168UL);
    check_true("status parse needs the name at the start of a line",
               !memory_gate_parse_status_kb("XVmHWM: 5 kB\n", "VmHWM", &value));

    check_whole("default threshold rounds the file size up and adds 200 MB", 287,
                memory_gate_default_threshold_mb(90868376UL));
    check_whole("default threshold for an exact MB size", 201, memory_gate_default_threshold_mb(1048576UL));

    check_true("gate allows when enough is free",
               memory_gate_decide(1, 1000, 500, message, sizeof(message)) == MEMORY_GATE_ALLOW);
    check_true("gate allows exactly at the threshold",
               memory_gate_decide(1, 500, 500, message, sizeof(message)) == MEMORY_GATE_ALLOW);
    check_true("gate refuses below the threshold",
               memory_gate_decide(1, 499, 500, message, sizeof(message)) == MEMORY_GATE_REFUSE);
    check_contains("refusal message names both numbers", message, "only 499 MB available, need at least 500 MB");
    check_true("gate warns and continues without a reading",
               memory_gate_decide(0, 0, 500, message, sizeof(message)) == MEMORY_GATE_ALLOW_UNKNOWN);
    check_contains("unknown-reading message is a warning", message, "warning");

    {
        MemoryGateDecision decision = memory_gate_check(1048576UL, 100000000UL, message, sizeof(message));

        check_true("the real gate refuses an impossible threshold (or warns when not on Linux)",
                   decision == MEMORY_GATE_REFUSE || decision == MEMORY_GATE_ALLOW_UNKNOWN);
        if (decision == MEMORY_GATE_REFUSE) {
            char error_text[ERROR_SIZE];
            Encoder *encoder = encoder_load("../models/minilm-l6-v2", 100000000UL, error_text, sizeof(error_text));

            check_true("encoder_load obeys the gate", encoder == NULL);
            check_contains("encoder_load gate message", error_text, "refusing to load");
            encoder_free(encoder);
        }
    }
}

static void test_profiles(void)
{
    static const char GOOD[] =
        "; comment\n\n[one]\ndirectory = ../a\nprefix = \"query: \"\npooling = mean_normalize\nmax_length = 512\n"
        "[two]\n  directory=../b  \npooling=none\nmax_length=256\n";
    ProfileTable table;
    char error_text[ERROR_SIZE];
    const ModelProfile *profile;

    check_true("profile text parses", profile_table_parse(GOOD, strlen(GOOD), "p.txt", &table, error_text, ERROR_SIZE));
    check_whole("profile count", 2, (unsigned long)table.count);
    profile = profile_table_find(&table, "one");
    check_true("profile keeps the trailing space of a quoted prefix",
               profile != NULL && strcmp(profile->prefix, "query: ") == 0);
    check_true("profile fields", profile != NULL && strcmp(profile->directory, "../a") == 0
                                 && profile->pooling == POOLING_MEAN_NORMALIZE && profile->max_length == 512);
    profile = profile_table_find(&table, "two");
    check_true("profile without a prefix has an empty one and trims blanks",
               profile != NULL && profile->prefix[0] == '\0' && strcmp(profile->directory, "../b") == 0
               && profile->pooling == POOLING_NONE);
    check_true("unknown profile name gives NULL", profile_table_find(&table, "three") == NULL);

#define CHECK_PROFILE_FAILS(name, text, message) \
    check_true(name, !profile_table_parse(text, strlen(text), "models.txt", &table, error_text, ERROR_SIZE)); \
    check_contains(name " (message)", error_text, message)

    CHECK_PROFILE_FAILS("profile rejects a setting before any section", "directory = x\n", "models.txt:1: expected a [name] section");
    CHECK_PROFILE_FAILS("profile rejects an unknown key", "[a]\ncolour = red\n", "models.txt:2: expected a known key");
    CHECK_PROFILE_FAILS("profile rejects an unknown pooling", "[a]\npooling = max\n", "models.txt:2: expected pooling");
    CHECK_PROFILE_FAILS("profile rejects an unquoted prefix", "[a]\nprefix = query\n", "models.txt:2: expected the prefix in double quotes");
    CHECK_PROFILE_FAILS("profile rejects a bad max_length", "[a]\nmax_length = lots\n", "models.txt:2: expected max_length");
    CHECK_PROFILE_FAILS("profile rejects a missing field", "[a]\ndirectory = x\n[b]\n", "directory, pooling and max_length");
    CHECK_PROFILE_FAILS("profile rejects a repeated section", "[a]\ndirectory = x\npooling = none\nmax_length = 9\n[a]\n", "models.txt:5: expected a new section name");
    CHECK_PROFILE_FAILS("profile rejects a line without equals", "[a]\njunk\n", "models.txt:2: expected key = value");
    CHECK_PROFILE_FAILS("profile rejects an unclosed section", "[a\n", "models.txt:1: expected a closing ]");
    CHECK_PROFILE_FAILS("profile rejects an empty file", "; only a comment\n", "at least one [name] section");

    check_true("models.txt loads", profile_table_load(PROFILES_PATH, &table, error_text, ERROR_SIZE));
    profile = profile_table_find(&table, "minilm");
    check_true("models.txt minilm", profile != NULL && profile->max_length == 256
                                    && profile->pooling == POOLING_MEAN_NORMALIZE && profile->prefix[0] == '\0'
                                    && strcmp(profile->directory, "../models/minilm-l6-v2") == 0);
    profile = profile_table_find(&table, "e5");
    check_true("models.txt e5", profile != NULL && profile->max_length == 512
                                && profile->pooling == POOLING_MEAN_NORMALIZE
                                && strcmp(profile->prefix, "query: ") == 0);
    profile = profile_table_find(&table, "distilbert");
    check_true("models.txt distilbert", profile != NULL && profile->max_length == 512
                                        && profile->pooling == POOLING_MEAN && profile->prefix[0] == '\0');
}

static void test_model_config(void)
{
    static const char BERT[] =
        "{\"model_type\":\"bert\",\"hidden_size\":384,\"num_hidden_layers\":6,\"num_attention_heads\":12,"
        "\"intermediate_size\":1536,\"layer_norm_eps\":1e-12,\"max_position_embeddings\":512}";
    static const char DISTILBERT[] =
        "{\"model_type\":\"distilbert\",\"dim\":768,\"n_layers\":6,\"n_heads\":12,\"hidden_dim\":3072,"
        "\"max_position_embeddings\":512}";
    static const char UNKNOWN_TYPE[] = "{\"model_type\":\"gpt2\"}";
    static const char MISSING_FIELDS[] = "{\"model_type\":\"bert\",\"hidden_size\":384}";
    ModelConfig config;
    char error_text[ERROR_SIZE];

    check_true("bert config parses", model_config_parse(BERT, strlen(BERT), "c.json", &config, error_text, ERROR_SIZE));
    check_true("bert config values", config.family == MODEL_FAMILY_BERT && config.hidden_size == 384
                                     && config.layer_count == 6 && config.head_count == 12
                                     && config.intermediate_size == 1536 && config.max_positions == 512
                                     && config.layer_norm_epsilon == 1e-12);
    check_true("distilbert config parses",
               model_config_parse(DISTILBERT, strlen(DISTILBERT), "c.json", &config, error_text, ERROR_SIZE));
    check_true("distilbert config values", config.family == MODEL_FAMILY_DISTILBERT && config.hidden_size == 768
                                           && config.layer_count == 6 && config.head_count == 12
                                           && config.intermediate_size == 3072
                                           && config.layer_norm_epsilon == DISTILBERT_LAYER_NORM_EPSILON);
    check_true("config rejects an unknown model type",
               !model_config_parse(UNKNOWN_TYPE, strlen(UNKNOWN_TYPE), "c.json", &config, error_text, ERROR_SIZE));
    check_contains("config model type message", error_text, "\"bert\" or \"distilbert\"");
    check_true("config rejects a missing field",
               !model_config_parse(MISSING_FIELDS, strlen(MISSING_FIELDS), "c.json", &config,
                                   error_text, ERROR_SIZE));
    check_contains("config missing field message", error_text, "num_hidden_layers");
    {
        static const char BAD_HEADS[] =
            "{\"model_type\":\"distilbert\",\"dim\":770,\"n_layers\":6,\"n_heads\":12,\"hidden_dim\":3072,"
            "\"max_position_embeddings\":512}";

        check_true("config rejects heads that do not divide the hidden size",
                   !model_config_parse(BAD_HEADS, strlen(BAD_HEADS), "c.json", &config, error_text, ERROR_SIZE));
        check_contains("config heads message", error_text, "multiple of the head count");
    }
    check_true("config load reports a missing file",
               !model_config_load("build/none.json", &config, error_text, ERROR_SIZE));
}

/* ------------------------------------------------------------------ */
/* Word senses and stand-ins                                            */
/* ------------------------------------------------------------------ */

#define AUC_TOLERANCE 1e-12

static const char TINY_VOCAB[] = "[UNK]\n[CLS]\n[SEP]\nquery\n:\nmy\nmum\n##my\nbank\nthe\nmu\n##m\n";

static WordPiece *load_tiny_tokenizer(void)
{
    char error_text[ERROR_SIZE];

    return wordpiece_load_from_string(TINY_VOCAB, strlen(TINY_VOCAB), "tiny vocab", error_text, ERROR_SIZE);
}

static void check_located(const char *test_name, const WordPiece *tokenizer, const char *prefix,
                          const char *word, const char *sentence,
                          size_t expected_position, size_t expected_pieces)
{
    char error_text[ERROR_SIZE];
    size_t position = 0;
    size_t pieces = 0;
    int found = sensebench_locate_word(tokenizer, prefix, word, sentence, &position, &pieces,
                                       error_text, ERROR_SIZE);

    check_true(test_name, found && position == expected_position && pieces == expected_pieces);
}

static void test_locate_word(void)
{
    WordPiece *tokenizer = load_tiny_tokenizer();
    char error_text[ERROR_SIZE];
    size_t position = 0;
    size_t pieces = 0;
    int found;

    check_true("tiny tokenizer loads", tokenizer != NULL);
    if (tokenizer == NULL) {
        return;
    }
    check_located("locate: a single-piece word", tokenizer, "", "bank", "The bank, my bank.", 2, 1);
    check_located("locate: the match is case-insensitive", tokenizer, "", "bank", "The BANK", 2, 1);
    check_located("locate: a word split into several pieces", tokenizer, "", "mummy", "My mummy", 2, 2);
    check_located("locate: the e5 prefix shifts the position", tokenizer, "query: ", "mum", "My mum", 4, 1);
    check_located("locate: a word that also occurs in the prefix", tokenizer, "query: ", "query", "my query", 4, 1);

    found = sensebench_locate_word(tokenizer, "", "mum", "My mummy", &position, &pieces, error_text, ERROR_SIZE);
    check_true("locate: a word must not match the start of a longer word", !found);
    check_contains("locate: the not-found error names the word", error_text, "\"mum\"");
    check_contains("locate: the not-found error shows the sentence", error_text, "My mummy");
    found = sensebench_locate_word(tokenizer, "query: ", "bank", "query bank", &position, &pieces,
                                   error_text, ERROR_SIZE);
    check_true("locate: a match inside the prefix does not count", found && position == 4);
    wordpiece_free(tokenizer);
}

static void test_data_parsing(void)
{
    static const char GOOD_SENSES[] = "# comment\n\nbank\triver\tThe river bank.\r\nbank\tmoney\tThe bank.\n";
    static const char GOOD_STANDINS[] = "MOTHER\tstandin\tmum\tMy mum.\n/FAMILY\tnot\tuncle\tAn uncle.";
    DataTable table;
    char error_text[ERROR_SIZE];

    check_true("senses parse", senses_parse(GOOD_SENSES, strlen(GOOD_SENSES), "s.txt", &table, error_text, ERROR_SIZE));
    check_whole("senses: comments and blank lines are skipped", 2, (unsigned long)table.count);
    check_whole("senses: line numbers are kept", 4, table.rows[1].line_number);
    check_text("senses: the sentence field", "The river bank.", table.rows[0].fields[SENSES_FIELD_SENTENCE]);
    data_table_free(&table);

    check_true("standins parse (no final newline)",
               standins_parse(GOOD_STANDINS, strlen(GOOD_STANDINS), "t.txt", &table, error_text, ERROR_SIZE));
    check_text("standins: keyword and tag", "/FAMILY", table.rows[1].fields[STANDINS_FIELD_KEYWORD]);
    check_text("standins: the word field", "mum", table.rows[0].fields[STANDINS_FIELD_WORD]);
    data_table_free(&table);

    check_true("a senses line with two fields is refused",
               !senses_parse("bank\tmoney\n", 11, "s.txt", &table, error_text, ERROR_SIZE));
    check_contains("bad line message has file and line", error_text, "s.txt:1: expected");
    check_true("a senses line with four fields is refused",
               !senses_parse("# c\nbank\tmoney\tx\ty\n", 19, "s.txt", &table, error_text, ERROR_SIZE));
    check_contains("bad line number counts comments", error_text, "s.txt:2:");
    check_true("an empty field is refused",
               !senses_parse("bank\t\tx\n", 9, "s.txt", &table, error_text, ERROR_SIZE));
    check_contains("empty field message", error_text, "no empty field");
    check_true("an unknown role is refused",
               !standins_parse("MOTHER\tmaybe\tmum\tMy mum.\n", 26, "t.txt", &table, error_text, ERROR_SIZE));
    check_contains("role message", error_text, "t.txt:1: expected the role");
}

static void test_auc_and_threshold(void)
{
    static const double SCORES[] = {0.9, 0.8, 0.7, 0.6, 0.5, 0.4};
    static const int LABELS[] = {1, 1, 0, 1, 0, 0};
    static const double TIED_SCORES[] = {0.5, 0.5, 0.5, 0.5};
    static const int TIED_LABELS[] = {1, 0, 1, 0};
    static const double SEPARATED_SCORES[] = {0.1, 0.2, 0.8, 0.9};
    static const int SEPARATED_LABELS[] = {0, 0, 1, 1};
    double accuracy = 0.0;
    double threshold;
    size_t indices[5];
    size_t other_indices[5];
    size_t seen_mask = 0;
    size_t index;

    /* Positives 0.9 0.8 0.6, negatives 0.7 0.5 0.4: 8 of the 9 pairs are won. */
    check_close("AUC of a hand-made list", 8.0 / 9.0, sensebench_auc(SCORES, LABELS, 6), AUC_TOLERANCE);
    check_close("AUC with every score tied is one half", 0.5, sensebench_auc(TIED_SCORES, TIED_LABELS, 4), AUC_TOLERANCE);
    check_close("AUC of a perfect ranking", 1.0, sensebench_auc(SEPARATED_SCORES, SEPARATED_LABELS, 4), AUC_TOLERANCE);
    check_close("AUC with one class missing is -1", -1.0, sensebench_auc(SEPARATED_SCORES, SEPARATED_LABELS, 2), AUC_TOLERANCE);

    threshold = sensebench_best_threshold(SEPARATED_SCORES, SEPARATED_LABELS, 4, &accuracy);
    check_close("best threshold separates the classes", 0.5, threshold, AUC_TOLERANCE);
    check_close("best threshold accuracy", 1.0, accuracy, AUC_TOLERANCE);

    sensebench_shuffled_indices(5, 1966UL, indices);
    sensebench_shuffled_indices(5, 1966UL, other_indices);
    check_true("shuffle is repeatable", memcmp(indices, other_indices, sizeof(indices)) == 0);
    for (index = 0; index < 5; index++) {
        seen_mask = seen_mask | ((size_t)1 << indices[index]);
    }
    check_whole("shuffle is a permutation", 31, (unsigned long)seen_mask);
}

static void test_sensebench(void)
{
    test_locate_word();
    test_data_parsing();
    test_auc_and_threshold();
}

/* ------------------------------------------------------------------ */
/* Reference files                                                      */
/* ------------------------------------------------------------------ */

typedef struct {
    char id[SENTENCE_ID_SIZE];
    char *text;
} ReferenceSentence;

static ReferenceSentence reference_sentences[MAX_SENTENCES];
static size_t reference_sentence_count = 0;

/* Reads one line of any length (without the newline). Returns NULL at the end of the file. */
static char *read_whole_line(FILE *stream)
{
    size_t capacity = 256;
    size_t length = 0;
    char *line = (char *)malloc(capacity);

    if (line == NULL) {
        return NULL;
    }
    while (1) {
        int character = fgetc(stream);

        if (character == EOF) {
            if (length == 0) {
                free(line);
                return NULL;
            }
            break;
        }
        if (character == '\n') {
            break;
        }
        if (length + 1 >= capacity) {
            capacity = capacity * 2;
            line = (char *)realloc(line, capacity);
            if (line == NULL) {
                return NULL;
            }
        }
        line[length] = (char)character;
        length = length + 1;
    }
    line[length] = '\0';
    return line;
}

static int load_reference_sentences(void)
{
    FILE *stream = fopen(SENTENCES_PATH, "rb");
    char *line;

    if (stream == NULL) {
        printf("cannot open %s (%s)\n", SENTENCES_PATH, FETCH_HINT);
        return 0;
    }
    while ((line = read_whole_line(stream)) != NULL) {
        char *tab;
        size_t id_length;

        if (line[0] == '#' || line[0] == '\0') {
            free(line);
            continue;
        }
        tab = strchr(line, '\t');
        if (tab == NULL || reference_sentence_count >= MAX_SENTENCES) {
            free(line);
            fclose(stream);
            return 0;
        }
        id_length = (size_t)(tab - line);
        memcpy(reference_sentences[reference_sentence_count].id, line, id_length);
        reference_sentences[reference_sentence_count].id[id_length] = '\0';
        reference_sentences[reference_sentence_count].text = (char *)malloc(strlen(tab + 1) + 1);
        strcpy(reference_sentences[reference_sentence_count].text, tab + 1);
        reference_sentence_count = reference_sentence_count + 1;
        free(line);
    }
    fclose(stream);
    return 1;
}

static void free_reference_sentences(void)
{
    size_t index;

    for (index = 0; index < reference_sentence_count; index++) {
        free(reference_sentences[index].text);
    }
}

static int is_long_sentence(const char *id)
{
    return strcmp(id, LONG_SENTENCE_FIRST) == 0 || strcmp(id, LONG_SENTENCE_SECOND) == 0;
}

static int should_skip_sentence(const char *id)
{
    return skip_long_sentences && is_long_sentence(id);
}

/* Finds the first line of the file that starts with prefix. Returns it (free it) or NULL. */
static char *find_line_with_prefix(const char *path, const char *prefix)
{
    FILE *stream = fopen(path, "rb");
    size_t prefix_length = strlen(prefix);
    char *line;

    if (stream == NULL) {
        return NULL;
    }
    while ((line = read_whole_line(stream)) != NULL) {
        if (strncmp(line, prefix, prefix_length) == 0) {
            fclose(stream);
            return line;
        }
        free(line);
    }
    fclose(stream);
    return NULL;
}

/* Parses "<count> v1 v2 ..." after the prefix into out. Returns 1 when the count is expected_count. */
static int parse_vector_fields(const char *fields, float *out, size_t expected_count)
{
    char *cursor = NULL;
    unsigned long declared_count = strtoul(fields, &cursor, 10);
    size_t index;

    if (declared_count != expected_count) {
        return 0;
    }
    for (index = 0; index < expected_count; index++) {
        char *next = NULL;
        double number = strtod(cursor, &next);

        if (next == cursor) {
            return 0;
        }
        out[index] = (float)number;
        cursor = next;
    }
    return 1;
}

/* Looks up the line starting with prefix (which ends with a space) and reads its vector.
 * Returns 1 found and parsed, 0 not found, -1 found but malformed. */
static int load_reference_vector(const char *path, const char *prefix, float *out, size_t expected_count)
{
    char *line = find_line_with_prefix(path, prefix);
    int parsed;

    if (line == NULL) {
        return 0;
    }
    parsed = parse_vector_fields(line + strlen(prefix), out, expected_count);
    free(line);
    if (!parsed) {
        return -1;
    }
    return 1;
}

static double max_absolute_difference(const float *actual, const float *expected, size_t count)
{
    double largest = 0.0;
    size_t index;

    for (index = 0; index < count; index++) {
        double difference = fabs((double)actual[index] - (double)expected[index]);

        if (difference > largest) {
            largest = difference;
        }
    }
    return largest;
}

static void report_error_check(const char *label, double max_error, double tolerance, unsigned long compared, int all_found)
{
    char test_name[DETAIL_SIZE];
    char detail[DETAIL_SIZE];

    sprintf(test_name, "%s", label);
    sprintf(detail, "max abs error %.3e, tolerance %.0e, %lu vectors compared", max_error, tolerance, compared);
    report_check(test_name, all_found && compared > 0 && max_error <= tolerance, detail);
}

/* ------------------------------------------------------------------ */
/* Reference checks, one model at a time                                */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *reference_path;
    const char *sentence_id;
    double max_error;
    unsigned long compared;
    int all_found;
} LayerCheck;

static void check_layer_hook(void *user_data,
                             unsigned long layer_index,
                             const float *hidden_states,
                             size_t token_count,
                             size_t hidden_size)
{
    LayerCheck *check = (LayerCheck *)user_data;
    float *expected = (float *)malloc(hidden_size * sizeof(float));
    size_t token_index;

    for (token_index = 0; token_index < token_count; token_index++) {
        char prefix[DETAIL_SIZE];
        int found;
        double error;

        sprintf(prefix, "hidden %.15s %lu %lu ", check->sentence_id, layer_index, (unsigned long)token_index);
        found = load_reference_vector(check->reference_path, prefix, expected, hidden_size);
        if (found != 1) {
            check->all_found = 0;
            continue;
        }
        error = max_absolute_difference(hidden_states + token_index * hidden_size, expected, hidden_size);
        if (error > check->max_error) {
            check->max_error = error;
        }
        check->compared = check->compared + 1;
    }
    free(expected);
}

static void check_layers_for_model(const ModelSession *session, const char *model_name)
{
    LayerCheck check;
    char reference_path[DETAIL_SIZE];
    char label[DETAIL_SIZE];
    char error_text[ERROR_SIZE];
    SentenceResult result;
    size_t sentence_index;
    const char *text = NULL;

    for (sentence_index = 0; sentence_index < reference_sentence_count; sentence_index++) {
        if (strcmp(reference_sentences[sentence_index].id, LAYERS_SENTENCE_ID) == 0) {
            text = reference_sentences[sentence_index].text;
        }
    }
    sprintf(reference_path, "%s%s.layers.txt", REFERENCE_DIRECTORY, session->profile.directory + strlen("../models/"));
    check.reference_path = reference_path;
    check.sentence_id = LAYERS_SENTENCE_ID;
    check.max_error = 0.0;
    check.compared = 0;
    check.all_found = 1;

    if (text == NULL || !session_encode(session, NULL, text, check_layer_hook, &check, &result, error_text, ERROR_SIZE)) {
        report_check("layer-by-layer run", 0, error_text);
        return;
    }
    sentence_result_free(&result);
    sprintf(label, "%s: every layer's hidden states for s01 (embeddings + %lu layers)", model_name,
            encoder_config(session->encoder)->layer_count);
    report_error_check(label, check.max_error, LAYER_STATE_TOLERANCE, check.compared, check.all_found);
}

/* The token ids from tokens.txt must equal what the tokenizer produced. */
static int token_ids_match_reference(const char *variant, const char *sentence_id, const SentenceResult *result)
{
    char prefix[DETAIL_SIZE];
    char *line;
    char *cursor;
    unsigned long untruncated_count;
    unsigned long count;
    size_t index;
    int matches = 1;

    sprintf(prefix, "tokens %.15s %.15s ", sentence_id, variant);
    line = find_line_with_prefix(TOKENS_PATH, prefix);
    if (line == NULL) {
        return 0;
    }
    cursor = line + strlen(prefix);
    untruncated_count = strtoul(cursor, &cursor, 10);
    count = strtoul(cursor, &cursor, 10);
    (void)untruncated_count;
    if (count != result->token_count) {
        free(line);
        return 0;
    }
    for (index = 0; index < count; index++) {
        unsigned long expected_id = strtoul(cursor, &cursor, 10);

        if (expected_id != result->token_ids[index]) {
            matches = 0;
        }
    }
    free(line);
    return matches;
}

typedef struct {
    double max_error;
    unsigned long compared;
    unsigned long token_mismatches;
    unsigned long missing;
    unsigned long skipped;
} SentenceTotals;

static void check_sentence_vectors_for_model(const ModelSession *session, const char *model_name)
{
    SentenceTotals totals;
    char reference_path[DETAIL_SIZE];
    char label[DETAIL_SIZE];
    size_t hidden_size = encoder_config(session->encoder)->hidden_size;
    float *expected = (float *)malloc(hidden_size * sizeof(float));
    size_t sentence_index;

    memset(&totals, 0, sizeof(totals));
    sprintf(reference_path, "%s%s.sentence.txt", REFERENCE_DIRECTORY, session->profile.directory + strlen("../models/"));

    for (sentence_index = 0; sentence_index < reference_sentence_count; sentence_index++) {
        const ReferenceSentence *sentence = &reference_sentences[sentence_index];
        SentenceResult result;
        char error_text[ERROR_SIZE];
        char prefix[DETAIL_SIZE];
        double error;

        if (should_skip_sentence(sentence->id)) {
            totals.skipped = totals.skipped + 1;
            continue;
        }
        if (!session_encode(session, NULL, sentence->text, NULL, NULL, &result, error_text, ERROR_SIZE)) {
            printf("        %s %s: %s\n", model_name, sentence->id, error_text);
            totals.missing = totals.missing + 1;
            continue;
        }
        if (!token_ids_match_reference(model_name, sentence->id, &result)) {
            totals.token_mismatches = totals.token_mismatches + 1;
        }
        sprintf(prefix, "vector %.15s -1 ", sentence->id);
        if (load_reference_vector(reference_path, prefix, expected, hidden_size) != 1) {
            totals.missing = totals.missing + 1;
            sentence_result_free(&result);
            continue;
        }
        error = max_absolute_difference(result.sentence_vector, expected, hidden_size);
        if (error > totals.max_error) {
            totals.max_error = error;
        }
        totals.compared = totals.compared + 1;
        sentence_result_free(&result);
    }
    free(expected);

    if (totals.skipped > 0) {
        printf("NOTE  %s: skipping %lu very long sentences (s29, s30) because of --skip-long\n", model_name,
               totals.skipped);
    }
    sprintf(label, "%s: sentence vectors (mean + L2 normalize) against the reference", model_name);
    report_error_check(label, totals.max_error, SENTENCE_VECTOR_TOLERANCE, totals.compared, totals.missing == 0);
    sprintf(label, "%s: token ids equal tokens.txt for every sentence", model_name);
    check_whole(label, 0, totals.token_mismatches);
}

/* DistilBERT: per-token vectors for the six dumped sentences, and mean vectors for all. */
static void check_distilbert_vectors(const ModelSession *session, const char *model_name)
{
    const char *reference_path = REFERENCE_DIRECTORY "distilbert-base-uncased.tokens.txt";
    size_t hidden_size = encoder_config(session->encoder)->hidden_size;
    float *expected = (float *)malloc(hidden_size * sizeof(float));
    double token_error = 0.0;
    double mean_error = 0.0;
    unsigned long token_vectors = 0;
    unsigned long mean_vectors = 0;
    unsigned long missing = 0;
    unsigned long token_mismatches = 0;
    unsigned long skipped = 0;
    char label[DETAIL_SIZE];
    size_t sentence_index;

    for (sentence_index = 0; sentence_index < reference_sentence_count; sentence_index++) {
        const ReferenceSentence *sentence = &reference_sentences[sentence_index];
        SentenceResult result;
        char error_text[ERROR_SIZE];
        char prefix[DETAIL_SIZE];
        size_t token_index;
        double error;

        if (should_skip_sentence(sentence->id)) {
            skipped = skipped + 1;
            continue;
        }
        if (!session_encode(session, NULL, sentence->text, NULL, NULL, &result, error_text, ERROR_SIZE)) {
            printf("        %s %s: %s\n", model_name, sentence->id, error_text);
            missing = missing + 1;
            continue;
        }
        if (!token_ids_match_reference(model_name, sentence->id, &result)) {
            token_mismatches = token_mismatches + 1;
        }

        sprintf(prefix, "vector %.15s -1 ", sentence->id);
        if (load_reference_vector(reference_path, prefix, expected, hidden_size) == 1) {
            error = max_absolute_difference(result.sentence_vector, expected, hidden_size);
            mean_error = error > mean_error ? error : mean_error;
            mean_vectors = mean_vectors + 1;
        } else {
            missing = missing + 1;
        }

        for (token_index = 0; token_index < result.token_count; token_index++) {
            int found;

            sprintf(prefix, "vector %.15s %lu ", sentence->id, (unsigned long)token_index);
            found = load_reference_vector(reference_path, prefix, expected, hidden_size);
            if (found == 0) {
                break;
            }
            if (found < 0) {
                missing = missing + 1;
                continue;
            }
            error = max_absolute_difference(result.hidden_states + token_index * hidden_size, expected, hidden_size);
            token_error = error > token_error ? error : token_error;
            token_vectors = token_vectors + 1;
        }
        sentence_result_free(&result);
    }
    free(expected);

    if (skipped > 0) {
        printf("NOTE  %s: skipping %lu very long sentences (s29, s30) because of --skip-long\n", model_name, skipped);
    }
    sprintf(label, "%s: per-token vectors (dumped sentences) against the reference", model_name);
    report_error_check(label, token_error, DISTILBERT_VECTOR_TOLERANCE, token_vectors, missing == 0);
    sprintf(label, "%s: mean vectors (not normalized) against the reference", model_name);
    report_error_check(label, mean_error, DISTILBERT_VECTOR_TOLERANCE, mean_vectors, missing == 0);
    sprintf(label, "%s: token ids equal tokens.txt for every sentence", model_name);
    check_whole(label, 0, token_mismatches);
}

static void check_model_against_reference(const ProfileTable *table, const char *model_name)
{
    const ModelProfile *profile = profile_table_find(table, model_name);
    char error_text[ERROR_SIZE];
    ModelSession *session;

    if (profile == NULL) {
        report_check("profile exists for the reference check", 0, model_name);
        return;
    }
    printf("--- %s: loading (one model in memory at a time)\n", model_name);
    session = session_open(profile, 0, error_text, sizeof(error_text));
    if (session == NULL) {
        report_check("model loads", 0, error_text);
        return;
    }
    check_layers_for_model(session, model_name);
    if (profile->pooling == POOLING_MEAN) {
        check_distilbert_vectors(session, model_name);
    } else {
        check_sentence_vectors_for_model(session, model_name);
    }
    session_close(session);
    printf("--- %s: freed\n", model_name);
}

static void test_reference_checks(void)
{
    ProfileTable table;
    char error_text[ERROR_SIZE];

    if (!profile_table_load(PROFILES_PATH, &table, error_text, ERROR_SIZE)) {
        report_check("profiles load for the reference checks", 0, error_text);
        return;
    }
    if (!load_reference_sentences() || reference_sentence_count != EXPECTED_SENTENCE_COUNT) {
        report_check("reference sentences load (30 expected)", 0, FETCH_HINT);
        return;
    }
    check_model_against_reference(&table, "minilm");
    check_model_against_reference(&table, "e5");
    check_model_against_reference(&table, "distilbert");
    free_reference_sentences();
}


/* ------------------------------------------------------------------ */
/* Unit tests: stand-in calibration                                     */
/* ------------------------------------------------------------------ */

#define CALIBRATION_TEST_FILE "build/scratch_standin.txt"
#define CALIBRATION_TEST_DIMENSION 32
#define CALIBRATION_TEST_FEATURES FEATURE_COUNT_WITH_EXEMPLARS

static void test_standin_fbeta_and_threshold(void)
{
    /* Positives score 0.9, 0.8, 0.4; negatives 0.7, 0.3, 0.2. */
    double scores[6] = {0.9, 0.8, 0.4, 0.7, 0.3, 0.2};
    int labels[6] = {1, 1, 1, 0, 0, 0};
    double best_value = 0.0;
    double threshold;
    Confusion confusion;

    confusion_reset(&confusion);
    confusion.true_positive = 3;
    confusion.false_positive = 1;
    confusion.false_negative = 2;
    /* F0.5 = 1.25 * 3 / (1.25 * 3 + 0.25 * 2 + 1) = 3.75 / 5.25 */
    check_close("F-beta of 3 TP, 1 FP, 2 FN at beta 0.5", 3.75 / 5.25, confusion_fbeta(&confusion, 0.5), 1e-12);
    check_close("precision", 0.75, confusion_precision(&confusion), 1e-12);
    check_close("recall", 0.6, confusion_recall(&confusion), 1e-12);

    /* Accepting only 0.9 and 0.8 gives P 1, R 2/3, F0.5 = 1.25*2/(2.5+0.25) = 0.909; accepting 0.4 too adds the
     * negative 0.7 as a false positive, so the careful cut between 0.7 and 0.8 wins for beta 0.5. */
    threshold = standin_choose_threshold(scores, labels, 6, 0.5, &best_value);
    check_close("best threshold sits between 0.7 and 0.8", 0.75, threshold, 1e-12);
    check_close("best F0.5 value", 2.5 / 2.75, best_value, 1e-12);
    /* Recall-heavy beta 2 prefers to keep everything above 0.35. */
    threshold = standin_choose_threshold(scores, labels, 6, 2.0, NULL);
    check_close("beta 2 threshold sits between 0.3 and 0.4", 0.35, threshold, 1e-12);
}

static void test_standin_threshold_edge_cases(void)
{
    double no_positive_scores[3] = {0.1, 0.5, 0.9};
    int no_positive_labels[3] = {0, 0, 0};
    double all_positive_scores[3] = {0.1, 0.5, 0.9};
    int all_positive_labels[3] = {1, 1, 1};
    double threshold;

    threshold = standin_choose_threshold(no_positive_scores, no_positive_labels, 3, 0.5, NULL);
    check_true("no positive line: the threshold accepts nothing", threshold > 0.9);
    threshold = standin_choose_threshold(all_positive_scores, all_positive_labels, 3, 0.5, NULL);
    check_true("only positive lines: the threshold accepts everything", threshold < 0.1);
    check_close("no lines: threshold 0", 0.0, standin_choose_threshold(NULL, NULL, 0, 0.5, NULL), 0.0);
}

static void test_standin_shrink_and_fallback(void)
{
    const char *keywords[8] = {"MOTHER", "MOTHER", "MOTHER", "MOTHER", "SAD", "SAD", "SAD", "SAD"};
    double scores[8] = {0.9, 0.8, 0.3, 0.2, 0.9, 0.8, 0.3, 0.2};
    int labels[8] = {1, 1, 0, 0, 1, 1, 0, 0};
    KeywordThreshold entries[STANDIN_MAX_KEYWORDS];
    size_t entry_count;

    check_close("shrink with prior 0 keeps the own threshold", 0.7, standin_shrink_threshold(0.7, 10, 0.5, 0.0), 1e-12);
    check_close("shrink with no lines gives the global threshold", 0.5, standin_shrink_threshold(0.7, 0, 0.5, 9.0), 1e-12);
    /* (10 * 0.7 + 10 * 0.5) / 20 */
    check_close("shrink halfway", 0.6, standin_shrink_threshold(0.7, 10, 0.5, 10.0), 1e-12);

    entry_count = standin_build_keyword_thresholds(keywords, scores, labels, 8, 0.5, 0.0, 0.5, entries,
                                                   STANDIN_MAX_KEYWORDS);
    check_whole("two keywords get entries", 2, (unsigned long)entry_count);
    check_text("first entry is the first keyword seen", "MOTHER", entries[0].keyword);
    check_whole("MOTHER has four lines", 4, (unsigned long)entries[0].line_count);
    check_close("MOTHER's own threshold is between 0.3 and 0.8", 0.55, entries[0].threshold, 1e-12);

    entry_count = standin_build_keyword_thresholds(keywords, scores, labels, 8, 0.5, 4.0, 0.5, entries,
                                                   STANDIN_MAX_KEYWORDS);
    /* (4 * 0.55 + 4 * 0.5) / 8 */
    check_close("prior 4 pulls MOTHER halfway to the global threshold", 0.525, entries[0].threshold, 1e-12);
    check_close("a keyword with an entry uses it", 0.525, standin_threshold_for(entries, entry_count, "MOTHER", 0.5), 1e-12);
    check_close("a keyword without an entry falls back to the global threshold", 0.42,
                standin_threshold_for(entries, entry_count, "WANT", 0.42), 1e-12);
}

static void fill_test_vector(float *vector, size_t dimension, unsigned long seed)
{
    size_t index;
    unsigned long state = seed;

    for (index = 0; index < dimension; index++) {
        state = (state * 1103515245UL + 12345UL) & 0x7fffffffUL;
        vector[index] = (float)((double)(state >> 8) / 8388608.0 - 1.0);
    }
}

static void test_standin_features(void)
{
    float word[CALIBRATION_TEST_DIMENSION];
    float reference[CALIBRATION_TEST_DIMENSION];
    float centroid[CALIBRATION_TEST_DIMENSION];
    double features[CALIBRATION_TEST_FEATURES];
    double block_sum = 0.0;
    size_t index;

    fill_test_vector(word, CALIBRATION_TEST_DIMENSION, 11);
    fill_test_vector(reference, CALIBRATION_TEST_DIMENSION, 22);
    fill_test_vector(centroid, CALIBRATION_TEST_DIMENSION, 33);
    standin_compute_features(word, reference, centroid, CALIBRATION_TEST_DIMENSION, 1, 0.8, 0.3, features);
    for (index = 0; index < FEATURE_BLOCK_COUNT; index++) {
        block_sum = block_sum + features[1 + index];
    }
    check_close("the 16 block products add up to the cosine", features[0], block_sum, 1e-12);
    check_close("exemplar difference feature", 0.5, features[FEATURE_COUNT_PLAIN + 2], 1e-12);
    check_whole("plain feature count", 35, (unsigned long)standin_feature_count(0));
    check_whole("feature count with exemplars", 38, (unsigned long)standin_feature_count(1));
}

static void build_test_calibration(StandinCalibration *calibration, size_t hidden_count)
{
    size_t feature_count = standin_feature_count(0);
    size_t index;

    calibration_init(calibration);
    strcpy(calibration->model_name, "testmodel");
    strcpy(calibration->recommended, "B");
    calibration->dimension = CALIBRATION_TEST_DIMENSION;
    calibration->global_threshold = 0.123456789012345;
    calibration->prior_lines = 9.0;
    calibration->keyword_count = 2;
    strcpy(calibration->keywords[0].keyword, "MOTHER");
    calibration->keywords[0].threshold = 0.61803398874989;
    strcpy(calibration->keywords[1].keyword, "/FAMILY");
    calibration->keywords[1].threshold = -0.25;
    calibration->reference_count = 2;
    strcpy(calibration->references[0].name, "MOTHER");
    strcpy(calibration->references[0].source, "templates:MOTHER:3-sentences");
    strcpy(calibration->references[1].name, "/FAMILY");
    strcpy(calibration->references[1].source, "templates:MOTHER+FATHER:6-sentences");
    for (index = 0; index < 2; index++) {
        calibration->references[index].vector = (float *)malloc(CALIBRATION_TEST_DIMENSION * sizeof(float));
        fill_test_vector(calibration->references[index].vector, CALIBRATION_TEST_DIMENSION, 100 + (unsigned long)index);
    }
    calibration->has_head = 1;
    head_allocate(&calibration->head, feature_count, hidden_count, CALIBRATION_TEST_DIMENSION);
    calibration->head.probability_threshold = 0.4375;
    calibration->head.output_bias = -0.3;
    for (index = 0; index < feature_count; index++) {
        calibration->head.feature_mean[index] = 0.01 * (double)index;
        calibration->head.feature_std[index] = 1.0 + 0.1 * (double)index;
    }
    for (index = 0; index < hidden_count * feature_count; index++) {
        calibration->head.hidden_weights[index] = 0.001 * (double)index - 0.2;
    }
    for (index = 0; index < hidden_count; index++) {
        calibration->head.hidden_biases[index] = 0.05 * (double)index;
    }
    index = hidden_count > 0 ? hidden_count : feature_count;
    while (index > 0) {
        index = index - 1;
        calibration->head.output_weights[index] = 0.02 * (double)index - 0.1;
    }
    fill_test_vector(calibration->head.centroid, CALIBRATION_TEST_DIMENSION, 77);
}

static void check_calibration_round_trip(size_t hidden_count, const char *label)
{
    StandinCalibration written;
    StandinCalibration read_back;
    char error_text[CALIBRATION_ERROR_TEXT_SIZE];
    char test_name[DETAIL_SIZE];
    double features[CALIBRATION_TEST_FEATURES];
    size_t index;
    int read_ok;
    int vectors_equal;
    double probability_written;
    double probability_read;

    build_test_calibration(&written, hidden_count);
    check_true("calibration file is written", calibration_write(&written, CALIBRATION_TEST_FILE, "2000-01-01",
                                                                  error_text, sizeof(error_text)));
    read_ok = calibration_read(CALIBRATION_TEST_FILE, &read_back, error_text, sizeof(error_text));
    sprintf(test_name, "calibration file is read back (%s)", label);
    report_check(test_name, read_ok, read_ok ? NULL : error_text);
    if (!read_ok) {
        calibration_free(&written);
        return;
    }
    check_text("model name survives", "testmodel", read_back.model_name);
    check_text("recommended method survives", "B", read_back.recommended);
    check_whole("dimension survives", CALIBRATION_TEST_DIMENSION, (unsigned long)read_back.dimension);
    check_close("global threshold survives exactly", written.global_threshold, read_back.global_threshold, 0.0);
    check_whole("keyword count survives", 2, (unsigned long)read_back.keyword_count);
    check_text("keyword name survives", "/FAMILY", read_back.keywords[1].keyword);
    check_close("keyword threshold survives exactly", written.keywords[0].threshold, read_back.keywords[0].threshold, 0.0);
    check_whole("reference count survives", 2, (unsigned long)read_back.reference_count);
    check_text("reference source survives", "templates:MOTHER+FATHER:6-sentences", read_back.references[1].source);
    vectors_equal = 1;
    for (index = 0; index < CALIBRATION_TEST_DIMENSION; index++) {
        if (written.references[1].vector[index] != read_back.references[1].vector[index]) {
            vectors_equal = 0;
        }
    }
    check_true("reference vector survives exactly", vectors_equal);
    check_true("the head section is read", read_back.has_head);
    check_close("probability threshold survives", 0.4375, read_back.head.probability_threshold, 0.0);
    for (index = 0; index < standin_feature_count(0); index++) {
        features[index] = 0.3 * (double)index - 2.0;
    }
    probability_written = head_probability(&written.head, features);
    probability_read = head_probability(&read_back.head, features);
    check_close("the head gives the same probability after a round trip", probability_written, probability_read, 0.0);
    calibration_free(&written);
    calibration_free(&read_back);
}

static void test_standin_calibration_file(void)
{
    StandinCalibration unused;
    char error_text[CALIBRATION_ERROR_TEXT_SIZE];

    check_calibration_round_trip(0, "logistic head");
    check_calibration_round_trip(3, "head with 3 hidden units");
    check_true("a missing file is refused", !calibration_read("build/no_such_standin_file.txt", &unused,
                                                              error_text, sizeof(error_text)));
}

static void test_standin_calibration_rejects_bad_files(void)
{
    FILE *file = fopen(CALIBRATION_TEST_FILE, "w");
    StandinCalibration calibration;
    char error_text[CALIBRATION_ERROR_TEXT_SIZE];
    int accepted;

    if (file == NULL) {
        report_check("scratch file can be written", 0, CALIBRATION_TEST_FILE);
        return;
    }
    fprintf(file, "standin-calibration 1\nmodel m\ndimension 4\n[thresholds]\nMOTHER\t0.5\n");
    fclose(file);
    accepted = calibration_read(CALIBRATION_TEST_FILE, &calibration, error_text, sizeof(error_text));
    check_true("a threshold line with two fields is refused", !accepted);
    check_contains("the message names file and line", error_text, "scratch_standin.txt:5");
}

/* ------------------------------------------------------------------ */
/* Main                                                                 */
/* ------------------------------------------------------------------ */

int main(int argument_count, char **arguments)
{
    int index;

    for (index = 1; index < argument_count; index++) {
        if (strcmp(arguments[index], "--skip-long") == 0) {
            skip_long_sentences = 1;
        }
    }

    printf("== Unit tests\n");
    test_erf_and_gelu();
    test_softmax();
    test_layer_norm();
    test_vector_helpers();
    test_json_parser();
    test_json_depth_limit();
    test_byte_decoding();
    test_safetensors_reader();
    test_safetensors_rejects_bad_files();
    test_memory_gate();
    test_profiles();
    test_model_config();
    test_sensebench();
    test_standin_fbeta_and_threshold();
    test_standin_threshold_edge_cases();
    test_standin_shrink_and_fallback();
    test_standin_features();
    test_standin_calibration_file();
    test_standin_calibration_rejects_bad_files();

    printf("== Reference checks against PyTorch (one model at a time)\n");
    test_reference_checks();

    printf("\n%d passed, %d failed\n", passed_check_count, failed_check_count);
    return failed_check_count == 0 ? 0 : 1;
}
