/* The stand-in calibration: features, head and the text file. See standin_calibration.h. */

#include "standin_calibration.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "file_util.h"

#define LINE_BUFFER_SIZE 262144
#define MAX_TOKEN_COUNT 4
#define LENGTH_FLOOR 1e-12

/* ------------------------------------------------------------------ */
/* Memory                                                               */
/* ------------------------------------------------------------------ */

void calibration_init(StandinCalibration *calibration)
{
    memset(calibration, 0, sizeof(*calibration));
}

void head_free(StandinHead *head)
{
    free(head->feature_mean);
    free(head->feature_std);
    free(head->hidden_weights);
    free(head->hidden_biases);
    free(head->output_weights);
    free(head->centroid);
    memset(head, 0, sizeof(*head));
}

void calibration_free(StandinCalibration *calibration)
{
    size_t reference_index;

    for (reference_index = 0; reference_index < calibration->reference_count; reference_index++) {
        free(calibration->references[reference_index].vector);
    }
    head_free(&calibration->head);
    memset(calibration, 0, sizeof(*calibration));
}

static double *allocate_doubles(size_t count)
{
    return (double *)calloc(count > 0 ? count : 1, sizeof(double));
}

int head_allocate(StandinHead *head, size_t feature_count, size_t hidden_count, size_t dimension)
{
    size_t output_weight_count = hidden_count > 0 ? hidden_count : feature_count;

    head_free(head);
    head->feature_count = feature_count;
    head->hidden_count = hidden_count;
    head->feature_mean = allocate_doubles(feature_count);
    head->feature_std = allocate_doubles(feature_count);
    head->hidden_weights = allocate_doubles(hidden_count * feature_count);
    head->hidden_biases = allocate_doubles(hidden_count);
    head->output_weights = allocate_doubles(output_weight_count);
    head->centroid = (float *)calloc(dimension > 0 ? dimension : 1, sizeof(float));
    if (head->feature_mean == NULL || head->feature_std == NULL || head->hidden_weights == NULL
        || head->hidden_biases == NULL || head->output_weights == NULL || head->centroid == NULL) {
        head_free(head);
        return 0;
    }
    return 1;
}

const CalibrationReference *calibration_find_reference(const StandinCalibration *calibration, const char *name)
{
    size_t reference_index;

    for (reference_index = 0; reference_index < calibration->reference_count; reference_index++) {
        if (strcmp(calibration->references[reference_index].name, name) == 0) {
            return &calibration->references[reference_index];
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Features and head                                                    */
/* ------------------------------------------------------------------ */

size_t standin_feature_count(int use_exemplars)
{
    if (use_exemplars) {
        return FEATURE_COUNT_WITH_EXEMPLARS;
    }
    return FEATURE_COUNT_PLAIN;
}

static double vector_length(const float *vector, size_t dimension)
{
    double sum_of_squares = 0.0;
    size_t index;

    for (index = 0; index < dimension; index++) {
        double value = (double)vector[index];

        sum_of_squares = sum_of_squares + value * value;
    }
    return sqrt(sum_of_squares);
}

void standin_compute_features(const float *word, const float *reference, const float *centroid,
                              size_t dimension, int use_exemplars,
                              double standin_similarity, double not_similarity, double *features_out)
{
    double word_length = vector_length(word, dimension);
    double reference_length = vector_length(reference, dimension);
    double word_scale = 1.0 / (word_length > LENGTH_FLOOR ? word_length : LENGTH_FLOOR);
    double reference_scale = 1.0 / (reference_length > LENGTH_FLOOR ? reference_length : LENGTH_FLOOR);
    double cosine_total = 0.0;
    double centroid_cosine = 0.0;
    size_t block_index;

    for (block_index = 0; block_index < FEATURE_BLOCK_COUNT; block_index++) {
        size_t start = block_index * dimension / FEATURE_BLOCK_COUNT;
        size_t end = (block_index + 1) * dimension / FEATURE_BLOCK_COUNT;
        double product_sum = 0.0;
        double difference_sum = 0.0;
        size_t index;

        for (index = start; index < end; index++) {
            double unit_word = (double)word[index] * word_scale;
            double unit_reference = (double)reference[index] * reference_scale;
            double difference = unit_word - unit_reference;

            product_sum = product_sum + unit_word * unit_reference;
            if (difference < 0.0) {
                difference = -difference;
            }
            difference_sum = difference_sum + difference;
        }
        cosine_total = cosine_total + product_sum;
        features_out[1 + block_index] = product_sum;
        features_out[1 + FEATURE_BLOCK_COUNT + block_index] = difference_sum / (double)(end - start);
    }
    features_out[0] = cosine_total;
    {
        size_t index;

        for (index = 0; index < dimension; index++) {
            centroid_cosine = centroid_cosine + (double)word[index] * word_scale * (double)centroid[index];
        }
    }
    features_out[1 + 2 * FEATURE_BLOCK_COUNT] = centroid_cosine;
    features_out[2 + 2 * FEATURE_BLOCK_COUNT] = word_length;
    if (use_exemplars) {
        features_out[FEATURE_COUNT_PLAIN] = standin_similarity;
        features_out[FEATURE_COUNT_PLAIN + 1] = not_similarity;
        features_out[FEATURE_COUNT_PLAIN + 2] = standin_similarity - not_similarity;
    }
}

double head_probability(const StandinHead *head, const double *features)
{
    double logit;
    size_t feature_index;
    double *standardized = allocate_doubles(head->feature_count);

    if (standardized == NULL) {
        return 0.0;
    }
    for (feature_index = 0; feature_index < head->feature_count; feature_index++) {
        standardized[feature_index] = (features[feature_index] - head->feature_mean[feature_index])
                                      / head->feature_std[feature_index];
    }
    if (head->hidden_count == 0) {
        logit = head->output_bias;
        for (feature_index = 0; feature_index < head->feature_count; feature_index++) {
            logit = logit + head->output_weights[feature_index] * standardized[feature_index];
        }
    } else {
        size_t hidden_index;

        logit = head->output_bias;
        for (hidden_index = 0; hidden_index < head->hidden_count; hidden_index++) {
            double net = head->hidden_biases[hidden_index];

            for (feature_index = 0; feature_index < head->feature_count; feature_index++) {
                net = net + head->hidden_weights[hidden_index * head->feature_count + feature_index]
                            * standardized[feature_index];
            }
            logit = logit + head->output_weights[hidden_index] * tanh(net);
        }
    }
    free(standardized);
    return 1.0 / (1.0 + exp(-logit));
}

/* ------------------------------------------------------------------ */
/* Writing                                                              */
/* ------------------------------------------------------------------ */

static void write_double_line(FILE *file, const char *key, const double *values, size_t count)
{
    size_t index;

    fprintf(file, "%s", key);
    for (index = 0; index < count; index++) {
        fprintf(file, " %.17g", values[index]);
    }
    fprintf(file, "\n");
}

static const char *source_of(const StandinCalibration *calibration, const char *keyword)
{
    const CalibrationReference *reference = calibration_find_reference(calibration, keyword);

    if (reference == NULL) {
        return "none";
    }
    return reference->source;
}

static void write_header_comment(FILE *file, const StandinCalibration *calibration, const char *created_text)
{
    fprintf(file, "# Stand-in calibration for ROUTER, made by `./encoder standincal` on %s.\n", created_text);
    fprintf(file, "# Model: %s (%lu dimensions). Use the same model in ROUTER.\n",
            calibration->model_name, (unsigned long)calibration->dimension);
    fprintf(file, "#\n");
    fprintf(file, "# Word vector: encode prefix + sentence with the model's profile (prefix, tokenizer),\n");
    fprintf(file, "# find the word's WordPiece pieces in the sentence, and take the mean of their\n");
    fprintf(file, "# last-layer vectors (no pooling, no normalization).\n");
    fprintf(file, "# Reference vector: in [references], one per keyword or tag. It is the mean of the\n");
    fprintf(file, "# same kind of word vector for the keyword itself in a few plain template sentences\n");
    fprintf(file, "# (a tag: the mean over its member keywords' templates), so ROUTER need not rebuild it.\n");
    fprintf(file, "#\n");
    fprintf(file, "# Method A: the word stands in for KEYWORD when cosine(word, reference) > global_threshold.\n");
    fprintf(file, "# Method B: the same with the keyword's own threshold from [thresholds] (a keyword\n");
    fprintf(file, "#   not listed uses global_threshold). Each was chosen for the best F0.5 on the\n");
    fprintf(file, "#   keyword's calibration lines, then pulled toward global_threshold:\n");
    fprintf(file, "#   (n * own + prior_lines * global) / (n + prior_lines), n = the keyword's line count.\n");
    fprintf(file, "# Method C: the [head] section. Features as described in standin_calibration.h\n");
    fprintf(file, "#   (cosine, 16 block products, 16 block differences, cosine to the centroid, word\n");
    fprintf(file, "#   length, and with use_exemplars 1 three more from calibration lines of the same\n");
    fprintf(file, "#   keyword). Standardize: (x - mean) / std. With hidden_count 0:\n");
    fprintf(file, "#   p = sigmoid(output_bias + sum(output_weights * x)); otherwise\n");
    fprintf(file, "#   p = sigmoid(output_bias + sum_h output_weights[h] * tanh(hidden_biases[h] +\n");
    fprintf(file, "#   sum_f hidden_weights[h][f] * x[f])). Stand-in when p > probability_threshold.\n");
    fprintf(file, "# `recommended` names the method with the best out-of-fold F0.5 on the calibration lines.\n");
    fprintf(file, "\n");
}

int calibration_write(const StandinCalibration *calibration, const char *path, const char *created_text,
                      char *error_text, size_t error_text_size)
{
    FILE *file = fopen(path, "w");
    size_t index;

    if (file == NULL) {
        file_util_set_error(error_text, error_text_size, path, 0, "cannot write the file");
        return 0;
    }
    write_header_comment(file, calibration, created_text);
    fprintf(file, "%s %d\n", CALIBRATION_FORMAT_NAME, CALIBRATION_FORMAT_VERSION);
    fprintf(file, "model %s\n", calibration->model_name);
    fprintf(file, "dimension %lu\n", (unsigned long)calibration->dimension);
    fprintf(file, "recommended %s\n", calibration->recommended);
    fprintf(file, "global_threshold %.17g\n", calibration->global_threshold);
    fprintf(file, "prior_lines %.17g\n", calibration->prior_lines);
    fprintf(file, "\n%s\n", CALIBRATION_SECTION_THRESHOLDS);
    for (index = 0; index < calibration->keyword_count; index++) {
        const KeywordThreshold *entry = &calibration->keywords[index];

        fprintf(file, "%s\t%.17g\t%s\n", entry->keyword, entry->threshold, source_of(calibration, entry->keyword));
    }
    fprintf(file, "\n%s\n", CALIBRATION_SECTION_REFERENCES);
    for (index = 0; index < calibration->reference_count; index++) {
        const CalibrationReference *reference = &calibration->references[index];
        size_t dimension_index;

        fprintf(file, "%s\t%s\t", reference->name, reference->source);
        for (dimension_index = 0; dimension_index < calibration->dimension; dimension_index++) {
            const char *separator = dimension_index == 0 ? "" : " ";

            fprintf(file, "%s%.9g", separator, (double)reference->vector[dimension_index]);
        }
        fprintf(file, "\n");
    }
    if (calibration->has_head) {
        const StandinHead *head = &calibration->head;
        size_t output_weight_count = head->hidden_count > 0 ? head->hidden_count : head->feature_count;
        double *centroid_values = allocate_doubles(calibration->dimension);
        size_t dimension_index;

        if (centroid_values == NULL) {
            fclose(file);
            file_util_set_error(error_text, error_text_size, path, 0, "not enough memory");
            return 0;
        }
        for (dimension_index = 0; dimension_index < calibration->dimension; dimension_index++) {
            centroid_values[dimension_index] = (double)head->centroid[dimension_index];
        }
        fprintf(file, "\n%s\n", CALIBRATION_SECTION_HEAD);
        fprintf(file, "feature_count %lu\n", (unsigned long)head->feature_count);
        fprintf(file, "hidden_count %lu\n", (unsigned long)head->hidden_count);
        fprintf(file, "use_exemplars %d\n", head->use_exemplars);
        fprintf(file, "probability_threshold %.17g\n", head->probability_threshold);
        write_double_line(file, "feature_mean", head->feature_mean, head->feature_count);
        write_double_line(file, "feature_std", head->feature_std, head->feature_count);
        write_double_line(file, "hidden_weights", head->hidden_weights, head->hidden_count * head->feature_count);
        write_double_line(file, "hidden_biases", head->hidden_biases, head->hidden_count);
        write_double_line(file, "output_weights", head->output_weights, output_weight_count);
        fprintf(file, "output_bias %.17g\n", head->output_bias);
        write_double_line(file, "centroid", centroid_values, calibration->dimension);
        free(centroid_values);
    }
    if (fclose(file) != 0) {
        file_util_set_error(error_text, error_text_size, path, 0, "write failed");
        return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Reading                                                              */
/* ------------------------------------------------------------------ */

typedef enum {
    SECTION_HEADER,
    SECTION_THRESHOLDS,
    SECTION_REFERENCES,
    SECTION_HEAD
} Section;

static void copy_text(char *destination, size_t destination_size, const char *source)
{
    size_t length = strlen(source);

    if (length >= destination_size) {
        length = destination_size - 1;
    }
    memcpy(destination, source, length);
    destination[length] = '\0';
}

/* Parses exactly count numbers from text (space separated) into out. */
static int parse_numbers(const char *text, double *out, size_t count)
{
    const char *position = text;
    size_t index;

    for (index = 0; index < count; index++) {
        char *end;
        double value = strtod(position, &end);

        if (end == position) {
            return 0;
        }
        out[index] = value;
        position = end;
    }
    while (*position == ' ') {
        position = position + 1;
    }
    return *position == '\0';
}

static size_t split_tabs(char *line, char **fields, size_t max_fields)
{
    size_t count = 0;
    char *position = line;

    while (count < max_fields) {
        fields[count] = position;
        count = count + 1;
        position = strchr(position, '\t');
        if (position == NULL) {
            break;
        }
        *position = '\0';
        position = position + 1;
    }
    return count;
}

static int read_header_line(StandinCalibration *calibration, char *line, const char *path, int line_number,
                            char *error_text, size_t error_text_size)
{
    char *value = strchr(line, ' ');

    if (value == NULL) {
        file_util_set_error(error_text, error_text_size, path, line_number, "expected \"key value\"");
        return 0;
    }
    *value = '\0';
    value = value + 1;
    if (strcmp(line, CALIBRATION_FORMAT_NAME) == 0) {
        if (atoi(value) != CALIBRATION_FORMAT_VERSION) {
            file_util_set_error(error_text, error_text_size, path, line_number, "unsupported format version");
            return 0;
        }
    } else if (strcmp(line, "model") == 0) {
        copy_text(calibration->model_name, sizeof(calibration->model_name), value);
    } else if (strcmp(line, "recommended") == 0) {
        copy_text(calibration->recommended, sizeof(calibration->recommended), value);
    } else if (strcmp(line, "dimension") == 0) {
        calibration->dimension = (size_t)atol(value);
    } else if (strcmp(line, "global_threshold") == 0) {
        calibration->global_threshold = atof(value);
    } else if (strcmp(line, "prior_lines") == 0) {
        calibration->prior_lines = atof(value);
    } else {
        file_util_set_error(error_text, error_text_size, path, line_number, "unknown header key");
        return 0;
    }
    return 1;
}

static int read_threshold_line(StandinCalibration *calibration, char *line, const char *path, int line_number,
                               char *error_text, size_t error_text_size)
{
    char *fields[MAX_TOKEN_COUNT];
    size_t field_count = split_tabs(line, fields, MAX_TOKEN_COUNT);
    KeywordThreshold *entry;

    if (field_count != 3 || calibration->keyword_count >= STANDIN_MAX_KEYWORDS) {
        file_util_set_error(error_text, error_text_size, path, line_number,
                            "expected KEYWORD <TAB> threshold <TAB> reference-source");
        return 0;
    }
    entry = &calibration->keywords[calibration->keyword_count];
    copy_text(entry->keyword, sizeof(entry->keyword), fields[0]);
    entry->threshold = atof(fields[1]);
    calibration->keyword_count = calibration->keyword_count + 1;
    return 1;
}

static int read_reference_line(StandinCalibration *calibration, char *line, const char *path, int line_number,
                               char *error_text, size_t error_text_size)
{
    char *fields[MAX_TOKEN_COUNT];
    size_t field_count = split_tabs(line, fields, MAX_TOKEN_COUNT);
    CalibrationReference *reference;
    double *numbers;
    size_t index;
    int parsed;

    if (field_count != 3 || calibration->reference_count >= CALIBRATION_MAX_REFERENCES
        || calibration->dimension == 0) {
        file_util_set_error(error_text, error_text_size, path, line_number,
                            "expected KEYWORD <TAB> reference-source <TAB> numbers (after dimension)");
        return 0;
    }
    numbers = allocate_doubles(calibration->dimension);
    reference = &calibration->references[calibration->reference_count];
    reference->vector = (float *)calloc(calibration->dimension, sizeof(float));
    if (numbers == NULL || reference->vector == NULL) {
        free(numbers);
        free(reference->vector);
        reference->vector = NULL;
        file_util_set_error(error_text, error_text_size, path, line_number, "not enough memory");
        return 0;
    }
    parsed = parse_numbers(fields[2], numbers, calibration->dimension);
    if (!parsed) {
        free(numbers);
        free(reference->vector);
        reference->vector = NULL;
        file_util_set_error(error_text, error_text_size, path, line_number, "expected one number per dimension");
        return 0;
    }
    for (index = 0; index < calibration->dimension; index++) {
        reference->vector[index] = (float)numbers[index];
    }
    free(numbers);
    copy_text(reference->name, sizeof(reference->name), fields[0]);
    copy_text(reference->source, sizeof(reference->source), fields[1]);
    calibration->reference_count = calibration->reference_count + 1;
    return 1;
}

static int read_head_line(StandinCalibration *calibration, char *line, const char *path, int line_number,
                          char *error_text, size_t error_text_size)
{
    StandinHead *head = &calibration->head;
    char *value = strchr(line, ' ');
    size_t output_weight_count;
    double *target = NULL;
    size_t target_count = 0;
    const char *key = line;

    if (value == NULL) {
        value = line + strlen(line);
    } else {
        *value = '\0';
        value = value + 1;
    }
    if (strcmp(key, "feature_count") == 0) {
        head->feature_count = (size_t)atol(value);
        return 1;
    }
    if (strcmp(key, "hidden_count") == 0) {
        head->hidden_count = (size_t)atol(value);
        return head_allocate(head, head->feature_count, head->hidden_count, calibration->dimension);
    }
    if (strcmp(key, "use_exemplars") == 0) {
        head->use_exemplars = atoi(value);
        return 1;
    }
    if (strcmp(key, "probability_threshold") == 0) {
        head->probability_threshold = atof(value);
        return 1;
    }
    if (strcmp(key, "output_bias") == 0) {
        head->output_bias = atof(value);
        return 1;
    }
    if (head->feature_mean == NULL) {
        file_util_set_error(error_text, error_text_size, path, line_number,
                            "feature_count and hidden_count must come first in [head]");
        return 0;
    }
    output_weight_count = head->hidden_count > 0 ? head->hidden_count : head->feature_count;
    if (strcmp(key, "feature_mean") == 0) {
        target = head->feature_mean;
        target_count = head->feature_count;
    } else if (strcmp(key, "feature_std") == 0) {
        target = head->feature_std;
        target_count = head->feature_count;
    } else if (strcmp(key, "hidden_weights") == 0) {
        target = head->hidden_weights;
        target_count = head->hidden_count * head->feature_count;
    } else if (strcmp(key, "hidden_biases") == 0) {
        target = head->hidden_biases;
        target_count = head->hidden_count;
    } else if (strcmp(key, "output_weights") == 0) {
        target = head->output_weights;
        target_count = output_weight_count;
    } else if (strcmp(key, "centroid") == 0) {
        double *numbers = allocate_doubles(calibration->dimension);
        size_t index;
        int parsed;

        if (numbers == NULL) {
            return 0;
        }
        parsed = parse_numbers(value, numbers, calibration->dimension);
        for (index = 0; parsed && index < calibration->dimension; index++) {
            head->centroid[index] = (float)numbers[index];
        }
        free(numbers);
        if (!parsed) {
            file_util_set_error(error_text, error_text_size, path, line_number, "expected one number per dimension");
        }
        return parsed;
    } else {
        file_util_set_error(error_text, error_text_size, path, line_number, "unknown key in [head]");
        return 0;
    }
    if (!parse_numbers(value, target, target_count)) {
        file_util_set_error(error_text, error_text_size, path, line_number, "wrong number of values");
        return 0;
    }
    return 1;
}

int calibration_read(const char *path, StandinCalibration *calibration,
                     char *error_text, size_t error_text_size)
{
    char *text = file_util_read_all(path, error_text, error_text_size);
    char *line = (char *)malloc(LINE_BUFFER_SIZE);
    size_t position = 0;
    int line_number = 0;
    Section section = SECTION_HEADER;
    int ok = 1;

    calibration_init(calibration);
    if (text == NULL || line == NULL) {
        free(text);
        free(line);
        return 0;
    }
    while (ok && file_util_next_line(text, &position, line, LINE_BUFFER_SIZE)) {
        char *content = file_util_trim(line);

        line_number = line_number + 1;
        if (content[0] == '\0' || content[0] == '#') {
            continue;
        }
        if (content[0] == '[') {
            if (strcmp(content, CALIBRATION_SECTION_THRESHOLDS) == 0) {
                section = SECTION_THRESHOLDS;
            } else if (strcmp(content, CALIBRATION_SECTION_REFERENCES) == 0) {
                section = SECTION_REFERENCES;
            } else if (strcmp(content, CALIBRATION_SECTION_HEAD) == 0) {
                section = SECTION_HEAD;
                calibration->has_head = 1;
            } else {
                file_util_set_error(error_text, error_text_size, path, line_number, "unknown section");
                ok = 0;
            }
        } else if (section == SECTION_HEADER) {
            ok = read_header_line(calibration, content, path, line_number, error_text, error_text_size);
        } else if (section == SECTION_THRESHOLDS) {
            ok = read_threshold_line(calibration, content, path, line_number, error_text, error_text_size);
        } else if (section == SECTION_REFERENCES) {
            ok = read_reference_line(calibration, content, path, line_number, error_text, error_text_size);
        } else {
            ok = read_head_line(calibration, content, path, line_number, error_text, error_text_size);
        }
    }
    free(text);
    free(line);
    if (!ok) {
        calibration_free(calibration);
    }
    return ok;
}
