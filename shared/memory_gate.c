/* The serial memory gate. See memory_gate.h. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "memory_gate.h"

#define KB_PER_MB 1024UL
#define BYTES_PER_MB (1024UL * 1024UL)
#define MEMINFO_BUFFER_SIZE 8192
#define AVAILABLE_KEY "MemAvailable"
#define PEAK_KEY "VmHWM"

static int is_line_start(const char *text, const char *position)
{
    return position == text || position[-1] == '\n';
}

int memory_gate_parse_status_kb(const char *status_text, const char *name, unsigned long *value_kb)
{
    size_t name_length = strlen(name);
    const char *search_from = status_text;

    while (1) {
        const char *found = strstr(search_from, name);
        const char *after_name;
        char *end = NULL;
        unsigned long value;

        if (found == NULL) {
            return 0;
        }
        search_from = found + 1;
        after_name = found + name_length;
        if (!is_line_start(status_text, found) || *after_name != ':') {
            continue;
        }
        after_name = after_name + 1;
        while (*after_name == ' ' || *after_name == '\t') {
            after_name = after_name + 1;
        }
        if (*after_name < '0' || *after_name > '9') {
            return 0;
        }
        value = strtoul(after_name, &end, 10);
        while (*end == ' ' || *end == '\t') {
            end = end + 1;
        }
        if (strncmp(end, "kB", 2) != 0) {
            return 0;
        }
        *value_kb = value;
        return 1;
    }
}

int memory_gate_parse_available_kb(const char *meminfo_text, unsigned long *available_kb)
{
    return memory_gate_parse_status_kb(meminfo_text, AVAILABLE_KEY, available_kb);
}

unsigned long memory_gate_default_threshold_mb(unsigned long file_size_bytes)
{
    unsigned long file_mb = file_size_bytes / BYTES_PER_MB;

    if (file_size_bytes % BYTES_PER_MB != 0) {
        file_mb = file_mb + 1;
    }
    return file_mb + MEMORY_GATE_HEADROOM_MB;
}

MemoryGateDecision memory_gate_decide(int reading_available,
                                      unsigned long available_mb,
                                      unsigned long threshold_mb,
                                      char *message,
                                      size_t message_size)
{
    char text[MEMORY_GATE_MESSAGE_SIZE];

    if (!reading_available) {
        sprintf(text, "warning: cannot read %s (not Linux?); loading without a memory check",
                MEMORY_GATE_MEMINFO_PATH);
        strncpy(message, text, message_size - 1);
        message[message_size - 1] = '\0';
        return MEMORY_GATE_ALLOW_UNKNOWN;
    }
    if (available_mb < threshold_mb) {
        sprintf(text, "refusing to load: only %lu MB available, need at least %lu MB "
                      "(close other programs, or lower it with --min-free-mb)",
                available_mb, threshold_mb);
        strncpy(message, text, message_size - 1);
        message[message_size - 1] = '\0';
        return MEMORY_GATE_REFUSE;
    }
    sprintf(text, "memory ok: %lu MB available, need at least %lu MB", available_mb, threshold_mb);
    strncpy(message, text, message_size - 1);
    message[message_size - 1] = '\0';
    return MEMORY_GATE_ALLOW;
}

/* Reads a whole small /proc file into buffer. Returns 1 on success. */
static int read_small_file(const char *path, char *buffer, size_t buffer_size)
{
    FILE *stream = fopen(path, "r");
    size_t got;

    if (stream == NULL) {
        return 0;
    }
    got = fread(buffer, 1, buffer_size - 1, stream);
    fclose(stream);
    buffer[got] = '\0';
    return got > 0;
}

MemoryGateDecision memory_gate_check(unsigned long file_size_bytes,
                                     unsigned long min_free_mb,
                                     char *message,
                                     size_t message_size)
{
    char meminfo[MEMINFO_BUFFER_SIZE];
    unsigned long available_kb = 0;
    unsigned long threshold_mb = min_free_mb;
    int have_reading = 0;

    if (threshold_mb == 0) {
        threshold_mb = memory_gate_default_threshold_mb(file_size_bytes);
    }
    if (read_small_file(MEMORY_GATE_MEMINFO_PATH, meminfo, sizeof(meminfo))) {
        have_reading = memory_gate_parse_available_kb(meminfo, &available_kb);
    }
    return memory_gate_decide(have_reading, available_kb / KB_PER_MB, threshold_mb, message, message_size);
}

unsigned long memory_gate_peak_mb(void)
{
    char status[MEMINFO_BUFFER_SIZE];
    unsigned long peak_kb = 0;

    if (!read_small_file(MEMORY_GATE_STATUS_PATH, status, sizeof(status))) {
        return 0;
    }
    if (!memory_gate_parse_status_kb(status, PEAK_KEY, &peak_kb)) {
        return 0;
    }
    return peak_kb / KB_PER_MB;
}
