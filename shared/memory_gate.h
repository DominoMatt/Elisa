/* The serial memory gate. This machine has 4 GB of RAM (about 1.8 GB
 * free), so before a model is loaded we read MemAvailable from
 * /proc/meminfo and refuse to load if too little is free. Only one model
 * is ever held in memory at a time.
 *
 * The decision logic is separate from the reading, so tests can inject a
 * reading. Default threshold: the model file's size in MB (rounded up)
 * plus 200 MB, overridable with --min-free-mb. If /proc/meminfo does not
 * exist (not Linux) the gate warns and lets the load go on. */
#ifndef MEMORY_GATE_H
#define MEMORY_GATE_H

#include <stddef.h>

#define MEMORY_GATE_MESSAGE_SIZE 320
#define MEMORY_GATE_HEADROOM_MB 200UL
#define MEMORY_GATE_MEMINFO_PATH "/proc/meminfo"
#define MEMORY_GATE_STATUS_PATH "/proc/self/status"

typedef enum {
    MEMORY_GATE_ALLOW,
    MEMORY_GATE_ALLOW_UNKNOWN,   /* no reading available: warn, continue */
    MEMORY_GATE_REFUSE
} MemoryGateDecision;

/* Finds "MemAvailable:   <n> kB" in meminfo text. Returns 1 and the value
 * in kB, or 0 when the line is missing or malformed. */
int memory_gate_parse_available_kb(const char *meminfo_text, unsigned long *available_kb);

/* Same idea for a "Name:  <n> kB" line of /proc/self/status (VmHWM). */
int memory_gate_parse_status_kb(const char *status_text, const char *name, unsigned long *value_kb);

/* The default threshold: file size rounded up to MB, plus the headroom. */
unsigned long memory_gate_default_threshold_mb(unsigned long file_size_bytes);

/* The pure decision. reading_available is 0 when /proc/meminfo could not
 * be read. Writes a one-line message for every outcome. */
MemoryGateDecision memory_gate_decide(int reading_available,
                                      unsigned long available_mb,
                                      unsigned long threshold_mb,
                                      char *message,
                                      size_t message_size);

/* Reads the real /proc/meminfo, then decides. min_free_mb 0 means use the
 * default threshold for file_size_bytes. */
MemoryGateDecision memory_gate_check(unsigned long file_size_bytes,
                                     unsigned long min_free_mb,
                                     char *message,
                                     size_t message_size);

/* Peak resident memory of this process in MB (VmHWM), or 0 if unknown. */
unsigned long memory_gate_peak_mb(void);

#endif
