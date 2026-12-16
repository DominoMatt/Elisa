/* ELIZA engine: public interface.
 *
 * The engine knows nothing about any particular personality. Everything
 * it says comes from a script file (see README.md and scripts/doctor.txt).
 */
#ifndef ELIZA_H
#define ELIZA_H

#include <stddef.h>

typedef struct ElizaEngine ElizaEngine;

/* Called once per trace line while eliza_respond() works. The line has
 * no newline and no prefix. */
typedef void (*ElizaTraceFunction)(const char *trace_line, void *user_data);

/* Recommended size for the error text passed to the load functions. */
#define ELIZA_ERROR_TEXT_SIZE 256

/* Loads and parses a script file. On failure returns NULL and writes a
 * message of the form "file:line: what was expected" into error_text. */
ElizaEngine *eliza_load_script(const char *script_path,
                               char *error_text,
                               size_t error_text_size);

/* Same, but the script is already in memory. script_name is only used
 * in error messages. */
ElizaEngine *eliza_load_script_from_string(const char *script_text,
                                           const char *script_name,
                                           char *error_text,
                                           size_t error_text_size);

/* Pass NULL to switch tracing off. */
void eliza_set_trace(ElizaEngine *engine,
                     ElizaTraceFunction trace_function,
                     void *user_data);

/* The script's first line, e.g. "HOW DO YOU DO.  PLEASE TELL ME YOUR PROBLEM". */
const char *eliza_opening_line(const ElizaEngine *engine);

/* The script's notice, declared with (NOTICE text ...) before the opening
 * line: a message the program should show first, as a system message
 * and not as ELIZA's own voice. Case and punctuation are as written in the
 * script. Returns an empty string when the script has no notice. */
const char *eliza_notice(const ElizaEngine *engine);

/* Produces one reply (uppercase, no end punctuation added) for one line
 * of user input. Over-long input is truncated, never rejected.
 * Returns 1 on success, 0 when the output buffer is unusable. */
int eliza_respond(ElizaEngine *engine,
                  const char *input,
                  char *output,
                  size_t output_size);

void eliza_free(ElizaEngine *engine);

#endif
