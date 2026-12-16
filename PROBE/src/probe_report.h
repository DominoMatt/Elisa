/* The text of a batch run: the script's notice, one block per turn, and a
 * summary. Written to any FILE, so `probe batch` prints it to the screen and
 * to --out FILE with the same code.
 *
 *   [system] the DOCTOR notice
 *
 *   probe batch FILE: N turns, L labeled, script doctor, step 3 on
 *
 *   #7  labels: family|desire  tag: nokey
 *   > my stepdad yells a lot
 *     eliza      none                   miss  [1966]  no keyword ...
 *                reply: PLEASE GO ON
 *     minilm     family        91.2%    OK    [standin] stand-in STEPDAD ...
 *                reply: TELL ME MORE ABOUT YOUR FAMILY
 *     ...
 *     cascade    family        91.2%    OK    [forced] ...
 *                used minilm, stopped: confident (...)
 *                reply: ...
 *
 *   summary: time and peak RAM per model, accuracy per column (overall and
 *   per tag), top pick only, the most frequent wrong pairs.
 *
 * A column that flags a crisis shows the crisis intent and the one fixed
 * reply, and nothing else. */
#ifndef PROBE_REPORT_H
#define PROBE_REPORT_H

#include <stdio.h>

#include "probe_batch.h"
#include "probe_core.h"
#include "probe_summary.h"

#define REPORT_CONFUSIONS_SHOWN 5
#define REPORT_SYSTEM_PREFIX "[system] "
#define REPORT_SYSTEM_WIDTH 72

/* Prints message as "[system] ...", wrapped at REPORT_SYSTEM_WIDTH columns. */
void report_print_system_message(FILE *out, const char *message);

/* Counts every labeled turn into summary (which the caller initialized with
 * summary_init for the probe's intent count). */
void report_build_summary(const Probe *probe,
                          const BatchTurnSet *turns,
                          const ProbeTurnResult *results,
                          ProbeSummary *summary);

void report_print_turn(FILE *out,
                       const Probe *probe,
                       const BatchTurn *turn,
                       const ProbeTurnResult *result,
                       size_t turn_number);

/* One line after an interactive turn: the time of each model's phase and
 * whether it had to load ("cached" = every vector was in the store), then
 * the replies phase. */
void report_print_turn_timing(FILE *out, const ProbeStats *stats, int use_standin);

void report_print_summary(FILE *out,
                          const Probe *probe,
                          const BatchTurnSet *turns,
                          const ProbeStats *stats,
                          const ProbeSummary *summary,
                          int use_standin);

/* The whole report: notice, header, every turn, summary. */
void report_print_batch(FILE *out,
                        const Probe *probe,
                        const char *batch_file_name,
                        const BatchTurnSet *turns,
                        const ProbeTurnResult *results,
                        const ProbeStats *stats,
                        const ProbeSummary *summary,
                        int use_standin);

#endif
