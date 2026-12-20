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

#include "probe_summary.h"
#include "turn_display.h"
#include "turn_engine.h"

#define REPORT_CONFUSIONS_SHOWN 5
/* Counts every labeled turn into summary (which the caller initialized with
 * summary_init for the probe's intent count). */
void report_build_summary(const Probe *probe,
                          const BatchTurnSet *turns,
                          const ProbeTurnResult *results,
                          ProbeSummary *summary);

void report_print_summary(FILE *out,
                          const Probe *probe,
                          const BatchTurnSet *turns,
                          const ProbeStats *stats,
                          const ProbeSummary *summary,
                          int use_standin);

/* The conversation flow of a batch, counted on the spoken (cascade) replies. */
typedef struct {
    size_t turns;
    size_t conversations;        /* 1 when the whole file is one conversation */
    int by_tag;                  /* 1: --conversations, a tag change starts a conversation */
    size_t repeated_replies;     /* turns whose reply equals an earlier one of the same conversation; crisis replies excluded */
    size_t mid_goodbyes;         /* goodbye readings not on the last turn of their conversation */
    size_t mid_goodbyes_against_label;   /* of those, turns with a label that does not include goodbye (false goodbyes) */
    size_t generic_replies;      /* ELIZA's NONE rules or memory: no keyword */
    ProbeFlowCounts rules;       /* how often each flow rule fired */
} ProbeFlowReport;

/* conversation_starts has turns->count flags (batch_turns_find_conversation_starts;
 * with by_tag 0 pass flags that are 1 only for the first turn). rules is the
 * conversations' flow_counts. */
void report_build_flow(const Probe *probe,
                       const BatchTurnSet *turns,
                       const ProbeTurnResult *results,
                       const int *conversation_starts,
                       int by_tag,
                       const ProbeFlowCounts *rules,
                       ProbeFlowReport *flow);

/* The "flow" block, printed after the summary. */
void report_print_flow(FILE *out, const ProbeFlowReport *flow);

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
