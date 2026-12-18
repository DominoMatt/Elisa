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

/* Prints prefix and message, wrapped at REPORT_SYSTEM_WIDTH columns; later lines are indented by the prefix's length. */
void report_print_wrapped(FILE *out, const char *prefix, const char *message);

/* Prints message as "[system] ...", wrapped the same way. */
void report_print_system_message(FILE *out, const char *message);

/* The cascade's path, as the line under its row: "used minilm; stopped: minilm
 * is confident (100.0%)", "used minilm+e5; stopped: e5 and minilm agree on
 * greeting", "used minilm+e5+distilbert; stopped: undecided after 3 models;
 * averaged: ..." (the pair the answer reads: never the crisis intent unless the
 * verdict is crisis), "used minilm; stopped: crisis, flagged by minilm", or
 * "used minilm; stopped: crisis (term net: 'kms')" when the term net decided. */
void report_describe_cascade_path(const ProbeTurnResult *result, char *out, size_t out_size);

/* Where the final ELIZA line came from, for the full chat view: "reading from
 * minilm (greeting 100.0%); minilm's reply 2 of 3" when the cascade stopped on
 * one model (confident, or agree: "reading from e5, agreed with minilm (...)"),
 * because its reply is then that model column's own. An undecided turn says
 * "reading averaged over minilm, e5, distilbert (...); reply 2 of 3 in the
 * cascade's own conversation"; a crisis "the fixed crisis reply". cycle_position
 * and cycle_count are those of the conversation that answered (the model's, or
 * the cascade's own). cycle_count is 0 when the position is not known (or the
 * reply did not come from an intent's reply cycle): the line then names the
 * reply step instead. */
void report_describe_reply_source(const Probe *probe,
                                  const ProbeTurnResult *result,
                                  size_t cycle_position,
                                  size_t cycle_count,
                                  char *out,
                                  size_t out_size);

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

/* The same, with the choice of printing the turn's text line ("> text").
 * A chat with a session transcript passes 0: the transcript already holds the
 * typed line, so the text would appear twice. */
void report_print_turn_echo(FILE *out,
                            const Probe *probe,
                            const BatchTurn *turn,
                            const ProbeTurnResult *result,
                            size_t turn_number,
                            int echo_text);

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
