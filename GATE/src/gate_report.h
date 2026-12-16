/* Printing the headroom report, and writing the per-turn probabilities that
 * a gate will train on.
 *
 * Probability file format (results/oof_train.txt and results/test_probs.txt),
 * plain text, one turn per line, fields separated by TABs:
 *
 *   lines starting with "#" are the header:
 *     # gate-probs 1
 *     # kind: oof_train | test
 *     # models: minilm e5 distilbert
 *     # classes: <the class names, space separated, in column order>
 *     # fields: index fold labels tag flags probs_minilm probs_e5 probs_distilbert text
 *
 *   index   the turn's position in its set (guard turns first, then script turns)
 *   fold    the cross-validation fold the turn was held out in (0-4) for
 *           oof_train; -1 for the test set. The probabilities of an oof_train
 *           turn come from heads that did NOT train on it.
 *   labels  the turn's labels (class names joined with "|", the central one first)
 *   tag     plain, nokey, trap or adversarial
 *   flags   three characters, one per model in the order above: 1 when that
 *           model's crisis verdict flags the turn (top pick, floor or term net), else 0
 *   probs_X the class probabilities of model X, one number per class in
 *           header order, separated by single spaces (%.9g)
 *   text    the turn's text (it never contains a TAB)
 *
 * A gate must be trained only on oof_train.txt, never on probabilities from
 * heads that saw the turn. */
#ifndef GATE_REPORT_H
#define GATE_REPORT_H

#include <stdio.h>

#include "gate_headroom.h"

#define GATE_PROBS_FORMAT_NAME "gate-probs"
#define GATE_PROBS_FORMAT_VERSION 1
#define GATE_PROBS_KIND_OOF "oof_train"
#define GATE_PROBS_KIND_TEST "test"
#define GATE_NO_FOLD (-1)

/* Prints the headroom tables. title names the set ("test set", ...). */
void gate_report_print(FILE *out,
                       const char *title,
                       const char *const *model_names,
                       const IntentTable *table,
                       const GateHeadroom *report);

/* Writes the probability file. fold_of may be NULL (every fold is
 * GATE_NO_FOLD). */
void gate_report_write_probabilities(FILE *out,
                                     const char *kind,
                                     const char *const *model_names,
                                     const IntentTable *table,
                                     const ExampleSet *set,
                                     const GateModelOutputs *outputs,
                                     const size_t *fold_of);

#endif
