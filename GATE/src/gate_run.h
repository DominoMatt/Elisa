/* The two jobs of the gate program: training the heads and measuring the
 * headroom. gate_run.c holds the file handling, main.c only the command
 * line. Everything reads the cached vectors; no model is loaded. */
#ifndef GATE_RUN_H
#define GATE_RUN_H

#include <stddef.h>

#include "gate_headroom.h"

#define GATE_PATH_SIZE 512
#define GATE_SCRIPT_NAME "doctor"
#define GATE_GUARD_NAME "guard"
/* The crisis floor of PROBE's saved heads (chosen there by 5-fold
 * cross-validation, probe tune), so the verdicts equal PROBE's. */
#define GATE_CRISIS_FLOOR 0.15

typedef struct {
    const char *data_directory;       /* data/guard and data/doctor inside */
    const char *cache_directory;      /* NAME.store */
    const char *heads_directory;      /* NAME.doctor.head */
    const char *results_directory;    /* oof_train.txt, test_probs.txt */
    const char *profile_path;         /* models.txt */
    const char *cascade_path;         /* the cascade thresholds file */
    unsigned long epochs;
} GateOptions;

extern const char *const GATE_MODEL_NAMES[GATE_MODEL_COUNT];

void gate_default_options(GateOptions *options);

/* gate heads: trains the three heads on the training set. Returns 0 on success. */
int gate_command_heads(const GateOptions *options);

/* gate headroom: the report on the test set and on the training set with
 * 5-fold cross-validation; writes the probability files. Returns 0 on success. */
int gate_command_headroom(const GateOptions *options);

#endif
