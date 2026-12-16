/* Stand-in calibration (the "standincal" command).
 *
 * Decides when a word in a sentence "stands in" for a DOCTOR keyword or tag
 * (a word set such as SAD counts as a keyword here), so that ROUTER can give
 * that word the tag for one turn. Three ways to decide are compared on the
 * held-out answer key (data/standins.txt), all calibrated only on
 * data/standins_train.txt:
 *   A  one global threshold on cosine(word, reference)
 *   B  a threshold per keyword (F-beta 0.5), shrunk toward the global one
 *   C  a small learned head on features of (word, reference); "Cx" adds
 *      features from the keyword's own calibration lines
 * The word vector and the reference vector are those of sensebench. See
 * README.md, "Stand-in calibration". */
#ifndef STANDINCAL_H
#define STANDINCAL_H

#include "model_profile.h"

typedef struct {
    const char *model_name;              /* NULL: every profile */
    const char *train_path;
    const char *standins_path;           /* the held-out test; never tuned on */
    const char *templates_path;
    const char *templates_extra_path;
    const char *results_dir;             /* calibration files go here */
    const char *cache_dir;               /* word vector caches go here */
    unsigned long min_free_mb;
    int refresh_cache;                   /* 1: ignore cached word vectors */
} StandinCalConfig;

/* Runs the calibration, one model at a time. Returns 0, or 1 on error. */
int standincal_run(const StandinCalConfig *config, const ProfileTable *profiles);

#endif
