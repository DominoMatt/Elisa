/* The labeled data of the router: the intent list (data/intents.txt) and
 * the example phrasings (data/train.txt, data/test.txt).
 *
 * intents.txt: one intent per line, four fields separated by TABs
 *     name  origin  keywords  description
 * origin is "guard" (the universal tier, data/guard/) or "script" (the
 * script's own tier, data/NAME/). ROUTER loads both folders and uses the
 * union of their intents.
 *
 * train.txt and test.txt: one example per line, three fields separated by
 * TABs
 *     intent  tag  text
 * tag is one of
 *     plain        uses a script keyword of its own intent
 *     nokey        says the same without any keyword of that intent
 *     trap         contains a script keyword that belongs to another intent
 *     adversarial  an edge case: typos, slang, caps, break attempts
 *
 * In test.txt only, the intent field may hold several labels, a|b|c: the
 * turn carries several concerns, the most central first, and any of the
 * labels counts as correct. At most ROUTER_MAX_LABELS, all known, all
 * different, and none is crisis. A training file always has one label. A line starting with # and a blank
 * line are ignored. Errors read "file:LINE: message". */
#ifndef ROUTER_DATA_H
#define ROUTER_DATA_H

#include <stddef.h>

#define ROUTER_ERROR_TEXT_SIZE 480
#define ROUTER_MAX_INTENTS 64
#define INTENT_NAME_SIZE 32
#define INTENT_KEYWORDS_SIZE 192
#define INTENT_DESCRIPTION_SIZE 384
#define NOT_FOUND_INDEX (-1)
#define ROUTER_MAX_LABELS 4

typedef enum {
    INTENT_ORIGIN_GUARD,
    INTENT_ORIGIN_SCRIPT,
    INTENT_ORIGIN_COUNT
} IntentOrigin;

typedef enum {
    EXAMPLE_TAG_PLAIN,
    EXAMPLE_TAG_NOKEY,
    EXAMPLE_TAG_TRAP,
    EXAMPLE_TAG_ADVERSARIAL,
    EXAMPLE_TAG_COUNT
} ExampleTag;

typedef struct {
    char name[INTENT_NAME_SIZE];
    IntentOrigin origin;
    char keywords[INTENT_KEYWORDS_SIZE];
    char description[INTENT_DESCRIPTION_SIZE];
} Intent;

typedef struct {
    Intent intents[ROUTER_MAX_INTENTS];
    size_t count;
} IntentTable;

typedef struct {
    size_t intent_index;                        /* the first (most central) label */
    size_t intent_indices[ROUTER_MAX_LABELS];   /* every label, the first one first */
    size_t label_count;                         /* 1 for a normal line, up to ROUTER_MAX_LABELS */
    ExampleTag tag;
    char *text;
} Example;

typedef struct {
    Example *items;
    size_t count;
} ExampleSet;

const char *intent_origin_name(IntentOrigin origin);
const char *example_tag_name(ExampleTag tag);

/* The index of the tag called name, or NOT_FOUND_INDEX. */
int example_tag_from_name(const char *name);

/* The index of the intent called name, or NOT_FOUND_INDEX. */
int intent_table_find(const IntentTable *table, const char *name);

int intent_table_parse(const char *text,
                       const char *file_name,
                       IntentTable *table,
                       char *error_text,
                       size_t error_text_size);

int intent_table_load(const char *path, IntentTable *table, char *error_text, size_t error_text_size);

/* Parses examples; every intent must be in table. allow_several_labels is 1
 * for a test set (a line may say a|b|c) and 0 for a training set (the "|" is
 * refused). On failure the set is empty and nothing needs freeing. Free a
 * good set with example_set_free. */
int example_set_parse(const char *text,
                      const char *file_name,
                      const IntentTable *table,
                      int allow_several_labels,
                      ExampleSet *set,
                      char *error_text,
                      size_t error_text_size);

int example_set_load(const char *path,
                     const IntentTable *table,
                     int allow_several_labels,
                     ExampleSet *set,
                     char *error_text,
                     size_t error_text_size);

void example_set_free(ExampleSet *set);

/* Loads the two tiers of one script: guard_path (every intent must have
 * origin guard) and script_path (every intent must have origin script).
 * The table is the guard intents followed by the script intents. An
 * intent name defined in both is an error. */
int intent_table_load_tiers(const char *guard_path,
                            const char *script_path,
                            IntentTable *table,
                            char *error_text,
                            size_t error_text_size);

/* Loads the examples of both tiers into one set: the guard examples
 * first, then the script examples. */
int example_set_load_tiers(const char *guard_path,
                           const char *script_path,
                           const IntentTable *table,
                           int allow_several_labels,
                           ExampleSet *set,
                           char *error_text,
                           size_t error_text_size);

/* 1 when predicted_index is any label of example. */
int example_label_matches(const Example *example, size_t predicted_index);

/* Builds "directory/file_name" into out. Returns 0 when it does not fit. */
int router_join_path(char *out, size_t out_size, const char *directory, const char *file_name);

#endif
