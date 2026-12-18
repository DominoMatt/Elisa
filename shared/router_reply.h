/* From intent to reply: given a user turn and the intent (the "reading")
 * chosen to answer it, produce a reply. The first step that works wins, and
 * every result records the step and a detail for the trace:
 *
 *   1. ELIZA AS IS    the ELIZA engine runs normally; when the keyword and
 *                     pattern it used map (eliza_map.txt) to the chosen
 *                     intent, its reply is used.
 *                     Detail: "keyword MY, pattern (0 YOUR 0 (/FAMILY) 0)".
 *   2. FORCED KEYWORD the map read backwards says which (keyword, pattern)
 *                     pairs belong to the intent. ELIZA runs restricted to
 *                     those: only keywords found in the turn, only the
 *                     decompositions the map gives to this intent. "I always
 *                     wanted a dog" routed to desire gets the I rule, not
 *                     ALWAYS. Detail: "forced keyword I, pattern ...".
 *   3. STAND-IN TAG  when the intent's decomposition patterns have a slot a
 *                     word could fill, a tag (/FAMILY, /BELIEF) or a word set
 *                     with a reference row (SAD, HAPPY, EVERYONE, NOBODY; never
 *                     WANT), a word of the turn that is not already one of
 *                     them but stands in for it (STEPDAD for FAMILY, found
 *                     with DistilBERT word-in-context vectors and a threshold
 *                     per keyword, see router_standin.h) is given that tag
 *                     for this turn with eliza_set_turn_tag(), and step 2
 *                     runs again. The reply keeps the user's word. Detail:
 *                     "stand-in STEPDAD for /FAMILY (cos 0.71 > 0.70), forced
 *                     keyword MY, pattern (0 YOUR 0 (/FAMILY) 0)".
 *                     Off unless reply_context_enable_standin() was called
 *                     (and while reply_context_set_standin_enabled(0)); when
 *                     off, nothing about DistilBERT is loaded. DistilBERT is
 *                     loaded only when the turn has such a slot and a needed
 *                     word vector is not in the cache; it stays open until
 *                     reply_context_release_model() or reply_context_free().
 *                     One model at a time: route first, free the routing
 *                     model, then call router_reply.
 *   3b. GUARD SCRIPT  for a guard intent other than crisis: a second engine,
 *                     loaded from scripts/guard.txt, is forced to the keyword
 *                     named after the intent (uppercase, underscores removed:
 *                     meta_identity -> METAIDENTITY). The keyword is not in
 *                     the user's text, so the run keeps the whole input (no
 *                     delimiter rule) and only specific decomposition
 *                     patterns may answer: the catch-all (0) is excluded.
 *                     "are you chatgpt" reaches the CHATGPT pattern.
 *                     Detail: "guard keyword METAIDENTITY, pattern (...)".
 *   4. INTENT REPLY   a slot-free reply from the data files, cycled per
 *                     intent in file order. Never fails while the intent has
 *                     a reply, and every intent of the loaded tiers has one.
 *
 * Guard intents have no DOCTOR keywords, so they skip steps 1 to 3 and try
 * the guard script, then step 4 (the script's in-character reply from
 * data/NAME/replies.txt, else the guard file's default).
 * CRISIS is always and only the one fixed reply of the guard file: no other
 * step, whatever the turn says and whether or not a crisis verdict flagged
 * it. The caller passes the intent name "crisis" for a flagged turn.
 *
 * Reply files (one reply per line, intent<TAB>reply, # comments, blank lines
 * ignored; a reply is the whole second field and is never split on
 * periods):
 *   data/guard/replies.txt   the guard tier's replies, shared by every
 *                            script. Exactly one crisis line; only guard
 *                            intents.
 *   data/NAME/replies.txt    the script's replies. Its entries for a guard
 *                            intent replace the guard file's for that
 *                            intent (the script's in-character version).
 *                            crisis is not allowed here.
 * Every intent of the loaded tiers must end up with at least one reply.
 * Errors read "file:LINE: message".
 *
 * Using it (PROBE and FRANKENSTEIN copy this file, router_reply.c, and what
 * they need: router_baseline.[ch], router_data.[ch], file_util.[ch], the eliza
 * files and, for step 3, router_standin.[ch] with router_cache.[ch], the
 * encoder files and data/standin_distilbert.txt):
 *
 *     ReplyContext context;
 *     reply_context_load(&context, &table, &baseline,
 *                        "data/guard/replies.txt", "data/doctor/replies.txt",
 *                        "scripts/guard.txt", error, sizeof(error));
 *     ReplyResult result;
 *     router_reply(&context, "my stepdad yells a lot", "family", &result,
 *                  error, sizeof(error));
 *     ... result.text, reply_step_name(result.step), result.detail ...
 *     reply_context_free(&context);
 *
 * Ownership: the context owns its own ELIZA engine (created from the
 * baseline's script text), its guard-script engine, the reply tables and the cycle positions. It only
 * borrows table and baseline: both must outlive the context and must not
 * move. baseline may be NULL (a script with no ELIZA map): steps 1 to 3 are
 * then skipped. The ReplyResult belongs to the caller and holds copies.
 *
 * State: the engine and the cycle positions live in the context, so one
 * context is one conversation. Each call that is answered by step 1 or 2
 * advances ELIZA's reassembly cycling and LIMIT like a normal reply; step 1
 * also stores MEMORY as ELIZA does, step 2 never does. A step that does not
 * answer leaves the engine as it was. Step 4 advances the intent's own cycle.
 * Calling router_reply for several readings of one turn therefore advances
 * the state once per call; reply_context_reset starts again. */
#ifndef ROUTER_REPLY_H
#define ROUTER_REPLY_H

#include <stddef.h>

#include "eliza.h"
#include "router_baseline.h"
#include "router_data.h"
#include "router_standin.h"

#define REPLY_TEXT_SIZE 1024
#define REPLY_DETAIL_SIZE 256
#define REPLY_ERROR_TEXT_SIZE 480

typedef enum {
    REPLY_STEP_ELIZA,         /* 1: ELIZA as is */
    REPLY_STEP_FORCED,        /* 2: forced keyword */
    REPLY_STEP_STANDIN,       /* 3: stand-in tag, for intents with a tag or word-set slot */
    REPLY_STEP_GUARD_SCRIPT,  /* 3b: guard script, for guard intents */
    REPLY_STEP_INTENT_REPLY,  /* 4: intent reply */
    REPLY_STEP_CRISIS,        /* the fixed crisis reply */
    REPLY_STEP_COUNT
} ReplyStep;

typedef struct {
    char text[REPLY_TEXT_SIZE];
    ReplyStep step;
    char detail[REPLY_DETAIL_SIZE];   /* for the trace, plain text */
} ReplyResult;

/* The replies of one intent and where the cycle stands. */
typedef struct {
    char **texts;
    size_t count;
    size_t capacity;
    size_t next_index;
} ReplyList;

typedef struct {
    const IntentTable *table;   /* borrowed */
    const Baseline *baseline;   /* borrowed; NULL: no ELIZA steps */
    ElizaEngine *engine;        /* owned; NULL when baseline is NULL */
    ElizaEngine *guard_engine;  /* owned; the guard script; NULL: step 3b off */
    char *guard_script_text;    /* owned copy, to start a new conversation */
    ReplyList lists[ROUTER_MAX_INTENTS];
    int crisis_index;           /* NOT_FOUND_INDEX when the table has no crisis */
    StandinContext *standin;    /* owned; NULL: step 3 was never enabled */
    int standin_enabled;        /* 0 skips step 3 and loads nothing */
} ReplyContext;

/* "eliza", "forced", "standin", "guard_script", "intent_reply" or "crisis". */
const char *reply_step_name(ReplyStep step);

/* Builds a context from the text of the two reply files and of the guard
 * script (file names are for error messages only). guard_script_text may be
 * NULL to switch the guard script step off; when it is given and does not
 * load, creation fails with the engine's "file:line: ..." message. script_replies_text may be NULL for a script with
 * no replies file of its own, then the guard file must cover every guard
 * intent and the table must have no script intents. On failure returns 0
 * with a message and nothing to free. */
int reply_context_create(ReplyContext *context,
                         const IntentTable *table,
                         const Baseline *baseline,
                         const char *guard_replies_text,
                         const char *guard_file_name,
                         const char *script_replies_text,
                         const char *script_file_name,
                         const char *guard_script_text,
                         const char *guard_script_name,
                         char *error_text,
                         size_t error_text_size);

/* The same, reading the files. guard_script_path may be NULL (step 3b off). */
int reply_context_load(ReplyContext *context,
                       const IntentTable *table,
                       const Baseline *baseline,
                       const char *guard_replies_path,
                       const char *script_replies_path,
                       const char *guard_script_path,
                       char *error_text,
                       size_t error_text_size);

/* Switches step 3 on: reads the calibration file (data/standin_distilbert.txt),
 * the tokenizer and the word-vector cache (word_cache_path, or NULL for none).
 * profile is the DistilBERT profile. No model is loaded here. Returns 0 with a
 * message when something does not fit (the calibration is for another model,
 * its dimension differs, a file is missing); the context is then unchanged.
 * A second call replaces the first. min_free_mb 0 means the default memory
 * gate. */
int reply_context_enable_standin(ReplyContext *context,
                                 const char *calibration_path,
                                 const ModelProfile *profile,
                                 const char *word_cache_path,
                                 unsigned long min_free_mb,
                                 char *error_text,
                                 size_t error_text_size);

/* Turns step 3 on or off after it was enabled (no effect before). Off also
 * frees the DistilBERT session if one is open. */
void reply_context_set_standin_enabled(ReplyContext *context, int enabled);

/* Frees the DistilBERT session step 3 may have opened; call it before another
 * model is loaded. The cache and the calibration stay. */
void reply_context_release_model(ReplyContext *context);

/* A new conversation: fresh ELIZA engines (no MEMORY, cycling and LIMIT at
 * the start) and every reply cycle back at its first reply. */
int reply_context_reset(ReplyContext *context, char *error_text, size_t error_text_size);

void reply_context_free(ReplyContext *context);

/* The reply for turn_text under the intent intent_name (a name in the
 * context's table). Returns 0 with a message for an unknown intent or an
 * engine failure; otherwise fills result and returns 1. */
int router_reply(ReplyContext *context,
                 const char *turn_text,
                 const char *intent_name,
                 ReplyResult *result,
                 char *error_text,
                 size_t error_text_size);

#endif
