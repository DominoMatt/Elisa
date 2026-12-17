/* Conversation-flow rules for the SPOKEN reply (the cascade column).
 *
 *   no repeats    a reply spoken within the last FLOW_REPEAT_WINDOW replies is
 *                 asked for again (up to FLOW_REPEAT_RETRIES times)
 *   weak goodbye  a goodbye reading below GOODBYE_SURE_BAR with no farewell cue
 *                 in the turn is answered with the cascade's next reading
 *   welcome back  the turn after a goodbye is greeted back
 *   second hello  a greeting that is not the first turn gets another greeting
 *
 * Data: data/guard/farewell_cues.txt (one cue per line, # comments) and
 * data/SCRIPT/flow_replies.txt (key<TAB>text, keys welcome_back,
 * welcome_back_prefix, hello_again). A missing file switches the part off.
 *
 * ProbeFlowData is read-only after loading. ProbeFlowState is the one spoken
 * conversation's memory; it lives in ProbeConversations and is saved and
 * restored with the rest of the conversation state. */
#ifndef PROBE_FLOW_H
#define PROBE_FLOW_H

#include <stddef.h>

#include "router_reply.h"

#define FLOW_REPEAT_WINDOW 6
#define FLOW_REPEAT_RETRIES 3
#define GOODBYE_SURE_BAR 0.90
#define FLOW_MAX_CUES 64
#define FLOW_CUE_SIZE 48
#define FLOW_TEXT_SIZE 256

typedef struct {
    char cues[FLOW_MAX_CUES][FLOW_CUE_SIZE];   /* lowercase, as written in the file */
    size_t cue_count;
    int has_welcome_back;
    int has_welcome_back_prefix;
    int has_hello_again;
    char welcome_back[FLOW_TEXT_SIZE];
    char welcome_back_prefix[FLOW_TEXT_SIZE];
    char hello_again[FLOW_TEXT_SIZE];
} ProbeFlowData;

typedef struct {
    char recent_replies[FLOW_REPEAT_WINDOW][REPLY_TEXT_SIZE];   /* oldest first */
    size_t recent_count;
    int previous_was_goodbye;
    size_t spoken_turn_count;
} ProbeFlowState;

/* How often each rule fired. A report counter: it belongs to the whole run
 * (a batch with --conversations restarts the flow state, not these) and is
 * not part of the saved conversation state. */
typedef struct {
    size_t weak_goodbye;
    size_t repeat_avoided;
    size_t repeat_kept;
    size_t welcome_back;
    size_t second_hello;
} ProbeFlowCounts;

/* Loads the cues and the reply texts. Never fails: a file that cannot be
 * opened leaves its part empty (off). */
void probe_flow_load(const char *data_directory, const char *script_name, ProbeFlowData *data);

/* 1 when the text holds a farewell cue as whole words (case and punctuation
 * do not matter; an apostrophe is part of a word). */
int probe_flow_has_farewell_cue(const ProbeFlowData *data, const char *text);

/* 1 when the reply text is one of the recent spoken replies. */
int probe_flow_reply_was_recent(const ProbeFlowState *state, const char *reply_text);

/* Adds a spoken reply to the window, dropping the oldest when it is full. */
void probe_flow_remember_reply(ProbeFlowState *state, const char *reply_text);

/* Appends "; NOTE" to the reply's detail as far as it fits. */
void probe_flow_append_detail(ReplyResult *reply, const char *note);

/* Puts prefix in front of the reply text. Returns 0 (text unchanged) when it
 * would not fit. */
int probe_flow_prefix_reply(ReplyResult *reply, const char *prefix);

#endif
