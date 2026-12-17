/* Conversation-flow rules for the SPOKEN reply (the cascade column).
 *
 *   no repeats    a reply spoken within the last FLOW_REPEAT_WINDOW replies is
 *                 asked for again (up to FLOW_REPEAT_RETRIES times)
 *   welcome back  the turn after a goodbye is greeted back
 *   second hello  a greeting that is not the first turn gets another greeting
 *
 * Data: data/SCRIPT/flow_replies.txt (key<TAB>text, keys welcome_back,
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
#define FLOW_TEXT_SIZE 256

typedef struct {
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
    size_t repeat_avoided;
    size_t repeat_kept;
    size_t welcome_back;
    size_t second_hello;
} ProbeFlowCounts;

/* Loads the reply texts. Never fails: a file that cannot be
 * opened leaves its part empty (off). */
void probe_flow_load(const char *data_directory, const char *script_name, ProbeFlowData *data);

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
