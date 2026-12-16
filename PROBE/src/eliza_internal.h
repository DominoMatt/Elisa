/* Data structures shared by the script loader (eliza_script.c) and the
 * runtime (eliza.c). Not part of the public interface. */
#ifndef ELIZA_INTERNAL_H
#define ELIZA_INTERNAL_H

#include <stddef.h>

#include "eliza.h"

/* ---- Limits. Every buffer in the engine is sized from these. ---- */

#define ELIZA_MAX_INPUT_CHARS 512        /* longer input is cut off */
#define ELIZA_MAX_WORD_LENGTH 31         /* longer words are cut off */
#define ELIZA_WORD_BUFFER_SIZE (ELIZA_MAX_WORD_LENGTH + 1)
#define ELIZA_MAX_WORDS 64               /* words kept from one input */
#define ELIZA_MAX_TOKENS 128             /* words plus delimiters */
#define ELIZA_MAX_KEYSTACK ELIZA_MAX_WORDS
#define ELIZA_MAX_OPENING_LENGTH 256
#define ELIZA_MAX_NOTICE_LENGTH 1024
#define ELIZA_MAX_TRACE_LINE 1024
#define ELIZA_MAX_LINK_DEPTH 8           /* =links and PRE nesting */

#define ELIZA_MAX_SCRIPT_BYTES (1024 * 1024)
#define ELIZA_MAX_KEYWORDS 1024
#define ELIZA_MAX_DECOMPOSITIONS 32      /* per keyword */
#define ELIZA_MAX_REASSEMBLY_RULES 64    /* per decomposition */
#define ELIZA_MAX_PATTERN_ELEMENTS 16
#define ELIZA_MAX_ALTERNATIVES 16        /* words in a (* A B C) group */
#define ELIZA_MAX_TAGS 8                 /* per keyword */
#define ELIZA_MAX_MEMORY_RULES 16
#define ELIZA_MAX_TURN_TAGS 8            /* words tagged for one reply only */

/* ---- Constants from the 1966 paper's memory mechanism. ---- */

#define ELIZA_LIMIT_INITIAL 1            /* LIMIT before the first input */
#define ELIZA_LIMIT_MAXIMUM 4            /* LIMIT cycles 1..4 */
#define ELIZA_MEMORY_RECALL_LIMIT 4      /* a memory is spoken when LIMIT is 4 */
#define ELIZA_MEMORY_QUEUE_SIZE 8
#define ELIZA_DELIMITER_WORD "BUT"       /* paper: "but" ends a clause like a comma */
#define ELIZA_DEFAULT_REPLY "PLEASE GO ON" /* used when a script has no NONE rules */

/* ---- Words ---- */

typedef struct Word {
    char text[ELIZA_WORD_BUFFER_SIZE];
} Word;

typedef struct WordList {
    Word words[ELIZA_MAX_WORDS];
    int count;
} WordList;

/* ---- Decomposition patterns ---- */

typedef enum PatternElementKind {
    ELEMENT_ANY_WORDS,   /* 0: any number of words, including none */
    ELEMENT_EXACT_COUNT, /* n: exactly n words */
    ELEMENT_WORD_CHOICE, /* a literal word, or (* A B C) */
    ELEMENT_TAG          /* (/FAMILY): any word carrying that tag */
} PatternElementKind;

typedef struct PatternElement {
    PatternElementKind kind;
    int word_count_required;   /* ELEMENT_EXACT_COUNT */
    char **choices;            /* ELEMENT_WORD_CHOICE */
    int choice_count;
    char *tag_name;            /* ELEMENT_TAG */
} PatternElement;

typedef struct Pattern {
    PatternElement *elements;
    int element_count;
} Pattern;

/* ---- Reassembly ---- */

typedef struct ReassemblyElement {
    int is_reference;          /* 1: copy decomposed part number part_number */
    int part_number;           /* 1-based */
    char *literal_word;
} ReassemblyElement;

typedef struct ReassemblyText {
    ReassemblyElement *elements;
    int element_count;
} ReassemblyText;

typedef enum ReassemblyKind {
    RULE_TEXT,    /* ordinary reply text */
    RULE_LINK,    /* (=WHAT): use another keyword's rules on the same text */
    RULE_NEWKEY,  /* (NEWKEY): give up on this keyword, try the next one */
    RULE_PRE      /* (PRE (text) (=KEY)): rebuild the text, then use KEY's rules */
} ReassemblyKind;

struct Keyword;

typedef struct ReassemblyRule {
    ReassemblyKind kind;
    ReassemblyText text;       /* RULE_TEXT and RULE_PRE */
    char *target_name;         /* RULE_LINK and RULE_PRE */
    struct Keyword *target;    /* resolved after the whole script is read */
    int line_number;
} ReassemblyRule;

typedef struct Decomposition {
    Pattern pattern;
    ReassemblyRule *rules;
    int rule_count;
    int next_rule_index;       /* rules are used in order, then start over */
} Decomposition;

/* ---- Keywords ---- */

typedef struct Keyword {
    char *word;
    char *substitution;        /* NULL when the word is left alone */
    int rank;
    char **tags;
    int tag_count;
    Decomposition *decompositions;
    int decomposition_count;
    char *link_name;           /* whole-entry link such as (HOW (=WHAT)) */
    struct Keyword *link_target;
    int line_number;
} Keyword;

typedef struct MemoryRule {
    Pattern pattern;
    ReassemblyText text;
} MemoryRule;

/* ROUTER hook: words that carry a tag for the next reply only. */
typedef struct TurnTags {
    char words[ELIZA_MAX_TURN_TAGS][ELIZA_WORD_BUFFER_SIZE];
    char tag_names[ELIZA_MAX_TURN_TAGS][ELIZA_WORD_BUFFER_SIZE];
    int count;
} TurnTags;

struct ElizaEngine {
    char opening_line[ELIZA_MAX_OPENING_LENGTH];
    char notice[ELIZA_MAX_NOTICE_LENGTH];  /* empty when the script has none */
    Keyword **keywords;
    int keyword_count;
    Keyword *none_keyword;     /* rules used when nothing else applies */
    char *memory_keyword_name;
    Keyword *memory_keyword;
    MemoryRule *memory_rules;
    int memory_rule_count;

    int limit_counter;
    WordList memory_queue[ELIZA_MEMORY_QUEUE_SIZE];
    int memory_count;

    TurnTags turn_tags;        /* ROUTER hook: cleared after each reply */

    ElizaTraceFunction trace_function;
    void *trace_user_data;

    /* ROUTER hook: set only while eliza_respond_restricted() runs. */
    ElizaDecompositionFilter active_filter;
    void *active_filter_data;
    ElizaForcedMatch *active_match;
};

/* eliza_script.c */
void eliza_release_engine(ElizaEngine *engine);

/* eliza.c */
Keyword *eliza_find_keyword(const ElizaEngine *engine, const char *word_text);

#endif
