# ELIZA (DOCTOR)

A re-creation of Joseph Weizenbaum's ELIZA (1966) in plain ANSI C (C89),
standard library only. ELIZA is a pattern-matching chatbot: it finds a
keyword in what you type, rewrites your sentence with a template, and
answers. With the DOCTOR script it plays a Rogerian psychotherapist.

The engine (`src/`) knows nothing about psychotherapy. Everything it says
comes from a script file, so new personalities need no C code.

Reference: J. Weizenbaum, "ELIZA - A Computer Program for the Study of
Natural Language Communication Between Man and Machine", CACM 9(1),
January 1966.

## Build and run

    make            # builds ./eliza
    make test       # builds and runs tests/test_eliza.c
    make check      # the same tests under AddressSanitizer + UBSan
    make clean

    ./eliza                      # DOCTOR script (scripts/doctor.txt)
    ./eliza -s other.txt         # another script (also --script PATH)
    ./eliza -t                   # show how each reply was made (--trace)

Type `bye`, `goodbye` or `quit` (or press Ctrl-D) to leave. Run it from the
project root so the default script path resolves.

A script can declare a notice (see "Script file format"). `scripts/doctor.txt`
does: this is a 1966 demonstration program, not a doctor or a therapist;
nothing it says is advice; consult a qualified professional; and, if you
are in danger, contact your local emergency number or find a crisis line at
findahelpline.com. `src/main.c` prints it before the opening line as a
system message (`[system] ...`, word-wrapped at 72 columns, in the case it
was written, so it cannot be mistaken for ELIZA's voice), also with
`--trace`. A script without a notice shows nothing extra. The notice lives
in the script, so it travels with `doctor.txt` into every program that
runs it.

## --trace

Before each reply, lines starting with `  [trace]` show: the input, the
text after substitutions, the keystack with ranks, the keyword being
tried, the decomposition pattern that matched and its numbered parts, the
reassembly rule used (`rule 2 of 4`), and any link, NEWKEY, PRE or memory
step.

## The algorithm in plain words

1. **Split the input.** Uppercase it, split it into words. Letters, digits
   and apostrophes inside words (DON'T) make words. `. , ? ! ; :` and the
   word `BUT` are *delimiters* (the paper names comma, period and BUT; the
   other marks are an addition for modern typing).
2. **Scan left to right.** Each word found in the script is replaced by its
   substitution (`MY = YOUR`, `I = YOU`, `AM = ARE`, ...). Words that have
   rules are keywords and go on the *keystack*, highest rank first; among
   equal ranks the one found first stays on top. At a delimiter: if a
   keyword was already found, the rest of the input is ignored; otherwise
   the text so far is thrown away and scanning goes on.
3. **Take the top keyword** and try its decomposition patterns in order
   against the substituted text. Pattern parts: `0` = any number of words
   (also none), a positive number `n` = exactly n words, a word = that
   word, `(* A B)` = any one of these words, `(/TAG)` = any word tagged
   with TAG.
4. **Reassemble.** The first pattern that fits supplies the next of its
   reply rules; rules are used *in order* and then start over. A reply
   refers to matched parts by number: `(4)` is the 4th part. Special rules:
   `(=KEY)` use another keyword's rules on the same text, `(NEWKEY)` give
   up on this keyword and try the next one on the stack, and
   `(PRE (text) (=KEY))` build new text first, then let KEY's rules answer
   *that*.
5. **Memory.** When the memory keyword (MY in DOCTOR) is answered, one of
   the script's memory rules (picked by hashing the last word) is applied
   to the text and the result is queued. A counter LIMIT cycles 1, 2, 3, 4
   with every input. When no keyword gives a reply and LIMIT is 4, the
   oldest queued memory is spoken; otherwise the NONE rules answer.

Choices where the paper is silent (the hash function, the queue size of 8,
the extra delimiters) are named constants at the top of `src/eliza.c` and
`src/eliza_internal.h`.

## Script file format

A script is parenthesized text. A `;` starts a comment that runs to the end
of the line. Case does not matter.

    (NOTICE Not a doctor. Please consult a professional.)   optional, before the opening line
    (HOW DO YOU DO.  PLEASE TELL ME YOUR PROBLEM)   first other list: the opening line
    START                                            optional marker, ignored

    (WORD = SUBST RANK rule ...)    keyword entry; "= SUBST" and RANK are optional
    (WORD DLIST(/TAG1 TAG2))        gives WORD tags (usable as (/TAG1) in patterns)
    (WORD (=OTHER))                 WORD uses OTHER's rules

    (MY = YOUR 2
      ((0 YOUR 0 (/FAMILY) 0)       a decomposition pattern ...
       (TELL ME MORE ABOUT YOUR FAMILY)   ... followed by its reply rules
       (WHO ELSE IN YOUR FAMILY (5)))
      ((0)
       (NEWKEY)))

    (MEMORY MY                       memory rules for keyword MY:
      (0 YOUR 0 = LETS DISCUSS FURTHER WHY YOUR 3))   pattern = text, bare numbers are parts

    (NONE ((0) (PLEASE GO ON) ...))  replies when nothing else applies

Details:

- `(NOTICE text ...)` is an optional message that programs show first, as a
  system message, read with `eliza_notice()`. It must come before the
  opening line (keyword entries always come after it, so a keyword named
  `NOTICE` is still possible). The text is copied from the script as
  written, so case and punctuation survive; runs of spaces and line breaks
  become one space, so it can be wrapped over several lines. Only one is
  allowed, it holds plain text (no nested lists), and it is limited to
  `ELIZA_MAX_NOTICE_LENGTH` characters. A misplaced, second, nested or
  over-long NOTICE is a load error. It is kept apart from the opening line
  on purpose: the opening line stays word for word as Weizenbaum printed it
  (the 1966 transcript test checks it), and the notice is modern text that
  must not be taken for ELIZA's own voice.
- Patterns match the text *after* substitution, so the rules of the entry
  `I = YOU` talk about `YOU`.
- Reply rules: plain words are copied, `(n)` copies part n. Rules may be
  `(=KEY)`, `(NEWKEY)` or `(PRE (text) (=KEY))`.
- An entry with no rules and no link (such as `ME = YOU` or a tag-only
  entry) only substitutes or tags; it never becomes a keyword.
- `NONE` and `MEMORY` are reserved names, so typing "none" is harmless.
- Parse errors are reported as `file:line: what was expected` and the
  program exits with status 1.
- Limits (words per input, rules per keyword, ...) are `#define`s in
  `src/eliza_internal.h`; input beyond them is truncated, scripts beyond
  them are rejected with an error.

## Writing a new script

1. Copy `scripts/doctor.txt` or start from an opening line plus a `NONE`
   entry.
2. Add keywords from the most to the least specific; give important ones a
   higher rank.
3. End each keyword's decompositions with a catch-all `((0) ...)` so it
   always has an answer; use `(NEWKEY)` there to defer to a lower keyword.
4. Run `./eliza -s your_script.txt -t` and read the trace to see which
   pattern and rule fired.

## Layout

    src/eliza.h            public API
    src/eliza.c            scan, match, reassemble, memory
    src/eliza_script.c     script loading and validation
    src/eliza_internal.h   data structures and limits
    src/sexpr.[ch]         reader for the parenthesized syntax
    src/text_util.[ch]     bounded string builder, helpers
    src/main.c             command line chat
    scripts/doctor.txt     the DOCTOR script
    tests/test_eliza.c     tests, including the 1966 conversation
