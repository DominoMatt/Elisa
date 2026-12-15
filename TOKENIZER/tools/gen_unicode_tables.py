#!/usr/bin/env python3
"""Generates src/unicode_data.c, the Unicode tables the WordPiece tokenizer needs.

Usage (from the TOKENIZER folder):

    python3 tools/gen_unicode_tables.py > src/unicode_data.c

Only the Python standard library is used (unicodedata). Python is NOT part
of the tokenizer: it is only the tool that writes the table once. The C
code never needs it again until the Unicode version should change.

What is written (all of it is exactly what BERT's BertNormalizer needs):

  other ranges      code points BERT's clean_text removes: categories Cc, Cf,
                    Cs, Co and Cn (unassigned). Tab, newline and carriage
                    return are Cc too; the C code handles them first.
  punctuation       category P* (BERT also treats the ASCII symbols as
                    punctuation; the C code does that part itself).
  mark ranges       category Mn (the accents that strip_accents drops).
  lowercase runs    single-character lowercase mappings, packed as runs of
                    (first, last, stride, delta). Only characters that can
                    still be uppercase after accent stripping are listed.
  decompositions    canonical decomposition (NFD, fully recursive) of every
                    character that has one, with the Mn characters already
                    removed, since they would be dropped anyway. Hangul
                    syllables are not listed: the C code computes them.
"""

import sys
import unicodedata

LAST_CODE_POINT = 0x10FFFF
HANGUL_FIRST = 0xAC00
HANGUL_LAST = 0xD7A3
OTHER_CATEGORIES = ("Cc", "Cf", "Cs", "Co", "Cn")
ITEMS_PER_LINE = 4


def is_hangul_syllable(code_point):
    return HANGUL_FIRST <= code_point <= HANGUL_LAST


def category_of(code_point):
    return unicodedata.category(chr(code_point))


def collect_ranges(category_test):
    ranges = []
    range_first = None
    range_last = None
    for code_point in range(LAST_CODE_POINT + 1):
        if category_test(category_of(code_point)):
            if range_first is None:
                range_first = code_point
            range_last = code_point
        elif range_first is not None:
            ranges.append((range_first, range_last))
            range_first = None
    if range_first is not None:
        ranges.append((range_first, range_last))
    return ranges


def collect_decompositions():
    decompositions = {}
    for code_point in range(LAST_CODE_POINT + 1):
        if is_hangul_syllable(code_point):
            continue
        if category_of(code_point) == "Mn":
            continue
        character = chr(code_point)
        decomposed = unicodedata.normalize("NFD", character)
        if decomposed == character:
            continue
        kept = [ord(c) for c in decomposed if unicodedata.category(c) != "Mn"]
        decompositions[code_point] = kept
    return decompositions


def collect_lowercase(decompositions):
    mappings = []
    for code_point in range(LAST_CODE_POINT + 1):
        if code_point in decompositions or is_hangul_syllable(code_point):
            continue
        category = category_of(code_point)
        if category == "Mn" or category in OTHER_CATEGORIES:
            continue
        lowered = chr(code_point).lower()
        if lowered == chr(code_point):
            continue
        if len(lowered) != 1:
            # Only U+0130, which has a decomposition and is handled there.
            raise SystemExit("unexpected multi-character lowercase: %X" % code_point)
        mappings.append((code_point, ord(lowered)))
    return mappings


def pack_runs(mappings):
    runs = []
    for code_point, lowered in mappings:
        delta = lowered - code_point
        if runs:
            first, last, stride, run_delta = runs[-1]
            gap = code_point - last
            gap_is_allowed = gap == stride or (first == last and gap in (1, 2))
            if run_delta == delta and gap_is_allowed:
                runs[-1] = (first, code_point, gap, run_delta)
                continue
        runs.append((code_point, code_point, 1, delta))
    return runs


def print_items(items):
    for index in range(0, len(items), ITEMS_PER_LINE):
        line_items = items[index:index + ITEMS_PER_LINE]
        print("    " + " ".join(line_items))


def print_range_table(name, ranges):
    print("const UnicodeRange %s[] = {" % name)
    items = ["{0x%X, 0x%X}," % (first, last) for first, last in ranges]
    print_items(items)
    print("};")
    print("const size_t %s_count = %d;\n" % (name, len(ranges)))


def main():
    other_ranges = collect_ranges(lambda c: c in OTHER_CATEGORIES)
    punctuation_ranges = collect_ranges(lambda c: c.startswith("P"))
    mark_ranges = collect_ranges(lambda c: c == "Mn")
    decompositions = collect_decompositions()
    lowercase_runs = pack_runs(collect_lowercase(decompositions))

    print("/* GENERATED FILE. Do not edit by hand.")
    print(" *")
    print(" * Made by: python3 tools/gen_unicode_tables.py > src/unicode_data.c")
    print(" * From:    Python %s, unicodedata (Unicode %s), standard library only."
          % (sys.version.split()[0], unicodedata.unidata_version))
    print(" * What the tables hold and why: see the top of tools/gen_unicode_tables.py")
    print(" * and src/unicode_tables.h. To use another Unicode version, run the script")
    print(" * with a Python that ships it and rebuild. */")
    print()
    print('#include "unicode_data.h"')
    print()
    print('const char *const unicode_data_version = "%s";\n' % unicodedata.unidata_version)

    print_range_table("unicode_other_ranges", other_ranges)
    print_range_table("unicode_punctuation_ranges", punctuation_ranges)
    print_range_table("unicode_mark_ranges", mark_ranges)

    print("const UnicodeLowercaseRun unicode_lowercase_runs[] = {")
    items = ["{0x%X, 0x%X, %d, %d}," % run for run in lowercase_runs]
    print_items(items)
    print("};")
    print("const size_t unicode_lowercase_run_count = %d;\n" % len(lowercase_runs))

    pool = []
    entries = []
    for code_point in sorted(decompositions):
        replacement = decompositions[code_point]
        entries.append("{0x%X, %d, %d}," % (code_point, len(pool), len(replacement)))
        pool.extend(replacement)

    print("const UnicodeDecomposition unicode_decompositions[] = {")
    print_items(entries)
    print("};")
    print("const size_t unicode_decomposition_count = %d;\n" % len(entries))

    print("const unsigned long unicode_decomposition_pool[] = {")
    print_items(["0x%X," % value for value in pool] or ["0"])
    print("};")
    print("const size_t unicode_decomposition_pool_count = %d;" % len(pool))


main()
