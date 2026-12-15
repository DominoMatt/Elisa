# WordPiece tokenizer build. Plain ANSI C (C89), standard library only.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

LIBRARY_SOURCES = src/wordpiece.c src/unicode_tables.c src/unicode_data.c src/utf8.c
LIBRARY_HEADERS = src/wordpiece.h src/unicode_tables.h src/unicode_data.h src/utf8.h

BUILD_DIR = build
TEST_BINARY = $(BUILD_DIR)/test_tokenizer
SANITIZED_TEST_BINARY = $(BUILD_DIR)/test_tokenizer_sanitized

all: tokenizer

tokenizer: src/main.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS)
	$(CC) $(CFLAGS) -o $@ src/main.c $(LIBRARY_SOURCES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_BINARY): tests/test_tokenizer.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_tokenizer.c $(LIBRARY_SOURCES)

$(SANITIZED_TEST_BINARY): tests/test_tokenizer.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -o $@ tests/test_tokenizer.c $(LIBRARY_SOURCES)

test: $(TEST_BINARY)
	./$(TEST_BINARY)

check: $(SANITIZED_TEST_BINARY)
	./$(SANITIZED_TEST_BINARY)

clean:
	rm -rf tokenizer $(BUILD_DIR)

.PHONY: all test check clean
