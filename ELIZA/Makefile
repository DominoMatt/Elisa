# ELIZA build. Plain ANSI C (C89), standard library only.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

ENGINE_SOURCES = src/eliza.c src/eliza_script.c src/sexpr.c src/text_util.c
ENGINE_HEADERS = src/eliza.h src/eliza_internal.h src/sexpr.h src/text_util.h

BUILD_DIR = build
TEST_BINARY = $(BUILD_DIR)/test_eliza
SANITIZED_TEST_BINARY = $(BUILD_DIR)/test_eliza_sanitized

all: eliza

eliza: src/main.c $(ENGINE_SOURCES) $(ENGINE_HEADERS)
	$(CC) $(CFLAGS) -o $@ src/main.c $(ENGINE_SOURCES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_BINARY): tests/test_eliza.c $(ENGINE_SOURCES) $(ENGINE_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_eliza.c $(ENGINE_SOURCES)

$(SANITIZED_TEST_BINARY): tests/test_eliza.c $(ENGINE_SOURCES) $(ENGINE_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -o $@ tests/test_eliza.c $(ENGINE_SOURCES)

test: $(TEST_BINARY)
	./$(TEST_BINARY)

check: $(SANITIZED_TEST_BINARY)
	./$(SANITIZED_TEST_BINARY)

clean:
	rm -rf eliza $(BUILD_DIR)

.PHONY: all test check clean
