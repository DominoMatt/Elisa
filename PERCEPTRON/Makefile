# Perceptron build. Plain ANSI C (C89), standard library only.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer

ENGINE_SOURCES = src/perceptron.c src/dataset.c src/rng.c src/file_util.c
ENGINE_HEADERS = src/perceptron.h src/dataset.h src/rng.h src/file_util.h

BUILD_DIR = build
TEST_BINARY = $(BUILD_DIR)/test_perceptron
SANITIZED_TEST_BINARY = $(BUILD_DIR)/test_perceptron_sanitized

all: perceptron

perceptron: src/main.c $(ENGINE_SOURCES) $(ENGINE_HEADERS)
	$(CC) $(CFLAGS) -o $@ src/main.c $(ENGINE_SOURCES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_BINARY): tests/test_perceptron.c $(ENGINE_SOURCES) $(ENGINE_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_perceptron.c $(ENGINE_SOURCES)

$(SANITIZED_TEST_BINARY): tests/test_perceptron.c $(ENGINE_SOURCES) $(ENGINE_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -o $@ tests/test_perceptron.c $(ENGINE_SOURCES)

test: $(TEST_BINARY)
	./$(TEST_BINARY)

check: $(SANITIZED_TEST_BINARY)
	./$(SANITIZED_TEST_BINARY)

clean:
	rm -rf perceptron $(BUILD_DIR)

.PHONY: all test check clean
