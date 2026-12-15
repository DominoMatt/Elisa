# Backpropagation build. Plain ANSI C (C89), standard library only (plus libm).

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LDLIBS = -lm

ENGINE_SOURCES = src/network.c src/dataset.c src/rng.c src/file_util.c
ENGINE_HEADERS = src/network.h src/dataset.h src/rng.h src/file_util.h
REPORT_SOURCES = src/report.c
REPORT_HEADERS = src/report.h

BUILD_DIR = build
TEST_BINARY = $(BUILD_DIR)/test_backprop
SANITIZED_TEST_BINARY = $(BUILD_DIR)/test_backprop_sanitized

all: backprop

backprop: src/main.c $(ENGINE_SOURCES) $(ENGINE_HEADERS) $(REPORT_SOURCES) $(REPORT_HEADERS)
	$(CC) $(CFLAGS) -o $@ src/main.c $(ENGINE_SOURCES) $(REPORT_SOURCES) $(LDLIBS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_BINARY): tests/test_backprop.c $(ENGINE_SOURCES) $(ENGINE_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_backprop.c $(ENGINE_SOURCES) $(LDLIBS)

$(SANITIZED_TEST_BINARY): tests/test_backprop.c $(ENGINE_SOURCES) $(ENGINE_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -o $@ tests/test_backprop.c $(ENGINE_SOURCES) $(LDLIBS)

test: $(TEST_BINARY)
	./$(TEST_BINARY)

check: $(SANITIZED_TEST_BINARY)
	./$(SANITIZED_TEST_BINARY)

clean:
	rm -rf backprop $(BUILD_DIR)

.PHONY: all test check clean
