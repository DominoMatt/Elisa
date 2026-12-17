# Transformer encoder build. Plain ANSI C (C89), standard library plus -lm.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LIBRARIES = -lm

TOKENIZER_SOURCES = src/wordpiece.c src/unicode_tables.c src/unicode_data.c src/utf8.c
TOKENIZER_HEADERS = src/wordpiece.h src/unicode_tables.h src/unicode_data.h src/utf8.h

LIBRARY_SOURCES = $(TOKENIZER_SOURCES) src/json.c src/safetensors.c src/tensor_ops.c \
                  src/memory_gate.c src/model_config.c src/model_profile.c src/encoder.c src/model_session.c src/sensebench.c \
                  src/rng.c src/file_util.c src/network.c src/standin_stats.c src/standin_calibration.c src/standincal.c
LIBRARY_HEADERS = $(TOKENIZER_HEADERS) src/json.h src/safetensors.h src/tensor_ops.h \
                  src/memory_gate.h src/model_config.h src/model_profile.h src/encoder.h src/model_session.h src/sensebench.h \
                  src/rng.h src/file_util.h src/network.h src/standin_stats.h src/standin_calibration.h src/standincal.h

BUILD_DIR = build
TEST_BINARY = $(BUILD_DIR)/test_encoder
SANITIZED_TEST_BINARY = $(BUILD_DIR)/test_encoder_sanitized

all: encoder

encoder: src/main.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS)
	$(CC) $(CFLAGS) -Isrc -o $@ src/main.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_BINARY): tests/test_encoder.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_encoder.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(SANITIZED_TEST_BINARY): tests/test_encoder.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -o $@ tests/test_encoder.c $(LIBRARY_SOURCES) $(LIBRARIES)

# Tests can load a real model, so they run under the shared model lock (one model in
# memory at a time, across all programs). If a chat or another run holds it, the tests
# say so and wait.
MODEL_LOCK = ../.model.lock
WITH_MODEL_LOCK = flock -n $(MODEL_LOCK) true || echo "waiting for $(MODEL_LOCK): another program has a model loaded"; flock $(MODEL_LOCK)

# make test runs every reference sentence; make check (sanitizers, much
# slower) skips the two very long ones, s29 and s30.
test: $(TEST_BINARY)
	$(WITH_MODEL_LOCK) ./$(TEST_BINARY)

check: $(SANITIZED_TEST_BINARY)
	$(WITH_MODEL_LOCK) ./$(SANITIZED_TEST_BINARY) --skip-long

clean:
	rm -rf encoder $(BUILD_DIR)

.PHONY: all test check clean
