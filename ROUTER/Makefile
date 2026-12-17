# Router build. Plain ANSI C (C89), standard library plus -lm.
# The sources of the encoder, the backpropagation network and the ELIZA
# engine are copied into src/ so this folder stands on its own.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LIBRARIES = -lm

ENCODER_SOURCES = src/wordpiece.c src/unicode_tables.c src/unicode_data.c src/utf8.c \
                  src/json.c src/safetensors.c src/tensor_ops.c src/memory_gate.c \
                  src/model_config.c src/model_profile.c src/encoder.c src/model_session.c
ENCODER_HEADERS = src/wordpiece.h src/unicode_tables.h src/unicode_data.h src/utf8.h \
                  src/json.h src/safetensors.h src/tensor_ops.h src/memory_gate.h \
                  src/model_config.h src/model_profile.h src/encoder.h src/model_session.h

NETWORK_SOURCES = src/network.c src/rng.c src/file_util.c
NETWORK_HEADERS = src/network.h src/rng.h src/file_util.h

ELIZA_SOURCES = src/eliza.c src/eliza_script.c src/sexpr.c src/text_util.c
ELIZA_HEADERS = src/eliza.h src/eliza_internal.h src/sexpr.h src/text_util.h

ROUTER_SOURCES = src/router_data.c src/router_cache.c src/router_head.c \
                 src/router_baseline.c src/router_eval.c src/router_api.c \
                 src/router_crisis.c src/router_tune.c src/router_reply.c \
                 src/router_cascade.c src/router_cascade_sim.c src/router_standin.c
ROUTER_HEADERS = src/router_data.h src/router_cache.h src/router_head.h \
                 src/router_baseline.h src/router_eval.h src/router_api.h \
                 src/router_crisis.h src/router_tune.h src/router_reply.h \
                 src/router_cascade.h src/router_cascade_sim.h src/router_standin.h

LIBRARY_SOURCES = $(ENCODER_SOURCES) $(NETWORK_SOURCES) $(ELIZA_SOURCES) $(ROUTER_SOURCES)
LIBRARY_HEADERS = $(ENCODER_HEADERS) $(NETWORK_HEADERS) $(ELIZA_HEADERS) $(ROUTER_HEADERS)

BUILD_DIR = build
TEST_BINARY = $(BUILD_DIR)/test_router
SANITIZED_TEST_BINARY = $(BUILD_DIR)/test_router_sanitized

all: router

router: src/main.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS)
	$(CC) $(CFLAGS) -Isrc -o $@ src/main.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_BINARY): tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARIES)

# Tests can load a real model, so they run under the shared model lock (one model in
# memory at a time, across all programs). If a chat or another run holds it, the tests
# say so and wait.
MODEL_LOCK = ../.model.lock
WITH_MODEL_LOCK = flock -n $(MODEL_LOCK) true || echo "waiting for $(MODEL_LOCK): another program has a model loaded"; flock $(MODEL_LOCK)

$(SANITIZED_TEST_BINARY): tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -o $@ tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARIES)

test: $(TEST_BINARY)
	$(WITH_MODEL_LOCK) ./$(TEST_BINARY)

# make check runs the same tests under the sanitizers (slower).
check: $(SANITIZED_TEST_BINARY)
	$(WITH_MODEL_LOCK) ./$(SANITIZED_TEST_BINARY)

clean:
	rm -rf router $(BUILD_DIR)

.PHONY: all test check clean
