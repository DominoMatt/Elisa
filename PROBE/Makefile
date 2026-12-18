# Probe build. Plain ANSI C (C89), standard library plus -lm.
# src/ has PROBE's own files; the encoder, the network, the ELIZA engine, the
# router and the cascade are in ../shared.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LIBRARIES = -lm

# Code that layers 7 and up share (see ../shared/README.md)
SHARED_DIR = ../shared

ENCODER_SOURCES = $(SHARED_DIR)/wordpiece.c $(SHARED_DIR)/unicode_tables.c $(SHARED_DIR)/unicode_data.c $(SHARED_DIR)/utf8.c \
                  $(SHARED_DIR)/json.c $(SHARED_DIR)/safetensors.c $(SHARED_DIR)/tensor_ops.c $(SHARED_DIR)/memory_gate.c \
                  $(SHARED_DIR)/model_config.c $(SHARED_DIR)/model_profile.c $(SHARED_DIR)/encoder.c $(SHARED_DIR)/model_session.c
ENCODER_HEADERS = $(SHARED_DIR)/wordpiece.h $(SHARED_DIR)/unicode_tables.h $(SHARED_DIR)/unicode_data.h $(SHARED_DIR)/utf8.h \
                  $(SHARED_DIR)/json.h $(SHARED_DIR)/safetensors.h $(SHARED_DIR)/tensor_ops.h $(SHARED_DIR)/memory_gate.h \
                  $(SHARED_DIR)/model_config.h $(SHARED_DIR)/model_profile.h $(SHARED_DIR)/encoder.h $(SHARED_DIR)/model_session.h

NETWORK_SOURCES = $(SHARED_DIR)/network.c $(SHARED_DIR)/rng.c $(SHARED_DIR)/file_util.c
NETWORK_HEADERS = $(SHARED_DIR)/network.h $(SHARED_DIR)/rng.h $(SHARED_DIR)/file_util.h

ELIZA_SOURCES = $(SHARED_DIR)/eliza.c $(SHARED_DIR)/eliza_script.c $(SHARED_DIR)/sexpr.c $(SHARED_DIR)/text_util.c
ELIZA_HEADERS = $(SHARED_DIR)/eliza.h $(SHARED_DIR)/eliza_internal.h $(SHARED_DIR)/sexpr.h $(SHARED_DIR)/text_util.h

ROUTER_SOURCES = $(SHARED_DIR)/router_data.c $(SHARED_DIR)/router_cache.c $(SHARED_DIR)/router_head.c \
                 $(SHARED_DIR)/router_baseline.c $(SHARED_DIR)/router_eval.c $(SHARED_DIR)/router_api.c \
                 $(SHARED_DIR)/router_crisis.c $(SHARED_DIR)/router_tune.c $(SHARED_DIR)/router_reply.c \
                 $(SHARED_DIR)/gate_cascade.c $(SHARED_DIR)/gate_cascade_sim.c $(SHARED_DIR)/router_standin.c
ROUTER_HEADERS = $(SHARED_DIR)/router_data.h $(SHARED_DIR)/router_cache.h $(SHARED_DIR)/router_head.h \
                 $(SHARED_DIR)/router_baseline.h $(SHARED_DIR)/router_eval.h $(SHARED_DIR)/router_api.h \
                 $(SHARED_DIR)/router_crisis.h $(SHARED_DIR)/router_tune.h $(SHARED_DIR)/router_reply.h \
                 $(SHARED_DIR)/gate_cascade.h $(SHARED_DIR)/gate_cascade_sim.h $(SHARED_DIR)/router_standin.h

PROBE_SOURCES = src/probe_batch.c src/probe_summary.c src/probe_core.c src/probe_report.c \
                 src/probe_chat.c src/probe_label.c src/probe_ask.c src/probe_clarify.c $(SHARED_DIR)/gate_backing.c src/probe_flow.c
PROBE_HEADERS = src/probe_batch.h src/probe_summary.h src/probe_core.h src/probe_report.h \
                 src/probe_chat.h src/probe_label.h src/probe_ask.h src/probe_clarify.h $(SHARED_DIR)/gate_backing.h src/probe_flow.h

LIBRARY_SOURCES = $(ENCODER_SOURCES) $(NETWORK_SOURCES) $(ELIZA_SOURCES) $(ROUTER_SOURCES) $(PROBE_SOURCES)
LIBRARY_HEADERS = $(ENCODER_HEADERS) $(NETWORK_HEADERS) $(ELIZA_HEADERS) $(ROUTER_HEADERS) $(PROBE_HEADERS)

BUILD_DIR = build
TEST_BINARIES = $(BUILD_DIR)/test_router $(BUILD_DIR)/test_probe
SANITIZED_TEST_BINARIES = $(BUILD_DIR)/test_router_sanitized $(BUILD_DIR)/test_probe_sanitized

all: probe

probe: src/main.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS)
	$(CC) $(CFLAGS) -Isrc -I$(SHARED_DIR) -o $@ src/main.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_router: tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -I$(SHARED_DIR) -o $@ tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR)/test_probe: tests/test_probe.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -I$(SHARED_DIR) -o $@ tests/test_probe.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR)/test_router_sanitized: tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -I$(SHARED_DIR) -o $@ tests/test_router.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR)/test_probe_sanitized: tests/test_probe.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -I$(SHARED_DIR) -o $@ tests/test_probe.c $(LIBRARY_SOURCES) $(LIBRARIES)

# Tests can load a real model, so they run under the shared model lock (one model in
# memory at a time, across all programs). If a chat or another run holds it, the tests
# say so and wait.
MODEL_LOCK = ../.model.lock
WITH_MODEL_LOCK = flock -n $(MODEL_LOCK) true || echo "waiting for $(MODEL_LOCK): another program has a model loaded"; flock $(MODEL_LOCK)

FIXTURE_DIRECTORIES = $(BUILD_DIR)/probe_fixture/cache $(BUILD_DIR)/probe_fixture/heads

test: $(TEST_BINARIES)
	mkdir -p $(FIXTURE_DIRECTORIES)
	$(WITH_MODEL_LOCK) ./$(BUILD_DIR)/test_router
	$(WITH_MODEL_LOCK) ./$(BUILD_DIR)/test_probe

# make check runs the same tests under the sanitizers (slower).
check: $(SANITIZED_TEST_BINARIES)
	mkdir -p $(FIXTURE_DIRECTORIES)
	$(WITH_MODEL_LOCK) ./$(BUILD_DIR)/test_router_sanitized
	$(WITH_MODEL_LOCK) ./$(BUILD_DIR)/test_probe_sanitized

clean:
	rm -rf probe $(BUILD_DIR)

.PHONY: all test check clean
