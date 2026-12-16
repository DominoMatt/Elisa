# GATE build. Plain ANSI C (C89), standard library plus -lm.
# The sources of the encoder, the backpropagation network, the router
# (data, cache, head, crisis, tune, cascade) and PROBE's backing policy are
# copied from PROBE into src/ so this folder stands on its own. The gate_*.c
# files and main.c are GATE's own.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LIBRARIES = -lm

COPIED_SOURCES = src/wordpiece.c src/unicode_tables.c src/unicode_data.c src/utf8.c \
                 src/json.c src/safetensors.c src/tensor_ops.c src/memory_gate.c \
                 src/model_config.c src/model_profile.c src/encoder.c src/model_session.c \
                 src/network.c src/rng.c src/file_util.c \
                 src/router_data.c src/router_cache.c src/router_head.c src/router_api.c \
                 src/router_crisis.c src/router_tune.c src/router_cascade.c \
                 src/router_cascade_sim.c src/router_eval.c src/probe_backing.c
GATE_SOURCES = src/gate_headroom.c src/gate_report.c src/gate_run.c

LIBRARY_SOURCES = $(COPIED_SOURCES) $(GATE_SOURCES)
LIBRARY_HEADERS = $(wildcard src/*.h)

BUILD_DIR = build

all: gate

gate: src/main.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS)
	$(CC) $(CFLAGS) -Isrc -o $@ src/main.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_gate: tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -o $@ tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR)/test_gate_sanitized: tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -o $@ tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARIES)

test: $(BUILD_DIR)/test_gate
	./$(BUILD_DIR)/test_gate

# make check runs the same tests under the sanitizers (slower).
check: $(BUILD_DIR)/test_gate_sanitized
	./$(BUILD_DIR)/test_gate_sanitized

clean:
	rm -rf gate $(BUILD_DIR)

.PHONY: all test check clean
