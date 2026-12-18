# GATE build. Plain ANSI C (C89), standard library plus -lm.
# The gate_*.c files and main.c are GATE's own; router_cascade and
# probe_backing are copies of PROBE's. The rest is in ../shared.

CC ?= gcc
CFLAGS_COMMON = -std=c89 -pedantic -Wall -Wextra -Werror
CFLAGS = $(CFLAGS_COMMON) -O2
CFLAGS_SANITIZED = $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
LIBRARIES = -lm

# Code that layers 7 and up share (see ../shared/README.md)
SHARED_DIR = ../shared

LAYER_SOURCES = $(SHARED_DIR)/wordpiece.c $(SHARED_DIR)/unicode_tables.c $(SHARED_DIR)/unicode_data.c $(SHARED_DIR)/utf8.c \
                 $(SHARED_DIR)/json.c $(SHARED_DIR)/safetensors.c $(SHARED_DIR)/tensor_ops.c $(SHARED_DIR)/memory_gate.c \
                 $(SHARED_DIR)/model_config.c $(SHARED_DIR)/model_profile.c $(SHARED_DIR)/encoder.c $(SHARED_DIR)/model_session.c \
                 $(SHARED_DIR)/network.c $(SHARED_DIR)/rng.c $(SHARED_DIR)/file_util.c \
                 $(SHARED_DIR)/router_data.c $(SHARED_DIR)/router_cache.c $(SHARED_DIR)/router_head.c $(SHARED_DIR)/router_api.c \
                 $(SHARED_DIR)/router_crisis.c $(SHARED_DIR)/router_tune.c src/router_cascade.c \
                 $(SHARED_DIR)/router_cascade_sim.c $(SHARED_DIR)/router_eval.c src/probe_backing.c
GATE_SOURCES = src/gate_headroom.c src/gate_report.c src/gate_run.c

LIBRARY_SOURCES = $(LAYER_SOURCES) $(GATE_SOURCES)
LIBRARY_HEADERS = $(wildcard src/*.h $(SHARED_DIR)/*.h)

BUILD_DIR = build

all: gate

gate: src/main.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS)
	$(CC) $(CFLAGS) -Isrc -I$(SHARED_DIR) -o $@ src/main.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_gate: tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -Isrc -I$(SHARED_DIR) -o $@ tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARIES)

$(BUILD_DIR)/test_gate_sanitized: tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARY_HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_SANITIZED) -Isrc -I$(SHARED_DIR) -o $@ tests/test_gate.c $(LIBRARY_SOURCES) $(LIBRARIES)

test: $(BUILD_DIR)/test_gate
	./$(BUILD_DIR)/test_gate

# make check runs the same tests under the sanitizers (slower).
check: $(BUILD_DIR)/test_gate_sanitized
	./$(BUILD_DIR)/test_gate_sanitized

clean:
	rm -rf gate $(BUILD_DIR)

.PHONY: all test check clean
