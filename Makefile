UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  CC ?= clang
else
  CC ?= gcc
endif

CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
LDFLAGS ?= -lm -lpthread
BUILD := build
PORTABLE ?= 0

ifeq ($(PORTABLE),1)
  ARCH_DIR :=
  OPT_FLAGS := -O3 -std=c11 -ffast-math
  ASM_FLAGS :=
  CFLAGS += -DAI_PORTABLE=1
else ifeq ($(UNAME_M),x86_64)
  ARCH_DIR := src/x86_64
  OPT_FLAGS := -O3 -std=c11 -mavx2 -mfma -mf16c -ffast-math
  ASM_FLAGS :=
else ifeq ($(UNAME_M),arm64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=native
  ASM_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),aarch64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=native
  ASM_FLAGS := -march=armv8.2-a+dotprod+fp16
else
  ARCH_DIR :=
  OPT_FLAGS := -O3 -std=c11 -ffast-math
  ASM_FLAGS :=
  CFLAGS += -DAI_PORTABLE=1
endif

METAL_OBJ :=
METAL_MODEL_OBJ :=
ifeq ($(UNAME_S),Darwin)
  CFLAGS += -DAI_HAS_METAL=1
  LDFLAGS += -framework Metal -framework Foundation
  METAL_OBJ := $(BUILD)/metal_backend.o
  METAL_MODEL_OBJ := $(BUILD)/metal_model.o $(BUILD)/qwen4_metal.o $(BUILD)/server.o
endif

ifneq ($(ARCH_DIR),)
  # The nano_* files belong to the Nano engine, which has its own targets below.
  ASM_SRC := $(filter-out $(ARCH_DIR)/nano_%,$(wildcard $(ARCH_DIR)/*.S))
  ASM_OBJ := $(patsubst $(ARCH_DIR)/%.S,$(BUILD)/asm_%.o,$(ASM_SRC))
else
  ASM_SRC :=
  ASM_OBJ :=
endif
REF_OPT_SRC := $(wildcard src/ref/opt_*.c)
REF_PLAIN_SRC := $(filter-out src/ref/opt_%,$(wildcard src/ref/*.c))

REF_OPT_OBJ := $(patsubst src/ref/opt_%.c,$(BUILD)/ref_opt_%.o,$(REF_OPT_SRC))
REF_PLAIN_OBJ := $(patsubst src/ref/%.c,$(BUILD)/ref_%.o,$(REF_PLAIN_SRC))
KERNEL_OBJ := $(ASM_OBJ) $(BUILD)/cpu_dispatch.o $(REF_PLAIN_OBJ) $(REF_OPT_OBJ) $(METAL_OBJ)
MODEL_OBJ := $(BUILD)/gguf.o $(BUILD)/tokenizer.o $(BUILD)/model.o $(METAL_MODEL_OBJ)

.PHONY: all test bench bench-0.8b clean

all: $(BUILD)/mlx-asm $(BUILD)/test_dot $(BUILD)/test_kernels $(BUILD)/bench_dot $(BUILD)/bench_0_8b

$(BUILD):
	mkdir -p $(BUILD)

ifneq ($(ARCH_DIR),)
$(BUILD)/asm_%.o: $(ARCH_DIR)/%.S src/asm_macros.h | $(BUILD)
	$(CC) $(ASM_FLAGS) -Isrc -c $< -o $@
endif

$(BUILD)/cpu_dispatch.o: src/cpu_dispatch.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_opt_%.o: src/ref/opt_%.c src/kernels.h | $(BUILD)
	$(CC) $(OPT_FLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_%.o: src/ref/%.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -fno-tree-vectorize -c $< -o $@

$(BUILD)/metal_backend.o: src/metal/metal_backend.m src/kernels.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/metal_model.o: src/metal/metal_model.m src/model.h src/kernels.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/qwen4_metal.o: src/metal/qwen4_metal.m src/qwen4.h src/gguf.h src/kernels.h src/tokenizer.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/server.o: src/server.c src/qwen4.h src/web_ui.h | $(BUILD)
	$(CC) $(CFLAGS) -Wno-overlength-strings -Isrc -c $< -o $@

$(BUILD)/gguf.o: src/gguf.c src/gguf.h src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/tokenizer.o: src/tokenizer.c src/tokenizer.h src/gguf.h src/unicode_tables.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/model.o: src/model.c src/model.h src/gguf.h src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/mlx-asm: src/main.c $(KERNEL_OBJ) $(MODEL_OBJ)
	$(CC) $(CFLAGS) -Isrc $^ $(LDFLAGS) -o $@

$(BUILD)/test_dot: tests/test_dot.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_kernels: tests/test_kernels.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/bench_dot: bench/bench_dot.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/bench_0_8b: bench/bench_0_8b.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test: $(BUILD)/test_dot $(BUILD)/test_kernels
	$(BUILD)/test_dot
	$(BUILD)/test_kernels

bench: $(BUILD)/bench_dot
	$(BUILD)/bench_dot

bench-0.8b: $(BUILD)/bench_0_8b
	$(BUILD)/bench_0_8b

clean:
	rm -rf $(BUILD)

.PHONY: nano
nano: $(BUILD)/mlx-asm-nano

NANO_ASM := draw tekken long ties exp log zip sample gguf gguf_parse dispatch tekinit memory tensor_name dfselect wire tree parts generate prompt_mqa prompt chain runtime serve graph weight build_draft matrix decode_plan ctx_plan layers screen_plan gates body_plan shaders tree_plan expert_plan
NANO_SRC := src/metal/nano.m $(addprefix src/aarch64/nano_,$(addsuffix .S,$(NANO_ASM)))
.PHONY: nano-asm-sources nano-mtpbench
nano-asm-sources:
	@echo $(filter %.S,$(NANO_SRC))
nano-mtpbench:
	mkdir -p $(BUILD)
	clang -O3 -Wall -Wextra -DNANO_MTP_BENCH -framework Foundation -framework Metal $(NANO_SRC) -o $(BUILD)/nano-mtpbench
NANO_MTP_ASM := $(addprefix src/aarch64/nano_mtp_,host.S rows.S build.S) bench/nano_autoload.S
.PHONY: nano-mtp-wire nano-mtp-sources
nano-mtp-sources:
	@echo $(filter %.S,$(NANO_SRC)) $(NANO_MTP_ASM)
nano-mtp-wire:
	mkdir -p $(BUILD)
	clang -O3 -Wall -Wextra -DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP -framework Foundation -framework Metal $(NANO_SRC) $(NANO_MTP_ASM) -o $(BUILD)/nano-mtp-wire
$(BUILD)/mlx-asm-nano: $(NANO_SRC) src/gguf.h src/asm_macros.h src/metal/tekken_classes.inc $(wildcard src/aarch64/nano*.inc src/metal/nano*.inc src/metal/nano*.metal)
	mkdir -p $(BUILD)
	clang -O3 -Wall -Wextra -framework Foundation -framework Metal $(NANO_SRC) -o $@
