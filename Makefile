# Stock Command Line Tools compiler only (no cmake / xcodebuild / xcrun metal).
CXX := /usr/bin/clang++
NM := /usr/bin/nm
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Isrc
DEPFLAGS = -MMD -MP
OBJCXXFLAGS := $(CXXFLAGS) -ObjC++ -fobjc-arc
LDFLAGS := -framework Metal -framework Foundation

BUILD_DIR := build
BIN := $(BUILD_DIR)/qwen4-metal
TEST_SMOKE := $(BUILD_DIR)/test_smoke
TEST_SLICE1 := $(BUILD_DIR)/test_slice1
TEST_SLICE2 := $(BUILD_DIR)/test_slice2
TEST_SLICE3 := $(BUILD_DIR)/test_slice3
TEST_SLICE4 := $(BUILD_DIR)/test_slice4
TEST_SLICE5 := $(BUILD_DIR)/test_slice5
TEST_SLICE7 := $(BUILD_DIR)/test_slice7
TEST_SLICE8 := $(BUILD_DIR)/test_slice8
TEST_SLICE9 := $(BUILD_DIR)/test_slice9
TEST_SLICE10 := $(BUILD_DIR)/test_slice10
TEST_SLICE12A := $(BUILD_DIR)/test_slice12a
TEST_SLICE12B := $(BUILD_DIR)/test_slice12b
TEST_SLICE12C := $(BUILD_DIR)/test_slice12c
TEST_SLICE13A := $(BUILD_DIR)/test_slice13a
TEST_SLICE14A := $(BUILD_DIR)/test_slice14a
TEST_SLICE15A := $(BUILD_DIR)/test_slice15a

# Plain C++ objects (no Objective-C, no framework references) and the
# Objective-C++ Metal runtime objects, kept apart so C++-only tests never need
# the Metal frameworks at link time. The local server is plain C++ but drives
# the Qwen4Engine, so it links only into binaries that carry the Metal objects.
SERVER_SRCS := src/server.cpp
CORE_SRCS := $(filter-out $(SERVER_SRCS),$(wildcard src/*.cpp))
OBJCXX_SRCS := $(filter-out src/main.mm,$(wildcard src/*.mm))
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS))
METAL_OBJS := $(patsubst src/%.mm,$(BUILD_DIR)/%.o,$(OBJCXX_SRCS))
SERVER_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(SERVER_SRCS))
ALL_OBJS := $(CORE_OBJS) $(METAL_OBJS)

NO_MMAP_OBJS := $(ALL_OBJS) $(SERVER_OBJS) $(BIN)

# Public Metal headers and every Slice 4 header must stay plain C++20 (no
# Objective-C syntax) and compile standalone.
PURE_CXX_HEADERS := dequant.hpp gguf.hpp metal_ctx.hpp metal_ops.hpp metal_shaders.hpp qwen4_model.hpp sampler.hpp \
	profiles.hpp json.hpp ui_html.hpp server.hpp tokenizer.hpp engram.hpp speculative.hpp

.PHONY: ui-ctl snap-app all app test-app test test-agent arxiv check-no-mmap check-headers clean

all: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.mm | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(BIN): src/main.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/main.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

$(TEST_SMOKE): tests/test_smoke.mm $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $< $(CORE_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE1): tests/test_slice1.cpp $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice1.d $< $(CORE_OBJS) -o $@

$(TEST_SLICE2): tests/test_slice2.mm $(ALL_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice2.d $< $(ALL_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE3): tests/test_slice3.mm $(ALL_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice3.d $< $(ALL_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE4): tests/test_slice4.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice4.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

# Reuses the Slice 3 synthetic-model fixtures (tests/test_slice3.mm is
# #included with its main renamed).
$(TEST_SLICE5): tests/test_slice5.mm tests/test_slice3.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice5.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

# Slice 7 (profiles, UI, tool calling, snapshots, prefix reuse, parallel
# Engram): reuses the Slice 3 synthetic-model fixtures the same way.
$(TEST_SLICE7): tests/test_slice7.mm tests/test_slice3.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice7.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

# Slice 8 (native F16 / NVFP4 QSA KV cache + 4-slot indexer tail ring):
# reuses the Slice 3 synthetic-model fixtures the same way.
$(TEST_SLICE8): tests/test_slice8.mm tests/test_slice3.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice8.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

# Slice 9 (--ple-gguf, --ppl, MTP nextn_predict_layers, roofline kernels):
# reuses the Slice 3 synthetic-model fixtures the same way.
$(TEST_SLICE9): tests/test_slice9.mm tests/test_slice3.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice9.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

# Slice 10 (lossless speculative decoding: zero-replay verify rollback,
# N-gram / MTP drafting): reuses the Slice 3 synthetic-model fixtures the
# same way.
$(TEST_SLICE10): tests/test_slice10.mm tests/test_slice3.mm tests/synthetic_mtp.hpp $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice10.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE12A): tests/test_slice12a.mm tests/test_slice7.mm tests/test_slice3.mm tests/synthetic_mtp.hpp $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice12a.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE12B): tests/test_slice12b.mm tests/test_slice7.mm tests/test_slice3.mm tests/synthetic_mtp.hpp $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice12b.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE12C): tests/test_slice12c.mm tests/test_slice7.mm tests/test_slice3.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice12c.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE13A): tests/test_slice13a.mm tests/test_slice7.mm tests/test_slice3.mm tests/synthetic_mtp.hpp $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice13a.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE14A): tests/test_slice14a.mm tests/test_slice3.mm $(ALL_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice14a.d $< $(ALL_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE15A): tests/test_slice15a.mm tests/test_slice7.mm tests/test_slice3.mm $(ALL_OBJS) $(SERVER_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice15a.d $< $(ALL_OBJS) $(SERVER_OBJS) $(LDFLAGS) -o $@

# Check every production object and the linked executable.
check-no-mmap: $(NO_MMAP_OBJS)
	@symbols="$$($(NM) -u $(NO_MMAP_OBJS))" || exit 1; \
	if printf '%s\n' "$$symbols" | grep -E '(^|[[:space:]])_mmap($$|[$$])'; then \
		echo "check-no-mmap: FAIL (mmap referenced)"; exit 1; fi
	@$(NM) -u $(BUILD_DIR)/engram.o | grep -qE '_pread$$' || { echo "check-no-mmap: FAIL (engram.o lacks pread)"; exit 1; }
	@$(NM) -u $(BUILD_DIR)/engram.o | grep -qE '_fcntl$$' || { echo "check-no-mmap: FAIL (engram.o lacks fcntl)"; exit 1; }
	@$(NM) -u $(BUILD_DIR)/metal_ctx.o | grep -q 'pread_exact' || { echo "check-no-mmap: FAIL (metal_ctx.o lacks pread_exact)"; exit 1; }
	@echo "check-no-mmap: PASS"

check-headers:
	@for h in $(PURE_CXX_HEADERS); do \
		printf '#include "%s"\n' $$h | $(CXX) $(CXXFLAGS) -x c++ -fsyntax-only - || \
			{ echo "check-headers: FAIL ($$h is not plain C++)"; exit 1; }; \
	done
	@echo "check-headers: PASS"

app: $(BIN)
	./app/build_app.sh

SWIFTC := /usr/bin/swiftc -swift-version 5 -target arm64-apple-macosx14.0 -O -warnings-as-errors
SNAP_SOURCES := $(filter-out app/Sources/MainApp.swift,$(wildcard app/Sources/*.swift))

$(BUILD_DIR)/mac_ui_ctl: tools/mac_ui_ctl.swift tools/WindowAudit.swift | $(BUILD_DIR)
	$(SWIFTC) $^ -o $@

$(BUILD_DIR)/genkan_snap: $(SNAP_SOURCES) app/Tests/SnapApp.swift tools/WindowAudit.swift | $(BUILD_DIR)
	$(SWIFTC) $^ -o $@

ui-ctl: $(BUILD_DIR)/mac_ui_ctl

snap-app: $(BUILD_DIR)/genkan_snap
	./$(BUILD_DIR)/genkan_snap

test-app: app $(BUILD_DIR)/mac_ui_ctl $(BUILD_DIR)/genkan_snap
	./app/build_app.sh test

test-agent:
	python3 -m unittest -v tests/test_q4m_agent.py tests/test_q4m_broker.py

arxiv:
	python3 paper/build_arxiv_bundle.py

test: $(TEST_SMOKE) $(TEST_SLICE1) $(TEST_SLICE2) $(TEST_SLICE3) $(TEST_SLICE4) $(TEST_SLICE5) $(TEST_SLICE7) $(TEST_SLICE8) \
		$(TEST_SLICE9) $(TEST_SLICE10) $(TEST_SLICE12A) $(TEST_SLICE12B) $(TEST_SLICE12C) $(TEST_SLICE13A) $(TEST_SLICE14A) $(TEST_SLICE15A) $(BIN) \
		check-no-mmap check-headers test-agent app test-app
	./$(TEST_SMOKE)
	./$(TEST_SLICE1) ./$(BIN)
	./$(TEST_SLICE2)
	./$(TEST_SLICE3) ./$(BIN)
	./$(TEST_SLICE4) ./$(BIN)
	./$(TEST_SLICE5) ./$(BIN)
	./$(TEST_SLICE7) ./$(BIN)
	./$(TEST_SLICE8) ./$(BIN)
	./$(TEST_SLICE9) ./$(BIN)
	./$(TEST_SLICE10) ./$(BIN)
	./$(TEST_SLICE12A) ./$(BIN)
	./$(TEST_SLICE12B) ./$(BIN)
	./$(TEST_SLICE12C) ./$(BIN)
	./$(TEST_SLICE13A) ./$(BIN)
	./$(TEST_SLICE14A) ./$(BIN)
	./$(TEST_SLICE15A) ./$(BIN)

clean:
	rm -rf $(BUILD_DIR)

-include $(wildcard $(BUILD_DIR)/*.d)
