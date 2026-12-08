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

CORE_SRCS := $(wildcard src/*.cpp)
OBJCXX_SRCS := $(filter-out src/main.mm,$(wildcard src/*.mm))
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS)) \
             $(patsubst src/%.mm,$(BUILD_DIR)/%.o,$(OBJCXX_SRCS))

# Objects that touch the Engram tensor / GGUF files: must never import mmap.
NO_MMAP_OBJS := $(BUILD_DIR)/engram.o $(BUILD_DIR)/gguf.o

.PHONY: all test check-no-mmap clean

all: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.mm | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(BIN): src/main.mm $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/main.d $< $(CORE_OBJS) $(LDFLAGS) -o $@

$(TEST_SMOKE): tests/test_smoke.mm $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $< $(CORE_OBJS) $(LDFLAGS) -o $@

$(TEST_SLICE1): tests/test_slice1.cpp $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_slice1.d $< $(CORE_OBJS) -o $@

# Static guard for the zero-RAM Engram invariant: the GGUF parser and the
# Engram gatherer must not reference mmap, and the gatherer must use pread +
# fcntl (F_NOCACHE).
check-no-mmap: $(NO_MMAP_OBJS)
	@if $(NM) -u $(NO_MMAP_OBJS) | grep -E '^_mmap$$|[[:space:]]_mmap$$'; then \
		echo "check-no-mmap: FAIL (mmap referenced)"; exit 1; fi
	@$(NM) -u $(BUILD_DIR)/engram.o | grep -qE '_pread$$' || { echo "check-no-mmap: FAIL (engram.o lacks pread)"; exit 1; }
	@$(NM) -u $(BUILD_DIR)/engram.o | grep -qE '_fcntl$$' || { echo "check-no-mmap: FAIL (engram.o lacks fcntl)"; exit 1; }
	@echo "check-no-mmap: PASS"

test: $(TEST_SMOKE) $(TEST_SLICE1) $(BIN) check-no-mmap
	./$(TEST_SMOKE)
	./$(TEST_SLICE1) ./$(BIN)

clean:
	rm -rf $(BUILD_DIR)

-include $(wildcard $(BUILD_DIR)/*.d)
