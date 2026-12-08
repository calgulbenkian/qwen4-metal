CXX := clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Isrc
OBJCXXFLAGS := $(CXXFLAGS) -ObjC++ -fobjc-arc
LDFLAGS := -framework Metal -framework Foundation

BUILD_DIR := build
BIN := $(BUILD_DIR)/qwen4-metal
TEST_SMOKE := $(BUILD_DIR)/test_smoke

CORE_SRCS := $(wildcard src/*.cpp)
OBJCXX_SRCS := $(filter-out src/main.mm,$(wildcard src/*.mm))
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS)) \
             $(patsubst src/%.mm,$(BUILD_DIR)/%.o,$(OBJCXX_SRCS))

.PHONY: all test clean

all: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.mm | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BIN): src/main.mm $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $< $(CORE_OBJS) $(LDFLAGS) -o $@

$(TEST_SMOKE): tests/test_smoke.mm $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) $< $(CORE_OBJS) $(LDFLAGS) -o $@

test: $(TEST_SMOKE)
	./$(TEST_SMOKE)

clean:
	rm -rf $(BUILD_DIR)
