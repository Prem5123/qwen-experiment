# q4 — Qwen4-35B-A3B inference engine for Apple Silicon
CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O3 -mcpu=native -fno-math-errno -Wall -Wextra -Wno-unused-parameter
OBJCXXFLAGS ?= $(CXXFLAGS) -fobjc-arc
LDFLAGS  ?=
FRAMEWORKS ?=

BUILD := build
SRCS  := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
MMSRC := $(wildcard src/*.mm)
OBJS  := $(patsubst src/%.cpp,$(BUILD)/%.o,$(SRCS)) $(patsubst src/%.mm,$(BUILD)/%.mm.o,$(MMSRC))
TESTS := $(patsubst tests/%.cpp,$(BUILD)/tests/%,$(wildcard tests/*.cpp))
ifneq ($(MMSRC),)
FRAMEWORKS += -framework Metal -framework Foundation
endif

.PHONY: all tests clean
all: $(BUILD)/q4

$(BUILD)/q4: $(OBJS) $(BUILD)/main.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS) $(FRAMEWORKS)

$(BUILD)/%.o: src/%.cpp $(wildcard src/*.h) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.mm.o: src/%.mm $(wildcard src/*.h) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

tests: $(TESTS)

$(BUILD)/tests/%: tests/%.cpp $(OBJS) $(wildcard src/*.h) | $(BUILD)/tests
	$(CXX) $(CXXFLAGS) -Isrc $< $(OBJS) -o $@ $(LDFLAGS) $(FRAMEWORKS)

$(BUILD) $(BUILD)/tests:
	mkdir -p $@

clean:
	rm -rf $(BUILD)
