CXX      := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra
BIN_DIR  := bin

TARGETS  := $(BIN_DIR)/solver_s3 $(BIN_DIR)/solver_dna_d2 $(BIN_DIR)/solver_s2_hyper

.PHONY: all verify clean

all: $(TARGETS)

$(BIN_DIR):
	@mkdir -p $(BIN_DIR)

$(BIN_DIR)/solver_s3: src/solver_s3.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/solver_dna_d2: src/solver_dna_d2.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/solver_s2_hyper: src/solver_s2_hyper.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

verify:
	@bash scripts/verify_all.sh

clean:
	rm -rf $(BIN_DIR)
