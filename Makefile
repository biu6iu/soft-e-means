VENV = .venv
PYTHON = $(VENV)/bin/python
CXX = clang++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
SEEDS = 1 2 3
TS = 1 2 3 5 10
TAU_SCALE = 0.1
# empty means the full training set
MAX_ROWS =

.PHONY: data train results

data:
	$(PYTHON) analysis/prep_data.py

train: build/train

build/train: $(wildcard src/*.cpp src/*.h)
	mkdir -p build
	$(CXX) $(CXXFLAGS) src/*.cpp -o $@
	
results: build/train
	rm -rf results
	for seed in $(SEEDS); do \
		for T in $(TS); do \
			./build/train 0 $$T $$seed $(MAX_ROWS) || exit 1; \
			./build/train $(TAU_SCALE) $$T $$seed $(MAX_ROWS) || exit 1; \
		done; \
	done
	$(PYTHON) analysis/baseline.py
	$(PYTHON) analysis/plots.py
