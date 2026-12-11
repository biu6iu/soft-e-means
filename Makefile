VENV = .venv
PYTHON = $(VENV)/bin/python
CXX = clang++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
MAX_ROWS =

.PHONY: data train lib results

data:
	$(PYTHON) analysis/prep_data.py

train: build/train

build/train: $(wildcard src/*.cpp src/*.h)
	mkdir -p build
	$(CXX) $(CXXFLAGS) src/*.cpp -o $@

lib: build/libsoftemeans.dylib

build/libsoftemeans.dylib: src/emeans.cpp src/emeans.h src/data.h src/capi.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -fPIC src/emeans.cpp src/capi.cpp -o $@
	
results: build/train
	rm -rf results/centroids results/logs results/scores.csv results/figure*.png
	$(PYTHON) analysis/eval.py $(MAX_ROWS)
	$(PYTHON) analysis/baseline.py
	$(PYTHON) analysis/plots.py
