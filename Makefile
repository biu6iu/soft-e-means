VENV = .venv
PYTHON = $(VENV)/bin/python
CXX = clang++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra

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
	
# tuning is not repeated here: tune.py was run once and its choice is fixed in experiment.py
results: build/libsoftemeans.dylib
	rm -f results/scores.csv results/figure*.png
	$(PYTHON) analysis/experiment.py
	$(PYTHON) analysis/plots.py
