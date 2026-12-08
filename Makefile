VENV = .venv
PYTHON = $(VENV)/bin/python
CXX = clang++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra

.PHONY: data train

data:
	$(PYTHON) analysis/prep_data.py

train: build/train

build/train: $(wildcard src/*.cpp src/*.h)
	mkdir -p build
	$(CXX) $(CXXFLAGS) src/*.cpp -o $@
