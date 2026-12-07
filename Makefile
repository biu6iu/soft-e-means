VENV = .venv
PYTHON = $(VENV)/bin/python

.PHONY: data

data:
	$(PYTHON) analysis/prep_data.py
