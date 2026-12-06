.DEFAULT_GOAL := setup

VENV := .env

ifeq ($(OS),Windows_NT)
	PYTHON ?= py -3.11
	VENV_PYTHON := $(VENV)/Scripts/python.exe
else
	PYTHON ?= python3.11
	VENV_PYTHON := $(VENV)/bin/python
endif

.PHONY: setup install run check-env

$(VENV)/pyvenv.cfg:
	$(PYTHON) -c "import sys; sys.exit('Python 3.11 is required. Install it before running make setup.') if sys.version_info[:2] != (3, 11) else None"
	$(PYTHON) -m venv $(VENV)

check-env: $(VENV)/pyvenv.cfg
	"$(VENV_PYTHON)" -c "import sys; sys.exit('The virtual environment must use Python 3.11. Rename or remove $(VENV), then run make setup again.') if sys.version_info[:2] != (3, 11) else None"

install: check-env
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

setup: install

run: check-env
	"$(VENV_PYTHON)" pipeline.py
