.DEFAULT_GOAL := setup

VENV := .env

ifeq ($(OS),Windows_NT)
	PYTHON ?= python
	VENV_PYTHON := $(VENV)/Scripts/python.exe
else
	PYTHON ?= python3
	VENV_PYTHON := $(VENV)/bin/python
endif

.PHONY: setup install run

$(VENV)/pyvenv.cfg:
	$(PYTHON) -m venv $(VENV)

install: $(VENV)/pyvenv.cfg
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

setup: install

run: $(VENV)/pyvenv.cfg
	"$(VENV_PYTHON)" pipeline.py