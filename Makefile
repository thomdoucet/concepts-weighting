.PHONY: run install help

# Default target
help:
	@echo "Available commands:"
	@echo "  make run      - Start the API server"
	@echo "  make install  - Install dependencies"

run:
	@echo "Starting API server..."
	export PYTHONPATH=$$PYTHONPATH:$$(pwd)/..; \
	/home/tdoucet/.venv/bin/python -m concept_weighting.main

install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt
