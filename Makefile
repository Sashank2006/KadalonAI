# KadalonAI Makefile
# One-line entry points for the most common workflows. Tab-indented by design.

.PHONY: help setup install dev install-dev test lint format type-check clean \
        train evaluate infer serve notebook-test docker-build docker-run \
        dvc-init dvc-pull dvc-push pre-commit

SHELL := /bin/bash
PYTHON ?= python
PIP ?= $(PYTHON) -m pip
PROJECT_ROOT := $(shell pwd)
CONFIG_TRAINING := configs/training_config.yaml
CONFIG_DATA := configs/data_config.yaml
CONFIG_MODEL := configs/model_config.yaml

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup:  ## Create venv and install runtime + dev deps
	bash scripts/setup_environment.sh
	$(PIP) install -r requirements-dev.txt
	pre-commit install

install:  ## Install runtime deps only
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install-dev: install  ## Install runtime + dev deps
	$(PIP) install -r requirements-dev.txt
	pre-commit install

test:  ## Run the full test suite
	$(PYTHON) -m pytest tests/ -v

test-cov:  ## Run tests with coverage
	$(PYTHON) -m pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

test-fast:  ## Skip slow/gpu/integration tests
	$(PYTHON) -m pytest tests/ -v -m "not slow and not gpu and not integration"

lint:  ## Run ruff linter
	ruff check src tests scripts

format:  ## Auto-format with black + isort + ruff
	black src tests scripts
	isort src tests scripts
	ruff check --fix src tests scripts

type-check:  ## Run mypy
	mypy src

clean:  ## Remove caches and build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov build dist *.egg-info

train:  ## Train the YOLOv8 model
	$(PYTHON) scripts/train.py --config $(CONFIG_TRAINING)

evaluate:  ## Evaluate a trained model
	$(PYTHON) scripts/evaluate.py --config $(CONFIG_TRAINING)

infer:  ## Run inference on images/1.png
	$(PYTHON) scripts/infer.py --image images/1.png --model outputs/models/best.pt

serve:  ## Start the FastAPI inference server on :8000
	$(PYTHON) scripts/serve.py --host 0.0.0.0 --port 8000

notebook-test:  ## Execute all starter notebooks in place (papermill)
	$(PYTHON) scripts/run_notebooks.py

docker-build:  ## Build the production Docker image
	docker build -t kadalonai:latest .

docker-run:  ## Run the Docker image (FastAPI server)
	docker run --rm -p 8000:8000 kadalonai:latest

dvc-init:  ## Initialize DVC in this repo
	dvc init
	dvc add data/raw data/processed outputs/models

dvc-pull:  ## Pull DVC-tracked data/artifacts
	dvc pull

dvc-push:  ## Push DVC-tracked data/artifacts
	dvc push

pre-commit:  ## Run pre-commit on all files
	pre-commit run --all-files
