PYTHON ?= python
PIP ?= pip

.PHONY: install install-dev lint format test pre-commit run-data run-train run-eval

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements-dev.txt

lint:
	ruff check src tests

format:
	ruff check --fix src tests
	black src tests

test:
	pytest

pre-commit:
	pre-commit install

run-data:
	$(PYTHON) scripts/download_dataset.py --config configs/train_lora.yaml

run-train:
	$(PYTHON) scripts/run_train.py --config configs/train_lora.yaml

run-eval:
	$(PYTHON) scripts/run_eval.py --config configs/eval.yaml
