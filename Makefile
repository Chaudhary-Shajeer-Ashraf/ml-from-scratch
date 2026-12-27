.PHONY: env setup format lint test docs docs-serve report train

ENV_NAME := ml-from-scratch

env:  ## Create the conda environment and point uv at it
	conda env create -f environment.yml
	conda env config vars set -n $(ENV_NAME) \
		UV_PROJECT_ENVIRONMENT="$$(conda run -n $(ENV_NAME) printenv CONDA_PREFIX)"

setup:  ## Install dependencies and git hooks
	uv sync --locked --inexact
	uv run pre-commit install

format:  ## Format code and apply safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## Check formatting, lint rules and types
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy

test:  ## Run tests with coverage
	uv run pytest

docs:  ## Build the docs site, failing on warnings
	uv run mkdocs build --strict

docs-serve:  ## Preview the docs at http://127.0.0.1:8000
	uv run mkdocs serve

report:  ## Re-run the notebook reports (downloads the data on first use)
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

train:  ## Train the network on MNIST (downloads 15 MB on first use, takes minutes)
	OPENBLAS_NUM_THREADS=1 uv run python scripts/train_mnist.py
