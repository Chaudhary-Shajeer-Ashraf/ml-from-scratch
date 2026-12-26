.PHONY: setup format lint test docs docs-serve

setup:  ## Install dependencies and git hooks
	uv sync --locked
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
