.PHONY: install lint test

install:
	uv sync --extra dev
	uv run pre-commit install

lint:
	uv run ruff check src tests

test:
	uv run pytest tests/ -v
