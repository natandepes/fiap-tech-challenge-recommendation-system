.PHONY: install lint test validate

install:
	uv sync --extra dev
	uv run pre-commit install

lint:
	uv run ruff check src tests

test:
	uv run pytest tests/ -v

validate:
	uv run python scripts/validate_env.py
