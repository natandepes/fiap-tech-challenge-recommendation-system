.PHONY: install lint test validate train dvc-repro docker-train

install:
	uv sync --extra dev
	uv run pre-commit install

lint:
	uv run ruff check src tests

test:
	uv run pytest tests/ -v

validate:
	uv run python scripts/validate_env.py

train:
	uv run python scripts/download_dataset.py && uv run dvc repro

dvc-repro:
	uv run dvc repro

docker-train:
	mkdir -p models data/processed
	docker compose up --build --abort-on-container-exit --exit-code-from train
	docker cp $$(docker compose ps -aq train):/app/dvc.lock ./dvc.lock
	docker cp $$(docker compose ps -aq train):/app/metrics.json ./metrics.json
