.PHONY: install lint test validate train dvc-repro docker-train promote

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
	train_cid=$$(docker compose ps -aq train); \
	docker cp $$train_cid:/app/dvc.lock ./dvc.lock && \
	docker cp $$train_cid:/app/metrics.json ./metrics.json
	docker compose down

promote:
	uv run python scripts/promote_model.py
