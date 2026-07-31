.PHONY: install lint test validate train compare leaderboard dvc-repro \
	docker-train promote

install:
	uv sync --extra dev
	uv run pre-commit install

lint:
	uv run ruff check src tests scripts

test:
	uv run pytest tests/ -v

validate:
	uv run python scripts/validate_env.py

# Trains the SINGLE model named in configs/train.yaml, via `dvc repro`.
# Use it to iterate on one architecture; use `make compare` for the table.
train:
	uv run python scripts/download_dataset.py && uv run dvc repro

# Trains all 5 registered models through `dvc exp run` and prints the
# comparison. The primary command: the table is only true if all 5 ran.
compare:
	uv run python scripts/download_dataset.py
	uv run python scripts/compare_models.py

# Prints the comparison from the runs already in MLflow. Read-only.
leaderboard:
	uv run python scripts/leaderboard.py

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
