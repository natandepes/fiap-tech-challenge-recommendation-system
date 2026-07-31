.PHONY: install lint test validate train compare leaderboard promote mlflow clean \
	docker-train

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

# Registers the latest embedding-based run and promotes it to Production.
promote:
	uv run python scripts/promote_model.py

# MLflow UI at http://localhost:5000. MLflow 3.x refuses a filesystem
# tracking backend without the opt-in, so it is baked in here.
mlflow:
	MLFLOW_ALLOW_FILE_STORE=true uv run mlflow ui

# Resets the pipeline's derived artifacts, so `make compare` can be shown
# running from scratch. Deliberately never touches mlruns/: the tracked
# runs are a graded deliverable and are gitignored, so they cannot be
# recovered. The models/ glob spares the versioned .gitkeep/.gitignore.
clean:
	rm -rf data/processed data/raw/ml-latest-small .dvc/cache .dvc/tmp
	rm -f models/*.pkl models/mlflow_run_id.txt

docker-train:
	mkdir -p models data/processed
	docker compose up --build --abort-on-container-exit --exit-code-from train
	train_cid=$$(docker compose ps -aq train); \
	docker cp $$train_cid:/app/dvc.lock ./dvc.lock && \
	docker cp $$train_cid:/app/metrics.json ./metrics.json
	docker compose down
