# Reco System — Tech Challenge Phase 2 (FIAP PosTech ML)

Embedding-based (PyTorch) product recommendation system, trained on the
MovieLens dataset. Two neural architectures are implemented and compared:
`embedding`, which scores a user-item pair by the dot product of their
learned embeddings plus per-entity bias terms, and `embedding_mlp`, which
concatenates the same embeddings and scores them with a dense MLP head.
Both train with early stopping and are compared against three
Scikit-Learn baselines; the dot-product arm won on all five metrics and is
the one promoted to Production.

Full modelling rationale, results and limitations: `docs/model-card.md`.
Problem framing and success criteria: `docs/ml-canvas.md`.

## Setup

```bash
make install
make lint
make test
```

Requires [uv](https://docs.astral.sh/uv/) and `make`; the Python version
(>=3.12) is managed automatically by `uv`. On a minimal Debian/Ubuntu (or
WSL) install, `make` may be absent — `sudo apt install make` first, or
run the underlying `uv` commands directly (see the `Makefile`, which is
short and readable).

## Configuration

Copy `.env.example` to `.env` and adjust the values if needed:

```bash
cp .env.example .env
```

Before running anything else, validate the local environment:

```bash
make validate
```

The script checks the Python version, the `torch`/`scikit-learn`/`mlflow`/`numpy`
installation, and that configuration via `Settings` loads correctly.

## Architecture

The package lives in `src/reco_system/`, one subpackage per
responsibility: `config/` (Pydantic Settings), `data/` (ingestion and
splitting), `features/` (encoders and scalers), `models/` (architectures),
`training/` (the loop and early stopping), `evaluation/` (metrics), and
`tracking/` (MLflow). The `scripts/` at the root are thin entry points —
each DVC stage is one script that wires the package together and owns no
logic of its own.

Three design patterns carry the extension points:

| Pattern | Where | What it buys |
|---|---|---|
| **Factory** | `models/factory.py` — `ModelFactory.create(name)` over a `_registry` dict, extensible via `register()` | `train_stage.py` names a model in `configs/train.yaml` and never imports a concrete class, so adding an architecture touches no training code |
| **Strategy** | `features/base.py` — `PreprocessingStrategy` (ABC), implemented by `CategoricalIdEncoder` and `MinMaxRatingScaler` | ID encoding and rating normalization are swappable behind one `fit`/`transform` contract |
| **Template Method** | `training/loop.py` — `TrainingLoop.run()` is the fixed skeleton; `EmbeddingTrainingLoop` fills the hooks | `prepare_data → (train_epoch → validate → log_metrics → early_stopping_check) → restore_best_weights` is written once; a new architecture overrides hooks, never the control flow |

`models/base.py` defines the `RecommenderModel` contract that both the
PyTorch models and the Scikit-Learn baselines satisfy, which is why the
evaluation and tracking code treats all five models identically.

## Pipeline (DVC)

The pipeline (`preprocess → feature_eng → train → evaluate`) is reproducible via
DVC. From a fresh clone, the one command that reproduces the published
results is:

```bash
make compare
```

It downloads MovieLens (idempotent), then trains **all 5 models** —
`popularity`, `random`, `svd_nmf`, `embedding`, `embedding_mlp` — one per
`dvc exp run`, and prints the comparison table below. This is the primary
command: the 5-model table is only meaningful if all 5 actually ran on the
same data and seed, which is precisely what `make compare` guarantees.
It leaves `configs/train.yaml` exactly as it found it.

To train a **single** model instead — the fast loop when iterating on one
architecture, and the direct demonstration of `dvc repro`:

```bash
make train   # download + dvc repro for the model named in configs/train.yaml
```

Results:

- `dvc metrics show` — metrics from the last run (`metrics.json`: `rmse`,
  `mae`, `hr@10`, `ndcg@10`, `map@10` — see `docs/model-card.md` for the
  full reading and the comparison across the 5 models).
- `make leaderboard` — reprints the comparison table from the runs already
  in MLflow. Read-only: it never touches the Model Registry.
- `make mlflow` — opens the local MLflow UI at `http://localhost:5000`
  (tracking store at `./mlruns`). The target sets
  `MLFLOW_ALLOW_FILE_STORE=true` for you: MLflow 3.x refuses a filesystem
  tracking backend without it, and the pipeline scripts set it themselves,
  so only the UI ever needed it passed explicitly.
- `make clean` — resets the derived pipeline artifacts (`data/processed`,
  the extracted dataset, `models/*.pkl`, the DVC cache) so the run above
  can be demonstrated from scratch. It deliberately leaves `mlruns/`
  alone: the tracked runs are gitignored and cannot be recovered.

Each MLflow run is named after what it trained (e.g.
`embedding_mlp-seed42`), tagged with `architecture` and `family`
(`neural` vs `baseline`), and linked to a digest of the encoded training
fold it was fitted on (the Datasets tab).

After any `dvc repro`, commit `dvc.lock` — this is what guarantees that
someone else cloning the repo can audit/reproduce the same pipeline without
needing to run `dvc repro` again to know what was executed.

### Via Docker

Prerequisite: `data/raw/ml-latest-small/` must exist on the host **before**
the build (the `Dockerfile` copies that directory directly into the image):

```bash
uv run python scripts/download_dataset.py   # or: uv run dvc pull, if the remote already has the dataset
```

Then, bring up the pipeline via compose (don't use `docker compose up --build`
directly — use `make docker-train`):

```bash
make docker-train
```

This brings up the `mlflow` service (`http://localhost:5000`) and runs
`dvc repro` inside the `train` service, waiting for `mlflow` to become
healthy before starting. `models/` and `data/processed/` are direct bind
mounts in `docker-compose.yml` — results appear on the host automatically.
`dvc.lock` and `metrics.json`, however, are **not** bind-mounted as
individual files (a single-file bind mount cannot be replaced by the
delete-and-recreate pattern DVC uses to write tracked outputs — a known
Docker/Linux limitation). That's why the Makefile's `docker-train` target
runs compose until the `train` service exits
(`--abort-on-container-exit --exit-code-from train`) and then runs
`docker cp` on `dvc.lock` and `metrics.json` from inside the already-exited
`train` container to the host. MLflow UI at `http://localhost:5000`.

If your host user's UID (`id -u`) differs from `1000`, export
`UID`/`GID` and add `user: "${UID}:${GID}"` to the `train` service in
`docker-compose.yml` to avoid `Permission denied` on the `models/` and
`data/processed/` bind mounts. That change does **not** cover DVC writes
inside the image's own `/app` (`dvc.lock`, `.dvc/cache/`, which remain
owned by the UID `1000` baked into the image) — making it work end to end
on a host with a different UID would require rebuilding the image with
that UID as a build-arg, which is out of scope for this local demo
environment (where UID `1000` is already the default for the first Linux
user, or irrelevant on Docker Desktop macOS/Windows).

Embedding `data/raw/ml-latest-small/` directly into the image is a local
demo-environment shortcut (avoids network/remote credentials inside the
container) — in production, the runtime would `dvc pull` from a real
remote (S3 or equivalent) instead of baking the dataset into the image.

## Status

Stage 4 complete: two embedding-based (PyTorch) architectures trained and
compared against baselines (`popularity`, `random`, `svd_nmf`), with the
best one registered in the MLflow Model Registry (Staging → Production).
Stages 1, 2, and 3 complete.

## Results

5 metrics × 5 models. The model in Production is **`embedding`** — user
and item embeddings plus per-user/per-item bias terms, scored by a dot
product, trained with early stopping (stopped at epoch 12, best weights
from epoch 6):

| Model | RMSE | MAE | HR@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| popularity | 0.9735 | 0.7568 | 0.5182 | 0.3267 | 0.2671 |
| random | 1.8331 | 1.4924 | 0.0967 | 0.0434 | 0.0275 |
| svd_nmf | 2.6676 | 2.4418 | **0.7582** | **0.5436** | **0.4763** |
| **embedding** | **0.8646** | **0.6656** | 0.5144 | 0.3236 | 0.2648 |
| embedding_mlp | 0.9169 | 0.7014 | 0.2984 | 0.1510 | 0.1067 |

Two results worth reading carefully rather than at face value:

- **`svd_nmf` leads the ranking metrics, but its RMSE of 2.6676 is the
  worst of all five** — it never learned to predict on the rating scale
  at all. The ranking protocol scores one held-out positive against 99
  uniformly sampled negatives; against 99 obscure films, a model that has
  merely absorbed which items are popular ranks well without
  personalizing. This is an artifact of the evaluation setup, not a
  baseline outperforming the neural network.
- **`popularity` is a genuinely strong ranking baseline** and edges out
  `embedding` on all three ranking metrics (0.5182 vs 0.5144 HR@10). The
  neural model's real advantage is on RMSE/MAE, where it beats every
  baseline by a clear margin — that is where modelling individual
  preference, rather than item averages, actually pays.

The simpler dot-product architecture beat the MLP-head variant on all
five metrics. Both are implemented, trained, and compared; see
`docs/model-card.md` for the full reading, limitations, and promotion
trade-offs.

## Choosing which model to train

`make compare` trains all 5 in sequence and needs no configuration. To
train just one, edit the `model_name` field in `configs/train.yaml` — one
of `popularity`, `random`, `svd_nmf`, `embedding`, `embedding_mlp`. Every
model's hyperparameters live in that same file (see the inline comments).
Then:

```bash
make train   # or: make docker-train, via Docker
```

`dvc metrics show` reports the 5 metrics from the last run. For either
embedding architecture, the MLflow run also shows the
`train_loss`/`val_loss` series per epoch and the
`best_epoch`/`epochs_ran`/`early_stopped` params (early stopping).

### Promoting an embedding model to the Registry

`make promote` registers the most recent embedding-based run (`embedding`
or `embedding_mlp`) as `reco-embedding-model` and promotes it to
Production, archiving whichever version was in Production before — the
registry keeps exactly one live version. The comparison it writes to
`docs/promotion-comparison.json` covers all 5 models.

**Run `make compare` first.** The comparison is built before anything is
written to the Registry, and it is refused if fewer than two models have a
logged run — a lone model wins every metric by default, which is not a
result. So `make train` followed by `make promote` on a fresh clone aborts
with a message pointing here, instead of quietly publishing a clean sweep.

**Pay attention to the tracking URI**, depending on where training ran:

- **Local pipeline** (`make compare`/`make train`): run `make promote`
  directly, no extra variable needed (uses `file:./mlruns` from `.env`).
- **Docker pipeline** (`make docker-train`): the stack needs to stay up
  (`docker compose up -d mlflow`), and the promotion runs with
  `RECO_MLFLOW_TRACKING_URI=http://localhost:5000 make promote`.

Running `make promote` on the wrong flow fails with an explicit message
citing the two options above.
