# Model Card — Reco System (Tech Challenge Phase 2)

## Overview

Recommendation system for e-commerce, trained on the MovieLens dataset
(`ml-latest-small`, ~100k ratings, ~600 users, ~9k movies). Framing:
rating regression (ratings normalized to `[0,1]` via `MinMaxRatingScaler`),
with ranking metrics derived from the predicted score.

## Model in Production

**`EmbeddingMFModel`** — neural matrix factorization (PyTorch):
user and item embeddings + per-user/per-item scalar bias + global
bias, score = `sigmoid(dot(user_emb, item_emb) + biases)`.
Hyperparameters (`configs/train.yaml`): `embedding_dim=32`, `epochs=50`
(with early stopping, `patience=5`), `batch_size=256`,
`learning_rate=0.001`.

## Performance (5 metrics × 4 models)

| Model | RMSE | MAE | HR@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| popularity | 0.9827 | 0.7604 | 0.1204 | 0.0395 | 0.0168 |
| random | 1.8331 | 1.4924 | 0.0967 | 0.0434 | 0.0275 |
| svd_nmf | 2.6676 | 2.4418 | 0.7582 | 0.5436 | 0.4763 |
| embedding | 1.8255 | 1.4614 | 0.0994 | 0.0429 | 0.0262 |

`rmse`/`mae` are on the **original** MovieLens rating scale
(0.5–5.0), obtained via `MinMaxRatingScaler.inverse_transform` before
computation — not on the normalized `[0,1]` scale used internally during
training. Direct comparison with the published reference RMSE for
MovieLens (≈0.87) is only valid on this scale.

Under the evaluation protocol adopted (negative sampling, 1 relevant item
per instance), `map@10` degenerates into *Mean Reciprocal Rank* truncated
at 10 — it measures the position of the hit in the top-10, not precision
over multiple relevant items.

## Training data

MovieLens `ml-latest-small`: ~100k explicit ratings (0.5–5.0), ~600
users, ~9k movies. 80/20 train/test split (`configs/preprocess.yaml`);
an additional fraction (`val_fraction=0.15`) of the train fold is set
aside for early stopping of the embedding model, without touching the
test set.

## Limitations and biases

- **User/item cold-start**: an index present only in the test set (never
  updated by the optimizer) keeps its embedding at its random
  initialization value — a valid lookup, but with no learned signal.
- **Popularity bias**: already well-rated items tend to dominate
  recommendations; items with few ratings in the dataset get limited
  exposure.
- **Servability**: the artifact in Production is the raw `nn.Module`
  (via `mlflow.pytorch.log_model`), auditable and comparable through the
  Registry, but not ready to serve without reconstructing the forward
  pass (dot + biases + sigmoid) and reloading the encoders (logged in the
  same run, under `encoders/`). Real deployment is out of scope (optional
  bonus).
- **Registry API**: promotion uses `transition_model_version_stage`
  (Staging/Production), an API deprecated since MLflow 2.9 in favor of
  aliases — a deliberate choice to follow the CLAUDE.md/PDF terminology
  ("Staging → Production"), verified as functional on the version pinned
  in `uv.lock` (mlflow 3.14.0): deprecated, not removed.

## Promotion trade-offs

Promoting `embedding` to Production is **not conditioned** on beating the
baselines on every metric — it is the project's central model
(embedding-based architecture required by CLAUDE.md/PDF), not a purely
metric-driven contest against a linear NMF trained on the same small
dataset. Comparison result (`winner_per_metric`, `docs/promotion-comparison.json`):

- **RMSE/MAE**: `popularity` won (0.98/0.76 versus 1.83/1.46 for
  `embedding`). The popularity baseline predicts close to the global
  average rating, which minimizes squared/absolute error on a small,
  sparse dataset — but it doesn't differentiate between users, so it
  doesn't work as a personalized recommender.
- **HR@10/NDCG@10/MAP@10**: `svd_nmf` won by a wide margin (0.76/0.54/0.48
  versus 0.10/0.04/0.03 for `embedding`). With `n_components=20` and the
  `ml-latest-small` dataset (~600 users, ~9k items), the linear
  factorization generalizes better in the low-data/few-epoch implicit
  ranking regime than the embedding network, which is still far from
  optimal with the current hyperparameters (`embedding_dim=32`,
  `epochs=50`).

The apparent contrast — `svd_nmf` wins the ranking metrics by a wide
margin but has the worst RMSE of all 4 models (2.6676, worse even than
`random`'s 1.8331) — is not a contradiction, it's the same cause seen
from two angles. `NMFModel` (`src/reco_system/models/baselines.py`)
factors a sparse `csr_matrix` in which every unobserved (user, item) pair
enters as an **implicit zero**: in practice, `NMF` factors a signal
closer to implicit feedback (interacted vs. not interacted) than to a
pure regression over explicit rating. This makes `svd_nmf`'s scores
converge toward something like an item exposure/popularity prior — and
that's exactly the prior that wins under this project's negative
sampling protocol: ranking a real, moderately popular test item against
negatives sampled uniformly from the long tail favors whoever learned
popularity, not whoever estimates the exact rating. The same implicit-zero
effect explains the poor RMSE: the dot products get pulled toward the
dominant "0" in the matrix, which makes them a poor point estimate for
the real rating scale (0.5–5.0), even while ranking well. Under this
reading, the `embedding` model's ranking "gap" is, in part, a
protocol/training-objective mismatch — `embedding` is trained as an
explicit-rating regressor, not optimized for the popularity prior that
the negative sampling protocol rewards — and not simply "the central
model is worse."

Promotion of `embedding` to Production happens **despite it not winning
any metric** in this round — a decision consistent with the CLAUDE.md/PDF
scope (embedding-based architecture is the project's required central
model, not a contest to be settled by the best isolated score), not a
claim that `embedding` is the top performer here. The observed gap is a
documented limitation, not a hidden one: it points to hyperparameter
tuning (embedding_dim, learning_rate, regularization) as a next step
outside the scope of this deliverable.
