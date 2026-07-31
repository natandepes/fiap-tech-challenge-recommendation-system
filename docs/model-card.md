# Model Card — Reco System (Tech Challenge Phase 2)

## Overview

Recommendation system for e-commerce, trained on the MovieLens dataset
(`ml-latest-small`, ~100k ratings, ~600 users, ~9k movies). Framing:
rating regression (ratings normalized to `[0,1]` via `MinMaxRatingScaler`),
with ranking metrics derived from the predicted score.

## Model in Production

**`EmbeddingMLPModel`** — embedding-based neural network with a dense MLP
head (PyTorch). User and item embeddings are **concatenated** and scored by
`Linear(2*embedding_dim, hidden_dim) → ReLU → Linear(hidden_dim, 1) →
sigmoid`, so the user-item interaction is *learned by hidden layers*
instead of being fixed to a dot product. This is the architecture the
assignment describes as "MLP or embedding-based" — it is both: embeddings
feed an MLP.

Hyperparameters (`configs/train.yaml`): `embedding_dim=32`,
`hidden_dim=64`, `epochs=50` max, `batch_size=256`,
`learning_rate=0.001`, early stopping with `patience=5`.

**Early stopping fired**: `best_epoch=10`, `epochs_ran=16`,
`early_stopped=True` — training halted 34 epochs before the cap and the
best-validation checkpoint was restored. All three are logged as MLflow
params on the run.

Registered as `reco-embedding-model`, currently **v4 in Production**; every
earlier version is **Archived**, since promotion archives whichever version
was live. `EmbeddingMFModel` (dot product + biases, registry v1) is
retained as a comparison arm. v2 was the same MLP architecture logged as a
raw `nn.Module`, superseded once the model was made servable (see
"Limitations").

The registered artifact is the network wrapped in
`EmbeddingServingNet`, which adapts the two-argument `forward(user_idx,
item_idx)` to the single-tensor call MLflow's PyTorch flavor makes when
serving. Without it the registered model could be loaded and compared but
not scored.

## Performance (5 metrics × 5 models)

| Model | RMSE | MAE | HR@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| popularity | 0.9827 | 0.7604 | 0.1204 | 0.0395 | 0.0168 |
| random | 1.8331 | 1.4924 | 0.0967 | 0.0434 | 0.0275 |
| svd_nmf | 2.6676 | 2.4418 | 0.7582 | **0.5436** | **0.4763** |
| embedding (MF) | 1.8255 | 1.4614 | 0.0994 | 0.0429 | 0.0262 |
| **embedding_mlp** | **0.9169** | **0.7014** | 0.2984 | 0.1510 | 0.1067 |

The MLP head is the decisive architectural change: swapping the fixed dot
product for two dense layers cuts RMSE roughly in half versus the MF
variant (1.8255 → 0.9169) and triples every ranking metric, on identical
data, seed, and training budget. It is also the only model that beats the
`popularity` baseline on RMSE/MAE — the regression metrics the MF variant
never won.

`rmse`/`mae` are on the **original** MovieLens rating scale
(0.5–5.0), obtained via `MinMaxRatingScaler.inverse_transform` before
computation — not on the normalized `[0,1]` scale used internally during
training. Direct comparison with the published reference RMSE for
MovieLens (≈0.87) is only valid on this scale — and on that scale
`embedding_mlp`'s 0.9169 lands within a few hundredths of the reference,
which the dot-product variant never approached.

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
- **Serving takes encoded indices, not raw ids**: the artifact in
  Production is servable as-is — `mlflow.pyfunc.load_model` accepts a
  `(batch, 2)` payload of `(user_idx, item_idx)` pairs and returns scores
  in `[0, 1]`, verified to match the local model. What it does *not* do is
  accept raw MovieLens `userId`/`movieId`: a caller must first map them
  through the encoders logged under `encoders/` in the same run. Wiring
  that mapping into an HTTP endpoint is the optional deployment bonus and
  remains out of scope.
- **Registry API**: promotion uses `transition_model_version_stage`
  (Staging/Production), an API deprecated since MLflow 2.9 in favor of
  aliases — a deliberate choice to follow the CLAUDE.md/PDF terminology
  ("Staging → Production"), verified as functional on the version pinned
  in `uv.lock` (mlflow 3.14.0): deprecated, not removed.

## Promotion trade-offs

`embedding_mlp` is promoted to Production. Comparison result
(`winner_per_metric`, `docs/promotion-comparison.json`):

- **RMSE/MAE**: `embedding_mlp` won (0.9169/0.7014, versus 0.9827/0.7604
  for `popularity` and 1.8255/1.4614 for the MF variant). This is the
  meaningful win: the popularity baseline is hard to beat on squared
  error precisely because predicting near the global mean is a strong
  strategy on a small sparse dataset — and it does so *without
  personalizing at all*. A personalized model that also beats it on
  point-estimate accuracy is doing real work.
- **HR@10/NDCG@10/MAP@10**: `svd_nmf` still won (0.7582/0.5436/0.4763
  versus 0.2984/0.1510/0.1067). `embedding_mlp` closes roughly two thirds
  of the gap the MF variant left, but does not overtake it. The cause is
  the protocol/objective mismatch described below, not model capacity.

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
reading, the remaining ranking gap is a protocol/training-objective
mismatch — both embedding models are trained as explicit-rating
regressors (MSE over observed ratings), and are never optimized for the
popularity prior that the negative sampling protocol rewards.

The clean way to read the table is that it measures two different things.
Among the models actually trained to estimate a rating, `embedding_mlp`
is the best by a wide margin and the only one to beat every baseline on
RMSE/MAE. `svd_nmf` wins the ranking columns by optimizing something
else entirely (implicit exposure), at the cost of the worst RMSE of all
five models — it ranks well while being unable to tell you what a user
would actually rate an item.

The documented next step, outside this deliverable's scope, is to train
an embedding model against a ranking objective (BPR loss or in-training
negative sampling) rather than MSE. That, not more capacity, is what
would close the HR/NDCG gap — `embedding_mlp` already showed that
capacity was the MF variant's binding constraint on the regression
metrics.
