# Model Card — Reco System (Tech Challenge Phase 2)

## Overview

Recommendation system for e-commerce, trained on the MovieLens dataset
(`ml-latest-small`, ~100k ratings, ~600 users, ~9k movies). Framing:
rating regression (ratings normalized to `[0,1]` via `MinMaxRatingScaler`),
with ranking metrics derived from the predicted score.

## Model in Production

**`EmbeddingMFModel`** — embedding-based neural network (PyTorch). User and
item embeddings are scored by a dot product, plus a per-user bias, a
per-item bias, and a global bias, through a sigmoid. Trained end to end in
PyTorch with Adam and MSE.

`EmbeddingMLPModel` — the variant that concatenates the embeddings and
scores them with `Linear(2*embedding_dim, hidden_dim) → ReLU →
Linear(hidden_dim, 1) → sigmoid`, learning the interaction in hidden
layers instead of fixing it to a dot product — is implemented, trained,
and compared under the same data, seed, and budget. It lost on all five
metrics (see "Promotion trade-offs"), so the simpler architecture was
promoted. The assignment allows "MLP or embedding-based"; both arms are
embedding-based neural networks trained in PyTorch, and the MLP arm
remains part of the comparison.

Hyperparameters (`configs/train.yaml`): `embedding_dim=32`, `epochs=50`
max, `batch_size=256`, `learning_rate=0.001`, early stopping with
`patience=5`, `val_fraction=0.15`.

**Early stopping fired**: `best_epoch=6`, `epochs_ran=12`,
`early_stopped=True` — training halted 38 epochs before the cap and the
best-validation checkpoint was restored. All three are logged as MLflow
params on the run. The MLP arm stops too (`best_epoch=10`,
`epochs_ran=16`), so the mechanism is demonstrable on both architectures
rather than merely present in the code.

Registered as `reco-embedding-model`, in stage **Production**. Promotion
archives whichever version was live, so exactly one version is in
Production at any time.

Version numbers are deliberately not cited here. The Registry lives in the
MLflow backend (`mlruns/`, gitignored — see the README), not in the
repository, so the version a reader observes depends on how many times
`make promote` has run in *their* backend: on the authors' machine this
model is v5, on a fresh clone the same command produces v1. What is
reproducible is the procedure and its outcome — the promoted model is
always the most recent `embedding`/`embedding_mlp` run, and the comparison
that justified promoting it is versioned in
`docs/promotion-comparison.json`.

The registered artifact is the network wrapped in
`EmbeddingServingNet`, which adapts the two-argument `forward(user_idx,
item_idx)` to the single-tensor call MLflow's PyTorch flavor makes when
serving. Without it the registered model could be loaded and compared but
not scored.

## Performance (5 metrics × 5 models)

| Model | RMSE | MAE | HR@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| popularity | 0.9735 | 0.7568 | 0.5182 | 0.3267 | 0.2671 |
| random | 1.8331 | 1.4924 | 0.0967 | 0.0434 | 0.0275 |
| svd_nmf | 2.6676 | 2.4418 | **0.7582** | **0.5436** | **0.4763** |
| **embedding** | **0.8646** | **0.6656** | 0.5144 | 0.3236 | 0.2648 |
| embedding_mlp | 0.9169 | 0.7014 | 0.2984 | 0.1510 | 0.1067 |

`embedding` wins RMSE/MAE outright, against every baseline and against the
MLP arm. On ranking it is effectively tied with `popularity` — marginally
behind on all three, by margins (0.5144 vs 0.5182 HR@10) small enough that
the honest reading is a tie, not a defeat, but too consistent across three
metrics to call noise. The claim this model earns is therefore narrow and
specific: **it predicts individual ratings better than anything else
here**, and it ranks about as well as knowing which films are popular.

`rmse`/`mae` are on the **original** MovieLens rating scale
(0.5–5.0), obtained via `MinMaxRatingScaler.inverse_transform` before
computation — not on the normalized `[0,1]` scale used internally during
training. Direct comparison with the published reference RMSE for
MovieLens (≈0.87) is only valid on this scale — and on that scale
`embedding`'s 0.8646 sits at the reference, with the MLP arm's 0.9169 a
few hundredths behind.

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

## Baselines (Scikit-Learn)

Three comparison arms, all trained on the same folds as the neural models:

- **`popularity`** — ranks by each item's mean rating, damped toward the
  global mean by `damping=10.0` pseudo-ratings (`configs/train.yaml`).
  Without damping, an item with a single 5-star rating outranks a
  genuinely popular one, which makes the baseline artificially weak and
  the comparison flattering. With it, `popularity` is a strong ranking
  baseline — it leads `embedding` on HR@10/NDCG@10/MAP@10 (see
  "Performance"), which is the expected result on a small, sparse dataset
  and the reason it is reported rather than buried.
- **`svd_nmf`** — `sklearn.decomposition.NMF` over the user-item matrix.
  See "Promotion trade-offs" for why its ranking lead is an artifact of
  the implicit zeros rather than a real result.
- **`random`** — uniform scores within the observed rating range. Present
  as a floor: any model not clearly above it is not learning.

`popularity` and `svd_nmf` are logged as `mlflow.pyfunc` models, so both
are loadable and servable for comparison against the Production model.
`random` deliberately is not — its predictions depend on RNG state, so a
served copy would not reproduce the metrics reported here, and shipping a
non-deterministic artifact as if it were a model invites misuse.

`popularity` doubles as the natural **cold-start fallback**: it needs no
learned embedding for a user or item, so it can serve the case listed
first under "Limitations", where the embedding model has no signal. That
fallback is available as a servable artifact but is not wired into a
serving path — routing between the two models is out of scope here.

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
  aliases — a deliberate choice to follow the assignment's terminology
  ("Staging → Production"), verified as functional on the version pinned
  in `uv.lock` (mlflow 3.14.0): deprecated, not removed.

## Promotion trade-offs

`embedding` is promoted to Production. Comparison result
(`winner_per_metric`, `docs/promotion-comparison.json`):

- **RMSE/MAE**: `embedding` won (0.8646/0.6656, versus 0.9735/0.7568 for
  `popularity` and 0.9169/0.7014 for the MLP arm). This is the meaningful
  win: the popularity baseline is hard to beat on squared error precisely
  because predicting near the global mean is a strong strategy on a small
  sparse dataset — and it does so *without personalizing at all*. A
  personalized model that also beats it on point-estimate accuracy is
  doing real work.
- **HR@10/NDCG@10/MAP@10**: `svd_nmf` won on paper (0.7582/0.5436/0.4763),
  but the cause is the protocol/objective mismatch described below, not
  model capacity — its RMSE of 2.6676 is the worst of all five, which is
  the tell that it never learned the rating scale. Excluding it,
  `popularity` leads `embedding` narrowly (0.5182 vs 0.5144 HR@10).

**Why the simpler architecture was promoted.** The dot-product model beat
the MLP-head variant on all five metrics, by 1.7× on the ranking ones —
too large and too consistent to attribute to seed variance. The
assignment's evaluation criterion asks for a functional neural network
with early stopping and a comparison against baselines; it does not
prescribe which architecture reaches Production. Promoting the arm that
loses every metric to satisfy a reading of the word "MLP" would be
choosing the worse model for presentational reasons, so the better one
was promoted and the MLP arm retained as a comparison.

**Why the MLP arm underperforms is not established.** One hypothesis is
that `_EmbeddingMLPNet` lacks the per-user and per-item bias terms
`_EmbeddingNet` carries, leaving additive "this user rates high" / "this
film is well liked" effects to be reconstructed through the dense head.
That the `popularity` baseline — essentially a per-item bias and nothing
else — ranks near the top is circumstantial support. It was tested: adding
the bias terms produced no measurable improvement on a synthetic
sparse-additive benchmark, so the hypothesis is **recorded as untested on
the real dataset, not confirmed**. Anyone continuing this work should
measure on MovieLens before assuming the cause.

The apparent contrast — `svd_nmf` wins the ranking metrics by a wide
margin but has the worst RMSE of all 5 models (2.6676, worse even than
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
Among the models actually trained to estimate a rating, `embedding`
is the best by a wide margin and the only one to beat every baseline on
RMSE/MAE. `svd_nmf` wins the ranking columns by optimizing something
else entirely (implicit exposure), at the cost of the worst RMSE of all
five models — it ranks well while being unable to tell you what a user
would actually rate an item.

The documented next step, outside this deliverable's scope, is to train
an embedding model against a ranking objective (BPR loss or in-training
negative sampling) rather than MSE. That, not more capacity, is what
would close the HR/NDCG gap. Added capacity is not the answer: the MLP
arm has strictly more of it and performed worse on every metric.
