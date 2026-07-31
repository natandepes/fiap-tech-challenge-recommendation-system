# ML Canvas — Reco System (Tech Challenge Phase 2)

## Value proposition

Recommend relevant products (movies, in the MovieLens dataset used as an
e-commerce proxy) to each user based on their interaction history,
increasing engagement/conversion without requiring content metadata —
the signal is purely collaborative (learned user and item embeddings,
scored by a dot product with per-entity bias terms; an MLP-head variant
is implemented and compared against it).

## Data sources

MovieLens `ml-latest-small` (~100k ratings, ~600 users, ~9k movies),
downloaded via `scripts/download_dataset.py`, versioned with DVC
(`data/raw/ml-latest-small.dvc`).

## Prediction framing

Rating regression: `(userId, movieId) -> rating in [0,1]` (normalized
via `MinMaxRatingScaler`). Ranking metrics (HR@10/NDCG@10/MAP@10) are
derived from the same score, via negative sampling, without requiring a
separate implicit-ranking framing.

## Offline success metrics

5 metrics, compared across `popularity`, `random`, `svd_nmf`, `embedding`
(dot-product MF), and `embedding_mlp` (MLP head): `rmse`, `mae`
(regression, original 0.5–5.0 scale), `hr@10`, `ndcg@10`, `map@10`
(ranking, via 1+99 negative sampling). See `docs/model-card.md` for the
measured values and how to read each one.

## Limitations

User/item cold-start for new entities (no interaction history, the
corresponding embedding carries no learned signal); popularity bias;
Registry artifact servability limited to auditing/comparison (no real
deployment in this deliverable). See `docs/model-card.md`, "Limitations
and biases" section, for the full breakdown.
