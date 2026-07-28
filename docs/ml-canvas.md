# ML Canvas — Reco System (Tech Challenge Fase 2)

## Proposta de valor

Recomendar produtos (filmes, no dataset MovieLens usado como proxy de
e-commerce) relevantes para cada usuário a partir do histórico de
interações, aumentando engajamento/conversão sem exigir metadados de
conteúdo — o sinal é puramente colaborativo (embeddings aprendidos de
usuário e item).

## Fontes de dados

MovieLens `ml-latest-small` (~100k ratings, ~600 usuários, ~9k filmes),
baixado via `scripts/download_dataset.py`, versionado com DVC
(`data/raw/ml-latest-small.dvc`).

## Framing da predição

Regressão de rating: `(userId, movieId) -> rating em [0,1]` (normalizado
via `MinMaxRatingScaler`). Métricas de ranking (HR@10/NDCG@10/MAP@10) são
derivadas do mesmo score, via negative sampling, sem exigir um framing de
ranking implícito separado.

## Métricas de sucesso offline

5 métricas, comparadas entre `popularity`, `random`, `svd_nmf` e
`embedding`: `rmse`, `mae` (regressão, escala original 0,5–5,0), `hr@10`,
`ndcg@10`, `map@10` (ranking, via negative sampling 1+99). Ver
`docs/model-card.md` para os valores medidos e a leitura de cada uma.

## Limitações

Cold-start de usuário/item novo (sem histórico de interação, a embedding
correspondente não carrega sinal aprendido); viés de popularidade;
servibilidade do artefato do Registry limitada a auditoria/comparação
(não há deploy real nesta entrega). Ver `docs/model-card.md`, seção
"Limitações e vieses", para o detalhamento completo.
