# Model Card — Reco System (Tech Challenge Fase 2)

## Visão geral

Sistema de recomendação para e-commerce, treinado sobre o dataset
MovieLens (`ml-latest-small`, ~100k ratings, ~600 usuários, ~9k filmes).
Framing: regressão de rating (ratings normalizados em `[0,1]` via
`MinMaxRatingScaler`), com métricas de ranking derivadas do score predito.

## Modelo em Production

**`EmbeddingMFModel`** — matrix factorization neural (PyTorch):
embeddings de usuário e item + bias escalar por usuário/item + bias
global, score = `sigmoid(dot(user_emb, item_emb) + biases)`.
Hiperparâmetros (`configs/train.yaml`): `embedding_dim=32`, `epochs=50`
(com early stopping, `patience=5`), `batch_size=256`,
`learning_rate=0.001`.

## Performance (5 métricas × 4 modelos)

<!-- Preencher após rodar o smoke test (Task 13) com os 4 model_name.
Fonte: metrics.json de cada run + docs/promotion-comparison.json. -->

| Modelo | RMSE | MAE | HR@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| popularity | | | | | |
| random | | | | | |
| svd_nmf | | | | | |
| embedding | | | | | |

`rmse`/`mae` estão na escala **original** de rating do MovieLens
(0,5–5,0), obtidos via `MinMaxRatingScaler.inverse_transform` antes do
cálculo — não na escala normalizada `[0,1]` usada internamente pelo
treino. Comparação direta com o RMSE de referência publicado para
MovieLens (≈0,87) só é válida nesta escala.

Sob o protocolo de avaliação adotado (negative sampling, 1 item relevante
por instância), `map@10` degenera no *Mean Reciprocal Rank* truncado em
10 — mede a posição do acerto no top-10, não precisão sobre múltiplos
relevantes.

## Dados de treino

MovieLens `ml-latest-small`: ~100k ratings explícitos (0,5–5,0), ~600
usuários, ~9k filmes. Split train/test 80/20 (`configs/preprocess.yaml`);
uma fração adicional (`val_fraction=0.15`) do fold de train é reservada
para early stopping do modelo de embeddings, sem tocar o test set.

## Limitações e vieses

- **Cold-start de usuário/item**: um índice presente só no test (nunca
  atualizado pelo otimizador) mantém a embedding em seu valor de
  inicialização aleatória — lookup válido, mas sem sinal aprendido.
- **Viés de popularidade**: itens já bem avaliados tendem a dominar as
  recomendações; itens pouco avaliados no dataset têm exposição limitada.
- **Servibilidade**: o artefato em Production é o `nn.Module` puro
  (via `mlflow.pytorch.log_model`), auditável e comparável pelo Registry,
  mas não pronto para servir sem reconstruir o forward pass (dot + biases
  + sigmoid) e recarregar os encoders (logados na mesma run, em
  `encoders/`). Deploy real fica fora de escopo (bônus opcional).
- **API de Registry**: a promoção usa `transition_model_version_stage`
  (Staging/Production), API deprecada desde o MLflow 2.9 em favor de
  aliases — escolha deliberada para seguir a nomenclatura do CLAUDE.md/PDF
  ("Staging → Production"), verificada como funcional na versão travada
  no `uv.lock` (mlflow 3.14.0): deprecada, não removida.

## Trade-offs de promoção

<!-- Preencher a partir de docs/promotion-comparison.json (Task 11). -->

A promoção do `embedding` a Production **não é condicionada** a vencer os
baselines em todas as métricas — é o modelo central do projeto
(arquitetura embedding-based exigida pelo CLAUDE.md/PDF), não uma disputa
puramente métrica contra um NMF linear treinado no mesmo dataset pequeno.
Resultado da comparação (`winner_per_metric`):

<!-- ex.: "embedding venceu hr@10/ndcg@10/map@10; svd_nmf venceu rmse/mae
por N pontos — aceitável dado o objetivo de ranking do produto." -->
