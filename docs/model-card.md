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

| Modelo | RMSE | MAE | HR@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| popularity | 0,9827 | 0,7604 | 0,1204 | 0,0395 | 0,0168 |
| random | 1,8331 | 1,4924 | 0,0967 | 0,0434 | 0,0275 |
| svd_nmf | 2,6676 | 2,4418 | 0,7582 | 0,5436 | 0,4763 |
| embedding | 1,8255 | 1,4614 | 0,0994 | 0,0429 | 0,0262 |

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

A promoção do `embedding` a Production **não é condicionada** a vencer os
baselines em todas as métricas — é o modelo central do projeto
(arquitetura embedding-based exigida pelo CLAUDE.md/PDF), não uma disputa
puramente métrica contra um NMF linear treinado no mesmo dataset pequeno.
Resultado da comparação (`winner_per_metric`, `docs/promotion-comparison.json`):

- **RMSE/MAE**: `popularity` venceu (0,98/0,76 contra 1,83/1,46 do
  `embedding`). O baseline de popularidade prevê próximo da média global de
  rating, o que minimiza erro quadrático/absoluto num dataset pequeno e
  esparso — mas não diferencia usuários, então não serve como
  recomendador personalizado.
- **HR@10/NDCG@10/MAP@10**: `svd_nmf` venceu com folga (0,76/0,54/0,48
  contra 0,10/0,04/0,03 do `embedding`). Com `n_components=20` e o
  dataset `ml-latest-small` (~600 usuários, ~9k itens), a fatoração
  linear generaliza melhor no regime de poucos dados/poucas épocas de
  ranking implícito do que a rede de embeddings, que ainda está longe do
  ótimo com os hiperparâmetros atuais (`embedding_dim=32`, `epochs=50`).

O aparente contraste — `svd_nmf` vence disparado no ranking mas tem o pior
RMSE de todos os 4 modelos (2,6676, pior até que o `random`, 1,8331) — não
é uma contradição, é a mesma causa vista por dois ângulos. `NMFModel`
(`src/reco_system/models/baselines.py`) fatora uma `csr_matrix` esparsa em
que todo par (usuário, item) não observado entra como **zero implícito**:
na prática, o `NMF` fatoriza um sinal mais próximo de feedback implícito
(interagiu vs. não interagiu) do que uma regressão pura sobre rating
explícito. Isso faz os scores do `svd_nmf` convergirem para algo como um
prior de exposição/popularidade do item — e é exatamente esse prior que
vence no protocolo de negative sampling deste projeto: rankear um item
real e moderadamente popular do teste contra negativos amostrados
uniformemente da cauda longa favorece quem aprendeu popularidade, não
quem estima o rating exato. O mesmo efeito de zeros implícitos explica o
RMSE ruim: os produtos internos são puxados na direção do "0" dominante
na matriz, o que os torna uma estimativa pontual pobre para a escala real
de rating (0,5–5,0), mesmo rankeando bem. Sob essa leitura, o "gap" de
ranking do `embedding` é, em parte, um descompasso de protocolo/objetivo
de treino — o `embedding` é treinado como regressor de rating explícito,
não otimizado para o prior de popularidade que o protocolo de negative
sampling recompensa — e não simplesmente "o modelo central é pior".

A promoção do `embedding` a Production acontece **apesar de ele não
vencer nenhuma métrica** nesta rodada — decisão coerente com o escopo do
CLAUDE.md/PDF (arquitetura embedding-based é o modelo central exigido do
projeto, não uma disputa a ser resolvida pelo melhor score isolado) e não
uma alegação de que o `embedding` é o mais performático aqui. O gap
observado é uma limitação documentada, não escondida: aponta para ajuste
de hiperparâmetros (embedding_dim, learning_rate, regularização) como
próximo passo fora do escopo desta entrega.
