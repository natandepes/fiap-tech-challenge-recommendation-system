# Reco System — Tech Challenge Fase 2 (FIAP PosTech ML)

Sistema de recomendação de produtos baseado em embeddings (PyTorch), treinado
sobre o dataset MovieLens. Ver `CLAUDE.md` para o contexto completo do
projeto e as 4 etapas de desenvolvimento.

## Setup

```bash
make install
make lint
make test
```

Requer [uv](https://docs.astral.sh/uv/) instalado; a versão do Python
(>=3.12) é gerenciada automaticamente pelo `uv`.

## Configuração

Copie `.env.example` para `.env` e ajuste os valores se necessário:

```bash
cp .env.example .env
```

Antes de rodar qualquer outra coisa, valide o ambiente local:

```bash
make validate
```

O script confere a versão do Python, a instalação de `torch`/`scikit-learn`/`mlflow`/`numpy`,
e que a configuração via `Settings` carrega corretamente.

## Pipeline (DVC)

O pipeline (`preprocess → feature_eng → train → evaluate`) é reproduzível via
DVC. Setup local, do zero:

```bash
uv run python scripts/download_dataset.py  # baixa o MovieLens (idempotente)
uv run dvc pull                            # ou: se o remote já tiver o dataset
make train                                 # download + dvc repro, ponta a ponta
```

Ou, se o dataset já estiver presente localmente:

```bash
make dvc-repro
```

Resultados:

- `dvc metrics show` — métricas do último run (`metrics.json`: RMSE, MAE).
- `uv run mlflow ui` — abre a UI do MLflow local (tracking store em `./mlruns`).

Após qualquer `dvc repro`, commitar `dvc.lock` — é o que garante que outra
pessoa clonando o repo consiga auditar/reproduzir o mesmo pipeline sem
precisar rodar `dvc repro` de novo para saber o que foi executado.

## Status

Em desenvolvimento — Etapa 3 (containerização e versionamento) em andamento:
pipeline DVC (`preprocess → feature_eng → train → evaluate`) com tracking
MLflow concluído; Docker ainda pendente. Etapas 1 e 2 concluídas.
