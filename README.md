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

## Status

Em desenvolvimento — Etapa 2 (ambiente e dependências) concluída. Etapa 1
(estrutura, clean code, design patterns) concluída.
