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

### Via Docker

Pré-requisito: `data/raw/ml-latest-small/` precisa existir no host **antes**
do build (o `Dockerfile` copia esse diretório direto para a imagem):

```bash
uv run python scripts/download_dataset.py   # ou: uv run dvc pull, se o remote já tiver o dataset
```

Depois, suba o pipeline via compose (não use `docker compose up --build`
direto — use `make docker-train`):

```bash
make docker-train
```

Isso sobe o serviço `mlflow` (`http://localhost:5000`) e roda `dvc repro`
dentro do serviço `train`, aguardando o `mlflow` ficar saudável antes de
começar. `models/` e `data/processed/` são bind mounts diretos no
`docker-compose.yml` — os resultados aparecem no host automaticamente. Já
`dvc.lock` e `metrics.json` **não** são bind-mounted como arquivos
individuais (um bind mount de arquivo único não pode ser substituído pelo
padrão delete-and-recreate que o DVC usa para escrever outputs rastreados —
uma limitação conhecida do Docker/Linux). Por isso o target `docker-train`
do `Makefile` roda o compose até o serviço `train` sair
(`--abort-on-container-exit --exit-code-from train`) e, na sequência, faz
`docker cp` de `dvc.lock` e `metrics.json` de dentro do container `train`
já encerrado para o host. MLflow UI em `http://localhost:5000`.

Se o UID do seu usuário no host (`id -u`) for diferente de `1000`, exporte
`UID`/`GID` e adicione `user: "${UID}:${GID}"` ao serviço `train` no
`docker-compose.yml` para evitar `Permission denied` nos bind mounts de
`models/` e `data/processed/`. Essa troca **não** cobre gravações do DVC
dentro do próprio `/app` da imagem (`dvc.lock`, `.dvc/cache/`, que
continuam pertencendo ao UID `1000` embutido na imagem) — para um host com
UID diferente funcionar de ponta a ponta seria necessário rebuildar a
imagem com esse UID como build-arg, fora do escopo deste ambiente de
demonstração local (onde o UID `1000` já é o padrão do primeiro usuário
Linux ou é irrelevante no Docker Desktop macOS/Windows).

Embutir `data/raw/ml-latest-small/` direto na imagem é um atalho de ambiente
de demonstração local (evita credenciais de rede/remote dentro do
container) — em produção, o runtime faria `dvc pull` a partir de um remote
real (S3 ou equivalente) em vez de embarcar o dataset na imagem.

## Status

Em desenvolvimento — Etapa 3 (containerização e versionamento) concluída:
pipeline DVC (`preprocess → feature_eng → train → evaluate`) com tracking
MLflow e execução via Docker Compose. Etapas 1 e 2 concluídas.
