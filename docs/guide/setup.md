# Setup

## 1. Install

You need Git, [Docker](https://docs.docker.com/get-docker/) (running) and
[uv](https://docs.astral.sh/uv/). uv installs Python 3.12 for you.
The dashboard (`mlteam ui`) also needs [Node.js](https://nodejs.org) 22 or later.

```sh
uv sync
uv run pre-commit install
```

## 2. Create `.env`

Copy the example, once:

```sh
cp .env.example .env
```

Then edit `.env`:

| Setting | What to do |
| --- | --- |
| `POSTGRES_PASSWORD` | Choose one, letters and digits only, **before** you first start Postgres |
| `ANTHROPIC_API_KEY` | Your Claude key. Or leave it empty and sign in with `ant auth login` |
| `OPENAI_API_KEY` | Only if you choose an OpenAI model. It [needs a price too](../../README.md#openai-models) |
| `KAGGLE_API_TOKEN` | Only for `mlteam data fetch` |

Leave the rest as it is. Git ignores `.env`: never commit it, paste it into a chat, or `source` it
in a shell. The tools read it themselves.

## 3. Start the services

```sh
docker compose up -d --wait
uv run alembic upgrade head
```

| Service | Address |
| --- | --- |
| Postgres | `127.0.0.1:5433`. Not the usual 5432, so it does not clash with another Postgres |
| MLflow | http://127.0.0.1:5001 |

Run `uv sync` and `uv run alembic upgrade head` again after pulling new changes.
Until then, every command that uses the database stops at once and says so.

## 4. Your first run

Accept the [Titanic rules](https://www.kaggle.com/competitions/titanic) on Kaggle first. Then:

```sh
uv run mlteam data fetch titanic
uv run mlteam freeze --data data/titanic/train.csv --target Survived --metric accuracy
uv run mlteam run --data data/titanic/train.csv --brief "Predict survival" --budget 5
```

`freeze` is permanent for that version of the data, so check the target and metric first.

**A bigger dataset?** Adult Income (48,842 rows) comes from UCI and needs no Kaggle account:

```sh
uv run mlteam data fetch adult
uv run mlteam freeze --data data/adult/adult.csv --target income --metric accuracy
uv run mlteam run --data data/adult/adult.csv --brief "Predict whether a person earns more than 50K a year" --budget 1
```

Bank Marketing (`mlteam data fetch bank`, target `y`) comes from UCI too. It has a known leak, its
`duration` column: see the [README](../../README.md#usage).

**No LLM key?** Use the example model, which skips the agents:

```sh
uv run mlteam run --data data/titanic/train.csv --brief "Predict survival" --package examples/titanic-hand-built
```

## Common errors

| You see | Do this |
| --- | --- |
| `cannot connect to Postgres` | Start Docker, then `docker compose up -d --wait`. If it is running, check the password (next row) |
| Password changed in `.env` but Postgres refuses it | Postgres keeps the password from its first start. Put the old one back |
| `the database schema is out of date` | `uv run alembic upgrade head` |
| `the database is at a migration that this code does not have` | Your code is older than the database: `git pull`, then `uv sync`. Do not downgrade the database |
| `missing or invalid setting: ...` | Set it in `.env`, and run the command from the repo root |
| `Could not resolve authentication method` | No Claude key was found. Set `ANTHROPIC_API_KEY` or sign in with `ant auth login` |
| `this data is not frozen yet` | Run `mlteam freeze` on the same file |
| `Run already exists; nothing was created` | Normal: same data and seed means the same run. If it failed, add `--retry` |
| `the dashboard is built with Node.js, which is not installed` | Install it, open a new terminal and repeat `mlteam ui` |
| `cannot reach MLflow` | The run is still saved. Start MLflow, then `uv run mlteam publish <run>` |
