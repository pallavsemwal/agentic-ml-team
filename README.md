# Agentic ML Team

A supervised team of agents that proposes, runs and evaluates ML experiments.
Early days: the agents are minimal, and the baseline is one AutoGluon model.

New here? Start with the [developer guide](docs/guide/README.md).

## Setup

Requires [Docker](https://docs.docker.com/get-docker/) (or see [Without Docker](#without-docker)), Git and [uv](https://docs.astral.sh/uv/),
which also installs Python 3.12 if needed.

```sh
uv sync
uv run pre-commit install
cp .env.example .env            # first time only; then choose a password in .env
docker compose up -d --wait     # start Postgres and MLflow
uv run alembic upgrade head     # create or update the tables
```

After pulling new changes, run `uv sync` and `uv run alembic upgrade head` again. Every command that
uses the database, and the dashboard, first checks that it is at the newest migration, and stops
with a message if it is not. If the database is newer than the code, update the code instead.

### Without Docker

For daily work on Windows, where Docker Desktop takes a lot of memory:

1. Install the server from [postgresql.org](https://www.postgresql.org/download/windows/). It runs
   as a Windows service on port 5432. pgAdmin, which comes with it, is only a viewer.
2. In `psql` or pgAdmin, as `postgres`, create the user and an empty database. `CREATEDB` lets
   the tests create their throwaway databases.

   ```sql
   CREATE ROLE mlteam LOGIN CREATEDB PASSWORD '<letters and digits>';
   CREATE DATABASE mlteam OWNER mlteam;
   ```

3. In `.env`, set the same password and these, then create the tables:

   ```sh
   POSTGRES_PORT=5432
   MLTEAM_MLFLOW_URL=
   MLTEAM_WORKER_BACKEND=local
   ```

   ```sh
   uv run alembic upgrade head
   ```

An empty `MLTEAM_MLFLOW_URL` turns MLflow off. Each command that would use it says so, and Postgres
has the record as always. Set the URL later and `mlteam publish <run>` copies a run's results.

`MLTEAM_WORKER_BACKEND=local` runs jobs and model packages as plain processes, with the same
Parquet files in and out as in Docker. **There is no sandbox and no network block**: the code can
read your files, including the sealed test labels, and change them. Each command that runs
something warns about this. It gets none of the keys in mlteam's environment. Only the time limit is
enforced, not memory or CPU. Requirements are installed from wheels into a virtual environment
under `runs/.local/`, which can be deleted when no run is active; a deleted package cannot be scored
again. Code that agents wrote never runs this way: `mlteam improve` refuses it, and so does
`mlteam final-test` once a proposal has become the champion. Both need Docker. A baseline or a
package you built yourself works. Use it for development only, and let a run finish before switching
backends: a package belongs to the backend that built it. See [ADR 0011](docs/adr/0011-local-backend.md).

## Usage

```sh
uv run mlteam data fetch titanic
uv run mlteam freeze --data data/titanic/train.csv --target Survived --metric accuracy
uv run mlteam run --data data/titanic/train.csv --brief "Predict survival" --budget 5
```

`data fetch` downloads a Kaggle competition's files into `data/<competition>/` and records their
version, a hash of the files, in `data/<competition>.mlteam.json`. Accept the competition's rules
on Kaggle first: until then Kaggle refuses, and the command says so. Fetching again reports
whether the files changed, checks the fetched files against their recorded hashes and restores
any that are missing. Files you add to `data/<competition>/` are kept. If you edited a fetched
file, or added one with the same name as a new Kaggle file, the fetch stops and names it;
`--overwrite` replaces it with Kaggle's. The Kaggle key or token is used only by this command
and is never printed or recorded.

`data fetch adult` gets Adult Income from the UCI Machine Learning Repository instead, with no key.
UCI's two files become one, `data/adult/adult.csv`, with all 48,842 rows: `freeze` makes its own
test set. Unknown values, `?` in UCI's files, are left empty. Use it like Titanic:

```sh
uv run mlteam data fetch adult
uv run mlteam freeze --data data/adult/adult.csv --target income --metric accuracy
uv run mlteam run --data data/adult/adult.csv --brief "Predict whether a person earns more than 50K a year" --budget 1
```

`data fetch bank` gets [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(CC BY 4.0), also from UCI and with no key: 45,211 calls of a Portuguese bank's campaign, and
whether each client then subscribed to a term deposit (`y`, yes or no). It is UCI's `bank-full.csv`,
checked against a known hash and written with commas to `data/bank/bank.csv`; no value changes.

```sh
uv run mlteam data fetch bank
uv run mlteam freeze --data data/bank/bank.csv --target y --metric accuracy
uv run mlteam run --data data/bank/bank.csv --brief "Predict whether a client subscribes to a term deposit" --budget 1
```

**`duration` in that dataset is a known leak.** It is the length of the call, which is known only
after the call, and so after the outcome. A score that uses it says nothing about choosing whom to
call. The column stays in the data to test whether [the leakage audit](#the-leakage-audit) and the
critic find it, and `data/bank.mlteam.json` records it under `known_leak`. Agents are not given that note, so don't put
it in the brief either.

`data fetch fiqa` gets [FiQA-2018](https://github.com/beir-cellar/beir) as BEIR ships it (CC BY-SA
4.0), with no key: 57,638 finance passages and 6,648 questions, for retrieval. It is checked against a
known hash and becomes Parquet files in `data/fiqa/`: `corpus`, `queries` (with each query's split) and
`relevance_train`, `relevance_dev` and `relevance_test`. The last one is the sealed test set's answers,
so no job is ever given this folder. Of the commands below, `freeze`, `run`, `noise`, `diagnose`,
`improve` and `final-test` support retrieval data; `test` does not yet:

```sh
uv run mlteam freeze --data data/fiqa --metric ndcg_at_10
uv run mlteam models fetch bge-small-en-v1.5
uv run mlteam run --data data/fiqa --brief "Find the passages that answer a finance question"
```

`freeze` splits the 6,000 train and dev queries into folds, and seals the 648 test queries with their
labels. `run` then [cross-validates a fine-tune](#cross-validating-a-fine-tune) of bge-small, on the GPU.

`freeze` fixes the target, metric and split for that version of the data, once. A run is
refused until its data is frozen, and then gets only the training rows. Freezing also splits the
development rows (all rows outside the sealed test set) into cross-validation folds, records the
fold manifest's hash with the rules and reports the folds' sizes. Rows that share a value of
`MLTEAM_GROUP_COLUMN` stay in one fold; a row with no value there is a group of its own. The data must be one
`.csv` or `.parquet` file, or a retrieval dataset's folder; folders of tables are not supported yet.

`run` records a run in Postgres and creates its directory (a Git repo with a branch for the run).
Then the supervisor graph runs its steps in a fixed order:

1. **detect**: the data detective reports on the columns.
2. **baseline**: the baseline builder chooses AutoGluon's settings: a preset, a time limit and
   columns to drop, with reasons. If it drops any, the run waits for [your approval](#approvals).
3. **run**: a Docker container, with no network and the training rows read-only, trains AutoGluon
   with them and leaves a model package.
4. **evaluate**: the evaluator scores the package on the validation split.
5. **cross_validate**: trains again for each frozen fold and seed (25 times by default), one at a
   time, and records the baseline as the run's champion 1. See [Noise](#cross-validation-and-noise).

The agent picks from what `MLTEAM_BASELINE_PRESETS` and `MLTEAM_BASELINE_TIME_LIMIT_S` allow: by
default a fast preset for at most two minutes. CatBoost is left out, as it takes most of the time
for almost no gain. For a better, slower model, allow bigger presets and more time; that starts a new run. `mlteam status` shows what was chosen, why, and how long
training took. The first run also installs AutoGluon (about 800 MB), which takes a few minutes.
With `MLTEAM_BASELINE=constant` the baseline is one constant prediction instead: the score to beat.

Postgres records the run as an experiment, its hypothesis, with a logical job for each fit: one on
the holdout split with the run's seed, and one for each cross-validation fold and seed. Each try at that job is an attempt under it, with its own
state, container, cost and spend reservation, so a retry adds an attempt and never changes the
job. Only one result per logical job counts, and Postgres enforces it. The reservation is
settled when the attempt ends; nothing releases it on a timer. `mlteam status` shows the
experiment's outcome: a technical failure (`implementation_failed`, `invalid_package`,
`infrastructure_failed`, `evaluation_failed`) is kept apart from `rejected`, which is reserved
for a valid evaluation that fails the acceptance rule.

Steps are checkpointed in Postgres. If `mlteam` stops, for any reason, repeating the command
continues after the last finished step, and never submits a job twice. Only one command drives
a run at a time; others wait.

The agents use Claude by default. Set `ANTHROPIC_API_KEY` in `.env`, or sign in with
`ant auth login`. Each agent can use an OpenAI model instead (see [OpenAI models](#openai-models)).
Either provider gets the brief, the target, the metric and the column names and types. The agents of
`mlteam run` never get values from the data; two agents of `mlteam improve` get
[common ones](#where-the-champion-fails). Each node's reply must fit its schema; an unusable reply is
asked for again twice, and then the run fails with the reason. What each call costs counts towards the spend caps.

Repeating the command with the same data and seed reports the existing run, or goes back to
waiting for it. `--retry` starts the next attempt of a failed or cancelled one. From another
terminal, using the run key or run ID:

```sh
uv run mlteam status <run>
uv run mlteam logs <run>
uv run mlteam cancel <run>
```

### Cross-validation and noise

After the run's own model is scored, the same settings train once per fold and seed: every frozen
fold, with the first 5 of the frozen seeds (`MLTEAM_CV_SEEDS`), which is all of them by default. A run keeps the number of seeds it
started with, so use another `--seed` to try more on the same data. Each model gives a probability per class for the rows of its fold, none of which it was trained on, and
Postgres keeps these with the log loss, Brier score and error of each row. The sealed test rows take
no part. These models train for log loss, whatever metric the data is frozen with.

```sh
uv run mlteam noise <run>       # log loss, Brier and accuracy side by side, with their noise
```

It shows row noise, seed noise and the standard error of each mean, as defined in
[ADR 0007](docs/adr/0007-acceptance-and-caps.md), and the experiment's lineage. Use it to choose the
primary metric, and to check the measured `min_gain`. "Reseed gain" is how far the mean moves when only the seeds change; a
gain much smaller than that says nothing. With only 2 seeds, both it and seed noise are rough guesses.

The time limit is a safety cap: a normal fit ends well before it. One that reaches it is cut off, and
its score depends on how busy the machine was. `mlteam run`, `status`, `noise` and the dashboard flag
such fits, and their scores are never compared as complete: `mlteam improve` does not start from a
baseline that has any, and a proposal ends as untested at its first one. If your baseline has some,
raise `MLTEAM_BASELINE_TIME_LIMIT_S`. mlteam times each fit from outside the training code, and a
proposal whose code changes the limit or switches it off is invalid and is not scored. Ctrl+C stops the fit in progress, and so
does `mlteam cancel` from another terminal, also after the command itself was killed. Between two fits
there is nothing for `cancel` to stop; repeat it. Repeating the run command goes on with the folds that
are missing, and so does repeating it after a fold failed. Hand-built packages, constant baselines and
data frozen with `mae` or `rmse` are not cross-validated.

Only the current attempt at a fold can record a result. One that was replaced, or whose settings have
changed since, is refused if it finishes late, with an error that names the attempt; the dashboard
keeps that error with the step.

### Lab notebook

Every run writes down what it tried, what came of it and why, in Postgres: the hypothesis, what each
step found or how it failed, and what was decided. Failed folds are in it too.

```sh
uv run mlteam notebook search                                  # the newest entries of every run
uv run mlteam notebook search missing age                      # entries with both words, in any form
uv run mlteam notebook search --status implementation_failed   # also --kind, --run and --limit
uv run mlteam notebook show <run>                              # one entry per experiment
```

`--kind` is `hypothesis`, `result` or `decision`. In a search, `or` between words gives a choice.
A status says whether the idea was tested: only `accepted` and `rejected` are, and every failure
reads as untested. A proposal refused because it repeats an earlier one is a decision without a status:
`mlteam notebook search refused` finds them. `show` prints the compact view that agents are to be given, and
then, for you only, why the proposer, the lead and the ML engineer chose what they did in each round. The evaluator's own
error messages are marked "Not shown to agents"; the views that agents read leave them out. The
sealed test score is never in the notebook. Runs from before the notebook have no entries, but
`show` still gives their status.

### Where the champion fails

```sh
uv run mlteam diagnose <run> --data data/titanic/train.csv
```

Scripts compare the champion's cross-validation predictions with the truth and list the few failures
that stand out most: weak subgroups (a feature value, a range, a missing value, or a pair of these),
probabilities that are off, and errors that fall on one true class. A finding must exceed the noise
of rows and seeds, allowing for how many slices were tried. It is a lead to test, not a proven cause.
The command asks no agent and records nothing.

The findings are aggregates. A group of fewer than `MLTEAM_DIAGNOSE_MIN_ROWS` rows (30; never below
10) is not reported, nor is a finding that would let one be worked out from the others. With two
classes, a group needs that many rows of each before its probabilities are judged. The diagnostician
agent, part of [the proposal loop](#improving-the-champion), reads only this report. So, like
[the leakage auditor](#the-leakage-audit) but unlike the other agents, it does see values from the
data: those that at least that many rows share, such as
`Sex = female`, and the rounded limits of ranges.

### Improving the champion

```sh
uv run mlteam improve <run> --data data/titanic/train.csv
```

This runs the proposal loop on a run that has finished. In each round an agent reads where the
champion fails, another proposes two or three changes, and the lead picks one from those the policy
allows. The ML engineer builds it and tries it on a sample. It is then scored on the champion's folds
and seeds, and the acceptance rule decides whether it becomes the champion. Last, the critic looks for
reasons not to trust the result; it gets the evidence without the ruling, and changes nothing.
Columns that the champion drops are taken out of the data before a proposal's code gets it, and the
diagnosis leaves them out.

You need, before the first round:

- **Docker** must be on (`MLTEAM_WORKER_BACKEND=docker`), because agents write code. Without it the
  command stops before it asks or spends anything.
- **The smallest gain and the guards' limits** come from the dataset's noise. When a complete
  baseline is cross-validated, mlteam stores 3 times the seed noise of each metric
  (`MLTEAM_THRESHOLD_MULTIPLIER`), and at least 0.0005 (`MLTEAM_THRESHOLD_FLOOR`), and every campaign on
  that data uses them. `mlteam status` shows them. A later baseline replaces them only if it has more
  seeds. If [the audit](#the-leakage-audit) leads to a drop, they are measured again without the leak,
  and no baseline replaces those.
- **Enough seeds** for that: at least 5 (`MLTEAM_THRESHOLD_MIN_SEEDS`), because fewer often make the
  noise look far too small. A run with fewer cannot be improved, unless you set the limits by hand;
  `mlteam run` warns about it before it trains, and `mlteam improve` stops before it asks anything.
  Both say which settings to change. A baseline from before this rule has 2 seeds by default, so make
  a new one with another `--seed`.
- **`MLTEAM_MIN_GAIN` and `MLTEAM_GUARD_HARD_LIMITS`** override them when set, for every dataset. Leave
  them empty to use the measured ones. Neither these nor the other criteria can change once the
  campaign has begun, also while it waits for your answers about the audit. The measured ones are fixed
  when the first round starts, and that campaign keeps them whatever is stored later.

Rounds go on until the campaign has used its proposals (`MLTEAM_MAX_PROPOSALS`), makes no progress
(`MLTEAM_NO_PROGRESS_LIMIT`), reaches a spend cap, or the lead stops it. A run has one campaign, and
one that has ended stays ended. If the command stops or is killed, repeat it: finished steps and folds
are kept. It pauses, with exit code 1, when:

| It says | What to do |
| --- | --- |
| Waiting for your approval | Answer it (see [Approvals](#approvals)), then repeat the command. Columns flagged by the audit are asked about one by one |
| A fault of the infrastructure | Fix it, for example start Docker, then repeat the command |
| Undetermined: scoring failed and the cause is not known | Look at the logs in `mlteam ui`, then repeat the command with `--reviewed` |

`mlteam status` lists what was tried and which experiment is the champion; `mlteam notebook show` has
the reasons.

#### What a campaign learns from

Before each pick, the proposer and the lead read a digest of every campaign on the same data: what was
tried, what the code really changed, the scores, and why each try ended. The data's hash decides what
the same data is, so a campaign never sees anything of another dataset. An idea that an earlier
campaign refuted is refused, unless the proposal says what is different this time. Ideas that lost for
another reason, such as a bad learning rate or a bug, may be tried again.

- **The diff check** compares the engineer's code with the code it started from, before it trains, and
  flags what goes beyond the idea. It trains either way.
- **The cause of a loss** is recorded once a try has lost. Where the records do not settle it, it is the
  diagnostician's guess, marked as one. The acceptance rule and the critic do not read it. Losses from
  before causes were recorded count as unknown. The next campaign on the data looks at each once, before
  its first proposals and on its own budget.
- **General lessons** (`lessons.py`) and **a recipe card** for each family of models
  (`src/agentic_ml_team/recipes/`) hold for every dataset. Nothing adds to them by itself.
- **For an embedding model**, the proposer also sees how fixed slices of the development queries score,
  and predicts which one its change will move.

To see what each of these is worth, ask the proposer again on a past retrieval campaign:

```sh
uv run mlteam replay-proposer <run> --data data/fiqa
```

It asks for 20 ideas with the digest alone, then for 20 more each time it adds the recipe card, the
slices, and the causes of past losses. It counts how many ideas are close to an earlier one and what
they cite. A reply that is refused is asked for again, as in a campaign. It costs money, so it shows
an estimate and asks first, and it stops at `MLTEAM_REPLAY_CAP_USD`. It trains nothing, only reads the database, and writes to `runs/replays/`,
which Git ignores.

#### The leakage audit

Before round 1, `mlteam improve` looks for columns that give the target away. Two checks flag them:

- **A script** predicts the target from each column alone, on the development rows and the frozen
  folds. It flags a column that reaches at least `MLTEAM_AUDIT_SOLO_SHARE` (0.8) of what the whole
  baseline gains over a constant prediction.
- **An agent**, the leakage auditor, says for each column whether its value is known when a prediction
  is made. It flags those that are not, and notes those it cannot tell. It sees each column's name,
  type, share of missing values, number of distinct values, common values, rounded quartiles and score
  alone. Values that fewer than `MLTEAM_DIAGNOSE_MIN_ROWS` rows share are left out.

Say what the columns mean if their names do not. `--descriptions` takes a JSON file of names and
descriptions, such as `{"pdays": "days since the last campaign's call"}`:

```sh
uv run mlteam improve <run> --data data/titanic/train.csv --descriptions columns.json
```

Nothing is dropped without you: each flagged column is a request to drop it, and the first round waits
for your answers. If you approve any, the champion is trained and scored again without those columns.
The result becomes the champion even though its score is worse, because the old score counted on the
leak. The smallest gain and the guards' limits are then measured again on it. A column whose request you reject stays. The audit runs once per campaign, and a campaign that
began before the audit existed is not audited.

`mlteam final-test` refuses a run until its audit is settled: the audit has finished, every flagged
column has your answer, and the champion was scored again without the ones you agreed to drop.

### Dashboard

```sh
uv run mlteam ui                # http://127.0.0.1:8501; --port picks another
```

It is built with [Node.js](https://nodejs.org) 22 or later. The first start and the first one after an
update install what it needs and build it, which takes about a minute. Nothing on its pages is loaded from
elsewhere.

It goes from the datasets down to one line of code, and every page has its own address:

1. **Datasets** and their versions, with what waits for you and what runs now.
2. **One dataset:** its versions, and its ideas from every campaign by status. An idea that lost for another
   reason is listed as open to retest. The notebook of all its runs can be searched here. A version has its
   evaluation rules, thresholds, sealed test set and runs.
3. **One run:** each round as a graph of its agents, which follows the run as it goes. Click a step to read
   what its agent was asked, said and left. Below it are the tries, the scores and their noise, the folds, the
   error groups, the champions, every agent call, the logs and every problem.
4. **One try:** the proposed method, the decision, what it predicted, why it lost, whether it repeats an
   earlier idea, its code next to the code that it started from, where it ran and for how long, its errors and
   retries, its scores and its cost. Changes that the diff check found outside the idea are coloured, each with
   its reason.

![One try, with its code next to the baseline's](docs/guide/images/dashboard-code.png)

What an agent guessed is marked as a guess. What a run did not record, as older runs did not, is shown as
"not recorded".

The buttons start a run or a campaign, retry, cancel, publish, run the final test, and approve or reject a
request. Each does the same as its command, with the same checks. What costs money, uses the GPU or cannot be
undone asks first, and the final test and opening the sealed test set need the run's name typed in. A command that
you start goes on when you close the page or stop `mlteam ui`. **Commands**, at the top, shows its output and
can stop it. Its files are in `.ui` in `MLTEAM_RUNS_DIR`.

The page listens on this computer only and needs the key in the link that `mlteam ui` opens in your
browser. Each start makes a new key, so an old link stops working. It refuses an order that comes from another
site. To change how often it asks for news, see `MLTEAM_UI_REFRESH_S` in `.env.example`.

While a command runs the run, a panel at the top shows the current step, for how long it has run, what
it waits for, the latest events, and the job's log as it grows.

Each agent call has its prompt, its reply, any reasoning that the provider returned, the model, the
tokens and the cost. These are copies: keys and other secrets are taken out, and a text of more than
100,000 characters loses its middle. mlteam does not ask a model for its reasoning, so there is often
none.

Four tabs show [the proposal loop](#improving-the-champion):

- **Rounds**: what each change gained, and each round's steps in order, with status, time and cost.
  Select a step to see what it did:
  - `propose` has the proposals, and why the proposer chose each.
  - `build` has each try at the code: its error, the fix that followed, the whole change, and why the
    engineer built it that way.
  - `decide` says why the change was accepted or not, with each check of the acceptance rule.
  - `critique` has the critic's answers to the five leakage questions, and its concerns.
  - `lead` has the shadow rule's pick beside the lead's.
- **Scores**: a candidate and its champion on each fold and seed, their means with error bars, and the
  gain against `min_gain`, with the decision.
- **Error groups**: where a champion fails, each group's error rate against that of all rows.
- **Champions**: the run's champions over time, with their scores.

Runs from before migration `0009` have no steps or agent calls recorded. The page, like every
command, needs the newest migration: after an update, run `uv run alembic upgrade head`.

The page is for development. It listens on localhost only and reads Postgres through a connection
that cannot write; approving, cancelling and testing stay in the CLI. It shows errors in full, so
its contents must not be given to agents.

### Settings

Settings come from the environment or from `.env` in the current folder. `.env` is ignored by
Git; never commit credentials.

| Variable | Purpose |
| --- | --- |
| `MLTEAM_DATABASE_URL` | Postgres connection. Required |
| `MLTEAM_MLFLOW_URL` | MLflow tracking server. Unset or empty: MLflow is off |
| `MLTEAM_WORKER_BACKEND` | What runs jobs and packages: `docker` (default) or `local` ([no sandbox](#without-docker)) |
| `MLTEAM_RUNS_DIR` | Where run directories go. Default: `runs/` in the current folder |
| `MLTEAM_WORKER_*` | Memory, CPU and time limits for each job. See `.env.example` |
| `MLTEAM_HAND_BUILT_MAX_BYTES` | Most bytes in a hand-built package. Default: 10000000 |
| `MLTEAM_EVALUATION_DIR` | Split manifests, training rows and sealed test sets, including labels. Keep it private. Default: `evaluation/` in the current folder |
| `MLTEAM_N_FOLDS`, `MLTEAM_N_SEEDS`, `MLTEAM_GROUP_COLUMN` | Cross-validation, fixed when data is frozen. Defaults: 5 folds, 5 seeds, no group column (plain k-fold) |
| `MLTEAM_CV_SEEDS` | How many of the frozen seeds a new run cross-validates with, from the first. Default: 5 |
| `MLTEAM_NOTEBOOK_LIMIT` | The most entries `mlteam notebook search` shows, unless `--limit` says otherwise. Default: 50 |
| `MLTEAM_NOTEBOOK_SCOPE` | What a campaign learns from: `dataset`, every campaign on the same data (default), or `run`, only its own. Fixed when the campaign begins. |
| `MLTEAM_DIGEST_CHARACTERS`, `MLTEAM_DIGEST_CODE_LINES` | The most characters that the digest of the dataset's notebook may take, and the most changed lines of each try in it. Defaults: 30000 and 20. |
| `MLTEAM_RECIPE_CHARACTERS` | The most characters that the recipe card may take. Default: 8000 |
| `MLTEAM_DUPLICATE_SIMILARITY` | How similar two ideas in words are at least, from 0 to 1, for the lead to be told. Default: 0.36 |
| `MLTEAM_SLICE_SHARE` | How large a part of the development queries each slice has, such as the longest. Default: 0.25 |
| `MLTEAM_REFLECT_NOISE`, `MLTEAM_REFLECT_DIFF_CHARACTERS` | A loss is put down to measurement if a gain that counts is within so many standard errors, and the most of the code's diff that the diagnostician reads. Defaults: 2 and 12000. |
| `MLTEAM_MAX_PROPOSALS`, `MLTEAM_NO_PROGRESS_LIMIT`, `MLTEAM_MAX_REFUSALS*` | When a campaign of proposals ends. Defaults: 10 proposals, 5 rounds, 3 refused repeats in a row and 10 in all. |
| `MLTEAM_MIN_GAIN`, `MLTEAM_GUARD_HARD_LIMITS` | The smallest gain worth accepting, and the most each guard metric may get worse (`accuracy=0.01`). Unset: from the [dataset's measured noise](#improving-the-champion). |
| `MLTEAM_THRESHOLD_MULTIPLIER`, `MLTEAM_THRESHOLD_FLOOR` | How those two are measured: this many times the seed noise, and at least the floor. Defaults: 3 and 0.0005. A dataset keeps the values it was measured with. |
| `MLTEAM_THRESHOLD_MIN_SEEDS` | The fewest seeds that they are measured from. At least 2. Default: 5 |
| `MLTEAM_EXPLORE`, `MLTEAM_EXPLORE_MARGIN` | Whether a retrieval campaign [explores with tries](#improving-a-fine-tune), and how much worse than the champion a try may be. Defaults: true, and the smallest gain. |
| `MLTEAM_ACCEPT_POLICY`, `MLTEAM_PRIMARY_METRIC`, `MLTEAM_SCREEN_SEEDS`, `MLTEAM_FAMILY_ALPHA`, `MLTEAM_GUARD_METRICS`, `MLTEAM_GUARD_T` | The rest of the [acceptance rule](docs/adr/0007-acceptance-and-caps.md). See `.env.example` |
| `MLTEAM_BASELINE` | `autogluon` (default) or `constant` |
| `MLTEAM_BASELINE_PRESETS` | The AutoGluon presets the agent may choose, separated by commas: `medium_quality` (default), `good_quality`, `high_quality`, `best_quality` |
| `MLTEAM_BASELINE_TIME_LIMIT_S` | The longest AutoGluon may train, in seconds: a [safety cap](#cross-validation-and-noise). Default: 120 |
| `MLTEAM_RUN_CAP_USD`, `MLTEAM_MONTH_CAP_USD` | Spend caps. Defaults: 10 and 150 |
| `MLTEAM_GPU_CAP_H`, `MLTEAM_GPU_FIT_LIMIT_S` | The GPU hours of one run, and the longest that one job may hold the GPU, in seconds. Defaults: 6 and 1800 |
| `MLTEAM_NEURAL_TIME_LIMIT_S`, `MLTEAM_NEURAL_MEMORY_MB`, `MLTEAM_NEURAL_CPUS` | The longest that one fine-tune may train, in seconds, and what each GPU job of a retrieval run may use. Another time limit makes a new run. Defaults: 900, 3072 and 4 |
| `MLTEAM_BUDGET_REQUEST_EXPIRY_H` | Hours a run's request for more budget waits for you. Default: 24 |
| `ANTHROPIC_API_KEY` | Claude. Optional after `ant auth login` |
| `MLTEAM_DIAGNOSE_*` | What `mlteam diagnose` looks for and reports. See `.env.example` |
| `MLTEAM_PROPOSE_MIN`, `MLTEAM_PROPOSE_MAX` | How many proposals the proposer hands back at a time. Defaults: 2 and 3. |
| `MLTEAM_REPLAY_IDEAS`, `MLTEAM_REPLAY_IDEAS_PER_CALL`, `MLTEAM_REPLAY_CAP_USD` | For `mlteam replay-proposer`: how many ideas it asks for with each kind of context, how many of them in one call, and its own spend limit in dollars. Defaults: 20, 5 and 3. |
| `MLTEAM_PROPOSE_MODEL` | The model for the proposer, like the agents' models below. |
| `MLTEAM_DETECT_MODEL`, `MLTEAM_BASELINE_MODEL`, `MLTEAM_DIAGNOSE_MODEL`, `MLTEAM_CRITIQUE_MODEL` | The model for each agent, as `anthropic:<model>` or `openai:<model>`. Without a provider it is a Claude model. Default: `claude-sonnet-5-5` |
| `MLTEAM_AUDIT_SOLO_SHARE` | How much of the baseline's gain a column may reach alone before [the leakage audit](#the-leakage-audit) flags it. Default: 0.8 |
| `MLTEAM_AUDIT_MODEL` | The same for the leakage auditor. Default: the critic's model |
| `MLTEAM_DIFF_CHECK_MODEL` | The same for the diff check. Default: the critic's model |
| `MLTEAM_LEAD_MODEL` | The same for the lead, which picks the next proposal. |
| `MLTEAM_BUILD_*` | How the ML engineer tries a candidate's code on a sample, and how often it may repair it. See `.env.example`. |
| `MLTEAM_DETECT_MODEL`, `MLTEAM_BASELINE_MODEL`, `MLTEAM_DIAGNOSE_MODEL`, `MLTEAM_CRITIQUE_MODEL`, `MLTEAM_ENGINEER_MODEL` | The model for each agent, as `anthropic:<model>` or `openai:<model>`. Without a provider it is a Claude model. Default: `claude-sonnet-5-5` |
| `OPENAI_API_KEY` | OpenAI. Needed only if an agent uses an `openai:` model |
| `MLTEAM_MODEL_PRICES` | Model prices, as JSON. Claude's are built in; OpenAI models need theirs here |
| `MLTEAM_DOCKER_USD_PER_HOUR` | Price of local compute. Default: 0 |
| `MLTEAM_GPU_BACKEND`, `MLTEAM_MODAL_GPU` | Where fine-tunes train: `local` (default) or [`modal`](#gpu-jobs-on-modal), and on which GPU there: `L4` (default) or `A10` |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Modal. Needed only to train there |
| `KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` and `KAGGLE_KEY` | Kaggle, for `mlteam data fetch`. Or `access_token` or `kaggle.json` in `~/.kaggle` |
| `MLTEAM_MODELS_DIR` | The model cache. Default: `models/` in the current folder |
| `MLTEAM_DATA_DIR` | Where fetched data goes. Default: `data/` in the current folder |
| `POSTGRES_*`, `MLFLOW_PORT` | Settings for the local containers |

When a run ends, its metrics and artifacts are copied to MLflow, at http://127.0.0.1:5001 by
default, tagged `mlteam.run_id`. Its scores follow once they are recorded, as
`validation_<metric>` and `test_<metric>`. Only the evaluator writes those names: a step's own
metrics named like that are left out, and listed in the `mlteam.ignored_metrics` tag. If MLflow is down, the run is still recorded, and
`uv run mlteam publish <run>` copies the results later.

### OpenAI models

Set `OPENAI_API_KEY`, name the model for one or more agents, and add its price in US dollars per
million tokens, from OpenAI's pricing page. In `.env`, with your own model and prices:

```sh
MLTEAM_BASELINE_MODEL=openai:<model>
MLTEAM_MODEL_PRICES={"openai:<model>": {"input": <price>, "output": <price>, "cache_write": <price>}}
```

A model without a price is refused before the run starts, because its spend could not count
towards the caps. OpenAI caches prompts by itself, and some models charge more for that; if yours
lists no cache write price, repeat the input price. If long prompts cost more, also set
`long_prompt_tokens` (the size above which they do), `long_input`, `long_output` and
`long_cache_write`. Calls use OpenAI's standard service tier, so give the standard prices, plus
any regional surcharge your account pays. Cached input is counted at the full input price.

### Spend caps

A run's cost is its compute plus its LLM calls. A run stops when it has cost $10, or when all runs together have cost $150 in a calendar month
(UTC). `--budget` can lower the cap for a run but not raise it. Local Docker time costs $0.

A job reserves the most it can cost when it starts. What is reserved and not charged yet counts as
spent for anything new, in this run and, for the monthly cap, in every other: a new job gets a
shorter time limit or is refused, and models are not asked. A job that already runs is stopped only
when the money is really spent. If a job's command died, its reservation stays until you repeat the
command or stop the job with `mlteam cancel <run>`.

GPU time on your own machine costs $0 too, so it has a cap in hours: `MLTEAM_GPU_CAP_H` for each run.
All of a run's training jobs that have the GPU count, and so does scoring on it. When the hours run
out, the job that runs is stopped and the campaign pauses; it does not end. Finished folds are kept, and
the candidate stays untested. Raise the cap and repeat the command to go on. A job that holds the GPU
for longer than `MLTEAM_GPU_FIT_LIMIT_S` is stopped by itself and recorded as failed.

A job on Modal counts towards these hours and also costs money, so it counts towards the caps in dollars too,
as if there were no free credit.

### Scoring a model package

A model package is a Docker image that the evaluator runs itself, without network access. A run
produces one by writing a folder to `/output/package` with `predict.py` and a `requirements.txt`
with pinned versions. When the job succeeds, `mlteam` builds the folder and records the image ID,
and only that image can be scored for the run:

```sh
uv run mlteam evaluate <run> --data train.csv
```

`mlteam run` scores the package itself; `evaluate` is for scoring it again or by hand.

A run can also use a package you wrote, in place of the agents' baseline:

```sh
uv run mlteam run --data data/titanic/train.csv --brief "Predict survival" --package examples/titanic-hand-built
```

The folder holds `predict.py`, `requirements.txt` and any other text files, without subfolders,
up to `MLTEAM_HAND_BUILT_MAX_BYTES` in all. No agent is asked anything. `mlteam` copies the files
it read into the run's directory, under `inputs/`, and the run's job sees that copy read-only at
`/package`, with no network as usual. The job leaves the files as its package, which is then built and scored as usual. The run key's hypothesis is
`hand-` and a hash of the files, so changing a file starts a new run, and repeating the command
with the same files reports or resumes the same one.
`uv run mlteam package <folder> --tag <name>`
checks that a folder builds.

Installing requirements can run any code, so it happens in a sandbox that reaches only PyPI. The
build log names any other host it tried. Requirements must therefore come from PyPI, not from
Git, other URLs or local files. The result is kept as a `mlteam-requirements:<hash>` image, so
packages with the same `requirements.txt` install it once; these images can be deleted at any time.

`predict.py` is
called with `--input <parquet> --output <parquet>`. The input holds the features and a
`mlteam_row_id` column, but not the target. The output must hold two columns,
`mlteam_row_id` and `prediction`, with one row for each input row.

#### Encoder packages

For retrieval, a package is a folder with `encode.py`, called with `--input <parquet> --output
<parquet>`, and with `--artifacts <folder>` when it should use a model that training left there. The
input holds `id`, `text` and `role` (`query` or `passage`); the output must hold `id` and `vector`. The
evaluator checks the vectors and ranks the passages itself. The package is built on the neural base
image (see [GPU jobs](#gpu-jobs)) and may not have a `requirements.txt`. mlteam's own is
`src/agentic_ml_team/neural_baseline/`. See [ADR 0004](docs/adr/0004-model-package-contract.md).

### The sealed test set

`freeze` sets the test rows and their labels aside. No run or model package is given the labels.
The test set is opened once for each version of the data, and only after you approve:

```sh
uv run mlteam final-test <run>  # refused, and asks for your approval
uv run mlteam approve <run>     # or: uv run mlteam reject <run>
uv run mlteam final-test <run>  # scores the test set, for the first and last time
```

It scores the run's champion: the baseline, or what `mlteam improve` made of it. Add `--data` with the
run's data file the first time. Cross-validation left only a model for each fold, so the champion's
code first trains on every development row (all but the test rows), with the settings it was
cross-validated with. That happens before you are asked, once for each champion, and the approval
covers exactly the package that came of it. The score is of this package.

That training is checked like a fold's. If the time limit cut it off, an agent's code changed the
limit, or it left no regular package folder, the command stops: nothing is asked, and the test set
stays sealed. Repeating the command trains again. After a cut-off that helps only if the PC was busy, as
the limit is one of the champion's settings and more rows take longer. Otherwise raise
`MLTEAM_BASELINE_TIME_LIMIT_S` and make a new baseline and champion. A training from an earlier version
that fails this check, or whose files under `runs/` are gone, is done again. That needs `--data`,
and your approval once more if it leaves another package.

A champion that came from `mlteam improve` needs Docker for all of this, because agents wrote its code.

A baseline is refused if mlteam's training code or the `MLTEAM_WORKER_*` limits have changed since
its cross-validation: it would be another model. Undo that, or make a new baseline.

Runs that are [not cross-validated](#cross-validation-and-noise) have no champion. They are scored with
their own package, and need no `--data`. A run whose cross-validation has not finished is refused:
repeat its `mlteam run` command first. A run with [a leakage audit](#the-leakage-audit) that is still
open is refused too, also after you approved the opening: answer its requests, and repeat
`mlteam improve` if you agreed to a drop. If its campaign ended before that, use another run. With
several runs, one of these stops them all.

A champion gets the frozen metric, the log loss, the Brier score and the accuracy, all from one
prediction. Postgres also keeps the losses of each test row, so that champions can be compared row by
row. A run without a champion gets the frozen metric only. MLflow gets the scores, as
`test_<metric>`, but no rows. Agents get none of this.

**To compare several runs on the test set, score them together.** It does not open again, so a run
that is left out can never be scored on this version of the data:

```sh
uv run mlteam final-test <run> <run> --data <file>  # trains each champion, and asks about each
uv run mlteam approve <run>                         # once for each run; the request names the others
uv run mlteam final-test <run> <run>                # scores them all, or none
```

All of them must have used the same data. An approval is for exactly this list and these packages.
With another list, or once a run has a new champion, you are asked about every run again.

**A retrieval run** has its baseline scored next to its champion, so that one opening compares them.
Give `--data` with the run's data folder each time:

```sh
uv run mlteam final-test <run> --data data/fiqa  # fine-tunes both on all development queries, and asks
uv run mlteam approve <run>                      # one approval, for both models
uv run mlteam final-test <run> --data data/fiqa  # scores both on nDCG@10 and recall@100
```

If the champion is the baseline, it is scored alone. The approval covers each model's encoder package
and the weights that training left. The test queries' text reaches the two encoder packages only after
you approve, and their labels never leave mlteam. MLflow gets the baseline's scores as
`test_baseline_<metric>`.

If a package fails before giving a score, nothing is recorded for any of them, the approvals still
stand and the test set stays sealed. Data that was scored before mlteam could take several runs
counts as opened.

### Approvals

Dropping a column, changing the split, a full GPU run, opening the test set and more budget need
your approval (ADR 0007). Only these commands give it; no agent can:

```sh
uv run mlteam status <run>                  # what is asked, why, and the request's number
uv run mlteam approve <run> --request <n>   # or: uv run mlteam reject <run> --request <n>
uv run mlteam run ...                       # or mlteam improve: the same command as before goes on
```

`--request` can be left out if only one request waits. An approval covers exactly what was shown: if
the change, the code or settings it starts from, or its cost is different later, you are asked
again. After a rejection the run goes on without the change; a baseline then keeps every column.
Postgres records who decided, what and when, and the lab notebook shows it, except for the test set:
agents read the notebook.

A run may ask once for more budget, for one proposal it cannot afford. No answer within
`MLTEAM_BUDGET_REQUEST_EXPIRY_H` (24 hours) counts as a no. An approved amount is added once, to
that run only, and counts towards the monthly cap. Proposals, and so all requests but the
baseline's and the test set's, come from `mlteam improve`. No agent files a budget request yet.

### Network access

Sandboxes have no network, apart from the hosts listed in `src/agentic_ml_team/network.py`. A
sandbox that may reach some hosts has no route to anything else; its only way out is a proxy that
checks each connection and reports what it blocks in the job's logs. Code that ignores the proxy
just fails to connect, which only shows in the logs if the code prints it.

### GPU jobs

A job that asks for it gets this machine's GPU, and the model cache read-only at `/models`. It has no
network, like any other job. One job at a time may have the GPU; a second one is refused with an error
that names the first. See [ADR 0013](docs/adr/0013-gpu-jobs.md).

```sh
uv run mlteam models fetch bge-small-en-v1.5   # 134 MB into models/ (MLTEAM_MODELS_DIR)
uv run mlteam gpu-check                        # a smoke job: 10,000 passages, time and peak VRAM
```

You need an NVIDIA GPU, a current driver, and Docker Desktop on WSL 2 (`wsl --update`). The first GPU
job builds the neural base image, `mlteam-neural:<hash>`: PyTorch with CUDA, transformers and
sentence-transformers, several GB. Everything neural shares that one image. When its requirements
change, a new one is built and the old one can be deleted.

Only models listed in `model_cache.py` can be fetched, each at one revision and checked against the
hash of every file. No checkpoint trained on FiQA's train split may be listed.

#### GPU jobs on Modal

Fine-tunes can train on a GPU at [Modal](https://modal.com) instead. Scoring and everything else stay on
this machine. See [ADR 0014](docs/adr/0014-gpu-jobs-at-a-cloud-provider.md).

1. Make a Modal account and add your card there. Modal asks for one before it gives a GPU.
2. In Modal's settings, set the workspace's budget to $30. That is the free credit of a month, so no more
   than that is used.
3. Make a token at https://modal.com/settings/tokens, and put it in `.env` as `MODAL_TOKEN_ID` and
   `MODAL_TOKEN_SECRET`.
4. Run the smoke job there. It uses some cents of the credit:

   ```sh
   uv run mlteam gpu-check --on modal
   ```

   If it fails with "no free GPU", try the other kind: `MLTEAM_MODAL_GPU=A10`, or `L4`. Modal does not
   charge for the wait.

5. Set `MLTEAM_GPU_BACKEND=modal`, and start a new run: with `mlteam run`, or, without training a
   baseline again, [from a finished one](#reusing-a-finished-baseline). A run's tries keep to the GPU that
   it was made for, so a run from this machine cannot go on at Modal.

With the default limits, an hour costs about $1.10 on an L4 and $1.35 on an A10. Your training data, the code that
agents wrote and the model cache are uploaded to your own Modal workspace; no keys are. What a job used is
deleted there when the job is removed, except the model cache.

#### Neural training jobs

Every neural training job starts with mlteam's runner, which runs the `train.py` next to it in a process
of its own. At the time limit it kills that process and all that it started, removes what it left as its
package, and fails the job. Its report, `mlteam_fit.json`, has the time taken as seen from outside, the
limit, whether the script was cut off, and the peak VRAM.

`train.py` gets the training folds' questions and relevance pairs and the whole corpus in `/data`, the
model cache in `/models` and its settings in `settings.json` next to it. It leaves its model in
`/output/package`, which the encoder package gets later as `--artifacts`. The held-out questions are
not in the job. mlteam's own `train.py` fine-tunes bge-small with an in-batch contrastive loss: see
`src/agentic_ml_team/neural_baseline/`, and `neural.py` for the settings.

#### Cross-validating a fine-tune

A run on a retrieval dataset asks no agent and needs no API key. Its steps are:

1. **run**: a small job puts the run's encoder package in place.
2. **evaluate**: the untrained start model is scored on every development query. That is a reference for
   the run, kept as its validation score. It is no experiment, so it never becomes a champion.
3. **cross_validate**: for each fold and seed, mlteam's fine-tune trains on the other folds' queries.
   The encoder package then encodes the fold's queries and all passages with that model, and the
   evaluator ranks them exactly. The baseline becomes champion 1.

Each query has a loss of 1 minus its nDCG@10, and one of 1 minus its recall@100. They are in Postgres
where the rows of a table have theirs, so `mlteam noise` and the dataset's thresholds work the same. No
job is given a held-out label, or anything of a test query. A fit that its time limit cut off is not
scored: half a fine-tune is not a smaller model, as it is with AutoGluon.

If the command stops, repeat it: only the missing fits are done. Fits and encodings all count towards the
run's [GPU hours](#spend-caps). Use `MLTEAM_CV_SEEDS` to choose how many of the frozen seeds are used.

#### Reusing a finished baseline

A campaign belongs to one run. To start another campaign on a baseline that is already measured:

```sh
uv run mlteam run --data data/fiqa --baseline <run>
uv run mlteam improve <new run> --data data/fiqa
```

The first command trains and scores nothing. The new run gets its own copy of the baseline's scores and
scoring image, and its cost and GPU hours start at zero. The gate and its limits are the same. Until the
new run's campaign begins, repeating the command gives the same run; after that, a new one.

The tries may train on another GPU than the baseline did, for example on Modal with a baseline from this
machine: set `MLTEAM_GPU_BACKEND` before the first command. Scoring stays on this machine either way, with
the baseline's own image. The run records which baseline it reuses and what each side trained on.
`mlteam status`, the notebook and the dashboard show it. How much the GPU alone changes a score has not been
measured, so be careful with a gain that only just passes.

It is refused if the baseline is not finished, is of other data, was made by another version of mlteam's
fine-tune or scoring code, or if its scoring image is no longer in Docker.

#### Improving a fine-tune

```sh
uv run mlteam improve <run> --data data/fiqa
```

This is [the proposal loop](#improving-the-champion), with the same limits and notebook. It needs
these in `.env`, and refuses to start without them:

```sh
MLTEAM_PRIMARY_METRIC=ndcg_at_10
MLTEAM_GUARD_METRICS=recall_at_100
```

It explores loosely and is strict about a champion:

1. **A proposal is a try.** It is scored on every fold with the first seed only
   (`MLTEAM_SCREEN_SEEDS`) and compared with the champion's mean score. It is flagged *above* the bar,
   *within* it or *below* it. The bar is the smallest gain measured for the dataset, or
   `MLTEAM_EXPLORE_MARGIN`.
2. **Only a try below the bar is dropped**, which means worse than the champion by more than the bar.
   Every other stays alive until there is a new champion. The lead sees its flag, and a later proposal
   may build on it. A guard that got much worse is noted, but does not drop a try.
3. **The lead nominates a live try** if it believes in it. The try is then trained again from scratch,
   with fresh seeds, on every fold, as many seeds as the baseline has. Only those fits count, and they
   must pass the same [acceptance rule](docs/adr/0007-acceptance-and-caps.md) as on a table. If it fails,
   the try is over.

The lead is told what a nomination costs in GPU hours and how many are left. Once the campaign has used
its proposals, or made no progress for too long, the lead may still nominate live tries before it ends.
A live try uses up a proposal but does not count as a round without progress. `MLTEAM_EXPLORE=false`
puts every proposal before the rule, as on a table. Neither setting can change once the campaign has
begun.

What else differs from a table:

- **No leakage audit:** there are no columns.
- **The diagnosis** groups queries by their length, the word they ask with, how many passages answer them,
  and how many words they share with those. `mlteam diagnose` shows it. No agent gets a query, a passage or
  an ID.
- **A proposal** changes the loss, the negatives, the schedule or the number of epochs, or else one thing
  in words. The start model cannot change, as only one is in the model cache.
- **The ML engineer** may write `train.py`, and nothing else. A change of numbers that the
  baseline's code already reads needs no engineer. Code is refused before it trains if it changes only
  comments, never reads a setting that the proposal sets, or by the engineer's own word leaves part of
  the idea out.
- **Scoring is always the baseline's.** Its own image, with mlteam's `encode.py`, encodes the texts of every try: the
  instruction, at most 512 tokens, half precision. The model that training leaves must keep the start
  model's pooling, prompts, modules and tokenizer, which is checked after every fit. Training is free, and
  so is its text length (`max_tokens`).
- **The sample.** The code first trains on about `MLTEAM_BUILD_ROWS`
  queries, or two full batches if that is more, with 2,000 passages. Its encoder package is then checked
  on other queries. That all runs on the GPU and counts towards the GPU hours.
- **A fit over its time limit** ends the candidate as untested, and counts as a round without progress.

### Phase 0 gate

The phase 0 gate checks the foundations on real data. It fetches Titanic with
`mlteam data fetch titanic` and runs the hand-built package in `examples/titanic-hand-built` with
`mlteam run --package`. It then checks that:

- the package is scored on validation, and recorded in Postgres and MLflow under the same run ID;
- the sealed test set is scored once after approval and refused the second time;
- a package looking for test labels, secrets or the network finds none, and a probe that does
  find something fails the run.

It needs Postgres, Docker and a Kaggle key in `~/.kaggle` (`access_token` or `kaggle.json`; tests do
not read keys from `.env`), and is not part of CI:

```sh
uv run pytest -m gate
```

It uses a throwaway database, evaluation folder and MLflow. That alone would not keep the
benchmark apart: the split depends only on the data and the seed, so freezing the real Titanic
file anywhere sets aside the same test rows as a real campaign. The gate therefore never reads
or scores Titanic's test rows. Real Titanic is scored on validation only, and the sealed test set
checks use a made-up Titanic-shaped table, new each time.

## Development

```sh
uv run mlteam --help            # CLI
uv run pytest                   # quick tests, in parallel (no Docker, Postgres or API key)
uv run pytest --full            # every test, as CI runs them (start Postgres first, below)
uv run pytest tests/test_run.py # just the tests named, slow or not
uv run pytest -m gpu            # jobs on a real GPU; needs the model cache (see GPU jobs)
uv run ruff check .             # lint
uv run ruff format .            # format
uv run mypy                     # type-check
```

The quick set leaves out tests marked `slow`: those that use Docker, Postgres or the network.
A file whose tests are all slow says so with `pytestmark = pytest.mark.slow`, and a test that
uses the Postgres or MLflow fixtures counts as slow without a marker. In the quick set, a test
that starts Docker or connects to Postgres fails at once and asks to be marked slow. The quick
set takes under a minute; the full set takes much longer. Naming files, tests or
a `-m` expression runs exactly what is named, so `uv run pytest tests/test_run.py` runs that file's
slow tests too.

CI always runs the full set, in 4 parallel jobs that each have their own Postgres; lint, format and
mypy have a job of their own. The slowest files are shared out by name in
`.github/workflows/ci.yml`; any other file, a new one included, runs in the `rest` job.

Tests get the default settings: they do not see `.env`, or settings and keys in your shell. The one
exception is `MLTEAM_DATABASE_URL`, for the server that holds their throwaway databases.

Before a full run, or any run of slow tests, start Postgres (a native server will do); Docker must
be running too, except for `tests/test_local.py`:

```sh
docker compose up -d --wait postgres
```

Both sets run in parallel with pytest-xdist: `quick_workers` (8) and `full_workers` (4) under
`[tool.pytest.ini_options]` in `pyproject.toml` set the number of workers, and `-n` on the
command line overrides them (`-n 0` runs in one process). Workers do not get in each other's
way: each has its own throwaway database, containers and images are named after a run ID or a
fresh UUID, and the tests that use MLflow share one worker, so a run starts MLflow once.

## Layout

| Path | Purpose |
| --- | --- |
| `src/agentic_ml_team/cli.py` | Command-line entry point |
| `src/agentic_ml_team/kaggle_data.py` | Downloading Kaggle data and recording its version |
| `src/agentic_ml_team/uci_data.py` | Downloading Adult Income and Bank Marketing from UCI |
| `src/agentic_ml_team/beir_data.py` | Downloading FiQA-2018 from BEIR |
| `src/agentic_ml_team/graph.py` | The supervisor graph: steps, checkpoints and resuming |
| `src/agentic_ml_team/loop.py` | The proposal loop's graph, `mlteam improve` |
| `src/agentic_ml_team/audit.py` | The leakage audit before the first round |
| `src/agentic_ml_team/agents.py` | What each agent asks its model |
| `src/agentic_ml_team/spec.py` | The model spec and each node's output schema |
| `src/agentic_ml_team/llm.py` | Calls to an LLM, their cost and retries |
| `src/agentic_ml_team/providers.py` | The LLM providers: Claude and OpenAI |
| `src/agentic_ml_team/models.py` | Model names and prices |
| `src/agentic_ml_team/execution.py` | Submitting, following and cancelling a run's job |
| `src/agentic_ml_team/worker.py` | Worker interface and the Docker backend |
| `src/agentic_ml_team/modal_worker.py` | The Modal backend, for neural training jobs |
| `src/agentic_ml_team/local.py`, `local_job.py` | The local backend: jobs and packages as plain processes |
| `src/agentic_ml_team/network.py` | Hosts that sandboxes may reach |
| `src/agentic_ml_team/gateway.py` | The proxy that enforces it |
| `src/agentic_ml_team/packages.py` | Building model packages in a sandbox |
| `src/agentic_ml_team/model_cache.py` | The pretrained models that jobs may start from |
| `src/agentic_ml_team/gpu_check.py`, `gpu_smoke/` | `mlteam gpu-check` and its job |
| `src/agentic_ml_team/tracking.py` | Copying results to MLflow |
| `src/agentic_ml_team/spend.py` | Costs and spend caps |
| `src/agentic_ml_team/evaluator.py` | Running and scoring model packages |
| `src/agentic_ml_team/encoding_setup.py` | Checking that a trained model is encoded as the baseline's is |
| `src/agentic_ml_team/encoders.py` | Running encoder packages, checking their vectors and ranking passages |
| `src/agentic_ml_team/neural.py` | Neural training jobs: their inputs, settings and report |
| `src/agentic_ml_team/neural_runner/` | Holds a neural `train.py` to its time limit |
| `src/agentic_ml_team/neural_changes.py` | What a proposal may change about a fine-tune |
| `src/agentic_ml_team/neural_brief.py` | What agents are told about FiQA and the training contract |
| `src/agentic_ml_team/neural_engineer.py` | How the ML engineer builds and tries an embedding model |
| `src/agentic_ml_team/query_diagnostics.py` | Groups of queries that the champion does worse on |
| `src/agentic_ml_team/neural_baseline/` | mlteam's bge-small fine-tune and its `encode` |
| `src/agentic_ml_team/scoring.py` | Frozen evaluation rules and recorded scores |
| `src/agentic_ml_team/cross_validation.py` | A fit per fold and seed, per-row losses, lineage, champion 1 |
| `src/agentic_ml_team/query_folds.py` | Folds over queries, the sealed test queries, and what a fit gets of them |
| `src/agentic_ml_team/retrieval_metrics.py` | nDCG@10 and recall@100 for each query |
| `src/agentic_ml_team/retrieval_cv.py` | The same for a fine-tune over query folds, and the untrained reference |
| `src/agentic_ml_team/reuse.py` | Starting a run from another run's finished baseline |
| `src/agentic_ml_team/retrieval_final.py` | The final test of a fine-tune, next to the run's baseline |
| `src/agentic_ml_team/noise.py` | Row and seed noise of per-row losses |
| `src/agentic_ml_team/approvals.py` | Approval requests and the user's decisions |
| `src/agentic_ml_team/store.py` | Postgres persistence |
| `src/agentic_ml_team/schema.py` | Check that the database is at the newest migration |
| `src/agentic_ml_team/records.py` | Recording steps and LLM calls |
| `src/agentic_ml_team/ui/` | The API of the dashboard, `mlteam ui` |
| `frontend/` | The dashboard itself, a React app. `npm run check`, `npm test` and `npm run build` there check and build it |
| `migrations/` | Database migrations (Alembic) |
| `examples/titanic-hand-built/` | A hand-built Titanic model package, used by the phase 0 gate |
| `docs/` | Design doc, glossary and ADRs |
