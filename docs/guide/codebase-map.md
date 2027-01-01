# Codebase map

The code is in `src/agentic_ml_team/`. To follow a run, read `cli.py`, then `graph.py`, then
`execution.py`.

## Modules

**Commands and settings**

| Module | What it does |
| --- | --- |
| `cli.py` | Every `mlteam` command. Turns errors into short messages |
| `config.py` | Settings from the environment and `.env` |
| `errors.py` | `MlteamError`, the base for errors a user can act on |

**The agents**

| Module | What it does |
| --- | --- |
| `graph.py` | The four steps, their order, checkpoints and resuming |
| `agents.py` | The prompts, and checks on the agents' choices |
| `baseline.py`, `autogluon_baseline/` | What the baseline builder may choose, and the scripts that train AutoGluon and predict |
| `spec.py` | The model spec and the shape each reply must have |
| `llm.py` | Asks a model, charges the cost, asks again if the reply is invalid |
| `providers.py` | The Claude and OpenAI clients |
| `models.py` | Model names and prices |
| `tools.py` | Registry for agent tools. Refuses any tool that could approve something or open the test set. No agent uses tools yet |

**Running jobs**

| Module | What it does |
| --- | --- |
| `runs.py`, `run_key.py` | Start or retry a run; build its key |
| `workspace.py` | Creates the run's folder, which is its own Git repo |
| `execution.py` | Submits, follows, cancels and records the run's job |
| `worker.py` | Starts Docker containers with memory, CPU, time and network limits |
| `modal_worker.py` | Runs neural training jobs on a GPU at Modal, if that is switched on |
| `packages.py` | Builds a model package into a Docker image |
| `network.py`, `gateway.py` | The hosts a sandbox may reach, and the proxy that enforces it |
| `untrusted.py` | Safe checks on files written by a job |
| `renaming.py` | Renaming a folder that Windows may have locked for a moment |

**Data and scoring**

| Module | What it does |
| --- | --- |
| `kaggle_data.py`, `uci_data.py` | `mlteam data fetch`: Kaggle competitions, and Adult Income and Bank Marketing from UCI |
| `splits.py`, `frozen.py` | Make the splits and folds; check they have not changed |
| `evaluator.py` | Runs a model package and reads its predictions |
| `scoring.py` | Freezes the rules; records validation scores, and the test scores of the one opening |
| `cross_validation.py` | Fits and scores every fold and seed; lineage and champion 1 |
| `retrieval_cv.py` | The same for a fine-tune over query folds; the untrained reference |
| `retrieval_final.py` | The final test of a retrieval run: its champion and its baseline, in one opening |
| `noise.py` | Row noise, seed noise and standard error |
| `thresholds.py` | The smallest gain and guard limits from a dataset's seed noise |
| `metrics.py` | `METRICS`, those that data is frozen with: accuracy, f1_macro, roc_auc, mae, rmse. `PLUGINS`, those that the gate can use: a loss for each row, query or fold |
| `query_folds.py` | `freeze_queries` for retrieval, and the inputs of a fit without other queries' labels |
| `retrieval_metrics.py` | nDCG@10 and recall@100 for each query, as BEIR computes them |
| `approvals.py` | Approval and budget requests, your answers, and what each covers |

**The proposal loop**

| Module | What it does |
| --- | --- |
| `loop.py` | `mlteam improve`: the loop's steps, their order, pausing and resuming |
| `audit.py` | The leakage audit before round 1: a script that scores each column alone, and an agent that asks whether each is known when a prediction is made |
| `proposals.py` | What an agent may propose; finds repeats, refuses and counts them |
| `near_repeats.py` | When two changes are the same idea with another number or in other words |
| `diagnostics.py` | Scripts that find where the champion fails. Reports aggregates only; `mlteam diagnose` shows them |
| `query_diagnostics.py` | The same for an embedding model: groups of queries that it does worse on |
| `diagnostician.py` | The agent that reads their report and names likely causes |
| `proposer.py` | The agent that turns the diagnosis into two or three proposals, knowing what was tried before |
| `neural_changes.py`, `neural_brief.py` | For a retrieval run: what a proposal may change, and what agents are told |
| `campaigns.py` | The tries of every campaign on the same data, which of them can be compared, and what became of each idea |
| `digest.py` | What the proposer and the lead read before each pick: the digest of those tries, with the lessons, the recipe card and the slices |
| `lessons.py`, `recipe.py`, `recipes/` | General lessons for every task, and the recipe card of each family of models. Only a person changes them |
| `slices.py` | Fixed groups of development queries with their scores, and whether a proposal's prediction held |
| `reflection.py` | Why a try lost: plain code where the records tell, else one call to the diagnostician. Also looks once at older losses that no one explained |
| `replay.py` | `mlteam replay-proposer`: asks the proposer again on a past campaign, with more context each time |
| `policy.py` | Which proposals may run, and when the campaign ends |
| `engineer.py` | The agent that writes a candidate's code. Tries it on a sample and repairs it |
| `diff_check.py` | Flags what a candidate's code changed beyond its idea, before it trains. It stops nothing |
| `neural_engineer.py` | How a candidate embedding model is built and tried |
| `lead.py` | The agent that picks the next proposal from the policy's allowed list, nominates a live try, or stops. A fixed shadow rule picks too, and the notebook shows where they differ |
| `acceptance.py` | Whether a proposal becomes the champion, and how a try is flagged. The deciding policy is swappable |
| `exploring.py` | The live tries of a retrieval campaign, and what nominating one costs |
| `critic.py` | The agent that looks for leakage and other reasons not to trust a scored proposal. It flags concerns in the notebook and never decides |

**Records**

| Module | What it does |
| --- | --- |
| `store.py` | The Postgres tables |
| `schema.py` | Checks that the database is at the newest migration, before a command or the page uses it |
| `jobs.py` | Experiments, logical jobs, attempts and results |
| `notebook.py` | The lab notebook: `record` adds an entry; the compact view and the searches read it |
| `spend.py` | Costs and caps |
| `records.py` | Records each step and LLM call as it starts and ends |
| `tracking.py` | Copies results to MLflow |
| `ui/` | The API of the dashboard (`mlteam ui`). `server.py` guards it, `reads.py` has what it shows and `writes.py` what the user can do. `launcher.py` starts commands that outlive the page, and `build.py` builds the app. `queries.py` reads the records; `views.py`, `try_view.py` and `history.py` turn them into the pages of a run, a try and a dataset. `judgements.py` reads what was guessed of a try. `rounds.py` and `sequence.py` put the loop in order, `explain.py` says why a change was accepted, `live.py` what runs now, `charts.py` makes the charts and `code_view.py` the code before and after |

## Outside `src/`

| Path | What it is |
| --- | --- |
| `migrations/versions/` | Database changes, numbered in order |
| `frontend/` | The dashboard's React app: `src/pages/` has a file for each level. Its types (`types.ts`) are checked against replies recorded from the API |
| `tests/` | Tests, with fake Claude and OpenAI servers |
| `examples/titanic-hand-built/` | A small working model package |
| `compose.yaml` | Local Postgres and MLflow |
| `data/`, `runs/`, `evaluation/` | Created as you work. Ignored by Git |

## Where do I change...?

| To change | Look at |
| --- | --- |
| What an agent is asked | `agents.py` |
| What an agent must answer | `spec.py`, then the step in `graph.py` |
| The order of steps | `STEPS` and `_build` in `graph.py`; for the loop, `LOOP_STEPS` and `_build` in `loop.py` |
| A setting | `config.py`, `.env.example` and the main README |
| A table | `store.py`, plus a new file in `migrations/versions/` |
| A metric | `METRICS` in `metrics.py`; for the gate, `register` a `MetricPlugin` there |
| How a proposal is accepted | `POLICIES` in `acceptance.py`, after reading [ADR 0007](../adr/0007-acceptance-and-caps.md) |
| A host a sandbox may reach | `network.py`, after reading [ADR 0006](../adr/0006-network-policy.md) |
