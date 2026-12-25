# Developer guide

Start here if you are new. Each page is short; read them in this order.

1. [Setup](setup.md): install, `.env`, Postgres, first run, common errors
2. [How a run works](run-flow.md): what happens between `mlteam run` and a score
3. [Codebase map](codebase-map.md): what each module does and where to change things
4. [Reading results](results.md): where everything is stored, and how to see what the agents said
5. [Tests and workflow](workflow.md): fast tests, branches, pull requests

## The project in one minute

`mlteam` is a command-line tool. You give it a dataset and a sentence about the problem. A small
team of LLM agents decides what model to try, a Docker container builds it, and a separate
evaluator scores it.

Three ideas explain most of the code:

- **Agents never score themselves.** The evaluator runs the model on rows the training job did not
  get. A final test set stays sealed until a person approves opening it.
- **Postgres is the record.** If the program dies, repeating the command continues from the last
  finished step. MLflow only holds a copy of the metrics and artifacts.
- **Money and network are limited by code, not by prompts.** Spend caps, approvals and sandbox
  network rules are enforced outside the agents.

## What works today, and what does not yet

| Works | Not built yet |
| --- | --- |
| Two agents: data detective and baseline builder | Agents that write code, propose changes or critique |
| A baseline trained by AutoGluon, with settings an agent picks | A baseline builder that writes code |
| One score, on a fixed validation split | Cross-validated scores; the folds are already made |
| Jobs in local Docker | Cloud jobs (RunPod) |

The design documents describe the full plan, so they are ahead of the code.
[`TASKS.md`](../TASKS.md) lists the planned tickets; GitHub issues show which are open.

## Where else to look

| For | Read |
| --- | --- |
| Every command and setting | [Main README](../../README.md) |
| What a word means | [Glossary](../GLOSSARY.md) |
| Why something was decided | [ADRs](../adr/) |
| The full plan | [Design doc](../Agentic_ML_Team_Design_Doc.md) and [planning doc](../planning/ml-agent-research-and-planning.md) |
