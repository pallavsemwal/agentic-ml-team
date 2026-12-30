# 0011 A local backend without a sandbox, for development

Status: accepted (Dec 25, 2026, requested by Pallav in #67)

`MLTEAM_WORKER_BACKEND=local` runs jobs and model packages as plain processes instead of containers. `docker` stays the default, in CI and until the cloud backend.

- The contract is the same: `predict --input --output` on Parquet files, the same logs, run states and records.
- A package is identified by a hash of its files (`local:<hash>`), and its pinned requirements go into a virtual environment, from wheels only.
- A small supervisor process enforces the time limit and records the job's end, even if mlteam has exited.
- There is no sandbox, no network block and no memory or CPU limit. Every command that runs something warns about it. Jobs get a short list of environment variables, without keys.

Why: Docker Desktop takes up to half of a 16 GB PC and freezes Windows; daily work should not need it.
Trade-off: ADR 0006 does not hold in this mode, and the code could read the sealed test labels. That is acceptable only while the code comes from us. Once agents write their own code, real runs use a sandbox: `mlteam improve` and the ML engineer refuse to run such code in this mode (#93). So does `mlteam final-test`, for a champion that came from a proposal, before it trains, asks for approval or opens the test set (#133). A baseline or a hand-built package still works.
