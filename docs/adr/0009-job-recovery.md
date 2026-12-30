# 0009 Job recovery: logical jobs, attempts, fencing and reconciliation before retry

Status: accepted (Dec 23, 2026, planning doc D-003: 7.1b, decided with amendments in 7.2; heartbeat definition decided by Pallav, Dec 23)

## Four guarantees, fixed in code with no switch

1. **Postgres is the source of truth** for experiments, jobs, attempts, results and spend (extends ADR 0002). LangGraph checkpoints recover orchestration only; when they disagree, Postgres wins.
2. **A fencing token on every protected write.** Writes to attempt state, results, spend and the spec go through one path that checks the token, and Postgres refuses a write that carries an old one.
3. **One authoritative result per logical job.** A logical job is (experiment, fold, seed); Postgres enforces at most one authoritative result for it.
4. **Reservations are never released by a timer.** An unresolved reservation counts against the run and monthly caps until it is reconciled.

With any of these off, a test run could give a wrong result without anyone noticing. Failure handling is tested with a fake backend that delays, drops or duplicates replies, not by switching guarantees off.

## Jobs and attempts

- Each try at a logical job is its own attempt row, with its state, submission ID, backend ID and cost. The attempt number is not part of the key.
- Attempt states: queued, running, unknown, finished, failed, lost.
- The attempt, a deterministic submission ID and its spend reservation are saved in one transaction before submitting. If the backend ID is missing after a crash, the supervisor looks the job up by submission ID before doing anything else.
- Only the current eligible attempt may commit a result, even if an older attempt finishes first. Late outputs are kept for audit and never count.

## Lease and heartbeat

- One active supervisor per run. The lease row holds the holder, the fencing token, the heartbeat and an expiry, all on Postgres time. Taking over a stale lease increases the token by one; a live lease cannot be taken.
- **The heartbeat is the supervisor's last successful status read of the job**, stamped with Postgres time. Jobs never write to Postgres.
- When the heartbeat is older than the lease expiry, the attempt becomes UNKNOWN. That means contact was lost, not that the job died.

## Reconciling an UNKNOWN attempt

Before any retry, the supervisor asks the backend about that attempt (Docker by container name and the `mlteam.submission` label; RunPod by pod name):

- still running: back to running, keep waiting;
- finished: collect the result, finished;
- failed or gone: lost, then apply the retry policy;
- backend unreachable: the run pauses and Pallav decides.

## Retries

- A new attempt starts only after the backend confirms the old one is inactive and no result can be recovered. While the status is uncertain, the run pauses.
- Up to 2 automatic retries for transient local Docker failures. Paid RunPod retries need approval. Deterministic code errors go back to the coding agent, not to a retry.

## Money and manual clearing

- Spend is reserved at submit and settled at the end. While a job runs, its charges come out of its reservation, so only the rest of it counts on top of the costs, in the current month. The check of the caps and the reservation happen under one lock for all runs, always taken after the run's own lock. If the final charge stays unknown, the full reservation counts until reconciled.
- Only the operator can clear a stuck attempt or reservation, through an `mlteam` command agents cannot call. Each correction logs the operator, time, reason, original reservation and final accounted cost.

## Config values

Heartbeat interval (30 s), lease expiry (120 s), provisioning and execution timeouts, retry policy and limit per backend, duplicate-refusal limits (planning doc 7.2), and image retention (ADR 0004). The four guarantees above are not config.

Priority: correctness, then cost control, then availability, then performance.

Why: crashes and network splits must never give two results for one (experiment, fold, seed), double-count spend, or let a stale supervisor write. Reconciling first means a job that is still running is never duplicated.
Trade-off: a run will sometimes stop and wait for Pallav instead of carrying on. An extra status read before every retry, and more rows and constraints in the schema.
