# 0009 Job recovery: Postgres ledger, fencing tokens and reconciliation before retry

Status: accepted (Dec 23, 2026, planning doc section 7.2)

- **Postgres is the source of truth** for jobs, attempts and results (extends ADR 0002). The worker backend and MLflow are never asked "what happened" except through reconciliation (below).
- **Logical job.** The unit of work is (experiment, fold, seed). Each logical job has exactly one authoritative result, enforced by a unique constraint. A later attempt can never overwrite a recorded result.
- **Attempts are rows.** Each try at a logical job is its own attempt row, with its backend job ID, status, timestamps and fencing token. Attempts are never updated into one another or deleted.
- **Fencing token.** Starting an attempt takes a strictly increasing token for its logical job. Every protected write (attempt status, the authoritative result, spend charges) carries the token and is refused if a newer token exists. A stale supervisor or a slow worker therefore cannot clobber newer state.
- **Reservations are never released by a timer.** A reserved slot or budget is released only when the attempt reaches a known terminal state, through reconciliation or an explicit cancel.
- **UNKNOWN state.** When the supervisor cannot tell whether an attempt is still running (crash, lost connection, interrupted submit), the attempt is marked UNKNOWN. Before any retry, the supervisor reconciles with the backend: it asks for that backend job's actual state, records it, and cancels or collects it. Only then may a new attempt start.
- **Heartbeat** means the supervisor's last successful status read of the job from the backend. It is not a signal sent by the job. A missing heartbeat means the supervisor has lost sight of the job, and leads to UNKNOWN and reconciliation, never to an automatic retry.

Why: crashes and network splits must never produce two results for one (experiment, fold, seed), double-charge spend, or let a stale writer win. Reconciling first means a job that is still running is never duplicated.
Trade-off: an extra status read before every retry, and attempts stay blocked while the backend can't be reached. More rows and constraints in the schema.
