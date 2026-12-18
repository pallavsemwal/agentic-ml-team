# 0002 Postgres is the source of truth; MLflow is metrics only

Status: accepted (Dec 18, 2026)

Postgres stores runs, proposals, decisions and the lab notebook. MLflow stores metrics, parameters and artifacts, linked by run ID.

Why: one place decides what happened; graph resume and stop rules read Postgres.
Trade-off: two stores to keep in sync by run ID.
