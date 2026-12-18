"""Store: Postgres persistence. Stub.

- Postgres is the source of truth for runs, proposals, decisions and the lab
  notebook. MLflow holds metrics and artifacts only.
- A run has a UUID run ID and a run key, ``dataset@version/hypothesis/seed/rung``,
  which is unique in Postgres.
"""
