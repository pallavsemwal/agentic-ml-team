"""Evaluator: runs model packages itself and scores them. Stub.

- A model package is a Docker image exposing
  ``predict --input <parquet> --output <parquet>``.
- The evaluator sandbox has no network access.
- Every run is scored on validation; the sealed test set is scored once.
"""
