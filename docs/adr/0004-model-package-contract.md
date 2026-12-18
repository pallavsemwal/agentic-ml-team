# 0004 Model package is a Docker image with a predict command

Status: accepted (Dec 18, 2026)

Every candidate is handed to the evaluator as a Docker image from the run's pinned environment, with `predict --input <parquet> --output <parquet>`.

Why: one contract for AutoGluon, PyTorch and custom runners; the evaluator never imports agent code into its own process.
Trade-off: image build time and storage per candidate; tracking and point-cloud tasks need an input format that fits Parquet or an agreed extension.
