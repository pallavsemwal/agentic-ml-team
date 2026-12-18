# 0005 Worker backends: Docker now, RunPod first in the cloud

Status: accepted (Dec 18, 2026)

The worker interface ships with a `docker` backend for development and `runpod` as the first cloud backend.

Why: GPU runs drive cost, and RunPod's rates are in the budget.
Trade-off: CPU-heavy tabular runs may be cheaper elsewhere later; the interface keeps that open.
