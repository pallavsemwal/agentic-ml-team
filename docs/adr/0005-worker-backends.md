# 0005 Worker backends: Docker now, RunPod first in the cloud

Status: accepted (Dec 18, 2026). Changed by ADR 0014: Modal is the first cloud backend, and RunPod is not built yet.

The worker interface ships with a `docker` backend for development and `runpod` as the first cloud backend.

Why: GPU runs drive cost, and RunPod's rates are in the budget.
Trade-off: CPU-heavy tabular runs may be cheaper elsewhere later; the interface keeps that open.
