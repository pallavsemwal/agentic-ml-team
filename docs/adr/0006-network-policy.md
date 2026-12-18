# 0006 Network policy for sandboxes

Status: accepted (Dec 18, 2026)

Agent sandboxes reach only PyPI and the Hugging Face Hub. The evaluator sandbox has no network.

Why: limits exfiltration of data and test labels, and stops agents from fetching answers.
Trade-off: datasets and paper indexes must be mounted, not downloaded inside a run; images must be built before scoring.
