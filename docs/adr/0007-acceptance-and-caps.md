# 0007 Acceptance rule, approval gates and spend caps

Status: accepted (Dec 18, 2026)

- Accept a change only if the mean paired gain over 3 seeds exceeds 2x the seed spread.
- Rerun tolerance: 1% relative.
- Approval needed for: full GPU runs, dropping a column, changing the split, opening the test set.
- Caps: $10 per run, $150 per month (prototype). Killed outside the model when hit.

Why: frozen before the first experiment so no agent can move the goalposts.
Trade-off: noisy tasks with few seeds may reject real gains; revisit per task after the first campaign.
