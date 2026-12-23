# 0007 Acceptance rule, approval gates and spend caps

Status: accepted (Dec 18, 2026); acceptance rule revised (Dec 23, 2026, planning doc section 6.3)

## Acceptance rule

Every number below is a config value read at run start and recorded with the run. None is hard-coded, and none can be changed by an agent during a run.

- **Design.** The candidate and the incumbent are scored on the same grouped K-fold split (default K = 5, grouped by the data detective's group column when there is one) under the same S paired seeds (default S = 5). Pairing is by (fold, seed).
- **Metric.** The primary metric defaults to log loss, computed from the package's per-row probabilities (ADR 0004). It can be swapped per task in config. Accuracy is a guard metric by default.
- **Gain and its noise.** The gain is the mean paired difference in the primary metric. Its standard error combines row noise (sampling of rows within folds) and seed noise (variation across the paired seeds).
- **Threshold.** The z threshold comes from the run's false-accept budget spread across the proposal cap: with budget α and at most N proposals per run, each test uses α / N, and the threshold is the matching one-sided normal quantile. Raising the proposal cap therefore raises the bar.
- **Accept** only if the gain beats the threshold times its standard error, **and** the gain is at least `min_gain`, **and** no guard metric gets worse by more than its guard limit.
- **Calibrating `min_gain` and the guard limits.** Both are set from baseline noise measured at the start of each run, by repeating the baseline over the same folds and seeds. They are not fixed numbers across tasks.

Rerun tolerance: 1% relative (config).

## Approval gates

Approval is needed for full GPU runs, dropping a column, changing the split and opening the test set.

## Spend caps

$10 per run and $150 per month during the prototype (config). Enforced outside the model; a breach kills the run.

Why: the rule is frozen before the first experiment so no agent can move the goalposts. Deriving the threshold from a run-level false-accept budget keeps the chance of accepting noise bounded however many proposals are tried. Calibrating to measured noise stops one fixed margin from being too strict on stable tasks and too loose on noisy ones.
Trade-off: 25 fits per candidate (5 folds × 5 seeds) is expensive. Small or very noisy tasks may reject real gains. The noise measurement adds a fixed cost at the start of every run.
