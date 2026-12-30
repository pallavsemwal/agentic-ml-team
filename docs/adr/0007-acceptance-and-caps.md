# 0007 Acceptance rule, approval gates and spend caps

Status: accepted (Dec 18, 2026); acceptance rule replaced (Dec 23, 2026, planning doc D-002: 6.1b, decided in 6.3); `min_gain` and guard limits measured per dataset (Dec 28, 2026, #127)

## Acceptance rule

Every number is a config value with a phase 1 default, not a constant in code. All are fixed in the run spec before the first proposal and do not change during a run. No agent can change them.

| Config value | Phase 1 default |
|---|---|
| `n_folds` | 5, grouped (passengers sharing a ticket or family stay in one fold) |
| `n_seeds` | 5 frozen with the data; experiments use the first 2 (`MLTEAM_CV_SEEDS`, Pallav, Dec 25, 2026), paired between candidate and champion |
| `primary_metric` | log loss; any per-row score is allowed (log loss and Brier will both be tested) |
| `max_proposals` | 10 evaluated proposals per run, counting those dropped early; refused duplicates do not count |
| `family_alpha` | 0.05, the false-accept budget for the whole run |
| `accept_t` | 2.58, derived from `family_alpha / max_proposals` (one-sided, Bonferroni) and recalculated when either changes |
| `min_gain` | 3 x the dataset's `s_seed` in `primary_metric`, at least 0.0005 (see below); `MLTEAM_MIN_GAIN` overrides it |
| `guard_metrics` | accuracy (the competition's metric for Titanic), plus at most 2 more |
| `guard_t` | 1.645 |
| `guard_hard_limit` | one per guard, the same way from that guard's own `s_seed`; `MLTEAM_GUARD_HARD_LIMITS` overrides it |
| `no_progress_limit` | 5 rounds |

The rule:

- For each row and seed, the paired gain is champion loss minus candidate loss on `primary_metric`, on the same folds and seeds. Positive means the candidate is better. The mean gain averages over all rows and seeds.
- Row noise `s_row`: average each row over the seeds, then take the standard deviation of those row averages. Seed noise `s_seed`: average each seed over the rows, then take the standard deviation of those seed averages.
- `SE = sqrt(s_row² / rows + s_seed² / seeds)` and `t = mean gain / SE`.
- Accept only if `t > accept_t`, the mean gain is at least `min_gain`, and no guard fails. If SE is zero, reject.
- A guard fails if its own t is below `-guard_t`, or if it gets worse by more than its hard limit.

The loop:

- Run one seed across all folds first. Drop the proposal if its mean gain is zero or negative; it still counts toward `max_proposals`.
- Otherwise run the remaining seeds and apply the rule. The critic comes after scoring and may flag concerns, but the rule decides.
- Log t, mean gain, `s_row` and `s_seed` for every proposal, including rejected and dropped ones, so other thresholds can be replayed.
- The last accepted experiment stays the champion; a rejected one never changes it. Pallav opens the sealed test set once for each data version, for one or more finished runs together (ADR 0001).
- Before the first proposal, the baseline is scored with both log loss and Brier and their noise compared (ticket #37). The choice of `primary_metric` is fixed from that, not by which score accepts more changes.

The code: `acceptance.py` holds this rule behind a policy interface, chosen by `MLTEAM_ACCEPT_POLICY`, so another policy (such as an LLM judge) can be compared with it on the same measurements. `Acceptance.judge` is the only code that makes a new champion, whichever policy decides. It accepts nothing before every seed has run, and refuses to start while `min_gain` or a guard's hard limit is neither measured nor set. `policy.py` holds the proposal cap and the stop rules.

Measured thresholds (`thresholds.py`, #127): one number cannot suit every dataset, so `min_gain` and the guard limits are a multiple of the seed noise of the dataset's first complete baseline. They are stored once per dataset version in `dataset_thresholds`, and later baselines or settings do not change them. A baseline with one seed, or with fits cut off by the time limit, sets none. On Bank, `s_seed` of 0.00047 gives 0.00141, against 0.0015 chosen by hand.

Rerun tolerance: 1% relative (config).

## Approval gates

Approval is needed for full GPU runs, dropping a column, changing the split and opening the test set.

The code (`approvals.py`, #17):

- Dropping a column covers the baseline builder's choice too, not only proposals. After a no, the baseline keeps every column.
- An approval is for one exact action. Its request holds a hash of the change, the code and settings it starts from and leads to, and its cost. If any of these changes, a new approval is needed.
- Opening the test set for several runs takes an approval for each of them. Its hash covers the whole list, every run with its package, and the request names the others. So it counts for no other list and not for the run alone, and an approval for a run alone counts for no list (#136).
- Only `mlteam approve` and `mlteam reject` answer a request. A separate operator credential for them comes with the database roles (plan ticket T4.6).
- While a request waits, work that needs no approval goes on; with nothing else to run, the run pauses instead of stopping.
- A run may ask once for more budget, for one proposal it cannot afford, with a cheaper scored experiment as evidence. The request expires after `MLTEAM_BUDGET_REQUEST_EXPIRY_H` (24), which counts as a no. An approved top-up equals the proposal's cost, is added once to that run's cap, and counts towards the monthly cap.

## Spend caps

$10 per run and $150 per month during the prototype (config). Enforced outside the model; a breach kills the run. Unresolved reservations count against both caps until reconciled (ADR 0009): new work, model calls included, may only use what is neither spent nor reserved, and so may a budget request. Only real spend stops a job that runs, so a job is never stopped for its own reservation.

Why: the rule is frozen before the first experiment so no agent can move the goalposts. Two noise terms are needed because a lucky seed lifts every row at once, which a row-only test cannot see. The run-level budget keeps the chance of accepting noise at about 5% over 10 proposals.
Trade-off: 10 fits per proposal with 2 seeds, 25 with 5 (early dropping lowers this). `s_seed` from 2 seeds is a rough guess that is often far too small, which makes `t` too large, so `min_gain` is better measured with 5 seeds; the floor limits the harm when 2 seeds happen to agree. Folds share training data, so true noise is somewhat larger than SE suggests. The lead picks proposals after seeing earlier results on the same rows, so Bonferroni is not a full guarantee; the sealed test set is the final check. A separate confirmation set, alpha spending and nested cross-validation were left out for phase 1 (planning doc 6.1b, section 7).
