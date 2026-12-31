# 0007 Acceptance rule, approval gates and spend caps

Status: accepted (Dec 18, 2026); acceptance rule replaced (Dec 23, 2026, planning doc D-002: 6.1b, decided in 6.3); `min_gain` and guard limits measured per dataset (Dec 28, 2026, #127), from at least 5 seeds and again after a leak is dropped (Dec 30, 2026, #135); retrieval campaigns explore, and only nominations are judged (Dec 31, 2026, #183)

## Acceptance rule

Every number is a config value with a phase 1 default, not a constant in code. All are fixed in the run spec before the first proposal and do not change during a run. No agent can change them.

| Config value | Phase 1 default |
|---|---|
| `n_folds` | 5, grouped (passengers sharing a ticket or family stay in one fold) |
| `n_seeds` | 5 frozen with the data; experiments use the first 5 (`MLTEAM_CV_SEEDS`; 2 from Dec 25, 2026 until #135), paired between candidate and champion |
| `primary_metric` | log loss; any metric plugin (`metrics.PLUGINS`) is allowed (log loss and Brier will both be tested) |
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
- A metric that is one score for a whole fold, such as F1, is paired over folds: each fold's gain is averaged over its seeds, and `s_fold` is the standard deviation of those averages. `SE = sqrt(s_fold² × (1 / folds + 1 / (folds - 1)) + s_seed² / seeds)`, where the second fraction allows for the training rows that folds share (Nadeau and Bengio, 2003). `accept_t` and `guard_t` become the values with the same chance in a t distribution with `folds - 1` degrees of freedom: 4.60 and 2.13 with 5 folds. Fold x seed is not taken as independent scores: in simulations of a change that is only noise, with a target of 0.5 accepted of 100, that accepted 0.8 to 15, and 7 or more where a change's errors on rows persist over seeds. The rule here accepted at most 0.3. The cost is power: F1 needs a much larger gain than a per-row metric, and more folds help more than more seeds.
- A guard fails if its own t is below `-guard_t`, or if it gets worse by more than its hard limit.

The loop:

- Run one seed across all folds first. Drop the proposal if its mean gain is zero or negative; it still counts toward `max_proposals`.
- Otherwise run the remaining seeds and apply the rule. The critic comes after scoring and may flag concerns, but the rule decides.
- Log t, mean gain, `s_row` and `s_seed` for every proposal, including rejected and dropped ones, so other thresholds can be replayed.
- The last accepted experiment stays the champion; a rejected one never changes it. Pallav opens the sealed test set once for each data version, for one or more finished runs together (ADR 0001).
- Before the first proposal, the baseline is scored with both log loss and Brier and their noise compared (ticket #37). The choice of `primary_metric` is fixed from that, not by which score accepts more changes.

The code: `acceptance.py` holds this rule behind a policy interface, chosen by `MLTEAM_ACCEPT_POLICY`, so another policy (such as an LLM judge) can be compared with it on the same measurements. `Acceptance.judge` is the only code that makes a new champion, whichever policy decides. It accepts nothing before every seed has run, and refuses to start while `min_gain` or a guard's hard limit is neither measured nor set. `policy.py` holds the proposal cap and the stop rules.

Measured thresholds (`thresholds.py`, #127): one number cannot suit every dataset, so `min_gain` and the guard limits are a multiple of the seed noise of a complete baseline on the dataset. They are stored per dataset version in `dataset_thresholds`, and later settings do not change them. A baseline with fits cut off by the time limit sets none. On Bank, `s_seed` of 0.00047 gives 0.00141, against 0.0015 chosen by hand.

What replaces them, and when they are fixed (#135):

- They need at least `MLTEAM_THRESHOLD_MIN_SEEDS` seeds (5). With 2, the measured noise is less than half of the real one about 38% of the time. Fewer seeds store nothing, and rows that fewer once stored are not used. So the default of `MLTEAM_CV_SEEDS` went from 2 to 5. A run with too few cannot start a campaign unless every limit is set by hand, even if another run has measured the dataset, because a drop would have to be measured with its own seeds.
- A baseline with more seeds replaces one with fewer.
- After an approved drop, the clean champion's noise replaces what is stored, in the transaction that makes it the champion. No baseline replaces that, however many seeds it has, since it may have the leak again. The one exception is a row of too few seeds, which is not used anyway.
- The measured limits are fixed after the audit and any rescoring, when round 1 begins. The campaign keeps them in its state and in the notebook, and later changes of the stored ones do not touch it.
- What the user sets is compared from the campaign's start. A change is refused during the audit's pause too: the audit and the rescoring show scores, and a limit chosen after seeing them is not fixed in advance.
- A campaign from before #135 has only the resolved criteria. If it had reached round 1 it keeps them. If it was still paused in the audit, it fixes them as above, and the limits may be set by hand then, as its baseline may have had too few seeds.

Exploring (`acceptance.Exploration`, `exploring.py`, #183), for campaigns on a retrieval run only:

- A proposal is a try. It runs the first seeds, and no rule accepts it. Its gain is flagged above, within or below a margin: `explore_margin`, by default `min_gain`. Below, which means worse by more than the margin, it is dropped. Any other stays alive while its champion stands, also with a gain below zero or a guard over its limit, which is only noted.
- A try is compared with the champion's mean over all its seeds, and not with the same seed. One seed of the champion is noisier, and the first seed of a champion that was a try helped to choose it.
- The lead may nominate a live try. It is trained again on every fold, with as many seeds as the baseline has and that neither the baseline nor any try used: seeds 5 to 9 after 0 to 4. The rule above then judges those fits alone, unchanged. The seed of the try does not count, as the try was chosen for it.
- The nomination's seeds are paired with the baseline's in order (5 with 0, and so on). A seed does nothing alike in two recipes, so this is as good as the same seeds, and the baseline need not be trained again. A later champion has the fresh seeds itself.
- `accept_t` is still shared over `max_proposals`, although only nominations are tested, so it is stricter than it has to be.
- A live try uses one of `max_proposals` and leaves `no_progress_limit` as it is. When either ends the campaign, the lead may still nominate live tries first.
- A proposal may build on a live try (`proposals.base_id`). It is compared with the champion all the same.
- `explore` and `explore_margin` are fixed when round 1 begins, like the other criteria. A campaign from before #183 goes on without exploring.

Rerun tolerance: 1% relative (config).

## Approval gates

Approval is needed for full GPU runs, dropping a column, changing the split and opening the test set.

The code (`approvals.py`, #17):

- Dropping a column covers the baseline builder's choice too, not only proposals. After a no, the baseline keeps every column.
- An approval is for one exact action. Its request holds a hash of the change, the code and settings it starts from and leads to, and its cost. If any of these changes, a new approval is needed.
- Opening the test set for several runs takes an approval for each of them. Its hash covers the whole list, every run with its package, and the request names the others. So it counts for no other list and not for the run alone, and an approval for a run alone counts for no list (#136).
- A retrieval run has its baseline scored with its champion, in one opening with one approval. Both are trained again on every development query. Its hash covers, for each, the encoder package and the weights that training left, as they are right before the opening. The baseline is in the request because its scores use up the opening too (#180).
- The final test refuses a run whose leakage audit is open: not finished, a flagged column without an answer, or an approved drop that the champion does not have yet. It is checked before anything is trained or asked and again before the opening, for every run on the list. A rejected drop is settled. A run that never had an audit is not refused (#153).
- Only `mlteam approve` and `mlteam reject` answer a request. A separate operator credential for them comes with the database roles (plan ticket T4.6).
- While a request waits, work that needs no approval goes on; with nothing else to run, the run pauses instead of stopping.
- A run may ask once for more budget, for one proposal it cannot afford, with a cheaper scored experiment as evidence. The request expires after `MLTEAM_BUDGET_REQUEST_EXPIRY_H` (24), which counts as a no. An approved top-up equals the proposal's cost, is added once to that run's cap, and counts towards the monthly cap.

## Spend caps

$10 per run and $150 per month during the prototype (config). Enforced outside the model; a breach kills the run. Unresolved reservations count against both caps until reconciled (ADR 0009): new work, model calls included, may only use what is neither spent nor reserved, and so may a budget request. Only real spend stops a job that runs, so a job is never stopped for its own reservation.

GPU time on the user's machine costs no money, so its cap is in hours: 6 for each run (`MLTEAM_GPU_CAP_H`), and 30 minutes for each job (`MLTEAM_GPU_FIT_LIMIT_S`). Unlike a spend cap, hours that run out pause the campaign and do not end it, and the candidate in progress is neither rejected nor counted. Nothing is reserved: one job at a time has the GPU, and a run's jobs follow each other (#171).

Why: the rule is frozen before the first experiment so no agent can move the goalposts. Two noise terms are needed because a lucky seed lifts every row at once, which a row-only test cannot see. The run-level budget keeps the chance of accepting noise at about 5% over 10 proposals.
Trade-off: 25 fits per proposal with 5 seeds, 10 with 2 (early dropping lowers this). `s_seed` from 2 seeds is a rough guess that is often far too small, which makes `t` too large, so `min_gain` is measured with at least 5 seeds. Folds share training data, so true noise is somewhat larger than SE suggests. The lead picks proposals after seeing earlier results on the same rows, so Bonferroni is not a full guarantee; the sealed test set is the final check. A separate confirmation set, alpha spending and nested cross-validation were left out for phase 1 (planning doc 6.1b, section 7).
