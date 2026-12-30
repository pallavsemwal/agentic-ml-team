# 0001 Evaluator runs models in its own sandbox

Status: accepted (Dec 18, 2026)

Agents hand the evaluator a model location, not predictions. The evaluator loads and runs the model in a separate sandbox, for validation scores and for the one opening of the sealed test set.

Why: predictions files could be produced from the wrong split or tampered with; running the model keeps scoring identical and test labels unreachable.
The one opening (#136): it scores a fixed list of champions, so that runs on the same data can be compared, and each on every metric, because a metric that is left out can never be added. All of it happens in one transaction: if a package fails, nothing is recorded or shown and the set stays sealed. Postgres enforces it, not only the code. `test_openings` has one row for each data version, a trigger takes test scores only in the transaction that made that row, and neither can be changed or deleted afterwards. A test set scored before this counts as opened. Agents never get test scores or the losses of test rows: neither is in the notebook, and no step of a campaign reads them.
Trade-off: the evaluator needs a model packaging contract and its own compute.
