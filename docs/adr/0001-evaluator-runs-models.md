# 0001 Evaluator runs models in its own sandbox

Status: accepted (Dec 18, 2026)

Agents hand the evaluator a model location, not predictions. The evaluator loads and runs the model in a separate sandbox, for validation scores and for the one final test score.

Why: predictions files could be produced from the wrong split or tampered with; running the model keeps scoring identical and test labels unreachable.
Trade-off: the evaluator needs a model packaging contract and its own compute.
