# 0008 Agent node design

Status: accepted (Dec 18, 2026)

- Data detective and diagnostician are script-first: predetermined scripts with options, LLM reads results; code-writing fallback when data is unusual, logged in the notebook.
- Baseline builder and ML engineer are coding nodes with a turn limit.
- Fixed graph edges; the lead decides only which proposal runs and when to stop.
- The proposer turns the diagnosis into two or three proposals (two to four until #119), each aimed at a finding. It sees aggregates, the compact notebook and every earlier proposal with its outcome. Code checks that each is possible and refuses exact repeats (#97).
- Near-repeats are refused too, with the earlier idea named, and the proposer gets a short list of what was tried or is queued (#126). This goes beyond planning doc 7.2, which refused exact matches only and asked for a review of missed ones first: in the Bank campaign, isotonic calibration was tested after sigmoid calibration had failed. It is plain logic and leans towards letting an idea through: the same technique on other columns is another idea, and so is one that was rejected against an earlier champion. A change in words gives the columns that it is for in a field of its own, which code checks; its text is not searched for them, since in the Bank data `previous`, `default` and `campaign` are columns (#140).
- The ML engineer changes only Python files. Settings are applied by code, and the environment stays the champion's. It tries its code on a small sample first, and sees errors without values from the data (planning doc 8.2, 9.2; #93).
- Every node returns a validated schema; two retries, then fail.
- The proposer, the lead and the ML engineer each give a short reason for what they chose. It goes in the lab notebook, for the user. A proposal is stored without its reason, so the lead and the critic judge without it (#114).
- The loop is a graph of its own, `mlteam improve`, after the graph of `mlteam run` (#101). The acceptance rule needs `min_gain` and the guards' limits, which come from the baseline's measured noise or from the user (ADR 0007), so a finished baseline comes first. The criteria are fixed when the first round starts, after the leakage audit and any drop that it led to (#135).
- The loop's counters are worked out from Postgres each time, not kept in the graph's checkpoint, so a resumed command cannot count twice.
- The critic gets a fresh context with evidence only. It answers a fixed list of leakage questions, adapted from RD-Agent, and flags concerns; it never decides (ADR 0007). It is told that `train.py` never gets a held-out row, and code refuses a `held_out_fit` concern that rests on that file alone (#115).
- Columns that the champion drops are taken out of the data by mlteam, not by `train.py`, which an agent may rewrite: before a candidate trains or predicts, on the sample, on each fold, in the refit and in its final test. The diagnosis leaves them out, the engineer is told that they are gone, and the critic gets the list, since no feature can come from them (#121).
- A leakage audit runs before round 1. A script scores each column alone, out of fold, and an agent says whether each is known when a prediction is made. Either flags a column, and neither drops it: each goes to the `drop_column` gate. Two checks, because a leak can be too weak alone for the script, and a name can tell the agent too little. The champion without the approved columns is scored again and crowned without the acceptance rule, which would always reject the loss of a leak (#128). Until that is done, the final test refuses the run (ADR 0007).
- The lead picks from the policy's allowed list or stops; code checks the pick again after its reply. A shadow rule picks by the evidence order of planning doc 5.1b, and the lab notebook records both picks and whether they differ (#95).
- Model per node: Sonnet for lead, engineer, researcher, critic; Haiku for write-ups and logs (prices to be rechecked). The provider is chosen per node too, with Anthropic as the default: see [ADR 0010](0010-llm-providers.md).

Why: predictable, testable behaviour early; LLM freedom only where the task needs code.
Trade-off: fixed edges can't skip steps; revisit once phase 2 runs are logged.
Open: whether the diagnostician needs code-writing in practice (defaulted to the same fallback as the detective).
