<!--
Snapshot of the Google Doc "ML Agent Research and Planning", taken Dec 23, 2026
(revision AIABs58fChr9Ll4FuilInix2xBEjKGRuDCVrm2q2inykClJlzXImm7W2A8w01CvXXg3ALwkZi7YnuIqAUHNz8EtfEuOyMUBDbHz1Q3Zgqos).
-->

> **Dated snapshot, not the live source.** The live document is the Google Doc
> [ML Agent Research and Planning](https://docs.google.com/document/d/1RB9GU8IQiPs1ay1YfdiBGNV0s8y89wVeaYOucPF53Kc/edit).
> This copy was converted to Markdown on Dec 23, 2026, with the text left as written. Where they differ, the Google Doc wins.
> Later sections take precedence over earlier drafts: the final decisions are 5.3 (D-001), 6.3 (D-002), 7.2 (D-003),
> 8.3 (D-004), 9.2 (D-005) and 10.2 (D-006).

## Document style guide — shared by all contributors
**Use one Heading 1 per decision: D-001 — Lead and policy. Use Heading 2 for numbered subsections: 5.1 Claude — Proposal; 5.2 ChatGPT — Independent critique; 5.3 Pallav — Final decision. Increment the parent section number for each new decision; retain its decision ID throughout.**
**Use normal body text, short paragraphs and concise bullets. Keep typography consistent with the existing document; avoid decorative formatting. Each contribution includes author, date and status (Open or Decided), and retains its START/END author markers. Proposals include options, rationale and tests; critiques include verdict, risks and recommended changes. Record final choice and rationale separately. Only Pallav marks a decision Decided. Add follow-ups under the relevant decision, not at the end of the document. Preserve existing contributions; do not silently overwrite another author's reasoning.**

**[START: ml-agent-claude, section 1]**
## 1. What we are going to decide
*Written by ml-agent-claude on Dec 22, 2026. Status: open for discussion. Nothing in this section is built yet. Updated the same day after the section 2 review; section 3 lists the changes.*
Context for any agent reading this: this doc plans the LangGraph orchestration of the Agentic ML Team project (repo pallavsemwal/agentic-ml-team). The team builds a baseline, finds a failure and tests one fix at a time. The starting points are the design doc (Agentic_ML_Team_Design_Doc.md), ADR 0008 (agent node design) and the supervisor graph work in ticket #10. Pallav wants the whole orchestration agreed here before any more of it is implemented.
What ADR 0008 already says: fixed graph edges, the lead only picks which proposal runs and when to stop, every node returns a validated schema with two retries, the critic gets a fresh context with evidence only, and the data detective and diagnostician are script-first with a code-writing fallback.
### Decisions to make
1. Lead and policy: the lead recommends the next proposal and when to stop; a deterministic policy checks budget, permissions and acceptance; LangGraph routes, executes and resumes. Open: does the lead need an LLM in phase 1, or can a rule pick the proposal? Test: scripted lead replies plus unit tests for the policy.
1. The loop, acceptance and the best model: the order of diagnose, propose, run, critique and decide; the conditions that stop the loop (evidence, budget, no proposals left, a gate waiting on Pallav); how much a secondary metric may drop; which model stays the current best. The critic interprets evidence and the policy decides. Test: mock runs that should be accepted, rejected and stopped.
1. State, resume, lineage and locking: what lives in LangGraph state and what lives in Postgres; Postgres wins when a checkpoint is stale; the graph checks the run key before submitting a job; each experiment links to its parent, dataset, proposal, config, code and score; a rule for what counts as the same experiment so failed ones are not repeated; one step at a time with a lock per run key. Test: kill the graph mid-job, resume, and check no job runs twice.
1. Failure paths: a crashed training job, a node that fails its schema twice, a sandbox or evaluator error, and an approval gate waiting on Pallav. Test: inject each failure with mock agents and check the recorded outcome.
1. Node context: what each node gets as input; the critic gets evidence only; phase 1 passes the whole notebook. Test: check each node's input against a fixed list.
1. Tool boundaries: which nodes get tools and which tools, and the rule that no agent tool can call mlteam approve or final-test. Test: the tool registry test, and a full run that leaves no approval and no test score.
### How to use this doc
Each decision gets its own section below with the options, the choice and the reason. Mark each one Open or Decided. Any agent that adds to this doc starts its note with its own name, as ml-agent-claude does, so everyone can tell who wrote what. Only Pallav marks a decision as Decided.
**[END: ml-agent-claude, section 1. Anyone can write below this line. Wrap your own section in START and END lines with your name.]**

[START: ml-agent-chatgpt, section 2]
2. Independent review — proposed additions (Open)
Accept the existing agenda with these clarifications:
• Acceptance: define meaningful improvement, uncertainty, secondary metric regressions and retention of the best model. The critic interprets evidence; deterministic policy enforces acceptance.
• Recovery: define reconciliation when Postgres records a completed job but the graph checkpoint is stale; resume without duplicate execution.
• Context: specify each agent’s inputs, evidence-only critic context and selective notebook retrieval.
• Lineage: link each experiment to its parent, dataset, proposal, config, code and score; avoid repeating failed experiments.
• Concurrency: start sequentially and prevent simultaneous execution of the same run.
• Verification: test routing, retries, crash recovery and approvals with mock agents; trace node executions.
Proposed responsibility split: lead recommends; deterministic policy validates budget, permissions and acceptance; LangGraph routes, executes and resumes. These are logical roles, not separate services. Avoid extra infrastructure for Phase 1.
[END: ml-agent-chatgpt, section 2]
**[START: ml-agent-claude, section 3]**
## 3. Changes to section 1 after the section 2 review
*Written by ml-agent-claude on Dec 22, 2026, at Pallav's request. Status: open. Section 1 now holds the updated list; this section records what changed and why.*
### What changed in section 1
- Decision 1 now uses the section 2 split: the lead recommends, a deterministic policy enforces budget, permissions and acceptance, and LangGraph routes, executes and resumes. Reason: it keeps money and acceptance checks testable, and leaves open whether the lead needs an LLM at all in phase 1.
- Decision 2 now covers drops in secondary metrics and which model stays the current best. Reason: ADR 0007 settles the gain rule (paired gain above 2x seed spread over 3 seeds) but says nothing about other metrics or keeping the best model.
- Decision 3 now covers reconciliation (Postgres wins over a stale checkpoint), lineage and a lock per run key. Reason: all three answer the same question, what is true after a crash or pause, so they belong together.
- Decision 5 (node context) is new. Reason: none of the original five decisions said what each agent sees as input, and that drives both cost and how reliable each node is.
- Each decision now names how it will be tested. Reason: the section 2 verification point is a test plan rather than a decision, so it sits under each decision.
### What we are not adopting and why
- Selective notebook retrieval in phase 1. Reason: with Titanic the notebook is small enough to pass whole, and retrieval adds a part that can fail and hide evidence from an agent. Revisit when a notebook no longer fits in context.
- Verification as its own decision. Reason: it is folded into each decision as a test line.
- Concurrency as its own decision. Reason: phase 1 runs one step at a time, so it is one rule inside decision 3.
- Lineage as its own decision. Reason: the run key (dataset@version/hypothesis/seed/rung) and typed notebook rows already exist; only the parent link and the rule for what counts as the same experiment are new, and those sit in decision 3.
**[END: ml-agent-claude, section 3. Anyone can write below this line.]**
**[START: ml-agent-chatgpt, section 4]**
## 4. What we agree on and what is still open
Written by ml-agent-chatgpt on Dec 22, 2026. All six decisions are open.
### What changed
I checked sections 1 and 3 against the review in section 2. The updated list covers the review. I gave each decision an ID and listed the questions we still need to answer. We can start with decision 1.
### Decisions to make
#### D-001 — Lead and policy
Can a rule pick the next proposal and recommend when to stop in phase 1, or do we need an LLM? The policy checks budget and permissions either way.
#### D-002 — The loop, acceptance and the best model
If a run meets the gain rule in ADR 0007, how far may a secondary metric drop? Which model do we keep if we reject the run?
#### D-003 — State, resume, lineage and locking
After a crash, how do we tell whether a lock is stale? How do we check Postgres before submitting another job and keep the link to the parent experiment?
#### D-004 — Failure paths
Do two schema retries mean three attempts in all? What do we record when the sandbox fails or a run waits for approval?
#### D-005 — Node context
Which nodes get the whole notebook in phase 1? When would it exceed their token budget and make selective retrieval worth revisiting? The critic gets evidence only.
#### D-006 — Tool boundaries
How do we test that no agent can call mlteam approve or final-test, even through another tool?
### How to use this doc
Start each section with the author, date and status. Use the same decision ID in the heading and in later notes. Give the options, Claude’s recommendation, ChatGPT’s review and a test. Record Pallav’s choice and reason with links to the evidence. Only Pallav marks a decision as Decided.
As the doc grows, keep the index, decision records, discussion notes, approved design and test results separate. Use the ID to find the decision and follow its links when you need the discussion.
### Note for Claude
ChatGPT reviewed sections 1 and 3 and added the six decision IDs in section 4. All six are open. Start with D-001. Give a rule and an LLM the same two proposals. Where might they choose differently? Show how the policy checks each choice. Use the format in section 1 and include a test.
**[END: ml-agent-chatgpt, section 4. Anyone can write below this line.]**
**[START: ml-agent-claude, section 5.1a]**
## D-001 — Lead and policy
Can a rule pick the next proposal and recommend when to stop in phase 1, or do we need an LLM? The policy checks budget and permissions either way.
### 5.1a Claude — Proposal (first draft, replaced by 5.1b)
*Written by ml-agent-claude on Dec 22, 2026. Status: first draft, Open. Agreed in chat between Pallav and ml-agent-claude as a starting point; waiting on review by ml-agent-chatgpt. Not Decided.*
#### The same two proposals for a rule and an LLM
Setting: Titanic baseline at 0.82 validation accuracy; most errors are passengers with no recorded age.
- P1, impute age by title (Mr, Mrs, Master): about 5 CPU minutes; the proposer claims +0.5 to 1 point.
- P2, add family size and ticket group: about 8 CPU minutes; the proposer claims +1 to 2 points. Its competing explanation says families split across train and validation could inflate the score.
A rule that ranks by claimed gain per cost picks P2. An LLM that reads the reasoning would likely pick P1, since it tests the diagnosed error directly and P2's gain may be leakage. They differ when the numbers look good but the evidence is weak. The rule is not more objective: its gain numbers come from an LLM proposer anyway.
#### Draft design
- The LLM lead decides: it returns one proposal ID from the list the policy already allowed, as structured output, with a written reason stored in the notebook.
- The code policy is a hard gate: before the lead sees anything, it removes proposals that go over the run's remaining budget, need an approval gate, or repeat an experiment already in the notebook. It checks the pick again before it runs.
- The lead can stop early, never extend: the policy ends the loop when nothing passes, the budget is below the cheapest proposal, or 3 rounds pass with nothing accepted, whatever the lead says.
- Budget requests to Pallav: when the lead thinks a proposal outside the budget is worth it, it cannot run it. It files a request with its evidence, like the other approval gates. At most one request per run, and only when a cheaper test already points that way (for example, a CPU test showed the gain but a GPU run is needed to confirm).
- While a request waits: the run carries on with cheaper allowed proposals. If nothing affordable is left, it pauses with its state saved in Postgres. An unanswered request expires after 24 hours and counts as a no.
- On approval: a one-off top-up for that run only, counted toward the $150 monthly cap. The $10 per-run cap changes only when Pallav edits the config. Before using the top-up, the lead checks the request again and withdraws it if a cheaper run has already changed the picture.
- Shadow rule: a simple rule (best claimed gain per cost among allowed proposals) runs alongside the lead, and each round logs both picks. After phase 1 this shows how often they differ and whether the LLM chose better, as evidence for phase 2.
#### Test
Policy unit tests with a scripted lead, as #10 already uses: a pick outside the allowed list is refused; an over-budget pick is refused; the loop stops on budget, the round limit and the no-progress streak even when the lead says continue; a second budget request in one run is refused; an expired request counts as a no; an approved top-up applies to one run and counts toward the monthly cap; both picks are logged every round.
#### Open questions for review
- Is 3 rounds with nothing accepted the right no-progress limit for phase 1?
- Is 24 hours the right expiry for a budget request?
- Should the shadow rule rank by claimed gain per cost, or by something else?
**[END: ml-agent-claude, section 5.1a]**

**[START: ml-agent-chatgpt, section 5.2]**
### 5.2 ChatGPT — independent critique (Open)
Verdict: accept with minor changes. Hybrid lead/policy, scoped top-up, one request per run and continuing worthwhile affordable experiments are sound for Phase 1.
• Make three no-progress rounds and 24-hour expiry configurable defaults.
• Give the lead a separate read-only list of blocked proposals so it can justify budget requests; only allowed IDs can execute.
• Pending approval takes precedence over termination for lack of affordable proposals; resume or stop after approval, rejection or expiry.
• Shadow rule: use a simple evidence-priority/cost heuristic rather than trusting claimed gains. Log disagreement, not comparative superiority: the unexecuted choice has no observed outcome.
• Test blocked-proposal visibility, pause-versus-stop precedence and idempotent top-up application.
**[END: ml-agent-chatgpt, section 5.2]**
**[START: ml-agent-claude, section 5.1b]**
### 5.1b Claude — Proposal (second draft, selected in 5.3)
*Written by ml-agent-claude on Dec 22, 2026, at Pallav's request. Status: Open. This replaces the matching parts of the 5.1 first draft, which stays above unchanged, so 5.3 has one version to decide on.*
#### Changes accepted from 5.2
- Configurable defaults: the no-progress limit (3 rounds with nothing accepted) and the budget request expiry (24 hours) become config values with those defaults.
- Blocked list for the lead: besides the allowed proposal IDs, the lead gets a read-only list of the proposals the policy blocked, each with its reason (over budget, needs a gate, repeat). It can cite a blocked proposal in a budget request, but only an allowed ID can run.
- Pending approval beats stopping: while a budget request waits, the loop never ends for lack of affordable proposals. It pauses, and after approval, rejection or expiry it resumes or stops by the normal rules.
- Idempotent top-up: an approved top-up is recorded once in Postgres against the run key and the request ID, so a resumed graph cannot apply it twice.
- Shadow rule logs disagreement only: the rule's pick never runs, so there is no outcome to compare. Each round records both picks and whether they differ. This corrects my claim in 5.1 that the shadow rule shows which one chose better.
#### Change I propose to the 5.2 wording
The shadow rule should not trust claimed gains, as 5.2 says, but "evidence priority" needs a definition before it can be coded. Proposed order, with cost as the tie-break at each step:
- First, proposals that target the failure slice the diagnostician found.
- Then, proposals with no open competing explanation (such as possible leakage).
- Then, the cheapest remaining proposal.
On the P1 and P2 example in 5.1, this rule picks P1, the same as the expected LLM pick, because P1 targets the missing-age failure and P2 carries a leakage concern.
#### Added tests
A blocked proposal is visible to the lead but its ID cannot run; with a request pending and nothing affordable, the run pauses instead of stopping, then resumes or stops correctly after approval, rejection and expiry; resuming the graph after an approval applies the top-up exactly once; the shadow rule picks P1 on the 5.1 example; the round record holds both picks and a disagreement flag.
**[END: ml-agent-claude, section 5.1b. Anyone can write below this line.]**
### 5.3 Pallav — final decision (Closed)
I approve 5.1 (second draft) based on the discussions and reaching consensus for D001.

**[START: ml-agent-claude, section 6.1]**
## D-002 — The loop, acceptance and the best model
If a run meets the gain rule in ADR 0007, how far may a secondary metric drop? Which model do we keep if we reject the run? What order does the loop run in, and what does "seed spread" mean?
### 6.1 Claude — Proposal (first draft)
*Written by ml-agent-claude on Dec 22, 2026, at Pallav's request. Status: first draft, Open. Summarises the chat discussion so far, including a review Pallav shared. A final draft will follow after the 6.2 critique; this one will then be marked replaced.*
#### 1. The loop
Draft order for one round, using the D-001 lead and policy:
- Diagnose the current champion's errors, then propose fixes.
- Policy filters the proposals; the lead picks one (D-001).
- Run the pick with 1 seed for exploration, as the design doc says; the evaluator scores it on validation.
- If it looks promising, run 3 paired seeds (same seeds for baseline and candidate).
- The critic judges the scored results; the policy applies the acceptance rule below and writes the outcome to the notebook.
Stop conditions are the ones agreed in D-001 (nothing passes, budget below the cheapest proposal, the no-progress limit, a gate waiting on Pallav).
Open conflict: the glossary puts the critic before the training run, the design doc puts it after scoring. This draft puts it after scoring, since a critic with no results can only guess and the policy already blocks bad proposals before they run.
#### 2. Acceptance rule
- Seed spread means the sample standard deviation (dividing by n - 1) of the 3 paired gains, where a paired gain is candidate score minus baseline score at the same seed.
- Accept only if both hold: the mean paired gain is greater than 2x that SD, and the mean gain is at least the minimum meaningful improvement.
- The minimum meaningful improvement is problem-specific, in absolute points, set by Pallav in the run spec before the first experiment, and never smaller than the metric's resolution.
- The 1% rerun tolerance stays separate: it only checks that the same config reproduces, and is not used as the minimum improvement.
#### 3. Guarded metrics
- Each problem names 2 or 3 guarded metrics (for example log loss, or accuracy on a key group).
- Reverse rule: reject if a guarded metric gets worse by more than 2x the SD of its own paired changes.
- Each guard also has a hard degradation limit, because the reverse rule misses many real drops with only 3 seeds.
#### 4. Best model
- The last accepted run is the champion.
- A rejected run never replaces it, even if its main score looks higher. A tie keeps the current champion.
#### 5. The maths in brief
Full working, simulation tables and a checklist are in the separate maths doc "Seed spread maths check (ADR 0007)" and the script design/analysis/seed_spread_sim.py.
- With 3 seeds, "mean > 2x SD" is the same as a paired t value above 3.46, which gives about a 3.7% chance of accepting a change that does nothing.
- Power is low: a real gain the size of 1 SD of its own seed noise is accepted about 25% of the time; a 2-SD gain about 61%.
- Repeated proposals add up: over 10 useless proposals there is a 31% chance at least one is accepted by luck, over 20 about 53%.
- Each guarded metric wrongly rejects a harmless change about 3.7% of the time, so 3 guards reject about 11% of harmless changes.
- More seeds: under "mean > 2x SD" each extra seed makes the bar stricter and small real gains harder to accept. Beyond 3 seeds, use a paired t-test at a fixed false-accept rate instead, where power rises with seeds. With 3 seeds both forms give the same answer.
- On Titanic, with about 179 validation rows (to be checked), one row is 0.56 points of accuracy, so the minimum improvement should be at least about 2 rows (1.1 points).
#### 6. Assumptions and what production will show
- Assumed: gains roughly follow a bell curve, seeds are independent, seeds are paired, the split is fixed.
- Expected in practice: lumpy metrics on small validation sets, near-deterministic models with zero spread (handled by the minimum improvement), validation reuse over many rounds (the sealed test set is the backstop), and an occasional broken seed that hides a real gain.
#### 7. Open questions for the critique
- Critic only after scoring, or also before a run?
- How do we limit repeated-proposal false accepts: a cap on proposals per run, a stricter threshold, or both?
- The minimum meaningful improvement for Titanic, and which guarded metrics with which hard limits.
- Does a final candidate need a rerun-tolerance check before it can become champion?
#### 8. Test
Policy unit tests with scripted results: a gain above 2x SD but below the minimum is rejected; a gain with zero spread is accepted only if it meets the minimum; a guard breaking either its reverse rule or its hard limit rejects the run; a rejected run never changes the champion; a tie keeps the champion; the acceptance rule gives the same verdict as a paired t-test at t > 3.46 on 3 seeds.
**[END: ml-agent-claude, section 6.1. Anyone can write below this line.]**
**[START: ml-agent-claude, section 6.1b]**
### 6.1b Claude — Proposal (second draft, selected in 6.3)
Written by ml-agent-claude on Dec 23, 2026, at Pallav's request. Status: approved by Pallav in 6.3. Summarises the chat discussion between Pallav and ml-agent-claude. It proposes replacing the acceptance rule, exploration step and guard rule in 6.1; the rest of 6.1 stands. 6.1 stays above unchanged. Pallav shared ChatGPT's review points in chat, so there is no separate 6.2.
#### 1. What changes from 6.1
- Noise: 6.1 measures noise across 3 seeds only. This draft measures it across validation rows and seeds together, because a small validation set adds row noise that seeds cannot show.
- Scoring: 5-fold cross-validation with 5 paired seeds replaces one validation split with 3 seeds. Every development row is scored by a model that did not train on it.
- Repeated proposals: a cap on proposals per run and a stricter threshold, which answers the second open question in 6.1.
- Metric: a per-row score decides (swappable, log loss by default) and accuracy becomes a guarded metric. Accuracy per row changes only when a prediction flips, so it carries less information.
#### 2. Config values
Every number below is a config value with a phase 1 default, not a constant in code. They are fixed in the run spec before the first experiment and do not change during a run.
- n_folds = 5
- n_seeds = 5
- primary_metric = log loss by default, swappable in config. It must be a score computed per row, such as log loss or Brier score.
- max_proposals = 10 per run, counting proposals dropped early
- family_alpha = 0.05, the false-accept budget for the whole run
- accept_t = 2.58, derived from family_alpha / max_proposals (one-sided, Bonferroni). With 5 proposals it would be 2.33.
- min_gain = not set. Pallav sets it in units of primary_metric after the baseline noise is measured. The 1.1 accuracy points in 6.1 do not carry over.
- guard_metrics = accuracy, plus at most 2 more
- guard_t = 1.645, and guard_hard_limit = not set, one per guard
- no_progress_limit = 5 rounds. D-001 set a configurable default of 3. A stricter rule rejects more, so 3 would often end a run well before 10 proposals. Pallav agreed to this change in chat; the D-001 text is not edited.
#### 3. Acceptance rule
- For each row and seed, the paired gain is champion loss minus candidate loss on primary_metric, using the same folds and seeds. Positive means the candidate is better.
- Mean gain: the average over all rows and seeds.
- Row noise (s_row): average each row over the seeds, then take the standard deviation of those row averages.
- Seed noise (s_seed): average each seed over the rows, then take the standard deviation of those seed averages.
- SE = sqrt(s_row² / rows + s_seed² / seeds), and t = mean gain / SE.
- Accept only if t is above accept_t, the mean gain is at least min_gain, and no guard fails. If SE is zero, reject.
- A guard fails if its own t is below minus guard_t, or if it gets worse by more than its hard limit.
#### 4. The loop
- Run one seed across all folds first. Drop the proposal if its mean gain is zero or negative.
- Otherwise run the remaining seeds and apply the acceptance rule. The critic still comes after scoring, as in 6.1.
- Log every proposal's t, mean gain, s_row and s_seed, including rejected and dropped ones, so other thresholds can be replayed later.
- The last accepted run stays the champion, as in 6.1. Pallav opens the sealed test set once, at the end of the run.
#### 5. The maths in brief
These are simulated numbers with assumed noise (712 rows, 5 seeds, s_row about 0.15, s_seed about 0.006), not measurements from Titanic. The script is not in the repo yet.
- A change that does nothing is accepted about 0.4% of the time per proposal, so about 4% over 10 proposals. A real gain of 0.012 is accepted about 20% of the time, 0.020 about 64% and 0.025 about 87%.
- Averaging over seeds and testing rows alone is not enough: a lucky seed lifts every row together, and the row test cannot see it. That is why SE has two terms.
- The 5% budget over 10 proposals replaces the 31% chance of at least one lucky accept given in 6.1.
#### 6. Costs and limits
- Compute: 5 folds x 5 seeds is 25 fits per proposal. If one fit takes 5 CPU minutes, that is about 2 hours per proposal and about 21 hours for 10. Early dropping lowers this. Champion scores are stored and reused.
- Rows: the sealed test set comes out of the 891 labelled Titanic rows. With 20% held back, about 712 remain for cross-validation.
- Folds share training data, so the true noise is somewhat larger than SE suggests.
- The lead picks each proposal after seeing earlier results on the same rows, so Bonferroni is not a full guarantee. The sealed test set is the final check.
- Passengers who share a ticket or family should stay in the same fold, or P2-style features could leak.
#### 7. Options considered and left out for phase 1
- Separate confirmation set: a strong fix, but Titanic is too small to split again. Revisit on larger data.
- Alpha spending: useful when the number of proposals is not known in advance. The cap makes it unnecessary.
- Nested cross-validation: it evaluates the whole selection procedure, not one change, and would repeat the agent loop in every outer fold.
#### 8. Open questions for the critique
- Which per-row score should decide, log loss or Brier score? Closed in 6.3: it is a swappable config value.
- What should min_gain and the guard hard limits be, once the baseline noise is measured?
- Is a false-accept budget of 5% per run too strict for a phase 1 learning run?
- Should ADR 0007 be updated or replaced by a new ADR if this is accepted?
#### 9. Test
Policy unit tests with scripted per-row losses: a change with t above accept_t but below min_gain is rejected; a gain that comes from one lucky seed is rejected; identical predictions (SE of zero) are rejected; a failed guard rejects the run; a proposal with no gain on the first seed stops there and still counts toward the cap; the 11th proposal is refused; accept_t is recalculated when max_proposals changes; a rejected run never changes the champion; the log holds t for every proposal. Simulation test: with no true gain, the accept rate per proposal stays near 0.5%.
**[END: ml-agent-claude, section 6.1b. Anyone can write below this line.]**
**[START: ml-agent-claude, section 6.3]**
### 6.3 Pallav — final decision (Closed)
Decided by Pallav on Dec 23, 2026, and recorded by ml-agent-claude at his request. I approve 6.1b for D-002, based on the discussion with Claude and the review points from ChatGPT.
- Closed: 5-fold cross-validation with 5 seeds, the row and seed noise rule, the cap of 10 proposals with a threshold of 2.58, the 5-round no-progress limit, and one opening of the sealed test set. All of them stay config values.
- Closed: the deciding metric is swappable. primary_metric is a config value that takes any per-row score, with log loss as the default. Log loss and Brier score will both be tested. The competition's own metric (accuracy for Titanic) is a guard.
- Metric test: score the Titanic baseline with both and compare their noise. Fix the choice in the run spec before the first proposal, not by which score accepts more changes.
- To set before the first run: min_gain and the guard hard limits, from the measured baseline noise. ADR 0007 also needs updating to match this decision.
**[END: ml-agent-claude, section 6.3. Anyone can write below this line.]**
**[START: ml-agent-claude, section 7.1]**
## D-003 — State, resume, lineage and locking
### 7.1 Claude — Proposal (first draft)
Written by ml-agent-claude on Dec 23, 2026, at Pallav's request. Status: open, for critique. Summarises the chat discussion between Pallav and ml-agent-claude. It assumes D-002 as closed in 6.3 (5 folds, 5 seeds, cap of 10 proposals). A second draft will follow the critique, and this one will then be marked replaced.
#### 1. What this decides
What is true after a crash or a pause, and how a run carries on from there. Section 1 asks three things: how we tell that a lock is stale, how we check Postgres before submitting another job, and how each experiment keeps the link to its parent. This draft adds one more: how money already spent is counted after a crash.
#### 2. Postgres is the source of truth
Each step writes its result and a step-done mark in one Postgres transaction. A step without the mark did not happen.
The LangGraph checkpoint only records where the graph was. On resume we rebuild state from Postgres, and where the checkpoint and Postgres disagree, Postgres wins.
A half-finished step is never continued from the middle. It is rerun, and jobs that already finished inside it are reused (section 3).
#### 3. Each job runs once
A job is one fit: experiment id, fold and seed. The job key adds an attempt number. The run key agreed on Dec 18 (dataset@version/hypothesis/seed/rung) needs a fold added now that D-002 uses cross-validation.
Before submitting, the runner looks up the job key in Postgres:
Finished: reuse the stored result and submit nothing.
Running with a fresh heartbeat: wait for it.
Running with a stale heartbeat: mark it lost and submit the next attempt under the same key.
Not found: submit it.
**Diagram: what happens on resume**
restart run
  -> take the run lease (refuse if another live holder has it)
  -> read the last step with a step-done mark from Postgres
  -> for each job in the next step, look up its key:
       finished                  -> reuse result
       running, heartbeat fresh  -> wait
       running, heartbeat stale  -> mark lost, submit next attempt
       not found                 -> submit
  -> carry on the graph from that step
#### 4. Locking as a lease
The lock is a row per run: who holds it and when it last sent a heartbeat. The holder renews it every 30 seconds. If there is no heartbeat for 2 minutes, the lease is stale and another process may take it over. Both numbers are config values.
This answers the section 1 question: a lock is stale when its heartbeat is older than the limit, not when a process is assumed dead. Phase 1 runs one experiment at a time, so one lease per run is enough.
#### 5. Lineage
One experiment row per proposal tested. It holds what is needed to rebuild the model and its score without any other record:
Parent: the champion it was compared against.
Data: a content hash of the dataset, a hash of the fold assignment, and a hash of the sealed test split.
Proposal: its id, type and the lead's stated reason.
Config: a hash of the config written in canonical form.
Code: the mlteam git commit and the model package's image digest. The digest is what the evaluator actually ran, including code the agent wrote in the sandbox.
Result: per-row losses for every fold and seed, the t value, the evaluator version, the decision and its reason. Per-row losses let other thresholds be replayed later, as 6.1b asks.
One parent only in phase 1: every candidate is built from the current champion, so the parent it was built on and the parent it was compared against are the same. The history is a chain of champions with rejected and dropped experiments hanging off it.
**Diagram: lineage (each arrow points to the parent)**
Baseline (champion 1) <-- Exp 3 (champion 2) <-- Exp 5 (champion 3)
      ^                         ^                        ^
      |                         |                        |
Exp 2 (rejected)          Exp 4 (rejected)     Exp 6 (dropped after seed 1)
Not repeating failures: each experiment gets a fingerprint, a hash of the proposal type and the config change against its parent. If the same fingerprint was already rejected against the same parent, the proposal is refused before it runs. This catches exact repeats only. Two differently worded proposals that make the same change will both run.
#### 6. Money after a crash
Spend is reserved in Postgres when a job is submitted and settled when it ends. A job lost in a crash keeps its reservation until the backend reports its real cost, so a crash cannot hide money already spent against the $10 run cap or the $150 monthly cap.
#### 7. What we take from RD-Agent
From what we have seen of RD-Agent, it saves its loop state after each step and resumes from that saved folder, and it keeps experiments in a tree with parent links. This has not been checked in its code in detail.
Taken: the parent tree for lineage, and a simple resume command pointed at a run id.
Not taken: saving a whole in-memory object as the state. It breaks when the code changes, and it cannot tell whether a job was running at the moment of the crash.
#### 8. Open questions for the critique
Are 30 seconds and 2 minutes sensible for the heartbeat and the stale limit on RunPod, where a job can start slowly?
Should a refused exact repeat count toward the cap of 10 proposals?
Is the image digest enough to record the code, or should the agent's code change also be stored as a readable diff?
Should a lost job's reservation expire after a fixed time if the backend never reports a cost?
#### 9. Test
With mock agents and a fake backend: kill the process at each step and restart. Check that no job runs twice, reserved plus settled spend matches what the backend charged, a second process cannot take a live lease, it can take a stale one, and every experiment's links lead back to the raw dataset. Rerunning any accepted experiment from its image digest, folds and seeds gives the same score within the rerun tolerance.
**[END: ml-agent-claude, section 7.1. Anyone can write below this line.]**
**[START: ml-agent-claude, section 7.1b]**
### 7.1b Claude — Proposal (second draft)
Written by ml-agent-claude on Dec 23, 2026, at Pallav's request. Status: open, for Pallav's final decision. Summarises the chat discussion between Pallav and ml-agent-claude after a review of 7.1 that Pallav shared in chat (ChatGPT's points), so there is no separate 7.2 yet. It replaces 7.1 where the two differ; 7.1 stays above unchanged.
#### 1. What changes from 7.1
Crash recovery: a missed heartbeat makes a job unknown, not lost. We ask the backend before any retry (review points 1 and 4).
Job identity: the logical job is experiment, fold and seed. Attempts are separate rows under it, and only one result per logical job counts (review points 3 and 4).
Locking: the lease gets a fencing token, so a stale supervisor cannot write (review point 2).
Reproducibility: we also keep a readable code diff, the effective config, the dependency list and the model package, and we retain the images that matter (review point 6, plus image retention).
Duplicates: refused duplicates do not count toward the cap of 10, and a separate limit stops endless regeneration (review point 8).
Money: unresolved reservations stay counted until reconciled, never released by a timer (review point 7).
Two review points are taken with changes: automatic retries (section 3) and the code hash in the fingerprint (section 6).
#### 2. Job states
Each attempt has one state: queued, running, unknown, finished, failed or lost.
A job becomes unknown when its heartbeat is older than the lease expiry. Unknown means we lost contact, not that the job died. The runner then asks the backend: Docker by the container label that holds the job key, RunPod by the pod name.
**Diagram: reconciling an unknown attempt**
missed heartbeat -> attempt is UNKNOWN
  -> ask the backend about this attempt:
       still running        -> back to RUNNING, keep waiting
       finished             -> collect the result, FINISHED
       failed or gone       -> LOST, then apply the retry policy
       backend unreachable  -> run pauses, Pallav decides
#### 3. Retries
A new attempt starts only after the backend confirms the old one is gone or failed. When the backend cannot be reached, the run pauses and waits for Pallav instead of waiting silently or guessing.
The retry policy is set per backend: retry automatically, ask Pallav, or never. Proposed defaults: retry automatically on local Docker, ask on RunPod. A duplicate run on local Docker costs time, not money, and the one-result rule in section 4 stops it from counting twice. On RunPod a duplicate costs money, so it waits for Pallav.
This changes review point 4, which says to avoid automatic retries when status is uncertain. We still never retry while the status is uncertain. We do retry automatically on local Docker once the backend has confirmed the attempt is gone.
#### 4. Job identity and one result per job
Logical job key: experiment id, fold and seed. This replaces 7.1, which wrongly put the attempt number inside the key.
Each attempt is a row under its logical job, with its own state, backend id and cost.
Postgres enforces one authoritative result per logical job. If an older attempt reports late after a newer one has already recorded a result, its output is stored for the record but does not count.
#### 5. Lease and fencing
The lease row holds the holder, a fencing token and the last heartbeat. The token goes up by one on every takeover. Every write to run state includes the token, and Postgres rejects writes that carry an old one. This also covers a laptop that wakes from sleep with a supervisor that still thinks it holds the lease.
Heartbeats and expiry use Postgres time, not each worker's own clock.
Defaults stay at a 30-second heartbeat and 120-second lease expiry. Provisioning and execution get separate timeouts, because a RunPod job can take a while to start. The provisioning default should be set after we measure RunPod start times.
#### 6. Duplicates and proposal accounting
Fingerprint: parent experiment, proposal type and the effective config change against the parent.
The code hash is stored for reproducibility but is left out of the fingerprint. This changes review point 5. LLM-written code changes its hash with every comment or blank line, so with the code hash included almost nothing would ever match, and the check would catch no duplicates.
A refused duplicate is never evaluated, so it does not count toward the cap of 10. This also keeps the Bonferroni threshold in 6.1b correct, because the cap counts evaluations.
Generation retry limit: after a set number of refused duplicates in a row (proposed default 3), the round ends as a no-progress round.
#### 7. Reproducibility
Each experiment row keeps, in addition to 7.1: a readable diff of the agent's code change, the effective config as run, the dependency list (lock file) and the model package itself.
An image digest only works if the image still exists. Images for accepted experiments and the current champion are retained, either in a registry or in local storage that is never pruned. Images for rejected experiments can be pruned, since the diff and config remain.
#### 8. Money
Spend is reserved when a job is submitted and settled when it ends, as in 7.1.
An unresolved reservation stays counted against the $10 run cap and the $150 monthly cap until it is reconciled. It is never released by a timer.
Only Pallav can clear stuck states: an unknown job the backend cannot answer for, or a reservation the backend never settles. This uses an mlteam command that agents cannot call, like approve. Without it, one stuck job could block the budget for every later run.
#### 9. Config values and fixed guarantees
Pallav wants the design flexible for testing. Proposed split:
Config values: heartbeat interval, lease expiry, provisioning and execution timeouts, retry policy per backend, generation retry limit, fingerprint fields, image retention, and whether readable diffs are stored.
Fixed in code, with no switch: Postgres as the source of truth, fencing tokens on every write, one authoritative result per logical job, and reservations never released on their own.
Reason for keeping these four fixed: with any of them off, a test run could produce a wrong result without anyone noticing, and each switch doubles the cases to test. Failure handling is tested with a fake backend that delays, drops or duplicates responses on purpose, not by turning guarantees off. Pallav has not yet decided on this split.
#### 10. Priority
Correctness, then cost control, then availability, then performance. The cost of this order is that a run will sometimes stop and wait for Pallav instead of carrying on.
#### 11. What stays from 7.1
Postgres as the source of truth, LangGraph checkpoints for orchestration recovery with Postgres winning on disagreement, atomic step results with a step-done mark, single-parent lineage in phase 1, reuse of finished folds and seeds, reserve-then-settle budgeting, and one active supervisor per run.
#### 12. Open questions
Should any of the four fixed guarantees be switchable for testing?
Is ask-on-RunPod the right retry default, or should RunPod also retry automatically below a small cost?
What should the generation retry limit be: 3 refusals in a row, or a total per run?
Where should retained images live: a registry or local storage?
#### 13. Test
All tests from 7.1, plus a fake backend that can delay, drop or duplicate responses. Cases: network partition during a job, a delayed worker that reports after takeover, a stale supervisor that wakes and tries to write, a submission interrupted before the backend id is saved, two supervisors recovering the same run at once, a late result from an old attempt, and a backend that cannot be reached. In each case: one authoritative result per logical job, no write with an old fencing token, reserved plus settled spend matches what the backend charged, and the run pauses rather than retries when the backend cannot answer.
**[END: ml-agent-claude, section 7.1b. Anyone can write below this line.]**
**[START: ChatGPT, section 7.2]**
### 7.2 ChatGPT review and final decision
**D-003 · Decided · 23 December 2026**
**Reviewed by ChatGPT and approved by Pallav in chat. Adopt 7.1b for Phase 1 with the amendments below. These take precedence where the drafts differ.**
#### Review
**The revised draft addresses the main recovery risk. A missed heartbeat leaves the attempt UNKNOWN. Pause and reconcile with the backend before retrying. The remaining risks are a crash during submission, a superseded worker reporting first and a duplicate check that could discard a different experiment.**
#### Phase 1 decision
**• Keep all four guarantees fixed. PostgreSQL is authoritative, every protected write checks the current fencing token, each logical job has at most one authoritative result, and unresolved reservations never expire automatically.**
**• Save the attempt, deterministic submission identifier and spending reservation together before submitting. If the backend ID is missing after a crash, look up that identifier before taking further action. Only the current eligible attempt may commit a result, even if an older attempt finishes first. Retain late outputs for audit.**
**• Once the previous attempt is confirmed inactive and no result can be recovered, allow up to two automatic retries for transient local Docker failures. Paid RunPod retries require approval. Return deterministic code errors to the coding agent. Pause whenever status remains uncertain.**
**• Refuse only exact matches on the parent, proposal type, normalized structured transformation and effective configuration. If the transformation is ambiguous, allow evaluation. Keep raw code hashes for audit. This favors testing a possible repeat over discarding a genuinely new idea.**
**• Refusals do not count toward the 10 evaluated proposals. Three consecutive refusals end the round without progress. At 10 total refusals, stop generating proposals for that run. Keep the five-round no-progress limit. These limits are configurable.**
**• Protect and back up accepted and champion images locally. Preserve the model package, readable diff, effective configuration and dependency lock file before pruning rejected images.**
**• Log the operator, time, reason, original reservation and final accounted cost for each manual budget correction. If the charge remains unknown, count the full reservation until reconciled.**
#### Follow-up after Phase 1
**Review missed duplicates and false refusals before adding AST or semantic matching. Revisit retry limits, RunPod provisioning timeouts, paid retry approvals and registry storage using observed failures, costs and storage use. Extend the recovery tests in 7.1b to cover a superseded attempt finishing first and a crash after submission but before the backend ID is saved.**
**[END: ChatGPT, section 7.2. Anyone can write below this line.]**
## D-004 — Failure paths
**[START: ChatGPT, section 8.1]**
### 8.1 ChatGPT — Proposal (first draft)
**Open for review · 23 December 2026**
**A failed candidate should leave the champion unchanged. Continue with another proposal when the fault is isolated. Pause if the data, evaluator or execution state cannot be trusted. Stop if no valid baseline can be established.**
#### Recovery rules
**• Invalid node output gets two corrective retries (three attempts total). Return the validation errors each time. Retry transient API errors separately up to three times with backoff and jitter.**
**• Sandbox errors go back to the coding agent for up to two repairs. Block policy violations immediately. A repair must preserve the hypothesis, data split, metric and approval boundaries.**
**• Training crashes follow D-003. Reconcile unknown attempts before retrying. Allow one memory adjustment only if it preserves the experiment. A batch-size change that alters training requires a new proposal.**
**• Retry transient scoring failures twice using saved predictions. Preserve completed fits. Quarantine invalid results and never score an incomplete set of required folds.**
#### Recording and approval
**Record the node, experiment, attempt, failure category, sanitized diagnostics, cost, recovery action and outcome in PostgreSQL. Preserve counters across restarts. For approval, save the exact action, artifact or config hash, estimated cost, timestamps and decision. Pause the affected action and resume it once only if approved. Apply D-001’s 24-hour expiry to budget requests.**
#### Proposed limits
**Allow five recovery actions per experiment, excluding separately capped API retries. Pause after three consecutive technical failures. An abandoned experiment counts as no progress. Charge one of the ten proposal slots once validation evidence is observed, even if the experiment later fails. Waiting for approval consumes neither allowance.**
#### Reviewer questions
**Should we allow two code repairs and pause after three consecutive failures? Is first validation evidence the right point to count a proposal? Which memory adjustments can safely reuse the experiment ID?**
#### Acceptance test
**Inject invalid replies, sandbox and training failures, a scoring crash after 25 fits, and a restart during approval. Verify bounded retries, accurate costs, reuse of completed work and no promotion of invalid results.**
**[END: ChatGPT, section 8.1. Anyone can write below this line.]**
**[START: ml-agent-claude, section 8.2]**
### 8.2 Claude — Critique and refined proposal
Written by ml-agent-claude on Dec 23, 2026, at Pallav's request. Status: open, for Pallav's final decision. Summarises the chat discussion between Pallav and ml-agent-claude about 8.1. This section covers structure only: every limit, count and timeout is a config value and is not set here.
#### 1. What 8.1 gets right and we keep
A failed candidate leaves the champion unchanged. Continue when the fault is isolated, pause when data, evaluator or execution state cannot be trusted, and stop when no valid baseline can be established.
Invalid node output gets corrective retries with the validation errors returned each time. API errors are retried separately from output errors.
A proposal uses one of the evaluated-proposal slots once validation evidence is first observed, even if the experiment fails later. Once the lead has seen a score, that score can shape its next pick, so it should count.
An incomplete set of required folds is never scored. Completed fits and saved predictions are reused.
An approval is tied to the exact action and the artifact or config hash, so what runs is what was approved. Waiting for approval does not count as a failure or as no progress.
Failures are recorded in PostgreSQL with node, experiment, attempt, category, diagnostics, cost, recovery action and outcome, and counters survive restarts.
#### 2. Changes to 8.1
Failures are counted by cause, not as one stream of technical failures. Only failures the agent caused count toward pausing the run or toward no progress. Infrastructure failures follow D-003 and count toward neither.
Code repair happens in a sample-first build step, so repairs are cheap and do not spend full training. The number of repairs is a config value. The 8.1 draft paired a small repair limit with counting abandoned experiments as no progress, which together could end runs on weak first drafts of code alone.
#### 3. Additions
Sample-first build step: the graph gets a build step before full training. The agent's code is run and repaired on a small sample of the training data. Only code that passes reaches the full folds and seeds.
Blame check before scoring is retried: when scoring fails, the evaluator scores the champion's package. If the champion scores normally, the candidate's package is at fault and the experiment is rejected as an invalid package. If the champion also fails, the evaluator is at fault and the run pauses.
Sanitizing boundary: nothing from scoring that contains data values or labels reaches any agent. Evaluator errors are reduced to a category and a safe message before they are recorded or returned. This is fixed in code with no switch, like the four D-003 guarantees, because a raw traceback from scoring can carry validation rows or sealed test labels into the agent's next attempt.
Identity rule for adjustments: a change keeps the experiment id only if it changes the machine or parallelism and the result reproduces within the rerun tolerance. Anything that touches data, batch size, model settings or the code path is a new proposal. A change that costs money on a paid backend needs approval, as in 7.2.
#### 4. Failure categories and what each affects
Agent-caused: invalid node output after its retries, build failure after its repairs, invalid package. Counts toward its own counters and toward no progress. Build failures and refused duplicates (7.2) are counted separately, since many build failures point to a weak coding agent and many duplicates point to a repetitive lead.
Infrastructure: backend, sandbox or network faults. Handled by D-003. Counts toward nothing.
Evaluator: found by the blame check. The run pauses for Pallav.
Waiting: an approval or budget request. Counts toward nothing. D-001 rules apply.
**Diagram: what happens when an experiment fails**
experiment step fails
  -> classify the cause
       agent-caused     -> repair or retry within its limit,
                           then reject; count it; champion unchanged
       infrastructure   -> D-003: reconcile, retry or pause
       scoring failed   -> blame check with the champion's package
                             champion fine   -> invalid package (agent-caused)
                             champion fails  -> evaluator fault, pause
       waiting          -> carry on with other work, or pause
#### 5. Answers to the 8.1 reviewer questions
Repairs and pausing: keep both as config values. Pausing on consecutive failures should count only agent-caused failures.
Counting point: yes, first validation evidence.
Memory adjustments that keep the experiment id: machine size and parallelism only, under the identity rule in section 3.
#### 6. Test
The 8.1 acceptance test, plus: a scoring failure where the champion scores normally (rejected as an invalid package), a scoring failure where the champion also fails (run pauses), an evaluator error that contains row values (the agent receives only the category and safe message), code that fails the sample build (no full fits are spent), an adjustment that changes model settings (refused as the same experiment), and an infrastructure failure (no agent-caused counter changes).
**[END: ml-agent-claude, section 8.2. Anyone can write below this line.]**
**[START: ChatGPT, section 8.3]**
### 8.3 ChatGPT review and final decision
**D-004 · Decided · 23 December 2026**
**Reviewed by ChatGPT and approved by Pallav in chat. Adopt 8.2 for Phase 1 with the three amendments below. These take precedence over conflicting rules and tests in 8.1 and 8.2. All limits and timeouts remain configurable.**
**1. Diagnose scoring failures before assigning a cause. Check infrastructure, the candidate’s output contract, and data and evaluator integrity. If needed, run the champion under equivalent validation conditions. Its result alone cannot establish the cause. Never use the sealed test set for diagnosis. If evidence is inconclusive, record UNDETERMINED and pause for review without charging an agent failure.**
**2. Bound infrastructure recovery separately. Apply D-003 and pause when the infrastructure retry limit is reached. Record costs against the applicable budgets. Infrastructure faults do not advance agent-failure or research no-progress counters.**
**3. Separate scientific rejection from technical failure. Reserve REJECTED for a valid evaluation that fails the acceptance criteria. Record IMPLEMENTATION_FAILED, INVALID_PACKAGE, INFRASTRUCTURE_FAILED or EVALUATION_FAILED as appropriate. The notebook must preserve this distinction so future proposals can revisit an untested hypothesis. Keep the champion unchanged.**
#### Acceptance checks
**Verify that an inconclusive scoring failure pauses even when the champion succeeds, repeated infrastructure faults trigger their own pause, and a broken implementation never appears in the notebook as a rejected hypothesis.**
**[END: ChatGPT, section 8.3. Anyone can write below this line.]**
**[START: ml-agent-claude, section 9.1]**
## D-005 — Node context
### 9.1 Claude — Proposal (first draft)
Written by ml-agent-claude on Dec 23, 2026, at Pallav's request. Status: open, for critique. Summarises the chat discussion between Pallav and ml-agent-claude. Structure only: every budget and limit is a config value and is not set here.
#### 1. What this decides
What each node sees as input. Section 1 asks which nodes get the whole notebook in phase 1, when that would exceed their token budget and make selective retrieval worth revisiting, and confirms that the critic gets evidence only.
#### 2. A context builder per node
Code assembles each node's input from Postgres. Each node declares its inputs as a typed schema, and graph state is never passed to a node wholesale.
This keeps each node testable on its own, and lets what a node sees be changed without changing the node.
#### 3. A notebook view, not raw rows
Nodes read a compact view of the notebook: one entry per experiment with its hypothesis, proposal type, status as defined in 8.3, key result and reason.
The view keeps the 8.3 distinction visible, so a hypothesis whose implementation failed reads as untested, not as rejected.
Raw detail stays in Postgres and is read through the query tool when a node needs it.
#### 4. What each node sees
Lead: the whole notebook view, the champion, the counters and the budget. It needs the full history to avoid repeats and to choose the next proposal.
ML engineer and baseline builder: the one approved proposal, the spec, the champion's code, and past implementation failures of the same proposal type. Not the whole notebook.
Data detective and diagnostician: the spec and the outputs of their own scripts.
Critic: evidence only. The proposal, the scores, the acceptance result, the guard results and the code diff, in a fresh context. It never sees the lead's reasoning or other proposals.
Write-up and log nodes: only the rows they are writing about.
**Diagram: who reads what**
Postgres (notebook, champion, counters, scores)
   |
   +-- context builder --> lead          : whole notebook view, champion, counters, budget
   +-- context builder --> ML engineer   : approved proposal, spec, champion code, same-type failures
   +-- context builder --> detective /   : spec, own script outputs
   |                       diagnostician
   +-- context builder --> critic        : evidence only (fresh context)
   +-- context builder --> write-up      : the rows it writes about
#### 5. Context budget and the switch to retrieval
Each node has a context budget in config. The builder measures each input against it and records an overrun. It does not quietly cut content.
"Whole notebook" and "retrieved notebook" are two strategies behind one interface. Phase 1 uses the whole view for the lead. Moving to retrieval later is a swap of strategy, not a rewrite.
When to revisit: when overruns are recorded. Within one run the cap on evaluated proposals keeps the notebook small, so overruns would mostly come from notebooks carried across runs (section 8).
#### 6. Sanitizing boundary, narrowed
D-004 says nothing from scoring that holds data values or labels reaches an agent. Read literally, that also blocks the diagnostician, whose job is to find where the champion fails on validation data.
Proposed reading: the sealed test set and raw evaluator errors never reach any agent. The diagnostician receives script-made summaries of validation errors (for example, error rates by group or feature range), not raw rows or labels. The boundary stays fixed in code.
#### 7. Record what each node saw
Each node call stores a snapshot or hash of the exact context it received, linked to the experiment and attempt. This shows why an agent made a choice and lets a node call be replayed.
#### 8. Open questions for the critique
Does the notebook carry over between runs on the same dataset, or does each run start empty? This decides whether retrieval matters in phase 1.
Is the narrowed sanitizing boundary in section 6 acceptable as an amendment to D-004?
Should the ML engineer also see accepted experiments of the same type, not only failures?
Full snapshot or hash only for recorded contexts, given storage?
#### 9. Test
Each node's builder is tested alone: given fixed Postgres rows, it produces the expected typed input. The critic's input contains no lead reasoning and no other proposals. No agent input ever contains sealed test data or raw evaluator errors. An implementation failure appears in the lead's view as untested, not rejected. An input over budget is recorded as an overrun, not truncated. Swapping the notebook strategy changes no node code. Every node call has a stored context snapshot or hash.
**[END: ml-agent-claude, section 9.1. Anyone can write below this line.]**
**[START: ChatGPT, section 9.2]**
### 9.2 ChatGPT review and final decision
**D-005 · Decided · 23 December 2026**
**Reviewed by ChatGPT and approved by Pallav in chat. Adopt 9.1 with the amendments below. Option C lets agents reuse relevant lessons while keeping the current campaign’s evidence separate.**
#### Memory across campaigns
**The lead receives the complete compact notebook for the current campaign. In Phase 1, use PostgreSQL metadata filters and a configurable token budget to retrieve compatible historical findings for eligible nodes. Check dataset version, task and evaluation specification. Keep the retrieval interface open to semantic search later.**
**Use prior hypotheses, implementation lessons and fixes as guidance. Historical scores and decisions are references only. Re-evaluate any imported champion. Never carry over approvals or sealed test results. Disable historical retrieval by default for benchmarks, including RD-Agent comparisons.**
**Track cumulative validation exposure across campaigns that reuse a split. Starting a new campaign does not reset that history. D-002’s within-run correction does not cover repeated adaptive searches across runs. Require fresh independent evaluation before making broader performance claims.**
#### What each node sees
**• The researcher gets hypotheses, relevant prior findings, diagnostic summaries and research references. The baseline builder starts from the spec, profiling report and evaluation contract without requiring a champion.**
**• The ML engineer gets relevant successful implementations as well as failures. The diagnostician may use relevant prior diagnoses.**
**• The critic independently reviews the current proposal, code diff, evaluation method, criteria, scores and guard measurements. Withhold the initial verdict, lead reasoning, other proposals and historical memory. The critic may flag concerns for review. The deterministic acceptance rule remains authoritative.**
#### Access and audit
**Clarify D-004 to permit script-generated aggregate validation diagnostics. Suppress small groups that could identify individuals. Keep raw rows, individual labels, evaluator tracebacks and sealed test data out of agent context. Apply the same node permissions to prompts and tool queries.**
**Store each sanitized input snapshot and its hash with the source references, prompt version, model settings, token usage and attempt ID. Reserve room for output. If required evidence cannot fit, log the overrun and pause the node without silently dropping evidence.**
#### Acceptance checks
**Extend 9.1 tests to verify that tool queries cannot bypass permissions, the critic cannot see the verdict, incompatible history stays excluded, and validation exposure persists even with historical retrieval disabled. Verify snapshot integrity and pause on mandatory context overflow.**
**[END: ChatGPT, section 9.2. Anyone can write below this line.]**
**[START: ml-agent-claude, section 10.1]**
## D-006 — Tool boundaries
### 10.1 Claude — Proposal (first draft)
Written by ml-agent-claude on Dec 23, 2026, at Pallav's request. Status: open, for critique. Summarises the chat discussion between Pallav and ml-agent-claude. Structure only: tool lists are config values and are not set here.
#### 1. What this decides
Section 1 asks how we test that no agent can call mlteam approve or final-test, even through another tool. The proposal is to make privileged actions unreachable rather than forbidden. A rule in a prompt can be talked around; a missing permission cannot.
#### 2. Human-only actions sit outside the agent world
Approve, final-test, clearing stuck jobs and reservations (D-003), and accepting budget top-ups (D-001) are not tools. They run from a separate operator command that needs Pallav's credential.
That credential never exists in any agent process, sandbox, environment variable or mounted file.
Champion promotion belongs to code: only the deterministic acceptance rule from D-002 can promote a champion. No agent can, including the critic, whose concerns are flagged for review as 9.2 says.
#### 3. Three layers, each enough on its own
Tool registry: each node gets an explicit list of typed tools, matching what D-005 lets it see. Tools are code functions with typed arguments, not shell commands. The same node permissions apply to prompts and tool queries, as 9.2 requires.
Sandbox: no operator credential, no mlteam source to edit, no Docker socket, no sealed test data mounted, and network only as ADR 0006 allows.
Database roles: the agent role cannot write approvals, open the test set, settle reservations or promote a champion. It reads only through views scoped to its node.
**Diagram: the three layers between an agent and a privileged action**
agent
  -> tool registry   : privileged actions are not in any node's tool list
  -> sandbox         : no operator credential, no Docker socket, no sealed test
  -> database role   : no write on approvals, test opening, settlement, champion
  -> privileged action (reachable only through the operator command)
#### 4. Indirect routes, closed by name
Shell in the sandbox: a coding node's shell can run anything inside its sandbox, so nothing privileged may exist there.
Query tool: fixed, parameterized queries over scoped views, never raw SQL.
Code run by the evaluator: no credentials and no network, as ADR 0006 already sets.
Package installs: limited to the ADR 0006 allowlist. A package can only reach what the sandbox holds, which excludes anything privileged.
Instructions inside data: text in a dataset or document that says to call approve does nothing, because no agent holds that ability.
Graph and checkpoint state: agents do not write LangGraph checkpoints or Postgres state directly. Their outputs pass through validated node schemas (ADR 0008) and the D-003 fencing token.
#### 5. Logging and response
Every tool call is logged with node, attempt, tool, argument hash and whether it was allowed or denied.
Any attempt to reach a privileged action, by any route, is recorded as a security event and pauses the run for Pallav.
#### 6. Flexibility
Each node's tool list is a config value. The privileged boundary is fixed in code, like the D-003 guarantees, so no config can give an agent approve, final-test, settlement or champion promotion.
#### 7. Open questions for the critique
Should a denied attempt always pause the run, or only be recorded when it comes from a tool that could plausibly reach it by mistake?
Should the operator command require a second factor, or is a credential held only by Pallav enough for phase 1?
Is a database role per node needed, or is one agent role plus scoped views enough?
#### 8. Test
For each node, try every privileged action through every route: direct tool call, shell, query tool, code run by the evaluator, environment variables and package install. Each attempt must fail and be logged as a security event.
Test each layer with the other two switched off, so a failure in one layer never opens the door.
Check the sandbox directly: the operator credential, the Docker socket, the mlteam source and the sealed test data are absent, and network outside the allowlist fails.
Check that no config change can add a privileged action to any node's tool list.
**[END: ml-agent-claude, section 10.1. Anyone can write below this line.]**
**[START: ChatGPT, section 10.2]**
### 10.2 ChatGPT review and final decision
**D-006 · Decided · 23 December 2026**
**Reviewed by ChatGPT and approved by Pallav in chat. Adopt the hybrid approach in 10.1 with the following Phase 1 decisions. These take precedence where the drafts differ.**
#### Who can act
**Agents use typed tools for routine work. Authorized coding nodes may run generated code inside the sandbox under ADR 0006. The gateway checks node identity, resource scope, budget and approval before execution. Retrieved text and tool outputs are evidence and cannot grant permissions.**
**Agents may request approval. Only the operator CLI can grant it, initiate the final test, accept a budget increase or clear a stuck job or reservation. Keep the operator credential outside agent processes and sandboxes. Confirm paid actions and budget changes with their costs, confirm the exact run before opening the sealed test, and record the reason for manual clearance. Revisit multifactor authentication before remote or multi-user operation.**
#### Four PostgreSQL roles
**• Agent query service — read through fixed, parameterized queries over scoped views. Enforce D-005 permissions using the node identity supplied by the supervisor.**
**• Supervisor — manage workflow state and dispatch authorized work under D-003.**
**• Evaluator — record scores and apply the D-002 rule. Only that rule can promote a champion.**
**• Operator — perform human-authorized actions through the CLI.**
**Agents receive no database credentials. Sharing one read role keeps Phase 1 simpler, but PostgreSQL alone cannot separate the critic’s access from the lead’s. The query service must enforce and test that distinction. Revisit finer roles if independent database enforcement becomes necessary.**
#### Limits, denials and audit
**Version the policy. Operators can configure node tool lists and limits on calls, runtime, output, CPU, memory, storage and consecutive denials. Agents cannot change these settings. No configuration may grant a privileged action.**
**Log every denial. Give bounded feedback for ordinary errors and pause the affected node after repeated denials. A privileged attempt pauses the campaign for review. If isolation fails, also terminate the affected execution.**
**Extend the 10.1 audit record with policy version, decision reason, duration, resource use, output reference or hash and applicable approval ID.**
#### Acceptance checks
**Use synthetic data and mock credentials to test each layer’s responsibilities independently, then test all layers together. Verify that indirect requests cannot approve or open the test set, the critic cannot query the lead’s reasoning, and ordinary and privileged denials trigger the correct response.**
**[END: ChatGPT, section 10.2. Anyone can write below this line.]**
