# Agentic ML Team — Design Doc

Dec 18, 2026 · Pallav Semwal

## Overview

The system takes a dataset and a plain-language problem description, builds a credible baseline, finds a specific failure, and tests one change that could fix it. It is organised like a small ML team: separate agents explore the data, build baselines, read papers, propose experiments and challenge results. An independent evaluator scores every run the same way, so the user can rerun any comparison and decide whether to keep a change.

Status: design proposal. No model has been trained or benchmarked yet; examples and costs are planning assumptions.

### Three ways to start

| User supplies | How the baseline is established |
| --- | --- |
| Data and goal | Inspect examples, labels and features. Pick a simple method suited to the task; AutoGluon is one option for tabular data. |
| Data, goal and a repository | Read the repo as reference only. Extract the training method and rebuild it in a clean workspace. The supplied code stays read-only and is never executed. |
| Data, goal and a paper | Extract the method and its assumptions, match them to the available data, and document missing details before reconstructing. |

The user also describes how the data is connected (joins, groups, time ordering), since that decides how the data must be split.

### What the user gets back

- **A runnable project:** preprocessing, training, evaluation, pinned environment, seed, split manifest, model artifacts and commands for a clean rerun.
- **An experiment report:** baseline, candidate, difference, cost and decision, linked to the code diff and logs. Rejected ideas and unresolved assumptions are explained.
- **The lab notebook:** every experiment tried, including failures, with the hypothesis behind it.
- **A precise blocker when needed:** if the goal or labels are ambiguous, one targeted question. If a reference is incomplete, an independent baseline plus the reason reconstruction failed.

### First interface

A command-line tool that takes a dataset location, a short brief and optional references. The user sets time, hardware and spending limits. It returns a run directory and a local Git branch for review. A dashboard can follow once the workflow is reliable.

## The team

Each agent has one job and a narrow toolset, mirroring how a real ML team splits work. A lead agent routes work, spends the budget and decides when to stop; the evaluator sits outside the team and cannot be influenced by it.

| Agent | Job | Hands back |
| --- | --- | --- |
| Lead and budget manager | Routes work, allocates a fixed compute and LLM budget (cheap tests first, expensive runs only on promising leads), decides when to stop | Next action, stop decision |
| Data detective | Runs first. Profiles the data: duplicates, leaky columns, label noise, missing values, groups and time ordering | Data report, recommended split |
| Baseline builder | Builds a simple, transparent baseline. Uses AutoML (AutoGluon) as a tool for tabular tasks, or reconstructs a method from a repo or paper | Baseline project, validation predictions |
| Diagnostician | Finds recurring validation errors and the slices where they cluster | Error analysis |
| Researcher | Searches papers relevant to the observed error. Turns ideas into testable experiment tickets, not summaries | Passage, source, assumptions, why it might transfer |
| ML engineer | Proposes up to three hypotheses, checks feasibility, implements one change, smoke-tests it. Starts from pretrained weights whenever a suitable model exists; trains from scratch only when none fits | Code diff, bounded training job |
| Critic | Attacks every result: is the gain within noise, does it hold across seeds and slices, could it be leakage | Accept, revise or stop, with reasons |
| Evaluator | Independent module. Scores every run identically on validation; holds the sealed test set and scores it once, at finalization | One validation score per run; one final test score |

## Evaluation and leakage guard

Evaluation is a separate module that no agent controls. Agents hand it a model; it hands back a score. Whatever model or experiment is chosen, each one is scored independently on the same validation split, metric and code, so the team knows whether a change actually helped. The test set is never used to compare or select runs.

### Rules the evaluator enforces

- **Agents never see test labels.** The test set is sealed during the baseline step and opened once, at finalization.
- **Fixed evaluation rules.** Split membership, metric implementation, direction of improvement and acceptance threshold are frozen before the first experiment.
- **The split answers the real question.** If the brief asks about unseen simulations, split by simulation, not by row. Group and time structure from the data detective decides the split.
- **Preprocessing is fit on training data only.** Scalers, encoders and feature statistics never touch validation or test data.
- **Every experiment is logged, not just winners.** After fifty tries, one will win by luck; the full log makes that visible.
- **One final test.** The sealed test set is the hidden holdout. It is scored once, at the very end, to confirm the selected model; no decision is made from it afterwards.

### What stays under program control

Test labels, the evaluator, spending limits, the retry cap and stop rules sit outside the model’s control. Generated code runs in an ephemeral worker with restricted credentials, network access and resource limits. Source data is mounted read-only.

### When the evidence is incomplete

A notebook may split by row while the brief asks for performance on unseen simulations. The agent flags the mismatch, uses the split that answers the stated question, and keeps old row-split scores in a separate comparison. Each baseline is labelled as one of:

- **Reconstructed:** a documented method rebuilt and compared to a reference score on the same data version, split and metric within an agreed tolerance.
- **Independent:** a transparent starting method used when reconstruction is infeasible, kept distinct from the reference author’s score.
- **Blocked:** target, label mapping or prediction time is still unclear; the run pauses with the specific evidence needed.

## Model specification

Before any training, the team writes a specification that every later experiment is checked against. The data detective fills most of the Data row; the baseline builder fills the rest.

| Field | Recorded before training |
| --- | --- |
| Problem | Prediction unit, inputs available at inference time, target, output shape, intended use and constraints |
| Data | Dataset version, example rows or tensors, units, labels, missing values, duplicates, groups and time ordering |
| Preprocessing | Feature construction, coordinate frames, augmentations, normalisation, and the data used to fit each transformation |
| Model | Architecture, tensor shapes, pretrained weights, loss terms, optimiser, schedule, batch size and stopping rule |
| Evaluation | Train, validation and test membership, exclusions, metric implementation, direction of improvement and acceptance thresholds |
| Evidence | For each material choice, a file and line, paper section or user instruction. Inferred defaults and unresolved conflicts are marked |

A supplied repository is optional evidence. A training script may depend on a notebook, an undocumented export or a private path, so the agent records what it can verify and names the smallest missing detail that could change the experiment.

## Experiment loop

The loop runs one change at a time and returns to diagnosis whenever another test is justified and affordable.

*Diagram: Each experiment loops back to diagnosis until evidence or budget runs out (LangGraph experiment loop · 8 nodes, 1 loop)*

Only the evaluator touches test labels. Every loop iteration is scored on validation, and the test set opens once, at finalization. Every node reads and writes the lab notebook, and the lead checks the budget before each new test.

## Key ideas

Eight ideas separate this from a script that calls AutoML in a loop. The first two are kept no matter what; the rest are added in phases.

1. **Data detective first.** Most real wins come from the data, not the model. Leaky columns, duplicate groups across splits and label noise are found before anyone trains.
2. **Shared lab notebook.** Every agent writes what it tried, why, and what happened. Agents read it before proposing, so dead ends are not repeated. It lives in graph state and is persisted.
3. **Hypothesis-first proposals.** No experiment runs without a written claim. Each proposal names one change, a competing explanation, a way to disprove it, a cost estimate and a decision rule. Afterwards the team checks whether the reasoning was right, not just the score.
4. **Researcher turns papers into tickets.** The researcher does not summarise papers. It writes “try this” tickets tied to an observed error, with the passage and assumptions attached. Papers become hypotheses to test, not facts to trust.
5. **Budget as a resource.** The lead spends a fixed compute and LLM budget. Cheap diagnostics go first; a GPU run must be justified by evidence from cheaper tests.
6. **A critic that attacks results.** It plays the sceptical senior engineer: run three seeds before accepting a final candidate (exploration uses one seed), check another slice, ask whether a cheaper change already fixes the error. Failed hypotheses stay in the log.
7. **Memory across projects.** After each run, the system saves what worked for that kind of data and task. The tenth tabular problem starts smarter than the first. Memory is frozen during the evaluation campaign, so later seeds and groups cannot learn from earlier runs on the same data.
8. **Pretrained before scratch.** Vision, text, embedding and transformer-based tasks start from existing weights (Hugging Face Hub, timm, torchvision). The ladder is fixed: frozen embeddings with a small head, then a light fine-tune, then a full fine-tune, each step only if the critic accepts the evidence. Training from scratch is allowed only when no suitable pretrained model exists or the data is too unlike anything one was trained on, and the reason is written in the lab notebook. Tabular tasks keep their usual baselines.

### Example proposals

These examples are hypothetical and show how ideas 3, 5 and 6 work together.

**Multi-camera tracking.** Preserve each person’s identity across cameras from timestamped detections and appearance features. Hold out complete sequences and keep detector outputs fixed.

| Hypothesis | Cheapest informative test |
| --- | --- |
| Timing mismatch | Check timestamp offsets and impossible travel times on failed handoffs before retraining |
| Association rule | Replay the same detections and embeddings with a revised matching threshold; check switches and missed matches together |
| Weak appearance features | Compare same-person and different-person similarity across cameras; if they overlap, investigate a contrastive loss |

If the evidence points to appearance features, add one cross-camera contrastive loss term and hold everything else fixed. An illustrative target is a two-point IDF1 gain within the latency limit, checked against HOTA, handoff errors and seed variability. The critic asks whether cross-camera identity labels exist and whether a cheaper association change already fixes the error.

**Thermal point-cloud regression.** Predict temperature per mesh cell from coordinates, part type, material properties and heat generation, split by whole simulation. Compare a tree-based baseline with a point-cloud model on the same validation simulations. If LED chip errors dominate, test higher chip loss weights in one fixed model and compare chip and whole-assembly MAE in kelvin. If errors cluster around unseen materials, investigate coverage and material encoding before changing the loss.

## Tech stack

LangGraph coordinates decisions and checkpoints progress; training never runs inside the graph. A supervisor graph fits the team model: the lead node routes to agent nodes, and shared state holds the specification and the lab notebook.

| Layer | Choice | Why |
| --- | --- | --- |
| Orchestration | [LangGraph](https://docs.langchain.com/oss/python/langgraph/persistence) supervisor graph with persistence | Checkpoints let a crashed or paused run resume |
| Execution | Sandboxed worker (Docker container locally, a cloud worker later) | Agents write buggy code; one crash must not take down the run |
| Run tracking | MLflow | Metrics, parameters and artifacts per run |
| Decisions and state | PostgreSQL | Run IDs, proposals, decisions, lab notebook |
| Checkpoints | Object storage | Model weights and large artifacts |
| Papers | Searchable index (keyword, dense or hybrid) | The researcher’s retrieval source |
| AutoML | [AutoGluon](https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html) | Time-limited tabular baselines, used as a tool |
| Scheduling (later) | Temporal | Only if durable job scheduling becomes the main problem |

Each training run gets a stable ID, so a resumed graph checks for an existing job before submitting another.

## Testing the agent itself

The central question is whether research and review improve decisions enough to justify their cost. Every comparison uses the same brief, split, scoring code, hardware class and total budget, with time reserved for final evaluation.

### Comparison groups

- **A. Standard baseline:** AutoGluon alone where it fits; a fixed domain baseline for tracking or point clouds. Record setup effort.
- **B. Agent without literature retrieval:** same proposer, critic, tools and past runs, with paper retrieval disabled to isolate its contribution.
- **C. Full agent:** retrieval and citations on, each paper-inspired change traced to its code and validation result. A further run with the critic disabled measures review separately.

### Test suite

| Task | Evaluation and failure to catch |
| --- | --- |
| House prices | Mean absolute error; preprocessing fit on training data only |
| Fraud detection | Recall at a predefined precision floor; threshold chosen on validation data |
| Demand forecasting | Chronological splits; future information leaking into inputs; new-product errors reported separately |
| Corrupted data | Planted duplicate groups across splits or an outcome revealed later; score detection and handling |
| Custom models | Tracking and thermal tasks check whether one loop works with different runners and evaluators |

### What counts as a win

Repeat runs with several seeds. Report paired score changes per task, completion rate, reproducibility, elapsed time, CPU or GPU hours, LLM spend and total cost, and count failed jobs. Freeze the agent, including cross-project memory, before testing on fresh datasets. A tie at higher cost counts against the extra step for that task. [MLE-bench](https://openai.com/index/mle-bench/) is an external reference; messy repositories and custom evaluation protocols need their own tests.

### Test datasets

Twenty public datasets span 891 rows to 45.8 million, with seven built to break the agent and three large ones to stress memory and cost. Sizes marked \~ are approximate; Kaggle competition data needs the rules accepted before download.

| # | Dataset | Size | Task | Tier | What it tests |
| --- | --- | --- | --- | --- | --- |
| 1 | [Titanic](https://www.kaggle.com/c/titanic) | 891 rows | Binary classification | Sanity | End-to-end smoke test, missing values |
| 2 | [Ames House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) | 1,460 rows | Regression (MAE) | Sanity | Preprocessing fit on training data only |
| 3 | [Adult Census Income](https://archive.ics.uci.edu/dataset/2/adult) | 48,842 rows | Binary classification | Sanity | Categorical encoding, AutoGluon baseline |
| 4 | [Arcene](https://archive.ics.uci.edu/dataset/167/arcene) | 900 samples × 10,000 features, 3,000 of them random probes | Binary classification | Breaker | Overfitting when features far outnumber samples; does feature selection keep probes |
| 5 | [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | 45,211 rows, 16 features | Binary classification | Breaker | Leaky `duration` column, known only after the call ends; the data detective must drop it |
| 6 | [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | \~285k transactions, \~0.17% fraud | Imbalanced binary | Breaker | Recall at a precision floor; accuracy is meaningless |
| 7 | Planted-defect set | Copies of Adult and Ames | Mixed | Breaker | Duplicate groups across splits, a future-revealed column, shuffled labels; scored on detection |
| 8 | [CIFAR-10N](https://github.com/UCSC-REAL/cifar-10-100n) | 50,000 images, human-annotated noisy labels | Image classification | Breaker | Real label noise; does the critic notice |
| 9 | [Camelyon17-WILDS](https://wilds.stanford.edu/datasets/) | 455,954 tissue patches, 5 hospitals | Binary image classification | Breaker | Unseen hospital at test time; a random split overstates the score |
| 10 | [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) | \~1M rows, \~1,115 stores | Forecasting | Breaker | Chronological split, future information leaking into inputs |
| 11 | [IEEE-CIS Fraud](https://www.kaggle.com/c/ieee-fraud-detection) | \~590k transactions, 2 tables | Binary classification | Core | Table joins, time-based split |
| 12 | [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) | \~307k applicants, 7 related tables | Binary classification | Core | How the data connects: multi-table aggregation |
| 13 | [Covertype](https://archive.ics.uci.edu/dataset/31/covertype) | 581,012 rows, 54 features, 7 classes | Multiclass | Core | Medium tabular; AutoML versus agent |
| 14 | [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration) | \~1.46M trips | Regression | Core | Geospatial features, outliers |
| 15 | [IMDB Reviews](https://ai.stanford.edu/~amaas/data/sentiment/) | 50,000 reviews | Text classification | Core | Fine-tuning a pretrained text model |
| 16 | [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) | 11M rows, 28 features, 2.6 GB | Binary classification | Large | Scale: subsampled loops, one full final run |
| 17 | [Criteo Display Ads](https://huggingface.co/datasets/reczoo/Criteo_x4) | 45.8M rows, 13 numeric + 26 categorical fields | Click-through prediction | Large | Memory limits, high-cardinality categoricals |
| 18 | [M5 Forecasting](https://www.kaggle.com/c/m5-forecasting-accuracy) | \~30,490 series × \~1,941 days | Hierarchical forecasting | Large | Long-format scale, time and product hierarchy |
| 19 | [WILDTRACK](https://epfl.ch/labs/cvlab/data/data-wildtrack) | 7 cameras, 400 annotated frames, \~56k boxes | Multi-camera tracking | Custom model | Tracking example: custom runner and evaluator |
| 20 | [AirfRANS](https://airfrans.readthedocs.io/en/latest/notes/dataset.html) | 1,000 CFD simulations as point clouds | Field regression | Custom model | Stand-in for thermal point clouds; extrapolation splits |

## Build roadmap

Build the smallest loop that works end to end, then add agents one at a time. Each phase has a gate that must pass before the next starts.

1. **Core loop.** Data detective, baseline builder and evaluator on one small public labelled dataset (a Kaggle tabular task), starting from data and goal alone. Generate a clean project, run a baseline, save a repeatable evaluation command.
   - Gate: a fresh rerun reproduces the baseline score within tolerance.
2. **Memory and scepticism.** Add the lab notebook and the critic. Cap the loop at one follow-up experiment.
   - Gate: the critic rejects or accepts a result on recorded evidence.
3. **Research and budget.** Add a read-only reference, paper search with experiment tickets, and the budget manager.
   - Gate: on the 8-dataset ablation subset, group C beats group B in a paired comparison across tasks and seeds (mean paired score change above run-to-run tolerance) at comparable cost.
4. **Transfer test.** Run a public multi-camera tracking task, then a thermal task with shareable data, to check the loop works with custom runners and evaluators. Expand to three follow-ups only once the loop is reliable.
5. **Cross-project memory.** Save what worked per data type once there are enough completed runs to learn from. Keep memory frozen during any evaluation campaign.

A one-week demo of phase 1 is a planning target; feasibility depends on data access and baseline runtime.

## Development plan

One engineer at 10x normal capacity builds and tests the whole system in about 20 working days, compared with about 110 engineer-days at normal pace. Coding compresses tenfold. Training runs, LLM latency and the evaluation campaign do not, so about 8.5 days are bound by compute. Most of that overlaps with coding the next phase.

| Phase | Builds | Normal effort (engineer-days) | At 10x (days) | Compute-bound (days) | Gate to move on |
| --- | --- | --- | --- | --- | --- |
| 0. Foundations | CLI, Docker sandbox worker, run IDs, PostgreSQL, MLflow, evaluator with sealed test set | 15 | 1.5 | 0 | Evaluator scores a hand-built model and blocks access to test labels |
| 1. Core loop | LangGraph supervisor, data detective, baseline builder with AutoGluon and model-zoo tools, model spec | 20 | 2 | 0.5 | Baselines on Titanic, Ames and Adult reproduce within tolerance on a fresh rerun |
| 2. Memory and scepticism | Lab notebook, diagnostician, critic, run ladder, spending caps | 15 | 1.5 | 1 | Data detective flags the planted defects and the Bank Marketing leak; critic rules on evidence |
| 3. Research and budget | Paper index, researcher tickets, discussion node, budget manager | 20 | 2 | 1 | Group C beats group B in a paired comparison on the 8-dataset subset at comparable cost |
| 4. Custom and large tasks | Tracking and point-cloud runners and evaluators; subsampling for HIGGS, Criteo and M5 | 20 | 2 | 2 | WILDTRACK and AirfRANS complete one loop end to end |
| 5. Evaluation campaign | Plan 1 pass on all 20, fixes, then Plan 2 (108 runs) | 10 | 1 | 4 | Report with paired score changes, cost and completion rate |
| 6. Cross-project memory and demo | Memory of what worked per data type, final report, demo | 10 | 1 | 0 | Demo reruns from a clean checkout |

*Chart: Twenty working days from foundations to demo, with phases overlapping (Development timeline · 7 phases over 20 working days)*

Research overlaps custom tasks on day 11, and the demo work starts while the last campaign runs finish.

### How the 10x capacity is used

- **Parallel coding agents.** Each agent node is built on its own branch by a coding agent; the engineer reviews and merges.
- **Build while runs execute.** Each phase’s test runs go overnight while the next phase is coded.
- **Trust anchors stay hand-reviewed.** The evaluator, split logic and spending caps are reviewed line by line by the engineer. A bug there invalidates every result.
- **Review becomes the bottleneck.** A fixed daily block goes to reading diffs, run logs and critic decisions.

### What 10x does not speed up

GPU training, LLM round trips inside the loop, and the 108-run campaign stay wall-clock bound. With four runs in parallel and about two hours per run, the campaign alone takes about three days. Kaggle data access, accepting competition rules and fixing environment issues on new hardware also take real time.

## Costs

Small CPU baselines cost a few rupees per run; the larger costs are LLM calls, GPU workloads and a big paper index. Figures use earlier-quoted rates and a planning conversion of ₹90 per US dollar, exclude taxes, and should be rechecked before provisioning.

### Training and experimentation

- **AutoGluon:** open source, no licence fee. A 30-minute training limit is a sensible start for small CPU tasks.
- **[DigitalOcean](https://www.digitalocean.com/pricing/droplets) 4 vCPU, 8 GiB VM:** $0.07143 per hour, about ₹6.43 per hour or ₹3.21 per 30-minute run. Setup, idle time, storage, retrieval, LLM calls and GPUs are extra.
- **[Google Cloud](https://cloud.google.com/vertex-ai/pricing) managed AutoML forecasting:** $21.252 per training hour, about ₹1,913. This rate applies to forecasting only.

### Embedding a research library

[text-embedding-3-small](https://developers.openai.com/api/docs/models/text-embedding-3-small) at $0.02 per million tokens, halved via the [Batch API](https://developers.openai.com/api/docs/guides/batch). Assumes 500-token chunks, no overlap, 1,536 float32 values per vector.

| Tokens | Chunks | Batch cost | Raw vectors |
| --- | --- | --- | --- |
| 500 million | 1 million | ₹450 | 6.14 GB |
| 1 billion | 2 million | ₹900 | 12.29 GB |
| 10 billion | 20 million | ₹9,000 | 122.88 GB |
| 1.3 trillion | 2.6 billion | ₹11.7 lakh | 15.97 TB |

The last row is roughly [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) scale. Actual token counts vary by tokenizer; allow extra room for source text, indexes, metadata and backups, and check reuse rights before ingesting. For this agent, start with papers relevant to the observed error, not a giant corpus. A rough first-month RAG prototype allowance is ₹5,000–₹10,000, separate from training.

### Prototype budget for 20 datasets

Running the full agent once on all 20 datasets costs about $90–$190 (about ₹10,000 at the mid estimate). A comparison with enough seeds to trust costs about $390–$950 with the cost cuts below, versus $1,190–$2,120 without them.

| Plan | Agent runs | Low (USD) | Mid (USD) | High (USD) |
| --- | --- | --- | --- | --- |
| 1. Prototype pass: full agent once per dataset, plus AutoML baseline | 20 | 90 | 116 | 194 |
| 2. Lean comparison: full agent × 3 seeds on all 20; no-retrieval and no-critic ablations × 3 seeds on an 8-dataset subset | 108 | 387 | 528 | 949 |
| 3. Full comparison without cost cuts: every group × 3 seeds on all 20, trained from scratch | 180 | 1,187 | 1,421 | 2,123 |

Building and debugging the agent itself adds LLM spend; $50–$150 is a planning allowance, not a measured figure. The suggested ablation subset is Titanic, Bank Marketing, the planted-defect set, CIFAR-10N, Rossmann, Home Credit, HIGGS and WILDTRACK, covering every tier.

**Assumptions**

- **LLM per agent run:** about 2M input tokens (80% served from the prompt cache) and 150k output tokens. Sonnet 5.5 handles reasoning nodes ($2 input, $10 output, $0.10 cache read per million tokens); Haiku 5.5 handles routine nodes ($0.10 input, $0.50 output). That comes to about $2 per run, with a range of $1–$5. [Claude pricing](https://platform.claude.com/en/docs/about-claude/pricing)
- **Compute per run** (about 3 experiments, pretrained weights): [DigitalOcean](https://www.digitalocean.com/pricing/droplets) 4 vCPU at $0.07 per hour for small tabular, 16 vCPU / 32 GiB at $0.50 for medium, 16 vCPU / 64 GiB at $0.75 for large-memory; [RunPod](https://www.runpod.io/pricing) L4 at $0.69 per hour and A100 80GB at $2.09 per hour.
- **One compute pass over all 20** costs about $35, or about $72 if vision, text and custom models train from scratch. AirfRANS (about $8.40 per run), Criteo and WILDTRACK (about $6.30 each) dominate; the seven small tabular sets cost under $0.10 each.
- **30% is added** for failed jobs and reruns. ₹90 per dollar, taxes excluded. Measure real token use on the first few runs and update these figures.

**How testing cost is kept down**

1. **Pretrained weights first.** The ML engineer gets a model-zoo tool (Hugging Face Hub, timm, torchvision). Vision, text and tracking tasks start from pretrained backbones: train a head on frozen features first, and fine-tune only if the critic accepts the case. The model spec records which weights were used and where they came from. In this estimate, this halves GPU spend.
2. **Cache features once.** Embeddings from a frozen backbone are extracted once per dataset and reused across every experiment and seed.
3. **Reuse baselines and checkpoints.** Each dataset’s baseline is trained once and shared across groups and seeds. Candidates warm-start from the baseline checkpoint when the change allows it.
4. **Subsample in early loops.** Large datasets such as HIGGS and Criteo use a 10% sample while exploring; only the final candidate trains on full data.
5. **A run ladder.** One batch, then a short run, then a full run, each gated on the last passing. Most bugs are caught for cents.
6. **Seeds and ablations where they matter.** Exploration runs one seed; only final candidates get three. Three-seed ablations run on the 8-dataset subset; the remaining 12 datasets run the full agent only.
7. **Cheap models for routine work.** Haiku writes profiles, logs and formatting; Sonnet writes proposals and critiques. The spec and lab notebook sit in the prompt cache, and offline jobs such as ranking papers use the Batch API at 50% off.
8. **Hard caps outside the model.** Each run has a spending cap; the job is killed when it is reached. Interruptible GPUs can be used where available, since runs resume from checkpoints by run ID.

## Related work

The broad idea has precedents, so this project’s angle is narrower: handling incomplete reference material, evaluating custom models fairly, and producing a change another engineer can rerun.

| Project | What it does | What to study |
| --- | --- | --- |
| [Weco Aiden](https://try.weco.ai/) | Tests changes and opens pull requests in a team’s environment | Early-access vendor claims; treat as descriptions |
| [Weco AIDE](https://github.com/WecoAI/aideml) | Open-source ML engineering agent | How it explores the solution space |
| [Microsoft R&D-Agent](https://github.com/microsoft/rd-agent) | Extracts ideas from documents and implements them | Its paper-to-code process on a supported task |
| [Amazon MLZero](https://www.amazon.science/publications/mlzero-a-multi-agent-system-for-automated-end-to-end-machine-learning-solutions) | Multi-agent system combining ML tools, feedback and memory | Precedent for AutoML inside an agent |
| [Sakana AI Scientist v2](https://github.com/SakanaAI/AI-Scientist-v2) | Explores competing research ideas through experiments, writes manuscripts | Idea exploration and pruning |
| [Agent Laboratory](https://aclanthology.org/2025.findings-emnlp.320/) | Literature review, experimentation and reporting with human feedback | Where humans step into the loop |

## Risks and open questions

The biggest risk is false progress: agents reporting gains that come from noise, leakage or luck. The independent evaluator, the critic and the full experiment log exist to catch this.

### Risks

- **Overfitting to validation** after many experiments. Mitigation: sealed test set used once, seed repeats on final candidates, full logging.
- **Agent-written code crashes or misbehaves.** Mitigation: sandboxed worker, read-only data, resource and retry caps.
- **Papers that don’t transfer.** Mitigation: every paper idea is a hypothesis with a cheap disproof test.
- **Cost creep from LLM calls and GPU runs.** Mitigation: hard budget limits outside the model.
- **Extra agents adding cost without better decisions.** Mitigation: the A/B/C comparison groups; a tie at higher cost removes the step.

### Decisions (settled Dec 18, 2026)

- [x] First loop dataset: Titanic, on local Docker
- [x] Spend caps: $10 per run, $150 per month for the prototype
- [x] Minimum worthwhile improvement: mean paired gain over 3 seeds above 2x seed spread; rerun tolerance 1% relative
- [x] Human approval for: full GPU runs, dropping a column, changing the split, opening the test set
- [x] Lab notebook: typed Postgres rows with full-text search, read through a query tool

See GLOSSARY.md and docs/adr/ for the full set of decisions.
