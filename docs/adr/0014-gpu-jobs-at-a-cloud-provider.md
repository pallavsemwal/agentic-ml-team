# 0014 GPU jobs at a cloud provider, Modal first

Status: accepted (Jan 1, 2027, ticket #188). Changes the order in ADR 0005: Modal comes before RunPod.

`MLTEAM_GPU_BACKEND=modal` sends the training jobs of a retrieval run to Modal. Everything else stays on this machine: scoring, encoder packages, tabular jobs, and mlteam itself.

- **One job is one Modal Sandbox**, behind the same worker interface as Docker. `RoutedWorker` picks by the job's image, and finds a job again where it was started. Job IDs at Modal start with `modal:`.
- **The same sandbox rules.** No network, no keys, and `/data`, `/package` and `/models` read-only. Each job has its own Volumes, which go when the job is removed. Only the model cache is shared, and it is uploaded once.
- **Output is not trusted.** It is fetched only after the job ended and saved it. A link, a name that could land elsewhere, or more than 5 GB fails the job.
- **Lost is not failed.** A job that Modal took back, never started, or stopped at a spend limit is lost, so the fit is tried again and the candidate is not blamed. If Modal cannot be reached, nothing is decided.
- **Waiting for a GPU is free and blocks nobody.** A start returns once Modal has queued the job. Modal's SDK stops a job that got no GPU in about 21 minutes, and mlteam counts that as lost. On Jan 1, 2027 an L4 was not free in that time, and an A10 was at once.
- **One job for one name.** What was asked for is written here before the Sandbox is made, so a command that died in between finds its job instead of paying for a second one.
- **Priced in dollars and in hours.** A Modal job costs the GPU's price plus its cores and memory, and reserves that under the spend caps. It counts towards the GPU hours too. The prices are in `modal_worker.py`, and have to be changed there when Modal's change.
- **One kind of GPU for a run's tries.** The run key has `-modal-l4` in it, and `improve` and `final-test` refuse a run that trains on another GPU than is set.
- **A baseline from another GPU may be reused** (#200). `mlteam run --baseline <run>` gives a new run its own copy of a finished baseline, also if that trained on this machine and the new tries train on Modal. Scoring does not move: every try is encoded here, with the baseline's own scoring image. The run records what each side trained on, and the notebook and the dashboard say so. Trade-off: two kinds of GPU may give slightly different models for the same recipe, and how large that difference is has not been measured. The gate looks for small gains (0.0026 on FiQA), so a part of a small gain or loss may come from the GPU.
- **L4 or A10, not T4.** Training computes in bfloat16, which a T4 has no hardware for.

Why Modal first: a Python job API, a network block for each job, and $30 of free compute a month, which is about 27 hours on an L4 with our limits.
Trade-off: scoring takes about half of a fit's time and still needs the local GPU, so a campaign is not freed from this machine. Moving it is a ticket of its own.
Trade-off: uploads happen while the run is locked, as every start does, so the first job of a dataset or model holds other commands up for as long as the upload takes.
Trade-off: CI has no Modal account. `mlteam gpu-check --on modal` is the real test, and the operator runs it.

## Kaggle and RunPod (checked Jan 1, 2027)

**Kaggle is not built.** Its API can do most of it: push a private job with the internet off and a time limit, read its state, and fetch its output. But jobs are not reliably started.

- In a [thread on Kaggle's forum](https://www.kaggle.com/discussions/product-feedback/760923) from about the start of December 2026, several users report GPU jobs queued for hours or days with their whole quota unused, some of them pushed through the API. It shows no answer from Kaggle and no fix.
- The free GPU is now two T4s: the API's own tool warns that the P100 is retired. Our training computes in bfloat16, which a T4 has no hardware for, so the recipe itself would have to change.
- Its [quota](https://www.kaggle.com/docs/efficient-gpu-usage) is 30 hours a week, sometimes more, with [12 hours for one session](https://www.kaggle.com/docs/notebooks). Its [terms](https://www.kaggle.com/terms) allow personal, non-commercial use and one account for each person.

**RunPod is not built yet.** Its documentation ([creating a Pod](https://docs.runpod.io/api-reference-v2/pods/create-a-pod), [security](https://docs.runpod.io/references/security-and-compliance)) shows no way to block a Pod's outgoing network. FiQA's answers are public, so code that an agent wrote could fetch them, and its scores would mean nothing. It needs a decision first.
