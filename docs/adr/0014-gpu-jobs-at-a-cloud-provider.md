# 0014 GPU jobs at a cloud provider, Modal first

Status: accepted (Jan 1, 2027, ticket #188). Changes the order in ADR 0005: Modal comes before RunPod.

`MLTEAM_GPU_BACKEND=modal` sends the training jobs of a retrieval run to Modal. Everything else stays on this machine: scoring, encoder packages, tabular jobs, and mlteam itself.

- **One job is one Modal Sandbox**, behind the same worker interface as Docker. `RoutedWorker` picks by the job's image, and finds a job again where it was started. Job IDs at Modal start with `modal:`.
- **The same sandbox rules.** No network, no keys, and `/data`, `/package` and `/models` read-only. Each job has its own Volumes, which go when the job is removed. Only the model cache is shared, and it is uploaded once.
- **Output is not trusted.** It is fetched only after the job ended and saved it. A link, a name that could land elsewhere, or more than 5 GB fails the job.
- **Lost is not failed.** A job that Modal took back, never started, or stopped at a spend limit is lost, so the fit is tried again and the candidate is not blamed. If Modal cannot be reached, nothing is decided.
- **One job for one name.** What was asked for is written here before the Sandbox is made, so a command that died in between finds its job instead of paying for a second one.
- **Priced in dollars and in hours.** A Modal job costs the GPU's price plus its cores and memory, and reserves that under the spend caps. It counts towards the GPU hours too. The prices are in `modal_worker.py`, and have to be changed there when Modal's change.
- **One kind of GPU for a run.** The run key ends in `-modal-l4`, and `improve` and `final-test` refuse a run from another GPU. Two kinds of GPU may give slightly different scores for the same recipe, and the gate looks for small gains (0.0026 on FiQA). How large that difference is has not been measured. So Modal needs its own baseline.
- **L4 or A10, not T4.** Training computes in bfloat16, which a T4 has no hardware for.

Why Modal first: a Python job API, a network block for each job, and $30 of free compute a month, which is about 27 hours on an L4 with our limits.
Trade-off: scoring takes about half of a fit's time and still needs the local GPU, so a campaign is not freed from this machine. Moving it is a ticket of its own.
Trade-off: uploads happen while the run is locked, as every start does, so the first job of a dataset or model holds other commands up for as long as the upload takes.
Trade-off: CI has no Modal account. `mlteam gpu-check --on modal` is the real test, and the operator runs it.
