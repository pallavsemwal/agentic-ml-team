# 0013 GPU jobs, the model cache and one neural base image

Status: accepted (Dec 31, 2026; spec "Embedding fine-tuning on FiQA", ticket A1, #158)

A job can ask for this machine's GPU and for the model cache. Nothing else about its sandbox changes: no network, a read-only disk, and `/data` and `/package` read-only.

- **GPU:** Docker gets `--gpus=all`. One job at a time may have the GPU. The worker refuses a second one, because two would share 8 GB of memory, and one could fail or slow down because of the other and be blamed for it.
- **Drivers on Windows:** the job also gets `/usr/lib/wsl/drivers` read-only, Windows' own driver folder. Docker Desktop 4.26 leaves out a file that newer NVIDIA drivers need (seen with driver 581.42), and CUDA then fails with error 500, "named symbol not found". The folder holds driver files only.
- **Model cache:** a folder that only the operator fills, with `mlteam models fetch`, mounted read-only at `/models`. `model_cache.py` lists what may be in it, each model at one revision with the hash of every file. For now that is bge-small-en-v1.5. No checkpoint trained on FiQA's train split may be listed: its scores would count labels that a fold keeps from its own training.
- **One base image:** `mlteam-neural:<hash>` holds PyTorch with CUDA, transformers and sentence-transformers, 6.4 GB. Neural jobs run in it, and encoder packages (contract v3) are built on it and add only their own small files. mlteam wrote its requirements, all pinned with hashes and installed only from wheels, so it is built with the network. Its tag is a hash of what it is built from.
- **Caches:** the image points the libraries' caches at `/tmp`, the job's only writable place besides `/output`. It is in memory, so what is there counts towards the job's memory limit.
- **Local backend:** a job gets the model cache's own folder, not a copy, and can use the GPU without asking. Neither the read-only rule nor the one-job rule holds there (ADR 0011).

Why: FiQA is public, so a training job with a network could fetch the answers. Weights must therefore come from somewhere the job cannot reach by itself.
Trade-off: a new start model needs a code change that lists it. CI has no GPU, so `mlteam gpu-check` is run by hand on the PC, and CI tests only what surrounds the GPU.
