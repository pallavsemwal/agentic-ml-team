"""The job of ``mlteam gpu-check``: encode passages on the GPU, and time it.

Runs in the neural base image. Writes ``/output/report.json``. Fails if there is no GPU, if the
vectors are wrong, or if the job could reach the network or change the model cache.
"""

import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

model_name, max_tokens, batch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
folder = Path("/models") / model_name

if not torch.cuda.is_available():
    sys.exit("the job has no GPU")
try:
    (folder / "written").write_text("x")
except OSError:
    pass
else:
    sys.exit("the job could write to the model cache")
try:
    socket.create_connection(("1.1.1.1", 443), 3).close()
except OSError:
    pass
else:
    sys.exit("the job could reach the network")
Path("/tmp/cache").mkdir(exist_ok=True)  # Must be writable: libraries keep things there.

passages = Path("/data/passages.txt").read_text(encoding="utf-8").splitlines()
started = time.perf_counter()
model = SentenceTransformer(
    str(folder), device="cuda", model_kwargs={"dtype": torch.float16}, local_files_only=True
)
model.max_seq_length = max_tokens
loaded = time.perf_counter()
vectors = model.encode(passages, batch_size=batch, normalize_embeddings=True)
torch.cuda.synchronize()
encoded = time.perf_counter()

if vectors.shape[0] != len(passages) or not np.isfinite(vectors).all():
    sys.exit(f"the vectors are wrong: {vectors.shape}")
report = {
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "model": model_name,
    "passages": len(passages),
    "dimensions": int(vectors.shape[1]),
    "max_tokens": max_tokens,
    "batch": batch,
    "load_s": round(loaded - started, 2),
    "encode_s": round(encoded - loaded, 2),
    "passages_per_s": round(len(passages) / (encoded - loaded)),
    # Allocated is what the tensors took; reserved is what PyTorch held for them.
    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20),
    "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
}
Path("/output/report.json").write_text(json.dumps(report), encoding="utf-8")
