"""Fine-tunes bge-small on a fold's training pairs: mlteam's own neural baseline.

The loss is the usual in-batch contrastive one. Each question should be closer to its passage than
to the passages of the other questions in the batch. Passages that also answer the question are left
out of that comparison, as FiQA has more than one for most questions.

Inputs and outputs are at the fixed places of the neural runner; see ``neural``.
"""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import batch_to_device

DATA, MODELS = Path("/data"), Path("/models")
INSTRUCTION = "Represent this sentence for searching relevant passages: "  # As in encode.py.

settings = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="utf-8"))
random.seed(settings["seed"])
torch.manual_seed(settings["seed"])


def texts(name: str, key: str) -> dict[str, str]:
    table = pq.read_table(DATA / name)
    return dict(zip(table[key].to_pylist(), table["text"].to_pylist(), strict=True))


queries, corpus = texts("queries.parquet", "query_id"), texts("corpus.parquet", "passage_id")
table = pq.read_table(DATA / "pairs.parquet").to_pylist()
pairs = [(row["query_id"], row["passage_id"]) for row in table if row["relevance"] > 0]
answers = defaultdict(set)
for query, passage in pairs:
    answers[query].add(passage)
pairs = [(query, passage) for query, passage in pairs if corpus[passage].strip()]

model = SentenceTransformer(
    str(MODELS / settings["start_model"]), device="cuda", local_files_only=True
)
model.max_seq_length = settings["max_tokens"]
model.train()
decayed = [p for p in model.parameters() if p.ndim > 1]
others = [p for p in model.parameters() if p.ndim <= 1]
optimizer = torch.optim.AdamW(
    [{"params": decayed, "weight_decay": settings["weight_decay"]}, {"params": others}],
    lr=settings["learning_rate"],
    weight_decay=0.0,
)
size = settings["batch"]
per_epoch = len(pairs) // size
steps = per_epoch * settings["epochs"]
warmup = max(1, round(steps * settings["warmup_share"]))
schedule = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda step: min((step + 1) / warmup, max(0.0, (steps - step) / max(1, steps - warmup))),
)
print(f"{len(queries)} queries, {len(pairs)} pairs, {steps} steps with {settings}")


def embed(batch: list[str]) -> torch.Tensor:
    features = batch_to_device(model.preprocess(batch), torch.device("cuda"))
    return F.normalize(model(features)["sentence_embedding"].float(), dim=1)


recent = []
for step in range(steps):
    if step % per_epoch == 0:
        random.shuffle(pairs)
    start = step % per_epoch * size
    batch = pairs[start : start + size]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = embed([INSTRUCTION + queries[query] for query, _ in batch])
        p = embed([corpus[passage] for _, passage in batch])
    scores = q @ p.T / settings["temperature"]
    # Also right for the question, but not the pair at hand: neither a target nor a wrong answer.
    also = torch.tensor([[passage in answers[query] for _, passage in batch] for query, _ in batch])
    also.fill_diagonal_(False)
    scores = scores.masked_fill(also.to("cuda"), -math.inf)
    loss = F.cross_entropy(scores, torch.arange(size, device="cuda"))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    schedule.step()
    optimizer.zero_grad(set_to_none=True)
    recent.append(loss.detach())
    if (step + 1) % 50 == 0 or step + 1 == steps:
        print(f"step {step + 1}/{steps}: loss {torch.stack(recent).mean().item():.4f}", flush=True)
        recent.clear()

model.save_pretrained("/output/package", create_model_card=False)
