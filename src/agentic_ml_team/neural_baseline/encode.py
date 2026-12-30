"""``encode`` of mlteam's own bge-small package (contract v3, ADR 0004).

With ``--artifacts`` it uses the model that training left there, and otherwise the untrained one
from the model cache. Half precision, and at most 512 tokens: with BGE's instruction in front of
each query, that gives the published score of the untrained model.
"""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer

UNTRAINED = "/models/bge-small-en-v1.5"
INSTRUCTION = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512
BATCH = 128

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--artifacts", default=UNTRAINED)
arguments = parser.parse_args()

table = pq.read_table(arguments.input)
texts = [
    INSTRUCTION + text if role == "query" else text
    for text, role in zip(table["text"].to_pylist(), table["role"].to_pylist(), strict=True)
]
model = SentenceTransformer(
    arguments.artifacts,
    device="cuda",
    model_kwargs={"dtype": torch.float16},
    local_files_only=True,
)
model.max_seq_length = MAX_TOKENS
vectors = model.encode(
    texts, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False
).astype("float32")
column = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), vectors.shape[1])
pq.write_table(pa.table({"id": table["id"], "vector": column}), arguments.output)
