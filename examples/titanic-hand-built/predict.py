"""A hand-built Titanic model: women, and boys under 10 in first or second class, survive.

A model package's ``predict.py``: it reads the passengers from ``--input`` and writes one
prediction for each ``mlteam_row_id`` to ``--output``. It learns nothing, so it needs no
training rows.
"""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq


def survives(sex: str | None, age: float | None, pclass: int | None) -> int:
    if sex == "female":
        return 1
    return int(age is not None and age < 10 and pclass in (1, 2))


parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

passengers = pq.read_table(args.input).to_pydict()
predictions = [
    survives(sex, age, pclass)
    for sex, age, pclass in zip(
        passengers["Sex"], passengers["Age"], passengers["Pclass"], strict=True
    )
]
table = pa.table(
    {"mlteam_row_id": passengers["mlteam_row_id"], "prediction": pa.array(predictions, pa.int64())}
)
pq.write_table(table, args.output)
