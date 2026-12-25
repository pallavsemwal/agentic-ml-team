"""The baseline's model package: ``predict --input <parquet> --output <parquet>``.

With ``--artifacts <folder>`` it uses the model in that folder, of one fold and seed, instead of
its own, and writes a probability for each class (contract v2, ADR 0004).
"""

import argparse
from pathlib import Path

import pandas as pd
from autogluon.tabular import TabularPredictor

ROW_ID = "mlteam_row_id"
PROBABILITY = "probability_"  # Then the class, as text.


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--artifacts")
    args = parser.parse_args()

    here = Path(__file__).parent if args.artifacts is None else Path(args.artifacts)
    predictor = TabularPredictor.load(str(here / "model"))
    rows = pd.read_parquet(args.input)
    features = rows.drop(columns=[ROW_ID])
    if args.artifacts is not None:
        table = predictor.predict_proba(features, as_multiclass=True).astype("float64")
        table.columns = [f"{PROBABILITY}{name}" for name in table.columns]
        table.insert(0, ROW_ID, rows[ROW_ID])
        table.to_parquet(args.output, index=False)
        return
    if (here / "metric.txt").read_text(encoding="utf-8") == "roc_auc":
        # This metric ranks rows, so it needs the probability of the class 1.
        predictions = predictor.predict_proba(features)[predictor.positive_class]
    else:
        predictions = predictor.predict(features)
    table = pd.DataFrame({ROW_ID: rows[ROW_ID], "prediction": predictions})
    table.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
