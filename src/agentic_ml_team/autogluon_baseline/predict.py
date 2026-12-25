"""The baseline's model package: ``predict --input <parquet> --output <parquet>``."""

import argparse
from pathlib import Path

import pandas as pd
from autogluon.tabular import TabularPredictor

ROW_ID = "mlteam_row_id"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    here = Path(__file__).parent
    predictor = TabularPredictor.load(str(here / "model"))
    rows = pd.read_parquet(args.input)
    features = rows.drop(columns=[ROW_ID])
    if (here / "metric.txt").read_text(encoding="utf-8") == "roc_auc":
        # This metric ranks rows, so it needs the probability of the class 1.
        predictions = predictor.predict_proba(features)[predictor.positive_class]
    else:
        predictions = predictor.predict(features)
    table = pd.DataFrame({ROW_ID: rows[ROW_ID], "prediction": predictions})
    table.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
