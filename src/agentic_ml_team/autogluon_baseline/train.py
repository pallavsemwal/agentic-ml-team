"""Trains the baseline. Runs as the run's job, in an environment with AutoGluon (requirements.txt).

mlteam's own code, not an agent's: the agent only picked what is in ``settings.json``. The job
gets this folder and the frozen training rows, and leaves a model package in its output.
"""

import json
import logging
import os
import re
import shutil
import time
from pathlib import Path

import pandas as pd
from autogluon.core.models import AbstractModel
from autogluon.tabular import TabularPredictor

# AutoGluon's names for the frozen metrics, and for the loss that cross-validation trains for.
METRICS = {
    "log_loss": "log_loss",
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
    "mae": "mean_absolute_error",
    "rmse": "root_mean_squared_error",
}

# Left out whatever the preset: on Bank Marketing CatBoost took 8 times as long as all the other
# models together, for 0.0004 of log loss (#113).
EXCLUDED = ["CAT"]

# How AutoGluon says that it stopped a model early, made it smaller or left it out for lack of time.
OUT_OF_TIME = re.compile(
    r"out of time|time limit exceeded|low time|maximum time limit|lack of time|not enough time"
    r"|timeout while",
    re.IGNORECASE,
)


class TimeWatch(logging.Handler):
    """Keeps what AutoGluon logs about running out of time."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if OUT_OF_TIME.search(message := record.getMessage()):
            self.messages.append(message.strip())


def problem_type(metric: str, target: "pd.Series") -> str:
    if metric in ("mae", "rmse"):
        return "regression"
    return "binary" if target.nunique() == 2 else "multiclass"


def main() -> None:
    here = Path(__file__).parent
    output = Path(os.environ.get("MLTEAM_JOB_OUTPUT", "/output"))
    [data] = Path(os.environ.get("MLTEAM_JOB_DATA", "/data")).iterdir()
    settings = json.loads((here / "settings.json").read_text(encoding="utf-8"))
    target, metric = settings["target"], settings["metric"]

    table = pd.read_parquet(data)
    table = table.drop(columns=settings["drop_columns"]).dropna(subset=[target])
    print(f"Training on {len(table)} rows with {settings}")
    work = output / "work"
    # AutoGluon seeds everything with 0 unless told otherwise, so fits would not differ by seed.
    # Two things take the seed: the rows it holds back to stop and weigh models, and the models.
    seed = settings.get("seed", 0)
    AbstractModel.default_random_seed = seed
    predictor = TabularPredictor(
        label=target,
        eval_metric=METRICS[metric],
        problem_type=problem_type(metric, table[target]),
        path=str(work),
        learner_kwargs={"random_state": seed},
    )
    watch = TimeWatch()
    logging.getLogger("autogluon").addHandler(watch)
    started = time.monotonic()
    predictor.fit(
        table,
        presets=settings["preset"],
        time_limit=settings["time_limit_s"],
        num_cpus=settings["cpus"],
        num_gpus=0,
        excluded_model_types=EXCLUDED,
        memory_limit=settings["memory_gb"],
        # For presets that bag: each bag counts up from this, so leave room between seeds.
        ag_args_ensemble={"model_random_seed": seed * 1000},
    )
    fit_s = time.monotonic() - started
    # The limit is a safety cap. The score of a fit that reached it depends on how fast the machine
    # was, so mlteam does not compare it. The clock covers what AutoGluon does not log.
    cut_off = bool(watch.messages) or fit_s >= 0.95 * settings["time_limit_s"]

    package = output / "package"
    package.mkdir()
    # Only what predicting needs, without the training rows that AutoGluon keeps next to it.
    predictor.clone_for_deployment(str(package / "model"))
    for name in ("predict.py", "requirements.txt"):
        shutil.copyfile(here / name, package / name)
    (package / "metric.txt").write_text(metric, encoding="utf-8")

    # On rows AutoGluon held back from the training rows. The run's score is the evaluator's.
    leaderboard = predictor.leaderboard()
    artifacts = output / "artifacts"
    artifacts.mkdir()
    leaderboard.to_csv(artifacts / "leaderboard.csv", index=False)
    metrics = {
        "models_trained": len(leaderboard),
        "fit_s": round(fit_s, 1),
        "hit_time_limit": int(cut_off),
    }
    print(json.dumps(metrics | {"best_model": predictor.model_best, "cut_off": watch.messages}))
    (output / "metrics.json").write_text(json.dumps(metrics))
    shutil.rmtree(work, ignore_errors=True)


# AutoGluon may start processes, which import this file again on Windows.
if __name__ == "__main__":
    main()
