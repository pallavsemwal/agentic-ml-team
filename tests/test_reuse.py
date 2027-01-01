"""Starting a campaign from a finished baseline without training it again: whole commands, with the
stand-in worker and the scripted models of ``test_neural_agents``.
"""

import json
from pathlib import Path
from typing import Any, cast

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError
from streamlit.testing.v1 import AppTest
from typer.testing import Result

from agentic_ml_team import cli, modal_worker, neural, reuse
from agentic_ml_team.cli import UI_KEY
from agentic_ml_team.modal_worker import ModalWorker, RoutedWorker
from agentic_ml_team.packages import PackageError, neural_image_tag
from agentic_ml_team.store import Run
from agentic_ml_team.ui import dashboard, page
from agentic_ml_team.worker import Job
from fake_claude import FakeClaude
from test_exploring import GOOD, explorer, says  # noqa: F401
from test_neural_agents import LONGER, MINED, SEEDS, Lab, Trainer, lab, proposed  # noqa: F401
from test_retrieval_cv import FOLDS, data, mlteam, query, worker  # noqa: F401


def start(lab: Lab, *extra: str, source: str | None = None) -> Result:  # noqa: F811
    return mlteam("run", "--data", str(lab.data), "--baseline", source or lab.key, *extra)


def copies(lab: Lab) -> list[dict[str, Any]]:  # noqa: F811
    return query(
        lab.db, "SELECT * FROM runs WHERE baseline_of_id IS NOT NULL ORDER BY created_at, run_key"
    )


def original(lab: Lab) -> dict[str, Any]:  # noqa: F811
    [found] = query(lab.db, "SELECT * FROM runs WHERE baseline_of_id IS NULL")
    return found


def improve(lab: Lab, run: str, *code: Any) -> Result:  # noqa: F811
    lab.claude.script("propose", proposed(MINED, LONGER))
    lab.claude.script("engineer", *code)
    return mlteam("improve", run, "--data", str(lab.data))


def on_modal(monkeypatch: pytest.MonkeyPatch, gpu: str = "A10") -> None:
    monkeypatch.setenv("MLTEAM_GPU_BACKEND", "modal")
    monkeypatch.setenv("MLTEAM_MODAL_GPU", gpu)


class Cloud(Trainer):
    """A stand-in for Modal."""

    def prepare(self) -> str:
        return neural_image_tag()

    def submit(self, job: Job) -> str:
        name = super().submit(job)
        self.ended[modal_worker._ID + name] = self.ended[name]
        return modal_worker._ID + name


# All that a run's baseline is compared by, without the IDs and the run that it is in.
BASELINE = """
    SELECT e.data_hash, e.folds_hash, e.test_hash, e.config_hash, e.code_commit, e.package,
        e.status::text, j.split, j.fold, j.seed, j.status::text AS fit, r.package AS scored_with,
        t.settings, t.train_s, p.rows, l.metric, l.losses
    FROM experiments e JOIN logical_jobs j ON j.experiment_id = e.id
    JOIN results r ON r.logical_job_id = j.id AND r.authoritative
    LEFT JOIN trainings t ON t.attempt_id = r.attempt_id
    LEFT JOIN fold_predictions p ON p.result_id = r.id
    LEFT JOIN row_losses l ON l.result_id = p.result_id
    WHERE e.number = 1 AND e.run_id = '{}' ORDER BY j.split, j.seed, j.fold, l.metric
"""


def everything_of(db: Engine, run_id: Any) -> str:
    """Every record of a run's baseline, to see that none changed."""
    tables = {
        "runs": "id = '{0}'",
        "experiments": "run_id = '{0}'",
        "champions": "run_id = '{0}'",
        "scores": "run_id = '{0}'",
        "logical_jobs": "experiment_id IN (SELECT id FROM experiments WHERE run_id = '{0}')",
        "attempts": "logical_job_id IN (SELECT j.id FROM logical_jobs j JOIN experiments e "
        "ON e.id = j.experiment_id WHERE e.run_id = '{0}')",
        "notebook_entries": "experiment_id IN (SELECT id FROM experiments WHERE run_id = '{0}')",
    }
    return str(
        {
            table: query(db, f"SELECT * FROM {table} x WHERE {which.format(run_id)} ORDER BY x")
            for table, which in tables.items()
        }
    )


@pytest.mark.slow
def test_a_copy_has_the_same_scores_and_trains_nothing(lab: Lab) -> None:  # noqa: F811
    source = original(lab)
    before = everything_of(lab.db, source["id"])
    thresholds = query(lab.db, "SELECT * FROM dataset_thresholds ORDER BY metric")

    result = start(lab)

    assert result.exit_code == 0, result.output
    assert lab.worker.jobs == [] and lab.claude.requests == []
    [copy] = copies(lab)
    assert copy["baseline_of_id"] == source["id"]
    assert (copy["status"], copy["package"]) == ("succeeded", source["package"])
    assert copy["brief"] == source["brief"]
    rows = query(lab.db, BASELINE.format(source["id"]))
    assert query(lab.db, BASELINE.format(copy["id"])) == rows
    metrics = len({row["metric"] for row in rows} - {None})
    assert len([row for row in rows if row["split"] == "cv"]) == FOLDS * SEEDS * metrics
    score = "SELECT split, data_hash, package, metric, value FROM scores WHERE run_id = '{}'"
    assert query(lab.db, score.format(copy["id"])) == query(lab.db, score.format(source["id"]))
    [champion] = query(lab.db, f"SELECT number FROM champions WHERE run_id = '{copy['id']}'")
    assert champion["number"] == 1
    assert everything_of(lab.db, source["id"]) == before
    assert query(lab.db, "SELECT * FROM dataset_thresholds ORDER BY metric") == thresholds
    # Its own cost starts at nothing.
    assert copy["cost_usd"] == 0
    spent = query(
        lab.db,
        "SELECT a.cost_usd, a.gpu_s FROM attempts a JOIN logical_jobs j ON j.id = a.logical_job_id "
        f"JOIN experiments e ON e.id = j.experiment_id WHERE e.run_id = '{copy['id']}'",
    )
    assert len(spent) == 1 + FOLDS * SEEDS
    assert all((row["cost_usd"], row["gpu_s"]) == (0, None) for row in spent)
    assert "GPU hours" not in result.output
    assert f"Baseline reused from run {lab.key}" in result.output


@pytest.mark.slow
def test_a_campaign_runs_on_it_and_a_second_one_gets_its_own_run(explorer: Lab) -> None:  # noqa: F811
    lab = explorer  # noqa: F811
    source = original(lab)
    before = everything_of(lab.db, source["id"])
    assert start(lab).exit_code == 0
    [first] = copies(lab)
    # Until its campaign begins, the command finds the same run, also by the copy's own name.
    again = start(lab, source=first["run_key"])
    assert again.exit_code == 0 and "its campaign has not begun" in again.output
    assert [run["id"] for run in copies(lab)] == [first["id"]]

    lab.claude.script("lead", says("run", "P1"), says("nominate", "P1"))
    result = improve(lab, first["run_key"], GOOD)

    assert result.exit_code == 0, result.output
    assert "Champion 2 of this run is experiment 2" in result.output
    # Only the try trained: on the sample, on its first seed, and on the fresh ones.
    assert len(lab.worker.weights) == 1 + FOLDS * (1 + SEEDS)
    assert everything_of(lab.db, source["id"]) == before

    assert start(lab, source=first["run_key"]).exit_code == 0
    _, second = copies(lab)
    assert second["baseline_of_id"] == source["id"]  # Not the copy.
    assert first["run_key"].split("/")[1].endswith(f"-from-{str(source['id'])[:8]}-c1")
    assert second["run_key"] == first["run_key"].replace("-c1/", "-c2/")
    assert query(lab.db, BASELINE.format(second["id"])) == query(
        lab.db, BASELINE.format(source["id"])
    )


@pytest.mark.slow
def test_tries_can_train_on_modal_and_are_scored_as_the_baseline_was(
    explorer: Lab,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab = explorer  # noqa: F811
    source = original(lab)
    on_modal(monkeypatch)
    # A scoring image that is built from now on would be another one.
    cloud = Cloud()
    routed = RoutedWorker(lab.worker, tmp_path / "modal", cast(ModalWorker, cloud))
    backend = cli._Backend(
        routed, lambda *_: "rebuilt-image", lambda name: name, lambda *_: "not-this-image"
    )
    monkeypatch.setattr(cli, "_backend", lambda settings: backend)
    monkeypatch.setattr(cli, "_modal", lambda settings: cloud)
    refused = mlteam("improve", lab.key, "--data", str(lab.data))
    assert refused.exit_code == 1 and "mlteam run --baseline" in " ".join(refused.output.split())

    result = start(lab)

    assert result.exit_code == 0, result.output
    [copy] = copies(lab)
    assert (copy["trains_on"], copy["baseline_trained_on"]) == ("modal-a10", "local")
    assert "-modal-a10-from-" in copy["run_key"]
    assert "the baseline trained on this machine's GPU" in result.output
    assert "tries train on Modal's A10" in result.output
    notes = query(
        lab.db,
        "SELECT n.summary, n.details FROM notebook_entries n JOIN experiments e "
        f"ON e.id = n.experiment_id WHERE e.run_id = '{copy['id']}' AND n.step = 'start' "
        "AND n.kind = 'result'",
    )
    assert "Its GPU differs" in notes[0]["summary"]
    assert notes[0]["details"]["trains_on"] == "modal-a10"

    lab.claude.script("lead", says("run", "P1"), says("nominate", "P1"))
    result = improve(lab, copy["run_key"], GOOD)

    assert result.exit_code == 0, result.output
    [candidate] = lab.candidates()
    assert candidate["status"] == "accepted"
    assert candidate["package"] == source["package"] == "encoder-image"
    # Modal only trains. This machine only scores, with the baseline's image.
    assert len(cloud.fits) == len(cloud.jobs) == 1 + FOLDS * (1 + SEEDS)
    assert len(lab.worker.encodings) == len(lab.worker.jobs) == len(cloud.jobs)
    assert {job.image for job in lab.worker.encodings} == {"encoder-image"}
    # It keeps to Modal from here on.
    monkeypatch.setenv("MLTEAM_GPU_BACKEND", "local")
    refused = mlteam("improve", copy["run_key"], "--data", str(lab.data))
    assert refused.exit_code == 1 and "MLTEAM_MODAL_GPU=A10" in refused.output


@pytest.mark.slow
def test_copied_fits_do_not_make_a_nomination_look_cheap(explorer: Lab) -> None:  # noqa: F811
    assert start(explorer).exit_code == 0
    [copy] = copies(explorer)
    explorer.claude.script("lead", says("run", "P1"), says("stop", None))
    assert improve(explorer, copy["run_key"], GOOD).exit_code == 0

    asked = [body for node, body in explorer.claude.requests if node == "lead"]
    said = asked[-1]["messages"][0]["content"]
    said = said if isinstance(said, str) else said[0]["text"]
    facts, _ = json.JSONDecoder().raw_decode(said[said.index("{") :])
    # The stand-in's fits take 60 s each, and scoring them a moment.
    least = FOLDS * SEEDS * 60 / 3600
    assert facts["exploration"]["nomination"]["gpu_hours"] >= round(least, 2)


@pytest.mark.slow
def test_a_baseline_that_tries_cannot_be_compared_with_is_refused(
    lab: Lab,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refused(why: str, *arguments: str) -> None:
        result = mlteam("run", "--baseline", lab.key, *(arguments or ("--data", str(lab.data))))
        assert result.exit_code == 1, result.output
        assert why in " ".join(result.output.split()), result.output
        assert copies(lab) == []

    table = tmp_path / "table.csv"
    table.write_text("x\n1\n")
    refused("only for a retrieval dataset", "--data", str(table))

    def change(sql: str) -> None:
        with lab.db.begin() as connection:
            connection.execute(text(sql))

    def gone(name: str) -> str:
        raise PackageError(f"there is no model package {name} on this machine")

    backend = cli._Backend(lab.worker, lambda *_: "x", gone, lambda *_: "x")
    with monkeypatch.context() as patch:
        patch.setattr(cli, "_backend", lambda settings: backend)
        refused("its scoring image is gone")
    with monkeypatch.context() as patch:
        files = neural.baseline_files
        patch.setattr(
            neural, "baseline_files",
            lambda *a, **k: files(*a, **k) | {"encode.py": "MAX_TOKENS = 256\n"},
        )  # fmt: skip
        refused("fine-tune or scoring code has changed")
    change("UPDATE experiments SET folds_hash = 'other'")
    refused("other folds")
    change("UPDATE experiments e SET folds_hash = r.folds_hash FROM evaluation_rules r")
    change("DELETE FROM champions")
    refused("it is not finished")
    change("INSERT INTO champions (run_id, number, experiment_id) SELECT run_id, 1, id "
           "FROM experiments")  # fmt: skip
    change("UPDATE runs SET status = 'failed'")
    refused("it is not finished")
    change("UPDATE runs SET status = 'succeeded', data_hash = data_hash || '0'")
    refused("not the data that it was scored on")
    change("UPDATE runs SET data_hash = left(data_hash, 64)")
    assert start(lab).exit_code == 0  # Nothing else was wrong with it.


@pytest.mark.slow
def test_the_baselines_image_must_still_be_there_when_the_campaign_starts(
    lab: Lab,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gone(name: str) -> str:
        raise PackageError(f"there is no model package {name} on this machine")

    backend = cli._Backend(lab.worker, lambda *_: "x", gone, lambda *_: "x")
    monkeypatch.setattr(cli, "_backend", lambda settings: backend)
    result = improve(lab, lab.key)

    assert result.exit_code == 1 and "no model package encoder-image" in result.output
    assert lab.claude.requests == [] and lab.worker.jobs == []


def test_baseline_goes_with_no_option_of_a_new_one(tmp_path: Path) -> None:
    for extra in (["--brief", "x"], ["--seed", "7"], ["--retry"], ["--refs", "x"]):
        result = mlteam("run", "--data", str(tmp_path), "--baseline", "x", *extra)
        assert result.exit_code == 2, result.output
    assert mlteam("run", "--data", str(tmp_path)).exit_code == 2  # Without it, a brief is needed.


def test_the_key_says_what_a_run_trains_on() -> None:
    key = "fiqa@b43458cf/ft-3222d7cae733{}/s42/full"
    for suffix, gpu in {
        "": "local", "-modal-l4": "modal-l4", "-from-2f8aa671-c1": "local",
        "-modal-a10-from-2f8aa671-c12": "modal-a10",
    }.items():  # fmt: skip
        assert reuse.gpu_of(key.format(suffix)) == gpu


def test_what_is_said_of_the_gpus() -> None:
    made = Run(baseline_of_id=None)
    assert reuse.describe(made, "x") is None
    same = Run(baseline_of_id="x", trains_on="local", baseline_trained_on="local")
    said = reuse.describe(same, "the-key")
    assert said is not None and "the-key" in said and "differs" not in said


@pytest.mark.slow
def test_a_run_records_all_of_it_or_none(lab: Lab) -> None:  # noqa: F811
    with pytest.raises(IntegrityError, match="ck_runs_reused_baseline"), lab.db.begin() as db:
        db.execute(text("UPDATE runs SET trains_on = 'local'"))


@pytest.mark.slow
def test_the_dashboard_shows_which_baseline_it_is_and_that_the_gpus_differ(
    lab: Lab,  # noqa: F811
    claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on_modal(monkeypatch)
    assert start(lab).exit_code == 0
    [copy] = copies(lab)
    monkeypatch.setenv(UI_KEY, "key")
    for script in (dashboard, page):
        test = AppTest.from_file(str(Path(str(script.__file__))), default_timeout=90)
        test.query_params["key"] = "key"
        test.query_params["run"] = str(copy["id"])
        test.run()
        assert not test.exception and not test.error
        said = "\n".join(str(found.value) for found in test.code)
        assert f"Baseline reused from run {lab.key}" in said, script.__name__
        assert "the baseline trained on this machine's GPU" in said
        assert "tries train on Modal's A10" in said
