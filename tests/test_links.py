"""A link that a job left in its output is never followed.

A job writes its own output folder, so what it calls its ``package`` can be a link to the frozen
labels. A container cannot follow it there, but Docker does when it mounts the folder for the next
job. Most of these make the link on this machine, so they need no Docker.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from agentic_ml_team import worker
from agentic_ml_team.local import LocalPackages, LocalWorker
from agentic_ml_team.untrusted import is_plain_folder
from agentic_ml_team.worker import (
    DockerWorker,
    Job,
    JobState,
    JobStatus,
    Limits,
    Worker,
    WorkerError,
    run_job,
)
from test_loop import BETTER, Bench, bench, second_run  # noqa: F401

IMAGE = "python:3.12-slim-bookworm"
SMALL = Limits(memory_mb=256, cpus=1, timeout_s=60)


def link(path: Path, target: Path) -> None:
    """Make a link to a folder. On Windows it is a junction, which needs no special rights."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


# A fold's package.


def link_packages(bench: Bench, fit: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:  # noqa: F811
    """Make the training jobs named like this swap their package for a link to the labels. Returns
    the packages that jobs are given from then on, and fails if one is such a link.
    """
    train, given = bench.stub._train, []

    def swap(job: Job) -> None:
        train(job)
        if job.output.name.startswith(fit):
            shutil.rmtree(job.output / "package")
            link(job.output / "package", bench.data.parent / "evaluation")

    def look(job: Job) -> JobStatus | None:
        if job.command[0] == "predict" and job.package is not None:
            assert is_plain_folder(job.package), "a scoring job was given a link"
            given.append(job.package.parent.name)
        return None

    monkeypatch.setattr(bench.stub, "_train", swap)
    bench.stub.fault = look
    return given


def assert_labels_are_there(bench: Bench) -> None:  # noqa: F811
    for name in ("train.parquet", "test.parquet"):
        assert list((bench.data.parent / "evaluation").rglob(name))


def test_candidate_whose_fold_package_is_a_link_is_not_scored(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench.claude.script("engineer", BETTER)
    given = link_packages(bench, "cv-x2-f1", monkeypatch)
    result = bench.improve()

    # It ends the proposal, as nothing is wrong with the infrastructure.
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["invalid_package"]
    assert bench.champions() == 1
    assert [name.rsplit("-", 2)[0] for name in given if name.startswith("cv")] == ["cv-x2-f0-s0"]
    folds = bench.query(
        "SELECT j.fold, j.status::text, j.status_reason FROM logical_jobs j "
        "JOIN experiments e ON e.id = j.experiment_id "
        "WHERE e.number = 2 AND j.split = 'cv' AND j.seed = 0 ORDER BY j.fold"
    )
    assert [fold["status"] for fold in folds] == ["evaluated", "invalid_package"]
    why = "left no regular package folder, so it was not scored"
    assert folds[1]["status_reason"] == why
    [note] = bench.notes("score")
    assert note["status"] == "invalid_package"
    assert note["summary"] == f"Its code worked on the sample, but training on a fold {why}"
    [fold_note] = [
        note for note in bench.notes("cross_validate") if note["status"] == "invalid_package"
    ]
    assert fold_note["summary"] == f"Fold 2, seed 0, try 1: its training {why}"
    assert "1 rounds without progress" in result.output
    assert_labels_are_there(bench)


def test_link_on_the_sample_goes_back_to_the_engineer(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench.claude.script("engineer", BETTER, BETTER)
    link_packages(bench, "build-x2-a1", monkeypatch)
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["accepted"]
    assert "packaging failed: the model package is not a regular folder" in " ".join(
        bench.prompts("engineer")[1].split()
    )
    assert_labels_are_there(bench)


def test_link_from_the_refit_opens_nothing(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench.claude.script("engineer", BETTER)
    assert bench.improve().exit_code == 0
    link_packages(bench, "final-", monkeypatch)
    result = bench.final_test()

    assert result.exit_code == 1, result.output
    assert "left no regular package folder, so it is not used" in result.output
    assert not bench.query("SELECT 1 FROM decisions")
    assert_labels_are_there(bench)


def test_baseline_whose_fold_package_is_a_link_has_no_champion(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link_packages(bench, "cv-f1", monkeypatch)
    result = second_run(bench)

    assert result.exit_code == 1, result.output
    said = " ".join(result.output.split())
    assert "training on fold 2 with seed 0 left no regular package folder" in said
    assert "repeat the mlteam run command" in said
    assert not bench.query(f"SELECT 1 FROM champions WHERE run_id = '{bench.run_id}'")
    assert_labels_are_there(bench)


# The workers, whatever asks them.


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, Path]:
    """What a job is given, and ``labels``, which it is not."""
    found = {name: tmp_path / name for name in ("data", "output", "package", "labels")}
    for folder in found.values():
        folder.mkdir()
    (found["labels"] / "test.parquet").write_text("sealed")
    return found


def job(folders: dict[str, Path], code: str = "pass") -> Job:
    command = ("python", "-c", code)
    name = f"mlteam-test-{uuid4()}"
    return Job(
        name, IMAGE, command, folders["data"], folders["output"], SMALL, package=folders["package"]
    )


@pytest.fixture
def docker_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Stands in for Docker, which has the image and no container."""
    calls = []

    def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        missing = args[:2] == ("container", "inspect")
        return subprocess.CompletedProcess(args, int(missing), "no such container")

    monkeypatch.setattr(worker, "docker", docker)
    return calls


@pytest.mark.parametrize("linked", ["data", "output", "package"])
@pytest.mark.parametrize("backend", ["docker", "local"])
def test_worker_refuses_to_mount_a_link(
    backend: str,
    linked: str,
    folders: dict[str, Path],
    docker_calls: list[tuple[str, ...]],
    tmp_path: Path,
) -> None:
    local = LocalWorker(tmp_path / "l", LocalPackages(tmp_path / "l"))
    chosen: Worker = DockerWorker() if backend == "docker" else local
    folders[linked].rmdir()
    link(folders[linked], folders["labels"])

    with pytest.raises(WorkerError, match=rf"{linked} folder .* is a link") as refused:
        chosen.submit(job(folders))

    assert str(tmp_path) not in str(refused.value)
    assert [call[:2] for call in docker_calls] == [("container", "inspect")] * (backend == "docker")
    assert not (tmp_path / "l" / "jobs").exists()


def test_worker_mounts_ordinary_folders(
    folders: dict[str, Path], docker_calls: list[tuple[str, ...]]
) -> None:
    folders["output"].rmdir()  # The worker makes it.
    DockerWorker().submit(job(folders))

    [create] = [call for call in docker_calls if call[0] == "create"]
    mounted = [part for part in create if part.startswith("--mount=")]
    assert len(mounted) == 3
    assert docker_calls[-1][0] == "start"


# With Docker: the links that a container makes, in every form that Docker Desktop's virtual
# machine could follow to this machine's files.


def targets(folder: Path) -> dict[str, str]:
    """Each form of a link from a job's package to the folder next to its output."""
    found = {"relative": f"../{folder.name}"}
    if sys.platform != "win32":
        return found | {"absolute": str(folder)}
    inside = f"{folder.drive[0].lower()}{folder.as_posix()[2:]}"
    roots = {"desktop": "/run/desktop/mnt/host", "host_mnt": "/host_mnt"}
    return found | {name: f"{root}/{inside}" for name, root in roots.items()}


FORMS = list(targets(Path.cwd()))


@pytest.mark.slow
@pytest.mark.parametrize("form", FORMS)
def test_link_made_in_a_container_is_refused(form: str, folders: dict[str, Path]) -> None:
    target = targets(folders["labels"])[form]
    made = job(folders, f"import os; os.symlink({target!r}, '/output/package')")
    status, logs = run_job(DockerWorker(), made)
    assert status.state is JobState.SUCCEEDED, logs
    left = folders["output"] / "package"

    assert not is_plain_folder(left)
    out = folders["labels"].parent / "out"
    read = job(folders | {"package": left, "output": out}, "open('/package/test.parquet').read()")
    with pytest.raises(WorkerError, match=r"package folder .* is a link"):
        run_job(DockerWorker(), read)

    shutil.rmtree(folders["output"], ignore_errors=True)  # As a fit's next attempt does.
    assert os.listdir(folders["labels"]) == ["test.parquet"]


@pytest.mark.slow
def test_links_inside_a_package_lead_nowhere(folders: dict[str, Path]) -> None:
    """Those are only followed in the next container, which does not have what they point to."""
    # One level deeper than the package itself.
    links = targets(folders["labels"])
    links["relative"] = f"../{links['relative']}"
    make = f"import os; os.mkdir('/output/package'); links = {links!r}\n"
    make += "for name, target in links.items(): os.symlink(target, f'/output/package/{name}')"
    status, logs = run_job(DockerWorker(), job(folders, make))
    assert status.state is JobState.SUCCEEDED, logs
    left = folders["output"] / "package"
    assert is_plain_folder(left)

    look = "import os\nfor name in sorted(os.listdir('/package')):\n"
    look += "    print(name, os.path.exists(f'/package/{name}/test.parquet'))"
    out = folders["labels"].parent / "out"
    status, logs = run_job(DockerWorker(), job(folders | {"package": left, "output": out}, look))

    assert status.state is JobState.SUCCEEDED, logs
    assert logs.split("\n")[:-1] == [f"{name} False" for name in sorted(links)]
    shutil.rmtree(left, ignore_errors=True)  # As after a fold is scored.
    assert not left.exists()
    assert os.listdir(folders["labels"]) == ["test.parquet"]
