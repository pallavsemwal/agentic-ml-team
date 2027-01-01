"""Model packages: Docker images exposing ``predict --input <parquet> --output <parquet>``, or
``encode`` for encoder packages (``build_encoder``).

Installing requirements can run any code, so that happens in a sandbox that reaches only PyPI.
It produces wheels, which run nothing when installed. The images are then built without a
network.
"""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.network import PACKAGE_BUILD
from agentic_ml_team.untrusted import is_plain_file, is_plain_folder
from agentic_ml_team.worker import DockerWorker, Job, JobState, Limits, docker, run_job

BASE_IMAGE = "python:3.12-slim-bookworm"
BUILD_LIMITS = Limits(memory_mb=2048, cpus=2, timeout_s=1800)

_DOCKERFILES = Path(__file__).parent / "package_base"
_NEURAL = ("neural.Dockerfile", "neural-requirements.txt")

# Large downloads go to /output, as /tmp is in memory and counts towards the memory limit.
_COLLECT_WHEELS = (
    "sh",
    "-c",
    "mkdir /output/wheels /output/tmp && TMPDIR=/output/tmp HOME=/output/tmp "
    "exec python -m pip wheel --no-cache-dir --disable-pip-version-check --no-input "
    "--progress-bar=off --wheel-dir=/output/wheels --requirement=/data/requirements.txt",
)


class PackageError(MlteamError):
    """A model package is missing or cannot be built. ``details`` holds any build output."""

    def __init__(self, summary: str, details: str = "") -> None:
        super().__init__(f"{summary}\n{details}".strip())
        self.summary = summary
        self.details = details


def read_hand_built(folder: Path, max_bytes: int) -> dict[str, str]:
    """Read a hand-built model package, given with ``mlteam run --package``: a folder of UTF-8
    text files, without subfolders or links. The run's job writes them out as its package.

    ``max_bytes`` bounds their total size: a sanity limit, as they reach the job in a mounted
    folder.
    """
    if not is_plain_folder(folder):
        raise PackageError(f"{folder} is not a regular folder")
    files: dict[str, str] = {}
    for path in sorted(folder.iterdir()):
        if not is_plain_file(path):
            raise PackageError(
                f"{path.name} in {folder} is not a regular file. A hand-built package is a "
                "folder of text files, without subfolders or links"
            )
        try:
            files[path.name] = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            raise PackageError(f"{path.name} in {folder} is not UTF-8 text") from None
    for name in ("predict.py", "requirements.txt"):
        if name not in files:
            raise PackageError(f"the model package has no {name}")
    size = sum(len(content.encode("utf-8")) for content in files.values())
    if size > max_bytes:
        raise PackageError(
            f"the hand-built package holds {size} bytes, and the most is {max_bytes} "
            "(MLTEAM_HAND_BUILT_MAX_BYTES)"
        )
    return files


def hand_built_hypothesis(files: dict[str, str]) -> str:
    """The run key's hypothesis for a hand-built package. Any change to its files changes it."""
    return f"hand-{hashlib.sha256(_canonical(files)).hexdigest()[:12]}"


def _canonical(files: dict[str, str]) -> bytes:
    return json.dumps(files, sort_keys=True, ensure_ascii=False).encode("utf-8")


def build_package(folder: Path, tag: str, limits: Limits = BUILD_LIMITS) -> str:
    """Build a model package from a folder and return its image ID.

    ``limits`` apply to collecting its requirements.
    """
    if not is_plain_folder(folder):
        raise PackageError("the model package is not a regular folder")
    for name in ("predict.py", "requirements.txt"):
        if not is_plain_file(folder / name):
            raise PackageError(f"the model package has no {name}")
    base = _install_requirements(folder / "requirements.txt", limits)
    _build_image(_DOCKERFILES / "Dockerfile", tag, folder, f"--build-arg=BASE={base}")
    return resolve_package(tag)


def build_encoder(folder: Path, tag: str, base: str | None = None) -> str:
    """Build an encoder package (contract v3) from a folder and return its image ID.

    It adds the folder's files to the neural base image, or to ``base``, and installs nothing.
    """
    if not is_plain_folder(folder):
        raise PackageError("the encoder package is not a regular folder")
    if not is_plain_file(folder / "encode.py"):
        raise PackageError("the encoder package has no encode.py")
    if (folder / "requirements.txt").exists(follow_symlinks=False):
        raise PackageError(
            "an encoder package uses the libraries of the neural base image, and may not have a "
            "requirements.txt"
        )
    base = neural_base_image() if base is None else base
    _build_image(_DOCKERFILES / "encoder.Dockerfile", tag, folder, f"--build-arg=BASE={base}")
    return resolve_package(tag)


def build_either(folder: Path, tag: str, limits: Limits) -> str:
    """Build a model package, or an encoder package if that is what the folder holds. A run's job
    may end when any command looks, so what to build cannot depend on the command.
    """
    names = {path.name for path in folder.iterdir()} if is_plain_folder(folder) else set()
    if "encode.py" in names and "predict.py" not in names:
        return build_encoder(folder, tag)
    return build_package(folder, tag, limits)


def prepare_environment(requirements: str, limits: Limits) -> str:
    """Return an image with the requirements installed, for a job that needs more than Python."""
    with tempfile.TemporaryDirectory(prefix="mlteam-env-", ignore_cleanup_errors=True) as work:
        listed = Path(work).resolve() / "requirements.txt"
        listed.write_bytes(requirements.encode("utf-8"))
        return _install_requirements(listed, limits)


def _install_requirements(requirements: Path, limits: Limits) -> str:
    """Return the tag of an image with the requirements installed, reusing an earlier one."""
    dockerfile = _DOCKERFILES / "requirements.Dockerfile"
    digest = hashlib.sha256()
    for part in (BASE_IMAGE.encode(), dockerfile.read_bytes(), requirements.read_bytes()):
        digest.update(hashlib.sha256(part).digest())
    tag = f"mlteam-requirements:{digest.hexdigest()}"
    if docker("image", "inspect", tag, check=False).returncode == 0:
        return tag

    with tempfile.TemporaryDirectory(prefix="mlteam-build-", ignore_cleanup_errors=True) as work:
        output = Path(work).resolve() / "output"
        name = f"mlteam-build-{uuid4()}"
        job = Job(name, BASE_IMAGE, _COLLECT_WHEELS, requirements, output, limits, PACKAGE_BUILD)
        status, logs = run_job(DockerWorker(), job)
        if status.state is not JobState.SUCCEEDED:
            raise _not_built(f"installing its requirements {status.reason}\n{logs}")
        # The sandbox wrote this folder, so it could be a link to somewhere on this machine.
        wheels = output / "wheels"
        if not is_plain_folder(wheels) or not all(
            is_plain_file(path) and path.suffix == ".whl" for path in wheels.iterdir()
        ):
            raise _not_built("installing its requirements left something other than wheels")
        _build_image(dockerfile, tag, wheels, f"--build-arg=BASE={BASE_IMAGE}")
    return tag


def neural_image_tag() -> str:
    """The neural base image's tag: a hash of all that it is built from."""
    digest = hashlib.sha256()
    for name in _NEURAL:
        digest.update(hashlib.sha256((_DOCKERFILES / name).read_bytes()).digest())
    return f"mlteam-neural:{digest.hexdigest()}"


def neural_recipe() -> dict[str, bytes]:
    """The files to build the same image from on another machine: ``Dockerfile`` and what it copies.
    Without the cache for pip, which not every builder has.
    """
    dockerfile, requirements = _NEURAL
    recipe = (_DOCKERFILES / dockerfile).read_text(encoding="utf-8")
    cache = "--mount=type=cache,target=/pip-cache"
    if cache not in recipe:
        raise PackageError(f"{dockerfile} no longer has the cache that neural_recipe leaves out")
    return {
        "Dockerfile": recipe.replace(cache, "").encode("utf-8"),
        requirements: (_DOCKERFILES / requirements).read_bytes(),
    }


def neural_base_image() -> str:
    """Return the tag of the one image that neural jobs and packages share, building it the first
    time. It holds PyTorch with CUDA, so that is several GB.

    Unlike a package's requirements, these are mlteam's own: pinned, with hashes, and only
    wheels. So the build may use the network.
    """
    tag = neural_image_tag()
    if docker("image", "inspect", tag, check=False).returncode == 0:
        return tag
    with tempfile.TemporaryDirectory(prefix="mlteam-neural-") as context:
        for name in _NEURAL:
            shutil.copyfile(_DOCKERFILES / name, Path(context) / name)
        result = docker(
            "build",
            "--quiet",
            f"--file={context}/{_NEURAL[0]}",
            f"--tag={tag}",
            context,
            check=False,
        )
    if result.returncode != 0:
        docker("version")  # If Docker itself is down, report that.
        raise PackageError("the neural base image did not build", result.stdout.strip()[-3000:])
    return tag


def _build_image(dockerfile: Path, tag: str, context: Path, *options: str) -> None:
    result = docker(
        "build",
        "--quiet",
        "--network=none",
        f"--file={dockerfile}",
        f"--tag={tag}",
        *options,
        str(context),
        check=False,
    )
    if result.returncode != 0:
        docker("version")  # If Docker itself is down, report that and not a bad package.
        raise _not_built(result.stdout)


def _not_built(details: str) -> PackageError:
    return PackageError("the model package did not build", details.strip()[-3000:])


def resolve_package(reference: str) -> str:
    """Return the image ID behind a tag. Tags can move; an ID always means the same package."""
    result = docker("image", "inspect", "--format={{.Id}}", reference, check=False)
    if result.returncode == 0:
        return result.stdout.strip()
    if "no such image" in result.stdout.lower():
        raise PackageError(f"there is no model package {reference} on this machine")
    raise PackageError(f"cannot look up model package {reference}: {result.stdout.strip()}")
