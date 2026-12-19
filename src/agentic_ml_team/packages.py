"""Model packages: Docker images exposing ``predict --input <parquet> --output <parquet>``."""

from pathlib import Path

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.untrusted import is_plain_file, is_plain_folder
from agentic_ml_team.worker import docker

_DOCKERFILE = Path(__file__).parent / "package_base" / "Dockerfile"


class PackageError(MlteamError):
    """A model package is missing or cannot be built. ``details`` holds any build output."""

    def __init__(self, summary: str, details: str = "") -> None:
        super().__init__(f"{summary}\n{details}".strip())
        self.summary = summary
        self.details = details


def build_package(folder: Path, tag: str) -> str:
    """Build a model package from a folder and return its image ID."""
    if not is_plain_folder(folder):
        raise PackageError("the model package is not a regular folder")
    for name in ("predict.py", "requirements.txt"):
        if not is_plain_file(folder / name):
            raise PackageError(f"the model package has no {name}")
    result = docker(
        "build", "--quiet", f"--file={_DOCKERFILE}", f"--tag={tag}", str(folder), check=False
    )
    if result.returncode != 0:
        docker("version")  # If Docker itself is down, report that and not a bad package.
        raise PackageError("the model package did not build", result.stdout.strip()[-3000:])
    return resolve_package(tag)


def resolve_package(reference: str) -> str:
    """Return the image ID behind a tag. Tags can move; an ID always means the same package."""
    result = docker("image", "inspect", "--format={{.Id}}", reference, check=False)
    if result.returncode == 0:
        return result.stdout.strip()
    if "no such image" in result.stdout.lower():
        raise PackageError(f"there is no model package {reference} on this machine")
    raise PackageError(f"cannot look up model package {reference}: {result.stdout.strip()}")
