"""Model packages: Docker images exposing ``predict --input <parquet> --output <parquet>``."""

from pathlib import Path

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.worker import docker

_DOCKERFILE = Path(__file__).parent / "package_base" / "Dockerfile"


class PackageError(MlteamError):
    """A model package is missing or cannot be built."""


def build_package(folder: Path, tag: str) -> str:
    """Build a model package from a folder and return its image ID."""
    for name in ("predict.py", "requirements.txt"):
        if not (folder / name).is_file():
            raise PackageError(f"{folder} has no {name}")
    result = docker(
        "build", "--quiet", f"--file={_DOCKERFILE}", f"--tag={tag}", str(folder), check=False
    )
    if result.returncode != 0:
        raise PackageError(f"the model package did not build:\n{result.stdout.strip()[-3000:]}")
    return resolve_package(tag)


def resolve_package(reference: str) -> str:
    """Return the image ID behind a tag. Tags can move; an ID always means the same package."""
    result = docker("image", "inspect", "--format={{.Id}}", reference, check=False)
    if result.returncode == 0:
        return result.stdout.strip()
    if "no such image" in result.stdout.lower():
        raise PackageError(f"there is no model package {reference} on this machine")
    raise PackageError(f"cannot look up model package {reference}: {result.stdout.strip()}")
