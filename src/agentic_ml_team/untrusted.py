"""Reading files written by code we do not trust."""

import stat
from pathlib import Path


def is_plain_file(path: Path) -> bool:
    """Whether the path is a regular file, not a link to somewhere else."""
    return (
        path.exists(follow_symlinks=False)
        and stat.S_ISREG(path.lstat().st_mode)
        and not _is_windows_link(path)
    )


def is_plain_folder(path: Path) -> bool:
    return (
        path.exists(follow_symlinks=False)
        and stat.S_ISDIR(path.lstat().st_mode)
        and not _is_windows_link(path)
    )


def _is_windows_link(path: Path) -> bool:
    # On Windows, links made inside a container otherwise look like regular files.
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
