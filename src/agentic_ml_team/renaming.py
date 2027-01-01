"""Renaming a folder that was just written, also if something has it open for a moment.

On Windows, antivirus or file indexing opens new files. Until it is done with them, a rename of
their folder is refused. One such moment ended a long cross-validation between two fits (#194).
"""

import time
from pathlib import Path

WAIT_S = 10.0
_POLL_S = 0.1


def rename(source: Path, target: Path) -> None:
    """Rename a folder. If that is refused, try again for ``WAIT_S``, then raise what it raised."""
    end = time.monotonic() + WAIT_S
    while True:
        try:
            source.rename(target)
            return
        except PermissionError:
            if time.monotonic() >= end:
                raise
        time.sleep(_POLL_S)
