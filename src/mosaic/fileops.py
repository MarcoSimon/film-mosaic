"""File moves that behave alike on macOS, Linux and Windows."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

# On Windows a rename onto a file fails while any process has it open, even for a
# moment: the settings page reading config.yaml or an index while a step writes it.
# Readers close their files at once, so a short wait is enough.
REPLACE_TRIES = 40
REPLACE_WAIT_S = 0.05


def replace(src: str | Path, dst: str | Path) -> None:
    """``os.replace``, retried briefly while the target is held open (Windows)."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(REPLACE_WAIT_S)


def move_new(src: Path, dst: Path) -> None:
    """Move ``src`` to ``dst``, failing with ``FileExistsError`` if ``dst`` exists.

    ``os.rename`` replaces an existing file on macOS and Linux, and ``os.link``
    does not work on FAT or exFAT drives; an exclusive create works everywhere.
    For small files: the content is copied.
    """
    with dst.open("xb") as fh:
        fh.write(src.read_bytes())
    shutil.copystat(src, dst)
    src.unlink()
