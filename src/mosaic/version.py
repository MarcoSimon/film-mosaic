"""Which code is running: the package version and, in a git checkout, the commit.

The version alone does not tell builds apart between releases; the commit does.
The settings page reads it once when the server starts, so it names the code that
is actually loaded, and compares it with the checkout to say when a restart would
pick up newer code.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # inside the checkout when run from one


@dataclass(frozen=True)
class Build:
    version: str
    commit: str | None  # short hash; None outside a git checkout
    changed: bool  # uncommitted changes to tracked files

    def __str__(self) -> str:
        s = f"v{self.version}"
        if self.commit:
            s += f" · {self.commit}" + ("+changes" if self.changed else "")
        return s


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None  # no git, or not a checkout (an installed package)
    return out.stdout.strip()


def commit() -> str | None:
    """The checkout's commit now; None without git, or when the package sits in
    some other repository (a virtualenv inside another project's checkout)."""
    top = _git("rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() / "src" / "mosaic" != ROOT:
        return None
    return _git("rev-parse", "--short", "HEAD") or None


def current() -> Build:
    try:
        v = version("mosaic")
    except PackageNotFoundError:
        v = "unknown"
    c = commit()
    changed = bool(c and _git("status", "--porcelain", "--untracked-files=no"))
    return Build(v, c, changed)
