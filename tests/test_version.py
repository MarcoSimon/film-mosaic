"""The build the settings page and ``mosaic --version`` show."""

import subprocess
from pathlib import Path

import pytest

from mosaic import version
from mosaic.cli import main
from mosaic.version import Build

REPO = Path(__file__).resolve().parents[1]


def git_head() -> str:
    out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    return out.stdout.strip()


def test_the_build_names_the_version_and_the_checkout_commit():
    b = version.current()
    assert b.version and b.version != "unknown"
    assert b.commit == git_head()
    assert str(b).startswith(f"v{b.version} · {b.commit}")


def test_the_text_marks_uncommitted_changes():
    assert str(Build("0.17.0", "abc1234", False)) == "v0.17.0 · abc1234"
    assert str(Build("0.17.0", "abc1234", True)) == "v0.17.0 · abc1234+changes"
    assert str(Build("0.17.0", None, False)) == "v0.17.0"


def test_outside_a_checkout_only_the_version_is_shown(tmp_path, monkeypatch):
    monkeypatch.setattr(version, "ROOT", tmp_path)
    assert version.commit() is None
    assert str(version.current()) == f"v{version.current().version}"


def test_another_repository_around_the_package_is_not_taken_for_ours(tmp_path, monkeypatch):
    # An installed package inside some other project's checkout (a virtualenv there).
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    lib = tmp_path / "venv" / "mosaic"
    lib.mkdir(parents=True)
    monkeypatch.setattr(version, "ROOT", lib)
    assert version.commit() is None


def test_mosaic_version_prints_the_build(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"mosaic {version.current()}"
