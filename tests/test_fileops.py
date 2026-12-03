"""Renames that must work alike on macOS, Linux and Windows."""

import os
import threading
import time

import numpy as np
import pytest

from mosaic import fileops


def test_replace_waits_for_a_reader_that_holds_the_target(tmp_path, monkeypatch):
    """What Windows does while the page reads an index that ``index`` replaces."""
    src, dst = tmp_path / "x.part.npz", tmp_path / "x.npz"
    src.write_bytes(b"new")
    dst.write_bytes(b"old")
    real, calls = os.replace, []

    def held(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError(13, "The process cannot access the file", str(b))
        real(a, b)

    monkeypatch.setattr(fileops.os, "replace", held)
    fileops.replace(src, dst)
    assert len(calls) == 3 and dst.read_bytes() == b"new" and not src.exists()


def test_replace_gives_up_on_a_target_held_for_good(tmp_path, monkeypatch):
    monkeypatch.setattr(fileops, "REPLACE_WAIT_S", 0)

    def held(a, b):
        raise PermissionError(13, "held", str(b))

    monkeypatch.setattr(fileops.os, "replace", held)
    with pytest.raises(PermissionError):
        fileops.replace(tmp_path / "a", tmp_path / "b")


def test_replace_over_an_index_a_reader_has_open(tmp_path):
    """The real thing: an open ``np.load`` while the new index is renamed into place.

    On macOS and Linux the rename goes through at once; on Windows it waits until
    the reader closes the file.
    """
    out, part = tmp_path / "film.npz", tmp_path / "film.part.npz"
    np.savez(out, v=np.array(1))
    np.savez(part, v=np.array(2))
    opened = threading.Event()

    def reader():
        with np.load(out) as z:
            opened.set()
            time.sleep(0.3)
            assert int(z["v"]) == 1

    t = threading.Thread(target=reader)
    t.start()
    opened.wait(5)
    fileops.replace(part, out)
    t.join()
    with np.load(out) as z:
        assert int(z["v"]) == 2


def test_move_new_never_overwrites_and_needs_no_hard_links(tmp_path, monkeypatch):
    def no_links(*_):  # FAT and exFAT drives
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("x: 1\n", encoding="utf-8")
    b.write_text("y: 2\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        fileops.move_new(a, b)
    assert a.exists() and b.read_text(encoding="utf-8") == "y: 2\n"
    b.unlink()
    fileops.move_new(a, b)
    assert not a.exists() and b.read_text(encoding="utf-8") == "x: 1\n"
