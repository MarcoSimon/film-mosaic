"""Cancel on every platform: the step and its workers stop, cleanly when they can."""

import sys
import textwrap
import time
from pathlib import Path

from mosaic import jobs
from mosaic.jobs import JobRunner

# A step like ``prepare``: it starts a worker process and works until stopped.
# Both write a heartbeat; the step notes a KeyboardInterrupt, as cleanup code would
# see it, and the worker is told to ignore the interrupt when the test wants a step
# that only the hard stop ends.
STEP = textwrap.dedent(
    """\
    import signal, subprocess, sys, time
    from pathlib import Path
    from mosaic.jobs import catch_break

    d, ignore = Path(sys.argv[1]), sys.argv[2] == "ignore"
    WORKER = '''
    import signal, sys, time
    from pathlib import Path
    if sys.argv[2] == "ignore":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if sys.platform == "win32":
            signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    while True:
        with open(Path(sys.argv[1]) / "worker", "a") as fh:
            fh.write(".")
        time.sleep(0.05)
    '''
    catch_break()
    if ignore:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if sys.platform == "win32":
            signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    worker = subprocess.Popen([sys.executable, "-c", WORKER, str(d), sys.argv[2]])
    try:
        for i in range(100000):
            with open(d / "step", "a") as fh:
                fh.write(".")
            print(f"working: {i % 100:3d}%|##        | {i}/100000", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        (d / "interrupted").write_text("yes")
        raise
    """
)


def runner(tmp_path: Path, mode: str) -> JobRunner:
    (tmp_path / "config.yaml").write_text("", encoding="utf-8")
    script = tmp_path / "step.py"
    script.write_text(STEP, encoding="utf-8")
    steps: list[tuple[str, bool]] = []
    r = JobRunner(
        tmp_path / "config.yaml",
        lambda step, ok: steps.append((step, ok)),
        command=lambda step: [sys.executable, str(script), str(tmp_path), mode],
    )
    r.steps_seen = steps  # type: ignore[attr-defined]
    return r


def until(cond, timeout: float, what: str) -> None:
    t0 = time.monotonic()
    while not cond():
        assert time.monotonic() - t0 < timeout, what
        time.sleep(0.05)


def size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def stopped(p: Path) -> bool:
    """A heartbeat file that no longer grows: its process is gone."""
    before = size(p)
    time.sleep(0.5)
    return size(p) == before


def run_and_cancel(tmp_path: Path, mode: str, timeout: float) -> dict:
    r = runner(tmp_path, mode)
    r.start(["prepare"])
    until(lambda: size(tmp_path / "worker") > 2 and r.status()["percent"] is not None,
          30, "the step and its worker did not start")  # fmt: skip
    r.cancel()
    until(lambda: not r.running, timeout, "cancel did not end the job")
    assert r.steps_seen == [("prepare", False)]  # type: ignore[attr-defined]
    return r.status()


def test_cancel_interrupts_the_step_and_its_workers(tmp_path):
    job = run_and_cancel(tmp_path, "obey", 10)
    assert job["state"] == "cancelled"
    # The step got a KeyboardInterrupt (Ctrl-Break on Windows), so its cleanup ran.
    assert (tmp_path / "interrupted").exists()
    assert stopped(tmp_path / "step") and stopped(tmp_path / "worker")


def test_a_step_that_ignores_the_interrupt_is_killed_with_its_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "CANCEL_GRACE_S", 1.0)
    job = run_and_cancel(tmp_path, "ignore", 15)
    assert job["state"] == "cancelled"
    assert not (tmp_path / "interrupted").exists()
    assert stopped(tmp_path / "step") and stopped(tmp_path / "worker")
