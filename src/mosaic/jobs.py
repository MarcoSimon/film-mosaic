"""Run pipeline steps for the UI: one job at a time, each step a ``mosaic`` subprocess.

A step runs as ``python -m mosaic.cli -c <config> -p <project> <step>`` against
the saved config, so the pipeline code stays as it is and its memory (the render canvas,
the worker pools of ``prepare`` and ``index``) never lives in the server. The
progress comes from the ``tqdm`` bars the steps print anyway.

A step runs in its own process group, so cancelling reaches it and every worker
it started, which is what Ctrl-C on the command line does: SIGINT on macOS and
Linux, Ctrl-Break on Windows (a new group ignores Ctrl-C there), which the step
turns into the same ``KeyboardInterrupt`` (``catch_break``). What differs per
platform lives in ``_group``, ``_interrupt`` and ``_kill``, nowhere else.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

# The steps a job may run, as ``mosaic`` arguments. Fixed here; a request only
# ever chooses among them. ``prepare-photos`` cuts the photo folder's tiles alone.
STEPS = {
    "prepare": ["prepare"],
    "prepare-photos": ["prepare", "--film", "photos"],
    "index": ["index"],
    "render": ["render"],
    # Films added from the catalog: only theirs, extracted afresh (a cancelled earlier
    # try may have left frames behind), then cut at the library's tile size.
    "extract-films": ["extract", "--force"],
    "prepare-films": ["prepare"],
    "catalog": ["catalog", "--no-list"],
}
# Steps that take the job's films, each as ``--film <slug>``.
FILM_STEPS = {"extract-films", "prepare-films"}
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
LOG_LINES = 200
CANCEL_GRACE_S = 10.0
WINDOWS = sys.platform == "win32"
# "rendering:  42%|████      | 31/74 [00:12<00:17, 2.5row/s]"
_TQDM = re.compile(r"^(?:(?P<desc>[^:|]+):\s*)?(?P<pct>\d{1,3})%\|")


class JobBusy(Exception):
    """Another job is still running."""


class Job:
    """One run of one or more steps; its fields are read through ``status``."""

    def __init__(self, steps: list[str], films: list[str] | None = None):
        self.steps = steps
        self.films = films or []  # slugs for the FILM_STEPS
        self.step = 0
        self.state = "running"  # running | done | failed | cancelled
        self.bar = ""  # what the current tqdm bar counts
        self.percent: int | None = None
        self.line = ""
        self.log: deque[str] = deque(maxlen=LOG_LINES)
        self.error = ""
        self.started = time.monotonic()
        self.finished: float | None = None
        self.cancelled = False
        self.proc: subprocess.Popen[bytes] | None = None

    def status(self) -> dict[str, Any]:
        end = self.finished or time.monotonic()
        return {
            "steps": self.steps,
            "films": self.films,
            "step": self.step,
            "name": self.steps[min(self.step, len(self.steps) - 1)],
            "state": self.state,
            "bar": self.bar,
            "percent": self.percent,
            "line": self.line,
            "log": list(self.log)[-30:],
            "error": self.error,
            "seconds": round(end - self.started),
        }


class JobRunner:
    """Starts jobs, keeps the last one for the page to poll, and cancels on request.

    ``after_step(name, ok)`` is called in the job's thread after every step that
    ran, with ``ok`` false for a failed or cancelled one; the job stops there.
    """

    def __init__(
        self,
        config_path: Path,
        after_step: Callable[[str, bool], None],
        command: Callable[[str], list[str]] | None = None,
    ):
        self.config_path = config_path
        # The project a step runs for; the page's own, whatever config.yaml says by then.
        self.project: str | None = None
        self.after_step = after_step
        self.command = command or self._mosaic
        self.lock = threading.Lock()
        self.job: Job | None = None

    def _mosaic(self, step: str) -> list[str]:
        project = ["-p", self.project] if self.project else []
        films: list[str] = []
        if step in FILM_STEPS:
            with self.lock:
                for slug in self.job.films if self.job else []:
                    films += ["--film", slug]
        return [sys.executable, "-m", "mosaic.cli", "-c", str(self.config_path), *project,
                *STEPS[step], *films]  # fmt: skip

    @property
    def running(self) -> Job | None:
        with self.lock:
            return self.job if self.job and self.job.state == "running" else None

    def status(self) -> dict[str, Any] | None:
        with self.lock:
            return self.job.status() if self.job else None

    def start(self, steps: list[str], films: list[str] | None = None) -> dict[str, Any]:
        unknown = [s for s in steps if s not in STEPS]
        if unknown or not steps:
            raise ValueError(f"unknown steps {unknown}")
        films = list(films or [])
        if any(s in FILM_STEPS for s in steps) != bool(films):
            raise ValueError("films go with extract-films and prepare-films, and only with them")
        bad = [f for f in films if not _SLUG.fullmatch(f)]
        if bad:
            raise ValueError(f"not a film slug: {bad}")
        with self.lock:
            if self.job and self.job.state == "running":
                raise JobBusy(f"{self.job.steps[self.job.step]} is still running")
            job = self.job = Job(list(steps), films)
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        with self.lock:
            return job.status()

    def cancel(self) -> dict[str, Any] | None:
        with self.lock:
            job = self.job
            if job is None or job.state != "running":
                return job.status() if job else None
            job.cancelled = True
            proc = job.proc
        if proc is not None:
            _interrupt(proc)
            threading.Thread(target=self._kill_later, args=(proc,), daemon=True).start()
        return self.status()

    @staticmethod
    def _kill_later(proc: subprocess.Popen[bytes]) -> None:
        try:
            proc.wait(CANCEL_GRACE_S)
        except subprocess.TimeoutExpired:
            _kill(proc)

    # ------------------------------------------------------------------ worker

    def _run(self, job: Job) -> None:
        for i, step in enumerate(job.steps):
            with self.lock:
                job.step, job.bar, job.percent, job.line = i, "", None, ""
                if job.cancelled:
                    break
            ok = self._run_step(job, step)
            try:
                self.after_step(step, ok)
            except Exception as exc:  # the job must end even if the hook fails
                ok = False
                with self.lock:
                    job.error = job.error or f"{step}: {exc}"
            if not ok:
                break
        with self.lock:
            if job.cancelled:
                job.state = "cancelled"
            elif job.error:
                job.state = "failed"
            else:
                job.state = "done"
            job.finished = time.monotonic()
            job.proc = None

    def _run_step(self, job: Job, step: str) -> bool:
        # UTF-8 whatever the locale: the steps print ΔE and ×, the runner reads UTF-8.
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
        try:
            proc = subprocess.Popen(
                self.command(step),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=self.config_path.parent,
                env=env,
                **_group(),  # its own process group, for cancel
            )
        except OSError as exc:
            with self.lock:
                job.error = f"{step}: {exc}"
            return False
        with self.lock:
            job.proc = proc
            cancelled = job.cancelled
        if cancelled:  # cancel came between two steps' processes
            _interrupt(proc)
        assert proc.stdout is not None
        pending = b""
        while chunk := proc.stdout.read1(4096):
            pending += chunk
            # tqdm redraws its bar with \r, everything else ends with \n.
            *done, pending = re.split(rb"[\r\n]", pending)
            for raw in done:
                self._line(job, raw.decode("utf-8", "replace").rstrip())
        if pending:
            self._line(job, pending.decode("utf-8", "replace").rstrip())
        code = proc.wait()
        with self.lock:
            if job.cancelled:
                return False
            if code != 0:
                job.error = f"{step} failed (exit code {code}): {job.line or 'no output'}"
                return False
        return True

    def _line(self, job: Job, line: str) -> None:
        if not line:
            return
        with self.lock:
            m = _TQDM.match(line)
            if m:
                job.bar = (m["desc"] or "").strip()
                job.percent = min(100, int(m["pct"]))
                job.line = line
                return
            job.line = line
            job.log.append(line)


def catch_break() -> None:
    """Make Ctrl-Break raise ``KeyboardInterrupt`` like Ctrl-C, so a step the page
    cancels on Windows cleans up as one stopped on the command line does. Python's
    default for Ctrl-Break is to end the process on the spot. No-op elsewhere."""
    if WINDOWS:
        signal.signal(signal.SIGBREAK, signal.default_int_handler)


def _group() -> dict[str, Any]:
    """``Popen`` arguments that start a step in a process group of its own."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _interrupt(proc: subprocess.Popen[bytes]) -> None:
    """What Ctrl-C does on the command line, to the step and its workers."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        if WINDOWS:  # reaches the whole group: the step was started as its leader
            os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGINT)


def _kill(proc: subprocess.Popen[bytes]) -> None:
    """The hard stop after the grace period, workers included."""
    if WINDOWS:
        # /T takes the worker processes along; proc.kill() would leave them running.
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True, check=False)  # fmt: skip
        with contextlib.suppress(OSError):
            proc.kill()
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
