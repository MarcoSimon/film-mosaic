"""Run pipeline steps for the UI: one job at a time, each step a ``mosaic`` subprocess.

A step runs as ``python -m mosaic.cli -c <config> -p <project> <step>`` against
the saved config, so the pipeline code stays as it is and its memory (the render canvas,
the worker pools of ``prepare`` and ``index``) never lives in the server. The
progress comes from the ``tqdm`` bars the steps print anyway.

A step runs in its own process group, so cancelling can send SIGINT to it and
every worker it started, which is what Ctrl-C on the command line does.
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
}
LOG_LINES = 200
CANCEL_GRACE_S = 10.0
# "rendering:  42%|████      | 31/74 [00:12<00:17, 2.5row/s]"
_TQDM = re.compile(r"^(?:(?P<desc>[^:|]+):\s*)?(?P<pct>\d{1,3})%\|")


class JobBusy(Exception):
    """Another job is still running."""


class Job:
    """One run of one or more steps; its fields are read through ``status``."""

    def __init__(self, steps: list[str]):
        self.steps = steps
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
        return [sys.executable, "-m", "mosaic.cli", "-c", str(self.config_path), *project,
                *STEPS[step]]  # fmt: skip

    @property
    def running(self) -> Job | None:
        with self.lock:
            return self.job if self.job and self.job.state == "running" else None

    def status(self) -> dict[str, Any] | None:
        with self.lock:
            return self.job.status() if self.job else None

    def start(self, steps: list[str]) -> dict[str, Any]:
        unknown = [s for s in steps if s not in STEPS]
        if unknown or not steps:
            raise ValueError(f"unknown steps {unknown}")
        with self.lock:
            if self.job and self.job.state == "running":
                raise JobBusy(f"{self.job.steps[self.job.step]} is still running")
            job = self.job = Job(list(steps))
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
            _signal_group(proc, signal.SIGINT)
            threading.Thread(target=self._kill_later, args=(proc,), daemon=True).start()
        return self.status()

    @staticmethod
    def _kill_later(proc: subprocess.Popen[bytes]) -> None:
        try:
            proc.wait(CANCEL_GRACE_S)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGKILL)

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
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        try:
            proc = subprocess.Popen(
                self.command(step),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=self.config_path.parent,
                env=env,
                start_new_session=True,  # its own process group, for cancel
            )
        except OSError as exc:
            with self.lock:
                job.error = f"{step}: {exc}"
            return False
        with self.lock:
            job.proc = proc
            cancelled = job.cancelled
        if cancelled:  # cancel came between two steps' processes
            _signal_group(proc, signal.SIGINT)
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


def _signal_group(proc: subprocess.Popen[bytes], sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)
