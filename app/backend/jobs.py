#!/usr/bin/env python3
"""
Mare Ingenii — background jobs.

A Refresh takes minutes (18 emails ≈ 3 min) and a Re-Fit a couple more. Both are
far too long to hold an HTTP request open, so the UI starts a job, gets an id
back immediately, and polls for state + log lines.

Design notes:

* ONE JOB AT A TIME, enforced by a lock. Keeps semantics simple and avoids two
  long tasks fighting over the model and the store.

* STDOUT IS ROUTED PER THREAD, not redirected globally. `contextlib.redirect_stdout`
  swaps `sys.stdout` for the WHOLE process, so while a job ran it would swallow
  uvicorn's own logging and anything else the server printed. Instead sys.stdout
  is replaced once by a proxy that sends a line to the job log if it came from a
  job thread, and to the real stdout otherwise.

* The log is exactly what the CLI prints. `refresh.py` and the layout code
  already emit good progress lines; the runner captures them rather than
  duplicating that reporting in a second place.

* Jobs live in memory. Restarting the server forgets them, which is fine: the
  WORK is persisted in Qdrant, only the transcript is lost.
"""

from __future__ import annotations

import io
import sys
import threading
import traceback
import uuid
from datetime import datetime
from typing import Callable

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_current: str | None = None


_local = threading.local()          # _local.job set inside job threads only


class _ThreadRoutedStdout(io.TextIOBase):
    """Route writes to the current thread's job log; everything else passes
    through to the real stdout untouched."""

    def __init__(self, real):
        self.real = real
        self._bufs: dict[int, str] = {}

    def write(self, text: str) -> int:
        job = getattr(_local, "job", None)
        if job is None:
            return self.real.write(text)
        key = threading.get_ident()
        buf = self._bufs.get(key, "") + text
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if line.strip():
                job["log"].append(line.rstrip())
        self._bufs[key] = buf
        return len(text)

    def flush(self) -> None:
        job = getattr(_local, "job", None)
        key = threading.get_ident()
        if job is not None:
            rest = self._bufs.pop(key, "")
            if rest.strip():
                job["log"].append(rest.rstrip())
        else:
            self.real.flush()


def _install() -> _ThreadRoutedStdout:
    if not isinstance(sys.stdout, _ThreadRoutedStdout):
        sys.stdout = _ThreadRoutedStdout(sys.stdout)
    return sys.stdout


def start(kind: str, fn: Callable[[], None]) -> dict:
    """Start `fn` in a background thread. Returns the job record immediately."""
    global _current
    with _lock:
        if _current and _jobs.get(_current, {}).get("state") == "running":
            return {"error": "busy", "job": _jobs[_current]}
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "kind": kind, "state": "running", "log": [],
               "started_at": datetime.now().isoformat(), "finished_at": None,
               "error": None}
        _jobs[job_id] = job
        _current = job_id

    proxy = _install()

    def run() -> None:
        _local.job = job
        try:
            fn()
            proxy.flush()
            job["state"] = "done"
        except BaseException as exc:                       # noqa: BLE001
            proxy.flush()
            job["state"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["log"].append("")
            job["log"].extend(traceback.format_exc().splitlines()[-6:])
        finally:
            job["finished_at"] = datetime.now().isoformat()
            _local.job = None

    threading.Thread(target=run, daemon=True).start()
    return job


def get(job_id: str) -> dict | None:
    return _jobs.get(job_id)


def current() -> dict | None:
    return _jobs.get(_current) if _current else None
