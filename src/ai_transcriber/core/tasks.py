"""Worker threads and safe delivery of results to the Tk main thread.

Tkinter widgets may only be touched from the thread that created them, so every job
runs on a worker thread and posts its outcome back through :meth:`TaskRunner.post`.
The UI drains that queue from a repeating ``widget.after`` callback.

When no widget is attached (tests, ``--transcribe`` on the command line) posted
callables are simply invoked on the posting thread.
"""

from __future__ import annotations

import logging
import queue
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("ai_transcriber.tasks")


class CancelToken:
    """A cooperative cancellation flag passed into long-running jobs."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def event(self) -> threading.Event:
        """The raw event, for APIs that take a ``threading.Event``."""
        return self._event

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelled("job cancelled by the user")


class JobCancelled(Exception):
    """Raised by a job that noticed its CancelToken was set."""


@dataclass
class Job:
    """Handle for a running job."""

    name: str
    token: CancelToken = field(default_factory=CancelToken)
    thread: threading.Thread | None = None
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None

    def cancel(self) -> None:
        self.token.cancel()

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


class TaskRunner:
    """Runs callables on daemon threads and marshals outcomes to the UI thread."""

    def __init__(self, widget: Any | None = None) -> None:
        self._widget = widget
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._jobs: list[Job] = []
        self._after_id: str | None = None
        self._closed = False
        if widget is not None:
            self._schedule()

    # -- scheduling -----------------------------------------------------
    def _schedule(self) -> None:
        if self._widget is None or self._closed:
            return
        try:
            self._after_id = self._widget.after(40, self._tick)
        except Exception:  # window destroyed underneath us
            self._after_id = None

    def _tick(self) -> None:
        self._after_id = None
        self.drain()
        self._schedule()

    def drain(self) -> int:
        """Run every queued callback. Returns how many ran."""
        ran = 0
        while True:
            try:
                callback = self._queue.get_nowait()
            except queue.Empty:
                return ran
            ran += 1
            try:
                callback()
            except Exception:
                logger.exception("UI callback failed")

    def post(self, callback: Callable[[], None]) -> None:
        """Queue a callable for the UI thread (or run it now if there is none)."""
        if self._widget is None or self._closed:
            callback()
            return
        self._queue.put(callback)

    # -- jobs -----------------------------------------------------------
    def submit(
        self,
        work: Callable[[Job], Any],
        *,
        name: str = "job",
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> Job:
        """Start ``work(job)`` on a worker thread.

        ``work`` receives its own :class:`Job` so it can poll ``job.token.cancelled``.
        Exceptions are delivered to ``on_error`` and never escape the thread.
        """
        job = Job(name=name)

        def runner() -> None:
            try:
                job.result = work(job)
            except BaseException as exc:  # noqa: BLE001 - reported to the UI
                job.error = exc
                logger.warning("Job %s failed: %s", name, exc)
                logger.debug("%s", traceback.format_exc())
                if on_error is not None:
                    self.post(lambda exc=exc: on_error(exc))
            else:
                if on_success is not None:
                    self.post(lambda value=job.result: on_success(value))
            finally:
                job.done.set()

        thread = threading.Thread(target=runner, name=f"ait-{name}", daemon=True)
        job.thread = thread
        self._jobs = [existing for existing in self._jobs if existing.running]
        self._jobs.append(job)
        thread.start()
        return job

    def submit_task(
        self,
        work: Callable[[CancelToken], Any],
        *,
        name: str = "job",
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> Job:
        """Convenience wrapper for work that only needs the cancellation token."""
        return self.submit(
            lambda job: work(job.token),
            name=name,
            on_success=on_success,
            on_error=on_error,
        )

    def cancel_all(self) -> None:
        for job in list(self._jobs):
            job.cancel()

    def shutdown(self) -> None:
        """Stop draining and cancel outstanding work (the threads are daemons)."""
        self._closed = True
        self.cancel_all()
        if self._after_id is not None and self._widget is not None:
            try:
                self._widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
