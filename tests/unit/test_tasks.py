"""TaskRunner: results, errors and cancellation on worker threads."""

from __future__ import annotations

import threading
import time

from ai_transcriber.core.tasks import CancelToken, Job, JobCancelled, TaskRunner


def test_submit_delivers_result() -> None:
    runner = TaskRunner()
    seen: list[int] = []
    done = threading.Event()

    runner.submit(lambda job: 42, on_success=lambda value: (seen.append(value), done.set()))
    assert done.wait(2.0)
    assert seen == [42]


def test_submit_delivers_errors() -> None:
    runner = TaskRunner()
    errors: list[BaseException] = []
    done = threading.Event()

    def boom(job: Job) -> None:
        raise RuntimeError("nope")

    runner.submit(boom, on_error=lambda exc: (errors.append(exc), done.set()))
    assert done.wait(2.0)
    assert isinstance(errors[0], RuntimeError)


def test_cancel_token_stops_work() -> None:
    runner = TaskRunner()
    started = threading.Event()
    finished = threading.Event()

    def work(job: Job) -> None:
        started.set()
        while not job.token.cancelled:
            time.sleep(0.01)
        finished.set()

    job = runner.submit(work, name="loop")
    assert started.wait(2.0)
    job.cancel()
    assert finished.wait(2.0)


def test_post_without_widget_runs_immediately() -> None:
    runner = TaskRunner()
    calls: list[str] = []
    runner.post(lambda: calls.append("now"))
    assert calls == ["now"]


def test_cancel_token_raises_helper() -> None:
    token = CancelToken()
    assert token.cancelled is False
    token.cancel()
    assert token.cancelled is True
    try:
        token.raise_if_cancelled()
    except JobCancelled:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected JobCancelled")
