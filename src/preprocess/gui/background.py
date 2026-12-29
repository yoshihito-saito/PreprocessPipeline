"""Run read-only filesystem work outside the Qt event loop."""

from collections import deque
from concurrent.futures import Future
from threading import Condition, Thread
from typing import Callable, TypeVar

T = TypeVar("T")
_work = deque()
_available = Condition()
_workers_started = False


def _serve_reads() -> None:
    while True:
        with _available:
            _available.wait_for(lambda: bool(_work))
            future, read = _work.popleft()
        if not future.set_running_or_notify_cancel():
            continue
        try:
            result = read()
        except Exception as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)


def start_background_read(read: Callable[[], T]) -> Future[T]:
    global _workers_started
    future: Future[T] = Future()
    with _available:
        # A blocked filesystem must neither hold GUI exit nor allow an
        # unlimited number of abandoned reads. Cancel queued obsolete work.
        if not _workers_started:
            for _ in range(3):
                Thread(target=_serve_reads, daemon=True).start()
            _workers_started = True
        for item in tuple(_work):
            if item[0].cancelled():
                _work.remove(item)
        _work.append((future, read))
        _available.notify()
    return future
