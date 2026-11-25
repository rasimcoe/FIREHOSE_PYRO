"""Background jobs, so the window never freezes during long runs.

The IDL GUI ran ``fire_pipe`` & co. inside the event handler (``xmanager, /no_block`` but
single-threaded), so the window froze for the whole "go get lunch" run. Here every long
action is a :class:`Job` run on a :class:`QThread`. The job's log records reach the
"Output from FIREHOSE" pane through :class:`~firehose_pyro.gui.log_console.QtLogHandler`.

Cancellation is cooperative: :meth:`CancelToken.check` raises :class:`JobCancelled` (a
``BaseException``, so the pipeline's ``except Exception`` "skip this exposure" guard does not
swallow it). The GUI checks the token in the pipeline's ``status`` callback, i.e. between
steps and exposures; a step that is already running finishes first.

Interactive prompts requested by a job (sky matching, "continue" after a ds9 inspection,
``box_rad`` fixes) must run on the GUI thread: :class:`GuiBridge` calls a function there and
blocks the worker until it returns.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal, pyqtSlot

log = logging.getLogger(__name__)


class JobCancelled(BaseException):
    """Raised inside a job when the user asked to cancel it."""


class CancelToken:
    def __init__(self):
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise JobCancelled()


class Job(QThread):
    """Run ``fn(token, *args, **kwargs)`` on a worker thread.

    Signals (delivered on the GUI thread): ``succeeded(result, elapsed)``,
    ``failed(message, traceback, elapsed)``, ``cancelled(elapsed)``, and ``done()`` after any of them.
    """

    succeeded = pyqtSignal(object, float)
    failed = pyqtSignal(str, str, float)
    cancelled = pyqtSignal(float)
    done = pyqtSignal()

    def __init__(self, name: str, fn: Callable[..., Any], *args, parent=None, **kwargs):
        super().__init__(parent)
        self.name = name
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.token = CancelToken()
        self.result = None
        self.error: BaseException | None = None

    def cancel(self) -> None:
        self.token.cancel()

    def run(self) -> None:          # worker thread
        t0 = time.monotonic()
        try:
            self.result = self.fn(self.token, *self.args, **self.kwargs)
        except JobCancelled:
            self.cancelled.emit(time.monotonic() - t0)
        except Exception as e:      # noqa: BLE001 - report every failure to the GUI
            self.error = e
            log.debug("job %s failed", self.name, exc_info=True)
            self.failed.emit(f"{type(e).__name__}: {e}", traceback.format_exc(), time.monotonic() - t0)
        else:
            self.succeeded.emit(self.result, time.monotonic() - t0)
        finally:
            self.done.emit()


class JobManager(QObject):
    """Runs one job at a time (the IDL GUI was strictly sequential)."""

    busy_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current: Job | None = None

    @property
    def busy(self) -> bool:
        return self.current is not None and self.current.isRunning()

    def start(self, job: Job) -> bool:
        if self.busy:
            return False
        self.current = job
        job.done.connect(self._finished)
        self.busy_changed.emit(True)
        job.start()
        return True

    def cancel(self) -> None:
        if self.current is not None:
            self.current.cancel()

    def _finished(self) -> None:
        job = self.current
        if job is not None:
            job.wait()
        self.current = None
        self.busy_changed.emit(False)

    def wait(self, msecs: int = -1) -> bool:
        if self.current is None:
            return True
        return self.current.wait() if msecs < 0 else self.current.wait(msecs)


class _Call:
    __slots__ = ("fn", "args", "kwargs", "result", "error")

    def __init__(self, fn, args, kwargs):
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.result, self.error = None, None


class GuiBridge(QObject):
    """Call a function on the GUI thread from any thread, blocking until it returns.

    Create it on the GUI thread. From the GUI thread itself :meth:`call` is a plain call
    (no deadlock).
    """

    _request = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._request.connect(self._run, Qt.ConnectionType.BlockingQueuedConnection)

    @pyqtSlot(object)
    def _run(self, c: _Call) -> None:
        try:
            c.result = c.fn(*c.args, **c.kwargs)
        except BaseException as e:  # noqa: BLE001 - re-raised in the calling thread
            c.error = e

    def call(self, fn: Callable, *args, **kwargs):
        if QThread.currentThread() is self.thread():
            return fn(*args, **kwargs)
        c = _Call(fn, args, kwargs)
        self._request.emit(c)
        if c.error is not None:
            raise c.error
        return c.result
