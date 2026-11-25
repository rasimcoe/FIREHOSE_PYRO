"""The "Output from FIREHOSE" pane and the logging handler that feeds it.

IDL: ``wtext = WIDGET_TEXT(main, XSIZE=60, ysize=20, /frame, /wrap, /scroll)`` in
``firehose.pro``; every stage wrote to it with ``WIDGET_CONTROL, s.wtext, set_value=..., /append``
or ``fire_siren, msg, widget=s.wtext`` (``Utils/fire_siren.pro``: the message boxed by lines of
stars). Here the Python stages log through :mod:`logging`; :class:`QtLogHandler` turns each
record into a Qt signal, so records emitted from worker threads are delivered to the pane on
the GUI thread (queued connection) and the pane is never touched from another thread.
"""
from __future__ import annotations

import logging
import time

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QFontDatabase, QTextCursor
from PyQt6.QtWidgets import QPlainTextEdit

STARS = "*" * 47


def siren_text(msg: str) -> str:
    """``fire_siren`` formatting: ``["", stars, msg, stars, ""]``."""
    return "\n".join(["", STARS, msg, STARS, ""])


def str_time(elapsed: float | None = None) -> str:
    """Port of ``Utils/fire_str_time.pro``: ``" (Wed Nov 25 10:00:00 2026)"`` [+ elapsed seconds]."""
    t = time.strftime("%a %b %d %H:%M:%S %Y")
    if elapsed is not None:
        t += f"; Elapsed time: {elapsed:10.1f} sec"
    return f" ({t})"


class _Emitter(QObject):
    record = pyqtSignal(str, int)


class QtLogHandler(logging.Handler):
    """A :class:`logging.Handler` that re-emits formatted records as a Qt signal (thread-safe).

    ``ERROR`` and above are boxed like ``fire_siren``; ``WARNING`` gets a ``WARNING:`` prefix;
    the rest is passed through unchanged (IDL wrote plain sentences to the pane).
    """

    def __init__(self, level: int = logging.INFO):
        super().__init__(level)
        self.emitter = _Emitter()
        self.record = self.emitter.record

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        if record.exc_info and record.levelno >= logging.ERROR:
            msg += "\n" + logging.Formatter().formatException(record.exc_info)
        if record.levelno >= logging.ERROR:
            return siren_text(msg)
        if record.levelno >= logging.WARNING:
            return f"WARNING: {msg}"
        return msg

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.record.emit(self.format(record), record.levelno)
        except RuntimeError:          # emitter deleted (window closed) while a worker still logs
            pass
        except Exception:             # noqa: BLE001 - logging must never raise
            self.handleError(record)


class LogConsole(QPlainTextEdit):
    """Read-only, wrapping, scrolling text pane (IDL ``WIDGET_TEXT(..., /wrap, /scroll)``)."""

    COLUMNS, ROWS = 60, 20      # IDL XSIZE=60, YSIZE=20 (characters)

    def __init__(self, parent=None, welcome: str = ""):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setMaximumBlockCount(20000)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.setFont(font)
        fm = self.fontMetrics()
        self.setMinimumHeight(fm.lineSpacing() * 12)
        self._hint = (fm.horizontalAdvance("M") * self.COLUMNS + 24, fm.lineSpacing() * self.ROWS + 12)
        if welcome:
            self.setPlainText(welcome)

    def sizeHint(self):
        from PyQt6.QtCore import QSize
        return QSize(*self._hint)

    def append_text(self, text: str, level: int = logging.INFO) -> None:
        """IDL ``set_value=text, /append``: add lines at the end and scroll to them."""
        self.appendPlainText(text)
        self.moveCursor(QTextCursor.MoveOperation.End)
        self.ensureCursorVisible()

    def set_text(self, text: str) -> None:
        """IDL ``set_value=text`` without ``/append`` (replaces the contents)."""
        self.setPlainText(text)

    def siren(self, msg: str) -> None:
        self.append_text(siren_text(msg), logging.ERROR)

    def attach(self, handler: QtLogHandler) -> None:
        handler.record.connect(self.append_text)


def install_handler(console: LogConsole, logger_name: str = "firehose_pyro",
                    level: int = logging.INFO) -> QtLogHandler:
    """Attach a :class:`QtLogHandler` feeding ``console`` to ``logger_name`` (default: the package logger)."""
    handler = QtLogHandler(level)
    console.attach(handler)
    logger = logging.getLogger(logger_name)
    logger.addHandler(handler)
    if logger.level == logging.NOTSET or logger.level > level:
        logger.setLevel(level)
    return handler


def remove_handler(handler: QtLogHandler, logger_name: str = "firehose_pyro") -> None:
    logging.getLogger(logger_name).removeHandler(handler)
