"""Keep the Mac from idle-sleeping during a running extraction (PUNCHLIST F5; not in IDL).

Owner requirement (2026-11-27): hold the assertion **only** while an extraction job is running
**and** the laptop is on AC power **and** its lid is open; release it as soon as any of these
stops holding. Only idle sleep is prevented (``caffeinate -i``): closing the lid still sleeps
the machine, and nothing is changed outside a running extraction.

How: while a guarded job runs, :class:`SleepGuard` polls every ``interval`` seconds
(``pmset -g batt`` for the power source, ``ioreg -r -k AppleClamshellState`` for the lid) and
runs ``caffeinate -i -w <gui pid>`` while all conditions hold (``-w`` also ends it if the GUI
dies). Not macOS, or the tools are missing: a no-op.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable

from PyQt6.QtCore import QObject, QTimer

log = logging.getLogger(__name__)

#: Jobs that hold the assertion (the GUI's extraction step, ``fire_pipe``).
GUARDED_JOBS = ("fire_pipe",)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def on_ac_power() -> bool:
    """``pmset -g batt`` first line: "Now drawing from 'AC Power'" (desktops report AC too)."""
    out = _run(["pmset", "-g", "batt"])
    return "AC Power" in out.splitlines()[0] if out else False


def lid_open() -> bool:
    """``AppleClamshellState = No`` means open; machines without a lid report nothing (= open)."""
    out = _run(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"])
    for line in out.splitlines():
        if "AppleClamshellState" in line:
            return line.rstrip().endswith("No")
    return True


def supported() -> bool:
    """macOS with the tools present, and not switched off with ``FIREHOSE_SLEEP_GUARD=0``."""
    if os.environ.get("FIREHOSE_SLEEP_GUARD", "1") == "0":
        return False
    return sys.platform == "darwin" and all(shutil.which(t) for t in ("caffeinate", "pmset", "ioreg"))


class SleepGuard(QObject):
    """Start with :meth:`job_started`, stop with :meth:`job_finished`; see the module docstring.

    ``power``/``lid``/``spawn`` are injectable for tests (``spawn(cmd) -> Popen-like``).
    """

    def __init__(self, parent=None, interval: float = 60.0, power: Callable[[], bool] = on_ac_power,
                 lid: Callable[[], bool] = lid_open, spawn: Callable | None = None, enabled: bool | None = None):
        super().__init__(parent)
        self.power, self.lid = power, lid
        self.spawn = spawn or (lambda cmd: subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                                            stderr=subprocess.DEVNULL))
        self.enabled = supported() if enabled is None else enabled
        self.proc = None
        self.active_job: str | None = None
        self.timer = QTimer(self)
        self.timer.setInterval(int(interval * 1000))
        self.timer.timeout.connect(self.check)

    @property
    def holding(self) -> bool:
        return self.proc is not None

    def job_started(self, name: str | None) -> None:
        if not self.enabled or name not in GUARDED_JOBS:
            return
        self.active_job = name
        self.check()
        if self.enabled:                  # check() disables the guard if caffeinate can't start
            self.timer.start()

    def job_finished(self) -> None:
        self.timer.stop()
        self.active_job = None
        self._release()

    def check(self) -> None:
        """Hold the assertion iff a guarded job runs, on AC power, lid open."""
        want = self.active_job is not None and self.power() and self.lid()
        if want and self.proc is None:
            try:
                self.proc = self.spawn(["caffeinate", "-i", "-w", str(os.getpid())])
            except OSError as e:          # caffeinate vanished: give up quietly, never break a reduction
                log.warning("Cannot prevent sleep (%s); continuing without it", e)
                self.enabled = False
                self.job_finished()
                return
            log.info("Preventing idle sleep while %s runs (AC power, lid open)", self.active_job)
        elif not want and self.proc is not None:
            self._release()
            if self.active_job is not None:
                log.info("Allowing sleep again (on battery or lid closed)")

    def _release(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:     # noqa: BLE001 - already gone
                pass
            self.proc = None
