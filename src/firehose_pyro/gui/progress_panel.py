"""Extraction progress on the Extract tab (not in IDL; PUNCHLIST 38/F2).

:class:`ProgressModel` collects ``PipelineCallbacks.progress(frame, step, fraction)`` events from any
thread (the serial worker thread, or the parallel coordinator that forwards the Ray workers' events)
under a lock; it never touches Qt. :class:`ExtractProgressPanel` polls it from a GUI-thread timer
(10 Hz) and redraws only when something changed, so a flood of events never floods the GUI.

The panel shows (a) an overall bar, frames finished / frames in the run, with the counts of done,
skipped and failed frames, and (b) one row per running frame: frame number, current step
("wavelength calibration", "sky model", "object finding", "extraction order 7 of 21",
"telluric 2049: ...") and a small bar with the frame's progress.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from firehose_pyro.echelle.pipeline import PROGRESS_FINAL, PROGRESS_QUEUED, PROGRESS_START

#: frame status -> count shown as (done counts 'exists' too: the products are there)
_COUNT_AS = {"done": "done", "exists": "done", "skipped": "skipped", "failed": "failed", "cancelled": "cancelled"}


@dataclass
class FrameProgress:
    frame: str
    step: str = "queued"
    fraction: float = 0.0
    final: str = ""                # '' while queued/running, else the frame's status


class ProgressModel:
    """Thread-safe progress state of one pipeline run."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.frames: dict[str, FrameProgress] = {}
            self.version = 0
            self.finished_version = 0      # bumped when a frame finishes done/exists (telluric tree, F3)

    def update(self, frame: str, step: str, fraction: float) -> None:
        """``PipelineCallbacks.progress`` (any thread)."""
        with self._lock:
            fp = self.frames.get(frame)
            if fp is None:
                fp = self.frames[frame] = FrameProgress(frame)
            if step in PROGRESS_FINAL:
                if not fp.final:
                    fp.final = step
                    if step in ("done", "exists"):
                        self.finished_version += 1
                fp.step, fp.fraction = step, 1.0 if step != "cancelled" else fp.fraction
            elif fp.final:
                return                         # late event of a finished frame (parallel runs): ignore
            elif step == PROGRESS_QUEUED:
                fp.step, fp.fraction = "queued", 0.0
            else:
                fp.step = "starting" if step == PROGRESS_START else step
                fp.fraction = max(0.0, min(1.0, float(fraction)))
            self.version += 1

    def snapshot(self) -> tuple[int, dict[str, int], list[FrameProgress]]:
        """``(total, counts, running)``: frames in the run, counts by final status, running frames."""
        with self._lock:
            counts = {"done": 0, "skipped": 0, "failed": 0, "cancelled": 0}
            running = []
            for fp in self.frames.values():
                if fp.final:
                    counts[_COUNT_AS[fp.final]] += 1
                elif fp.step != "queued":
                    running.append(FrameProgress(fp.frame, fp.step, fp.fraction))
            return len(self.frames), counts, running


class ExtractProgressPanel(QFrame):
    """Overall bar + one row per running frame; redrawn by a 10 Hz timer from :class:`ProgressModel`.

    ``on_frame_finished``: called (GUI thread) when frames have finished since the last redraw
    (the main window refreshes the Telluric tree, PUNCHLIST F3).
    """

    INTERVAL_MS = 100

    def __init__(self, model: ProgressModel | None = None, on_frame_finished: Callable[[], None] | None = None,
                 parent=None):
        super().__init__(parent)
        self.setObjectName("extract_progress")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.model = model or ProgressModel()
        self.on_frame_finished = on_frame_finished
        self._seen = (-1, -1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        top = QHBoxLayout()
        self.title = QLabel("Extraction progress")
        top.addWidget(self.title)
        top.addStretch(1)
        self.mode_label = QLabel("")
        top.addWidget(self.mode_label)
        self.cancel_bt = QPushButton("Cancel run")
        self.cancel_bt.setObjectName("extract_cancel")
        self.cancel_bt.setToolTip("Stop the reduction: frames not yet started are dropped, running frames stop at "
                                  "their next step; only finished frames are kept")
        self.cancel_bt.setEnabled(False)
        top.addWidget(self.cancel_bt)
        lay.addLayout(top)
        self.overall = QProgressBar()
        self.overall.setObjectName("extract_overall")
        self.overall.setRange(0, 1)
        self.overall.setValue(0)
        self.overall.setFormat("No reduction running")
        self.overall.setTextVisible(True)
        lay.addWidget(self.overall)
        self.counts = QLabel("")
        self.counts.setObjectName("extract_counts")
        lay.addWidget(self.counts)
        self.rows_box = QWidget()
        self.rows = QGridLayout(self.rows_box)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setHorizontalSpacing(10)
        self.rows.setColumnStretch(1, 1)
        lay.addWidget(self.rows_box)
        self._row_widgets: list[tuple[QLabel, QLabel, QProgressBar]] = []
        self.timer = QTimer(self)
        self.timer.setInterval(self.INTERVAL_MS)
        self.timer.timeout.connect(self.refresh)

    # ------------------------------------------------------------ run control
    def start(self, mode: str = "") -> None:
        """A new run: clear the model and start polling it."""
        self.model.reset()
        self._seen = (-1, -1)
        self.mode_label.setText(mode)
        self.cancel_bt.setText("Cancel run")
        self.cancel_bt.setEnabled(True)
        self.refresh()
        self.timer.start()

    def cancelling(self) -> None:
        """Cancel was pressed: show it until the run actually ends."""
        self.cancel_bt.setEnabled(False)
        self.cancel_bt.setText("Cancelling…")

    def stop(self) -> None:
        """The run ended: a last redraw, then stop polling."""
        self.refresh()
        self.timer.stop()
        self.cancel_bt.setEnabled(False)
        self.cancel_bt.setText("Cancel run")

    # ------------------------------------------------------------ drawing
    def _row(self, i: int) -> tuple[QLabel, QLabel, QProgressBar]:
        while len(self._row_widgets) <= i:
            frame, step, bar = QLabel(), QLabel(), QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedWidth(160)
            bar.setMaximumHeight(14)
            r = len(self._row_widgets)
            self.rows.addWidget(frame, r, 0)
            self.rows.addWidget(step, r, 1)
            self.rows.addWidget(bar, r, 2)
            self._row_widgets.append((frame, step, bar))
        return self._row_widgets[i]

    def refresh(self) -> None:
        """Redraw if the model changed (GUI thread)."""
        m = self.model
        if (m.version, m.finished_version) == self._seen:
            return
        finished_changed = m.finished_version != self._seen[1] and self._seen[1] >= 0
        self._seen = (m.version, m.finished_version)
        total, counts, running = m.snapshot()
        nfin = sum(counts.values())
        if total == 0:
            self.overall.setRange(0, 1)
            self.overall.setValue(0)
            self.overall.setFormat("No reduction running")
            self.counts.setText("")
        else:
            self.overall.setRange(0, total)
            self.overall.setValue(nfin)
            self.overall.setFormat(f"{nfin} of {total} frame{'s' if total != 1 else ''} finished")
            parts = [f"done {counts['done']}", f"skipped {counts['skipped']}", f"failed {counts['failed']}"]
            if counts["cancelled"]:
                parts.append(f"cancelled {counts['cancelled']}")
            parts.append(f"running {len(running)}")
            self.counts.setText(" · ".join(parts))
        for i, fp in enumerate(sorted(running, key=lambda f: f.frame)):
            frame, step, bar = self._row(i)
            frame.setText(fp.frame)
            step.setText(fp.step)
            bar.setValue(int(round(100 * fp.fraction)))
            for w in (frame, step, bar):
                w.setVisible(True)
        for frame, step, bar in self._row_widgets[len(running):]:
            for w in (frame, step, bar):
                w.setVisible(False)
        if finished_changed and self.on_frame_finished is not None:
            self.on_frame_finished()
