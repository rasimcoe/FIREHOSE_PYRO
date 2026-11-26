"""Shared machinery of the xtellcor panels: IDL-style plot windows on matplotlib's QtAgg canvas.

The Spextool widgets (``xconkern``, ``xscalelines``, ``fire_xfindshift``) share one interaction
model, reproduced here:

* every plot window keeps a current and an "absolute" x/y range (``state.p.xrange*`` /
  ``absxrange*``);
* a *cursor mode* chosen with a key decides what mouse clicks do; zooms are two clicks
  (``x`` = x zoom, ``y`` = y zoom, ``z`` = box zoom), ``w`` resets the window to its absolute
  ranges, ``i``/``o`` zoom in/out by a factor 2 about the centre (IDL ``*_zoom``), ``c`` clears
  the mode;
* clicks are acted on at button *release* (IDL ``event.type eq 1``); drags (control points,
  region edges) start at the press;
* the message line shows the cursor position.

Panels subclass :class:`IdlPlotDialog` and implement ``redraw``/``panel_key``/``panel_click``.
The public slots ``key(ch)``, ``click(win, x, y)``, ``press(win, x, y)``, ``drag(win, x, y)`` and
``release(win, x, y)`` take data coordinates, so tests (and scripts) can drive a panel without
synthesising mouse events; real mouse/key events from the canvas are routed to the same slots.
"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

ZOOM_MODES = ("XZoom", "YZoom", "Zoom")

#: IDL ``mkct`` colours used by the Spextool plots (1 white/black, 2 red, 3 green, 4 blue, 5 grey-ish
#: atmosphere, 6 magenta, 7 cyan/yellow region markers).
COLORS = {"data": "black", "red": "tab:red", "green": "tab:green", "blue": "tab:blue", "atmos": "0.75",
          "region": "tab:orange", "mark": "tab:purple", "cursor": "tab:red"}


class PlotWindow:
    """One IDL plot window: a matplotlib ``Axes`` with current and absolute ranges."""

    def __init__(self, name: str, ax, canvas):
        self.name, self.ax, self.canvas = name, ax, canvas
        self.xrange = [0.0, 1.0]
        self.yrange = [0.0, 1.0]
        self.absxrange = [0.0, 1.0]
        self.absyrange = [0.0, 1.0]

    def set_abs(self, xrange=None, yrange=None) -> None:
        if xrange is not None:
            self.xrange, self.absxrange = list(map(float, xrange)), list(map(float, xrange))
        if yrange is not None:
            self.yrange, self.absyrange = list(map(float, yrange)), list(map(float, yrange))

    def apply(self) -> None:
        if np.all(np.isfinite(self.xrange)) and self.xrange[0] != self.xrange[1]:
            self.ax.set_xlim(*self.xrange)
        if np.all(np.isfinite(self.yrange)) and self.yrange[0] != self.yrange[1]:
            self.ax.set_ylim(*self.yrange)


def robust_yrange(values, pct: float = 95.0, scale: float = 1.2, neg: float = 0.05) -> list[float]:
    """Hot-pixel-proof plot range: ``[-neg*top, top]`` with ``top = scale * pct``-th percentile.

    Port deviation (owner request 2026-11-26): IDL used min/max (``xconkern``) or the 99.9th
    percentile (``xscalelines``), so a single hot pixel squashed the spectrum flat.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    top = scale * float(np.percentile(v, pct)) if v.size else 1.0
    if not np.isfinite(top) or top <= 0:
        top = float(np.max(v)) if v.size and np.max(v) > 0 else 1.0
    return [-neg * top, top]


def zoom_range(cur, absr, zin: bool):
    """IDL ``*_zoom``: ``z = log2(delabs/del) +- 1``, half-window ``delabs/2^z/2`` about the centre."""
    delabs, d = absr[1] - absr[0], cur[1] - cur[0]
    if d == 0 or delabs == 0:
        return list(cur)
    z = math.log10(abs(delabs / d)) / math.log10(2.0)
    z = z + 1 if zin else z - 1
    hwin = delabs / 2.0 ** z / 2.0
    cen = cur[0] + d / 2.0
    return [cen - hwin, cen + hwin]


def make_canvas(width: int, height: int, nrows: int = 1, height_ratios=None):
    """A ``FigureCanvasQTAgg`` of about ``width`` x ``height`` pixels with ``nrows`` stacked axes."""
    fig = Figure(figsize=(width / 100.0, height / 100.0), dpi=100, layout="constrained")
    canvas = FigureCanvasQTAgg(fig)
    canvas.setMinimumSize(int(width * 0.6), int(height * 0.6))
    canvas.resize(width, height)
    canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    axes = fig.subplots(nrows, 1, sharex=False, gridspec_kw={"height_ratios": height_ratios} if height_ratios else None)
    if nrows == 1:
        axes = [axes]
    return canvas, list(axes)


def data_to_widget(win: PlotWindow, x: float, y: float) -> QPoint:
    """Widget pixel position of data point ``(x, y)`` in ``win`` (for QTest mouse events)."""
    canvas = win.canvas
    canvas.draw()
    dx, dy = win.ax.transData.transform((x, y))
    ratio = canvas.devicePixelRatioF() or 1.0
    h = canvas.figure.bbox.height
    return QPoint(int(round(dx / ratio)), int(round((h - dy) / ratio)))


def labeled_field(title: str, value: str = "", width: int = 90) -> tuple[QWidget, QLineEdit]:
    """``coyote_field2``: a label and a line edit in a row."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(QLabel(title))
    edit = QLineEdit(value)
    edit.setMinimumWidth(width)
    lay.addWidget(edit)
    return w, edit


def frame_box(title: str) -> tuple[QGroupBox, QVBoxLayout]:
    """An IDL ``/FRAME`` base with a bold step label (``1.  Load Spectra``)."""
    box = QGroupBox(title)
    lay = QVBoxLayout(box)
    return box, lay


def float_spin(lo: float, hi: float, step: float, decimals: int, value: float = 0.0) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(decimals)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


class IdlPlotDialog(QDialog):
    """Base for the Spextool plot widgets (modal ``QDialog``; ``accept`` = Accept, ``reject`` = Cancel)."""

    HELP = ""
    linked_x = False        # all windows share one x range (xscalelines, xfindshift)

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.mode = "None"
        self.reg: list[tuple[float, float]] = []
        self.windows: dict[str, PlotWindow] = {}
        self.active: str | None = None
        self.message = QLineEdit()
        self.message.setReadOnly(True)
        self._dragging = False

    # ------------------------------------------------------------------ construction helpers
    def add_window(self, name: str, ax, canvas) -> PlotWindow:
        win = PlotWindow(name, ax, canvas)
        self.windows[name] = win
        if self.active is None:
            self.active = name
        if not getattr(canvas, "_idl_connected", False):
            canvas.mpl_connect("key_press_event", self._mpl_key)
            canvas.mpl_connect("button_press_event", self._mpl_press)
            canvas.mpl_connect("button_release_event", self._mpl_release)
            canvas.mpl_connect("motion_notify_event", self._mpl_motion)
            canvas._idl_connected = True
        return win

    def help_button(self) -> QPushButton:
        b = QPushButton("Help")
        b.clicked.connect(self.show_help)
        return b

    def show_help(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(self.windowTitle() + " help")
        box.setText(self.HELP)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.exec()

    def error(self, text: str) -> None:
        """``dialog_message(..., /ERROR)`` (also logged in the message line, for headless runs)."""
        self.message.setText(text)
        if not getattr(self, "quiet_errors", False):
            QMessageBox.critical(self, self.windowTitle(), text)

    # ------------------------------------------------------------------ to override
    def redraw(self, which=None) -> None:     # pragma: no cover - abstract
        raise NotImplementedError

    def panel_key(self, ch: str) -> bool:
        return False

    def panel_click(self, win: str, x: float, y: float) -> bool:
        return False

    def panel_press(self, win: str, x: float, y: float) -> bool:
        return False

    def panel_drag(self, win: str, x: float, y: float) -> bool:
        return False

    def panel_release(self, win: str, x: float, y: float) -> bool:
        return False

    def cursor_text(self, win: str, x: float, y: float) -> str:
        return f"Cursor X: {x:.6g}, Y: {y:.6g}"

    def zoomable(self, win: str) -> bool:
        return True

    # ------------------------------------------------------------------ slots (data coordinates)
    def key(self, ch: str) -> None:
        """Keyboard command (IDL ``'Keyboard'`` events); panel keys first, then the common ones."""
        if not ch:
            return
        ch = ch.lower() if len(ch) == 1 else ch
        if self.panel_key(ch):
            return
        if ch == "c":
            self.mode, self.reg = "None", []
            self.redraw()
        elif ch == "x":
            self.mode, self.reg = "XZoom", []
        elif ch == "y":
            self.mode, self.reg = "YZoom", []
        elif ch == "z":
            self.mode, self.reg = "Zoom", []
        elif ch == "w":
            self.reset_ranges(self.active)
        elif ch in ("i", "o"):
            self.zoom(ch == "i")

    def reset_ranges(self, name: str | None) -> None:
        targets = self._xlinked(name)
        for n in targets:
            w = self.windows[n]
            w.xrange = list(w.absxrange)
        if name in self.windows:
            w = self.windows[name]
            w.yrange = list(w.absyrange)
        self.redraw()

    def _xlinked(self, name):
        if name not in self.windows:
            return []
        return list(self.windows) if self.linked_x else [name]

    def zoom(self, zin: bool) -> None:
        """IDL ``*_zoom,/IN|/OUT``: acts per cursor mode (in mode None: x, a port convenience)."""
        name = self.active
        if name not in self.windows:
            return
        w = self.windows[name]
        mode = self.mode if self.mode in ZOOM_MODES else "XZoom"
        if mode in ("XZoom", "Zoom"):
            xr = zoom_range(w.xrange, w.absxrange, zin)
            for n in self._xlinked(name):
                self.windows[n].xrange = list(xr)
        if mode in ("YZoom", "Zoom"):
            w.yrange = zoom_range(w.yrange, w.absyrange, zin)
        self.redraw()

    def click(self, win: str, x: float, y: float) -> None:
        """A completed click (button release) at data ``(x, y)`` in window ``win``."""
        self.active = win
        if self.mode in ZOOM_MODES and self.zoomable(win):
            self._zoom_click(win, x, y)
            return
        self.panel_click(win, x, y)

    def _zoom_click(self, win: str, x: float, y: float) -> None:
        if not self.reg:
            self.reg = [(x, y)]
            self.redraw()
            return
        (x0, y0), self.reg = self.reg[0], []
        w = self.windows[win]
        if self.mode in ("XZoom", "Zoom") and x0 != x:
            for n in self._xlinked(win):
                self.windows[n].xrange = [min(x0, x), max(x0, x)]
        if self.mode in ("YZoom", "Zoom") and y0 != y:
            w.yrange = [min(y0, y), max(y0, y)]
        self.mode = "None"
        self.redraw()

    def press(self, win: str, x: float, y: float) -> None:
        self.active = win
        self._dragging = bool(self.panel_press(win, x, y))

    def drag(self, win: str, x: float, y: float) -> None:
        if self._dragging:
            self.panel_drag(win, x, y)

    def release(self, win: str, x: float, y: float) -> None:
        handled = self.panel_release(win, x, y) if self._dragging else False
        self._dragging = False
        if not handled:
            self.click(win, x, y)

    # ------------------------------------------------------------------ matplotlib event routing
    def _win_of(self, ax) -> str | None:
        for name, w in self.windows.items():
            if w.ax is ax or ax in getattr(w, "twins", ()):
                return name
        return None

    @staticmethod
    def _xy(win: PlotWindow, event):
        """Data coordinates of ``event`` in ``win.ax`` (twin axes report their own y)."""
        x, y = win.ax.transData.inverted().transform((event.x, event.y))
        return float(x), float(y)

    def _mpl_key(self, event) -> None:
        if event.inaxes is not None:
            name = self._win_of(event.inaxes)
            if name:
                self.active = name
        self.key(event.key or "")

    def _mpl_press(self, event) -> None:
        name = self._win_of(event.inaxes) if event.inaxes is not None else None
        if name and event.button == 1:
            self.press(name, *self._xy(self.windows[name], event))

    def _mpl_release(self, event) -> None:
        name = self._win_of(event.inaxes) if event.inaxes is not None else None
        if name and event.button == 1:
            self.release(name, *self._xy(self.windows[name], event))
        else:
            self._dragging = False

    def _mpl_motion(self, event) -> None:
        canvas = event.canvas
        if not canvas.hasFocus():
            canvas.setFocus()            # IDL: tracking events give the plot the keyboard focus
        name = self._win_of(event.inaxes) if event.inaxes is not None else None
        if not name:
            return
        x, y = self._xy(self.windows[name], event)
        self.message.setText(self.cursor_text(name, x, y))
        if self._dragging and event.button == 1:
            self.drag(name, x, y)
