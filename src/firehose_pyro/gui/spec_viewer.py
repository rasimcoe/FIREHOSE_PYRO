"""Native Qt 1D spectrum viewer: replaces the xidl ``x_splot`` / ``x_specplot`` (and FIREHOSE's
``Utils/f_splot.pro``) windows that FIREHOSE opens.

Where IDL used them: ``Flux/fire_telluric.pro`` / ``fire_stdcombine.pro`` (telluric
extractions), ``Flux/fire_echcombspec.pro`` / ``fire_1dspec.pro`` / ``fire_long_combspec.pro``
(combine checks), ``Extract/fire_skymodel.pro`` / ``fire_skyshift.pro`` / ``f_extechopt.pro`` /
``fire_echextobj.pro`` (debug plots); ``x_specpan`` / ``x_speczoom`` / ``xgetx_plt`` are the pan,
zoom and cursor helpers also used by ``Flux/fire_echfittell.pro``.

Pieces:

* :class:`SpectrumViewer` - embeddable ``QWidget`` (matplotlib ``FigureCanvasQTAgg`` + a
  control row + a cursor readout). ``set_data`` / ``set_second`` / ``set_telluric`` load
  anything :func:`firehose_pyro.gui.spec_data.load_spectrum` accepts.
* :class:`SpectrumWindow` - a top-level window around one viewer, with a File menu.
* :func:`open_spectrum` - build (and optionally show / block on) a window; usable headless.
* ``main`` - the ``firehose-view`` command (``python -m firehose_pyro.gui.spec_viewer``).

Speed: only the visible wavelength range is handed to matplotlib, min/max-decimated to about two
points per screen pixel, and the cursor crosshair is blitted (the background is cached after each
full draw), so a 26553-pixel FSpec or a 21-order object file redraws in tens of ms.

Key bindings follow ``x_splot`` / ``x_specplot`` (see :data:`HELP_TEXT`, shown with H or ?);
deviations are listed there and in ``docs/GUI_MAP.md``.
"""
from __future__ import annotations

import argparse
import os
import sys
import weakref
from collections.abc import Callable

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # embedded canvas; pyplot is not used
from matplotlib.figure import Figure
from PyQt6.QtCore import QEventLoop, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QFontDatabase, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from firehose_pyro.gui import spec_data as SD

HELP_TEXT = """\
FIREHOSE spectrum viewer: key bindings (after xidl x_splot / x_specplot)
Keys act at the mouse cursor position. Click the plot first to give it the keyboard.

Limits
  l / r       set left / right x limit at the cursor
  b / t       set bottom / top y limit at the cursor
  Z           set ymin = 0
  T or N      set ymax = 1.1          (x_specplot T, x_splot N)
  y           rescale y to the visible data            (new)
  z  z        zoom to the box between two cursor positions
  i / o       zoom in / out (x2) about the cursor
  [ / ]       pan left / right by 90% of the window, rescale y
  { / }       pan left / right, keep y
  w or W      reset the view (whole order)
  mouse       left click: left limit; right click: right limit;
              middle click: top limit (as f_splot); wheel: zoom about the cursor (new)

Orders and overlays
  . / ,       next / previous order   (also PageDown / PageUp)
  A           all-orders overview on/off (current order drawn dark)
  e           error spectrum on/off
  k           sky spectrum on/off  (objstruct SKY, right axis)
  x           telluric spectrum on/off (right axis)
  2           second spectrum on/off
  f           cycle the objstruct flux column (FLUX -> FX -> BOX_FX)

Smoothing
  S / U       boxcar-smooth the spectrum (width 3, 5, 7, ...) / unsmooth
  s / u       smooth / unsmooth the second spectrum

Measuring
  move        readout: wavelength, flux, nearest pixel (index, value, error), redshift of
              the selected line at the cursor and, with z set, rest wavelength and velocity
  space       print the cursor values to the message line
  a  a        stats between two cursor positions (4-sigma clipped mean/median/sigma)
  n           S/N at the cursor (median flux / median error over 51 pixels)
  L           set z so the selected line falls at the cursor
  *  /  &     set z with Mg II 2799.4 / [O III] 5008.24 at the cursor (x_specplot)
  m           emission-line markers at z on/off
  h           histogram (steps) / line drawing

Absorption systems (vacuum wavelengths; several can be marked at once; cleared by pans,
order changes and w, but kept through zooms and limit changes)
  M           Mg II 2796/2803 doublet, with 2796 at the cursor
  C           C IV 1548/1550 doublet, with 1548 at the cursor
  F           Fe II 2344/2374/2382/2586/2600, with 2382 at the cursor
  d           delete the marked system nearest the cursor
  D           delete all marked systems

Other
  P           save the plot (PNG/PDF/...)
  H or ?      this help
  q           close the window (top-level viewer only)

Not ported from x_specplot: the EW, AODM and Gaussian tools (E, N, G), the DLA/LLS/QSO/galaxy
template overplots (D, B, R, Q, I, g) and the other per-ion doublet guesses (A, V, O, K).
Changed: stats is a a (x_splot M M), since M now marks Mg II.
"""

SYSTEM_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#e377c2", "#17becf", "#bcbd22", "#8c564b")

COLORS = {"main": "k", "other": "#7a8db3", "err": "#d62728", "second": "#1f77b4", "sky": "#2ca02c",
          "tel": "#9467bd", "cross": "#888888", "mark": "#ff7f0e", "line": "#8c564b"}


def _concat(pieces: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Join (x, y) segments into one NaN-separated pair (one Line2D for many orders)."""
    pieces = [p for p in pieces if p[0].size]
    if not pieces:
        return np.array([np.nan]), np.array([np.nan])
    if len(pieces) == 1:
        return pieces[0]
    xs, ys = [], []
    for x, y in pieces:
        xs += [x, [np.nan]]
        ys += [y, [np.nan]]
    return np.concatenate(xs[:-1]), np.concatenate(ys[:-1])


class _Canvas(FigureCanvasQTAgg):
    """Canvas that hands key presses to the viewer before matplotlib's own key handling."""

    def __init__(self, fig: Figure, viewer: SpectrumViewer):
        super().__init__(fig)
        self.viewer = viewer
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def keyPressEvent(self, ev) -> None:          # noqa: N802 (Qt name)
        if not self.viewer.handle_qt_key(ev):
            super().keyPressEvent(ev)


class SpectrumViewer(QWidget):
    """Embeddable 1D spectrum viewer (see the module docstring and :data:`HELP_TEXT`).

    State useful to callers and tests: ``xymnx`` ([xmin, ymin, xmax, ymax], as IDL
    ``state.xymnx``), ``iorder``, ``overview``, ``cursor`` (data x, y), ``readout`` (text),
    ``message`` (last action text), ``nsmooth``, ``z``, ``overlays`` (which overlays are on).
    """

    limitsChanged = pyqtSignal(object)    # xymnx
    orderChanged = pyqtSignal(int)
    closeRequested = pyqtSignal()

    def __init__(self, data=None, parent=None, err=None, column: str | None = None, title: str | None = None,
                 second=None, telluric=None, order: int = 0, order_number: int | None = None,
                 overview: bool = False):
        super().__init__(parent)
        self.data: SD.SpecData | None = None
        self.second: SD.SpecData | None = None
        self.telluric: SD.SpecData | None = None
        self.iorder = 0
        self.overview = False
        self.xymnx = [0.0, 0.0, 1.0, 1.0]
        self.svxymnx = [0.0, 0.0, 1.0, 1.0]
        self.histogram = True
        self.overlays = {"err": True, "sky": False, "tel": True, "second": True}
        self.nsmooth = 0
        self.nsmooth2 = 0
        self.z: float | None = None
        self.show_lines = True
        self.systems: list[tuple[str, float]] = []               # marked absorption systems (ion, z)
        self.line = ("Ha", dict(SD.LINES)["Ha"])
        self.cursor: tuple[float, float] | None = None
        self.pending: tuple[str, float, float] | None = None     # ('z'|'a', x, y) awaiting 2nd press
        self.readout = ""
        self.message = ""
        self.last_stats: dict | None = None
        self.save_dialog: Callable[[], str] | None = None         # tests replace the file dialog
        self.help_box: QDialog | None = None
        self.help_edit: QPlainTextEdit | None = None
        self._smooth_cache: dict = {}
        self._bg = None
        self.draw_count = 0

        self._build_ui()
        if data is not None:
            self.set_data(data, err=err, column=column, title=title, order=order, order_number=order_number)
        if second is not None:
            self.set_second(second)
        if telluric is not None:
            self.set_telluric(telluric)
        if overview:
            self.set_overview(True)

    # ============================================================ UI
    def _build_ui(self) -> None:
        self.fig = Figure(figsize=(10, 5), dpi=100, layout="constrained")
        self.canvas = _Canvas(self.fig, self)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.ax = self.fig.add_subplot(111)
        self.ax2 = self.ax.twinx()
        self.ax2.set_visible(False)
        self.ax.set_zorder(self.ax2.get_zorder() + 1)
        self.ax.patch.set_visible(False)
        ds = "steps-mid"
        a = self.ax
        self.l_other, = a.plot([], [], color=COLORS["other"], lw=0.7, drawstyle=ds)
        self.l_err, = a.plot([], [], color=COLORS["err"], lw=0.7, drawstyle=ds)
        self.l_second, = a.plot([], [], color=COLORS["second"], lw=0.8, drawstyle=ds)
        self.l_main, = a.plot([], [], color=COLORS["main"], lw=0.8, drawstyle=ds)
        self.l_sky, = self.ax2.plot([], [], color=COLORS["sky"], lw=0.7, drawstyle=ds)
        self.l_tel, = self.ax2.plot([], [], color=COLORS["tel"], lw=0.7, drawstyle=ds)
        self.l_zero = a.axhline(0.0, color="#bbbbbb", lw=0.5, zorder=0)
        self.l_mark = a.axvline(np.nan, color=COLORS["mark"], lw=1.0, ls="--", visible=False)
        self.cross_v = a.axvline(np.nan, color=COLORS["cross"], lw=0.6, animated=True)
        self.cross_h = a.axhline(np.nan, color=COLORS["cross"], lw=0.6, animated=True)
        self._line_artists: list = []
        a.set_xlabel("Wavelength (Å)")
        a.set_ylabel("Flux")
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_press_event", self._on_button)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("resize_event", lambda _e: self.redraw())

        bar = QHBoxLayout()
        self.b_prev = QPushButton("<")
        self.b_prev.setToolTip("Previous order (,)")
        self.b_prev.clicked.connect(lambda: self.step_order(-1))
        self.c_order = QComboBox()
        self.c_order.setMinimumContentsLength(18)
        self.c_order.currentIndexChanged.connect(self._order_combo)
        self.b_next = QPushButton(">")
        self.b_next.setToolTip("Next order (.)")
        self.b_next.clicked.connect(lambda: self.step_order(1))
        self.k_all = QCheckBox("All orders")
        self.k_all.setToolTip("All-orders overview (A)")
        self.k_all.toggled.connect(self.set_overview)
        self.c_column = QComboBox()
        self.c_column.setToolTip("Object-structure flux column (f)")
        self.c_column.currentTextChanged.connect(self._column_combo)
        self.k_over = {}
        for key, text, tip in (("err", "Error", "e"), ("sky", "Sky", "k"), ("tel", "Telluric", "x"),
                               ("second", "2nd", "2")):
            k = QCheckBox(text)
            k.setToolTip(f"Show the {text.lower()} spectrum ({tip})")
            k.setChecked(self.overlays[key])
            k.toggled.connect(lambda on, key=key: self.set_overlay(key, on))
            self.k_over[key] = k
        self.c_line = QComboBox()
        self.c_line.setToolTip("Reference line for the redshift / velocity readout (L sets z)")
        for name, w in SD.LINES:
            self.c_line.addItem(f"{name} {w:.2f}", (name, w))
        self.c_line.setCurrentIndex([n for n, _ in SD.LINES].index("Ha"))
        self.c_line.currentIndexChanged.connect(self._line_combo)
        self.e_z = QLineEdit()
        self.e_z.setPlaceholderText("z")
        self.e_z.setMaximumWidth(90)
        self.e_z.setToolTip("Redshift (Enter to apply; empty = none)")
        self.e_z.editingFinished.connect(self._z_edit)
        self.b_help = QPushButton("?")
        self.b_help.setToolTip("Key bindings (H)")
        self.b_help.setMaximumWidth(30)
        self.b_help.clicked.connect(self.show_help)
        for w in (self.b_prev, self.c_order, self.b_next, self.k_all, self.c_column, *self.k_over.values()):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(QLabel("line"))
        bar.addWidget(self.c_line)
        bar.addWidget(QLabel("z"))
        bar.addWidget(self.e_z)
        bar.addWidget(self.b_help)
        for w in (self.b_prev, self.b_next, self.c_order, self.k_all, self.c_column, *self.k_over.values(),
                  self.c_line, self.b_help):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.l_readout = QLabel(" ")
        self.l_readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.l_message = QLabel("Press H for help")
        self.l_message.setStyleSheet("color: #555;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.l_readout)
        lay.addWidget(self.l_message)
        self.setFocusProxy(self.canvas)

    # ============================================================ data
    def set_data(self, src, err=None, column: str | None = None, title: str | None = None, order: int = 0,
                 order_number: int | None = None) -> None:
        """Load the main spectrum (anything ``spec_data.load_spectrum`` accepts) and show order index
        ``order`` (or physical order ``order_number``)."""
        self.data = SD.load_spectrum(src, err=err, column=column, title=title)
        self._smooth_cache.clear()
        self.nsmooth = 0
        self.c_order.blockSignals(True)
        self.c_order.clear()
        for i, o in enumerate(self.data.orders):
            self.c_order.addItem(o.label or f"order {i}")
        self.c_order.blockSignals(False)
        multi = self.data.norders > 1
        for w in (self.b_prev, self.b_next, self.c_order, self.k_all):
            w.setEnabled(multi)
        self.c_column.blockSignals(True)
        self.c_column.clear()
        self.c_column.addItems(list(self.data.columns))
        if self.data.column:
            self.c_column.setCurrentText(self.data.column)
        self.c_column.blockSignals(False)
        self.c_column.setVisible(bool(self.data.columns))
        has_sky = any(o.sky is not None and np.isfinite(o.sky).any() for o in self.data.orders)
        self.k_over["sky"].setEnabled(has_sky)
        self.k_over["err"].setEnabled(any(o.err is not None for o in self.data.orders))
        self.ax.set_title(self.data.title, fontsize=10)
        self.ax.set_ylabel(self._ylabel())
        self.set_order(self.order_index(order, order_number))

    def _ylabel(self) -> str:
        if self.data is None:
            return "Flux"
        if self.data.kind == "objstruct":
            return {"FLUX": "Flux (FLUX)", "FX": "Counts (FX)", "BOX_FX": "Counts (BOX_FX)"}.get(self.data.column,
                                                                                                "Flux")
        if self.data.kind == "tellspec":
            return "Telluric spectrum"
        return "Flux"

    def order_index(self, order: int | None = None, number: int | None = None) -> int:
        """Order index from an index ``order`` (0..n-1, negative counts from the end) or a physical
        order ``number`` (e.g. 31..11 for FIRE echelle)."""
        if self.data is None:
            return 0
        n = self.data.norders
        if number is not None:
            nums = [o.number for o in self.data.orders]
            if number not in nums:
                raise ValueError(f"no order {number} (have {nums})")
            return nums.index(number)
        order = 0 if order is None else int(order)
        return int(np.clip(order + n if order < 0 else order, 0, n - 1))

    def set_second(self, src, err=None, column: str | None = None) -> None:
        """Overlay a second spectrum (``x_splot`` ``YTWO``); ``None`` removes it."""
        self.second = None if src is None else SD.load_spectrum(src, err=err, column=column)
        self._smooth_cache.clear()
        self.nsmooth2 = 0
        self.k_over["second"].setEnabled(self.second is not None)
        self.redraw()

    def set_telluric(self, src) -> None:
        """Overlay a telluric spectrum (e.g. ``Tel_*_tellspec.fits``) on the right axis; ``None`` removes it."""
        self.telluric = None if src is None else SD.load_spectrum(src)
        self.k_over["tel"].setEnabled(self.telluric is not None)
        self.redraw()

    def set_column(self, column: str) -> None:
        """Switch the objstruct flux column (``FLUX``/``FX``/``BOX_FX``), keeping order and x limits."""
        if self.data is None or self.data.kind != "objstruct" or column not in self.data.columns:
            return
        obj = self.data.meta["obj"]
        self.data.orders = SD.objstruct_orders(obj, column)
        self.data.column = column
        self._smooth_cache.clear()
        self.c_column.blockSignals(True)
        self.c_column.setCurrentText(column)
        self.c_column.blockSignals(False)
        self.ax.set_ylabel(self._ylabel())
        self._compute_home()
        self.xymnx[1], self.xymnx[3] = self.svxymnx[1], self.svxymnx[3]
        self.autoscale_y()
        self.say(f"Flux column {column}")

    # ============================================================ orders / overlays
    @property
    def current(self) -> SD.Order | None:
        return self.data.orders[self.iorder] if self.data is not None and self.data.orders else None

    def _compute_home(self) -> None:
        """Default view (IDL ``svxymnx``): x = the order's full range, y = robust range of its flux."""
        if self.data is None:
            return
        spans = [SD.data_span(o) for o in (self.data.orders if self.overview else [self.current])]
        x0 = min(s[0] for s in spans)
        x1 = max(s[1] for s in spans)
        pad = (x1 - x0) * 0.01
        lim = self._ylimits(x0, x1) or (0.0, 1.0)
        self.svxymnx = [x0 - pad, lim[0], x1 + pad, lim[1]]

    def set_order(self, i: int) -> None:
        if self.data is None:
            return
        i = int(np.clip(i, 0, self.data.norders - 1))
        self.iorder = i
        self.systems = []                # trial identifications are not persistent
        self.c_order.blockSignals(True)
        self.c_order.setCurrentIndex(i)
        self.c_order.blockSignals(False)
        self.pending = None
        if not self.overview:
            self._compute_home()
            self.xymnx = list(self.svxymnx)
        self.redraw()
        self.orderChanged.emit(i)
        self.say(self.current.label)

    def step_order(self, d: int) -> None:
        if self.data is not None:
            self.set_order((self.iorder + d) % self.data.norders)

    def set_overview(self, on: bool) -> None:
        on = bool(on) and self.data is not None and self.data.norders > 1
        self.overview = on
        self.systems = []
        self.k_all.blockSignals(True)
        self.k_all.setChecked(on)
        self.k_all.blockSignals(False)
        self._compute_home()
        self.xymnx = list(self.svxymnx)
        self.redraw()

    def set_overlay(self, key: str, on: bool) -> None:
        self.overlays[key] = bool(on)
        k = self.k_over[key]
        k.blockSignals(True)
        k.setChecked(bool(on))
        k.blockSignals(False)
        self.redraw()

    def _order_combo(self, i: int) -> None:
        if i >= 0 and i != self.iorder:
            self.set_order(i)

    def _column_combo(self, text: str) -> None:
        if text and self.data is not None and text != self.data.column:
            self.set_column(text)

    def _line_combo(self, i: int) -> None:
        self.line = self.c_line.itemData(i)
        self.redraw()

    def _z_edit(self) -> None:
        t = self.e_z.text().strip()
        try:
            self.set_z(float(t) if t else None)
        except ValueError:
            self.say(f"Not a redshift: {t!r}")

    def set_z(self, z: float | None) -> None:
        self.z = z
        self.e_z.blockSignals(True)
        self.e_z.setText("" if z is None else f"{z:.6f}")
        self.e_z.blockSignals(False)
        self.redraw()

    def set_line(self, name: str) -> None:
        names = [n for n, _ in SD.LINES]
        self.c_line.setCurrentIndex(names.index(name))

    # ============================================================ limits
    def set_limits(self, xmin=None, xmax=None, ymin=None, ymax=None) -> None:
        for i, v in ((0, xmin), (2, xmax), (1, ymin), (3, ymax)):
            if v is not None:
                self.xymnx[i] = float(v)
        self.redraw()

    def _ylimits(self, x0: float, x1: float) -> tuple[float, float] | None:
        """Robust y range of the (smoothed) flux in [x0, x1]: current order, or all orders in overview.
        Pixels with errors > 5x the median error (order edges, telluric gaps) are ignored."""
        idxs = range(self.data.norders) if self.overview else [self.iorder]
        ys, es = [], []
        for i in idxs:
            o = self.data.orders[i]
            sel = (o.wave >= x0) & (o.wave <= x1)
            ys.append(self._flux(i)[sel])
            es.append(o.err[sel] if o.err is not None else np.full(sel.sum(), np.nan))
        if not ys:
            return None
        e = np.concatenate(es)
        lim = SD.robust_limits(np.concatenate(ys), err=e if np.isfinite(e).any() else None)
        if lim is None:
            return None
        # Owner request: automatic limits never put the bottom above zero (only b / a box zoom do);
        # a small margin keeps the zero line visible.
        lo, hi = lim
        return min(lo, -0.02 * abs(hi)), hi

    def autoscale_y(self) -> None:
        """y limits from the visible flux (robust percentiles; IDL ``x_specpan`` used min/max)."""
        if self.data is None:
            return
        lim = self._ylimits(self.xymnx[0], self.xymnx[2])
        if lim is not None:
            self.xymnx[1], self.xymnx[3] = lim
        self.redraw()

    def pan(self, left: bool = False, noy: bool = False) -> None:
        """Port of xidl ``x_specpan`` / ``xsplot_pan``: move 90% of a screen; rescale y unless ``noy``."""
        self.systems = []                # trial identifications are cleared by a pan
        x0, x1 = self.xymnx[0], self.xymnx[2]
        sz = x1 - x0
        if not left:
            self.xymnx[0], self.xymnx[2] = x1 - 0.1 * sz, x1 + 0.9 * sz
        else:
            self.xymnx[0], self.xymnx[2] = x0 - 0.9 * sz, x0 + 0.1 * sz
        if noy:
            self.redraw()
        else:
            self.autoscale_y()

    def zoom(self, out: bool, center: float | None = None) -> None:
        """Port of xidl ``x_speczoom``: in = half the width about the cursor, out = twice."""
        x0, x1 = self.xymnx[0], self.xymnx[2]
        c = center if center is not None else 0.5 * (x0 + x1)
        d = (x1 - x0) if out else (x1 - x0) / 4.0
        self.xymnx[0], self.xymnx[2] = c - d, c + d
        self.redraw()

    def reset(self) -> None:
        self.systems = []
        self.xymnx = list(self.svxymnx)
        self.redraw()

    # ============================================================ smoothing
    def _flux(self, i: int) -> np.ndarray:
        o = self.data.orders[i]
        if self.nsmooth <= 0:
            return o.flux
        key = ("main", i, self.nsmooth)
        if key not in self._smooth_cache:
            self._smooth_cache[key] = SD.smooth(o.flux, 2 * self.nsmooth + 1)
        return self._smooth_cache[key]

    def _flux2(self, i: int) -> np.ndarray:
        o = self.second.orders[i]
        if self.nsmooth2 <= 0:
            return o.flux
        key = ("second", i, self.nsmooth2)
        if key not in self._smooth_cache:
            self._smooth_cache[key] = SD.smooth(o.flux, 2 * self.nsmooth2 + 1)
        return self._smooth_cache[key]

    def smooth(self, second: bool = False, reset: bool = False) -> None:
        """Port of ``x_specplot_smooth``: each call widens the boxcar by 2 (3, 5, 7 ...); reset = raw."""
        if second and self.second is None:
            self.say("No 2nd spectrum to smooth")
            return
        if second:
            self.nsmooth2 =0 if reset else self.nsmooth2 + 1
            self.say(f"2nd spectrum smoothing: {2 * self.nsmooth2 + 1 if self.nsmooth2 else 'none'}")
        else:
            self.nsmooth = 0 if reset else self.nsmooth + 1
            self.say(f"Smoothing: boxcar {2 * self.nsmooth + 1 if self.nsmooth else 'none'}")
        self.redraw()

    # ============================================================ drawing
    def _npix(self) -> int:
        return max(int(self.ax.bbox.width), 200)

    def _overlay_pieces(self, sd: SD.SpecData, x0, x1, npx, attr="flux", fluxfn=None):
        """Segments of overlay ``sd`` to draw: the matching order if ``sd`` has as many orders as the main
        spectrum (and not in overview), else every order in view."""
        if sd is None:
            return []
        same = sd.norders == self.data.norders and not self.overview
        idxs = [self.iorder] if same else range(sd.norders)
        out = []
        for i in idxs:
            o = sd.orders[i]
            y = fluxfn(i) if fluxfn is not None else getattr(o, attr)
            if y is None:
                continue
            sl = SD.visible_slice(o.wave, x0, x1)
            if sl.stop - sl.start > 0:
                out.append(SD.decimate(o.wave[sl], y[sl], npx))
        return out

    def redraw(self) -> None:
        """Re-render the visible range (call after changing data or ``xymnx``)."""
        if self.data is None:
            return
        x0, y0, x1, y1 = self.xymnx
        if x1 <= x0:
            x1 = x0 + max(abs(x0) * 1e-6, 1e-6)
            self.xymnx[2] = x1
        if y1 <= y0:
            y1 = y0 + max(abs(y0) * 1e-6, 1e-30)
            self.xymnx[3] = y1
        npx = self._npix()
        orders = self.data.orders
        cur, others, errs = [], [], []
        idxs = range(len(orders)) if self.overview else [self.iorder]
        for i in idxs:
            o = orders[i]
            sl = SD.visible_slice(o.wave, x0, x1)
            if sl.stop - sl.start <= 0:
                continue
            seg = SD.decimate(o.wave[sl], self._flux(i)[sl], npx)
            (cur if i == self.iorder else others).append(seg)
            if self.overlays["err"] and o.err is not None:
                errs.append(SD.decimate(o.wave[sl], o.err[sl], npx))
        self.l_main.set_data(*_concat(cur))
        self.l_other.set_data(*_concat(others))
        self.l_other.set_visible(bool(others))
        self.l_err.set_data(*_concat(errs))
        self.l_err.set_visible(bool(errs))
        sec = self._overlay_pieces(self.second, x0, x1, npx, fluxfn=self._flux2) if self.overlays["second"] else []
        self.l_second.set_data(*_concat(sec))
        self.l_second.set_visible(bool(sec))
        ds = "steps-mid" if self.histogram else "default"
        for ln in (self.l_main, self.l_other, self.l_err, self.l_second, self.l_sky, self.l_tel):
            ln.set_drawstyle(ds)

        # right axis: sky and telluric, autoscaled to what is visible
        sky = self._overlay_pieces(self.data, x0, x1, npx, attr="sky") if self.overlays["sky"] else []
        tel = self._overlay_pieces(self.telluric, x0, x1, npx) if self.overlays["tel"] else []
        self.l_sky.set_data(*_concat(sky))
        self.l_sky.set_visible(bool(sky))
        self.l_tel.set_data(*_concat(tel))
        self.l_tel.set_visible(bool(tel))
        right = sky + tel
        self.ax2.set_visible(bool(right))
        if right:
            lim = SD.robust_limits(np.concatenate([p[1] for p in right]), 1.0, 99.0)
            if lim is not None:
                self.ax2.set_ylim(min(lim[0], 0.0), lim[1])
            lab = [n for n, p in (("sky", sky), ("telluric", tel)) if p]
            self.ax2.set_ylabel(" / ".join(lab))

        self._draw_line_markers(x0, x1)
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        self.canvas.draw_idle()
        self.limitsChanged.emit(list(self.xymnx))

    def _draw_line_markers(self, x0: float, x1: float) -> None:
        for a in self._line_artists:
            a.remove()
        self._line_artists = []
        tr = self.ax.get_xaxis_transform()
        for k, (ion, z) in enumerate(self.systems):
            col = SYSTEM_COLORS[k % len(SYSTEM_COLORS)]
            for j, (name, rest) in enumerate(SD.ABS_SYSTEMS[ion]["lines"]):
                w = rest * (1.0 + z)
                if x0 <= w <= x1:
                    lab = f"{name} z={z:.4f}" if j == 0 else name.split()[-1]
                    self._line_artists.append(self.ax.axvline(w, color=col, lw=1.0, ls="--", zorder=1))
                    self._line_artists.append(self.ax.text(w, 0.02, lab, transform=tr, rotation=90, fontsize=8,
                                                           va="bottom", ha="right", color=col,
                                                           bbox={"fc": "white", "ec": "none", "alpha": 0.7,
                                                                 "pad": 1}))
        if self.z is None or not self.show_lines:
            return
        for name, rest in SD.LINES:
            if name in ("MgII 2796", "MgII 2803"):
                continue
            w = rest * (1.0 + self.z)
            if x0 <= w <= x1:
                sel = name == self.line[0]
                self._line_artists.append(self.ax.axvline(w, color=COLORS["line"], lw=1.0 if sel else 0.6,
                                                          ls="-" if sel else ":", zorder=1))
                self._line_artists.append(self.ax.text(w, 0.98, name, transform=tr, rotation=90, fontsize=8,
                                                       va="top", ha="right", color=COLORS["line"]))

    def draw_now(self) -> None:
        """Synchronous full draw (tests / screenshots)."""
        self.canvas.draw()

    def _on_draw(self, _ev) -> None:
        self.draw_count += 1
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        self._blit_cross(full=False)

    def _blit_cross(self, full: bool = True) -> None:
        if self.cursor is None:
            return
        self.cross_v.set_xdata([self.cursor[0]] * 2)
        self.cross_h.set_ydata([self.cursor[1]] * 2)
        if full:
            if self._bg is None:
                return
            self.canvas.restore_region(self._bg)
        self.ax.draw_artist(self.cross_v)
        self.ax.draw_artist(self.cross_h)
        if full:
            self.canvas.blit(self.fig.bbox)

    def save_figure(self, path: str) -> None:
        self.fig.savefig(path, dpi=120)
        self.canvas.draw_idle()          # savefig rendered at another dpi: refresh the blit background
        self.say(f"Saved {path}")

    # ============================================================ cursor / readout
    def data_coords(self, px: float, py: float) -> tuple[float, float]:
        """Display pixels -> data coordinates of the main axes (the twin axis would give its own y)."""
        x, y = self.ax.transData.inverted().transform((px, py))
        return float(x), float(y)

    def _on_motion(self, ev) -> None:
        if ev.x is None or ev.y is None:
            return
        self.set_cursor(*self.data_coords(ev.x, ev.y))

    def set_cursor(self, x: float, y: float, blit: bool = True) -> None:
        """Move the measuring cursor to data coordinates (x, y) and update the readout."""
        self.cursor = (x, y)
        self.readout = self.format_readout(x, y)
        self.l_readout.setText(self.readout)
        if blit:
            self._blit_cross()

    def _cursor(self) -> tuple[float, float]:
        if self.cursor is not None:
            return self.cursor
        return 0.5 * (self.xymnx[0] + self.xymnx[2]), 0.5 * (self.xymnx[1] + self.xymnx[3])

    def pixel_at(self, x: float) -> tuple[int, int] | None:
        """(order index, index into that order) of the pixel nearest to wavelength ``x``; the current
        order first, then (overview / merged overlap) any order covering ``x``."""
        if self.data is None:
            return None
        cand = [self.iorder] + ([i for i in range(self.data.norders) if i != self.iorder] if self.overview else [])
        for i in cand:
            j = SD.nearest_pixel(self.data.orders[i], x)
            if j is not None:
                return i, j
        return None

    def format_readout(self, x: float, y: float) -> str:
        parts = [f"λ = {x:.3f} Å", f"y = {y:.5g}"]
        hit = self.pixel_at(x)
        if hit is not None:
            i, j = hit
            o = self.data.orders[i]
            s = f"pix {int(o.pix[j])}"
            if o.number is not None:
                s += f" (order {o.number})"
            s += f": λ = {o.wave[j]:.3f}, f = {self._flux(i)[j]:.5g}"
            if o.err is not None and np.isfinite(o.err[j]):
                s += f" ± {o.err[j]:.3g}"
            parts.append(s)
        name, rest = self.line
        if self.z is None:
            parts.append(f"z({name}) = {SD.redshift_from(x, rest):.5f}")
        else:
            parts.append(f"z = {self.z:.5f}: λrest = {x / (1 + self.z):.3f}, "
                         f"v({name}) = {SD.velocity(x, rest, self.z):+.1f} km/s")
        return "   ".join(parts)

    def say(self, msg: str) -> None:
        self.message = msg
        self.l_message.setText(msg)

    # ============================================================ mouse
    def _on_button(self, ev) -> None:
        if ev.x is None or self.data is None:
            return
        self.canvas.setFocus()
        x, y = self.data_coords(ev.x, ev.y)
        self.set_cursor(x, y, blit=False)
        b = int(ev.button)
        if b == 1:
            self._set_xlim_side(0, x)          # f_splot: LMB = left
        elif b == 3:
            self._set_xlim_side(2, x)          # RMB = right
        elif b == 2:
            self.xymnx[3] = y                  # MMB = top
            self.redraw()

    def _set_xlim_side(self, k: int, x: float) -> None:
        other = self.xymnx[2 - k]
        if (k == 0 and x >= other) or (k == 2 and x <= other):
            self.say("Limit not set: left must stay below right")
            return
        self.xymnx[k] = x
        self.redraw()

    def _on_scroll(self, ev) -> None:
        if ev.x is None:
            return
        x, _ = self.data_coords(ev.x, ev.y)
        f = 0.8 if ev.button == "up" else 1.25
        x0, x1 = self.xymnx[0], self.xymnx[2]
        self.xymnx[0], self.xymnx[2] = x - (x - x0) * f, x + (x1 - x) * f
        self.redraw()

    # ============================================================ keys
    def handle_qt_key(self, ev) -> bool:
        k = ev.key()
        if k == Qt.Key.Key_PageDown:
            self.step_order(1)
            return True
        if k == Qt.Key.Key_PageUp:
            self.step_order(-1)
            return True
        text = ev.text()
        return bool(text) and self.key(text)

    def key(self, ch: str) -> bool:
        """Apply one key binding at the current cursor (see :data:`HELP_TEXT`). Returns False if unbound."""
        if self.data is None or not ch:
            return False
        if self.pending is not None and ch != self.pending[0]:
            self.say(f"Expecting another '{self.pending[0]}' (press it again at the other side)")
            return True
        x, y = self._cursor()
        m = self.xymnx
        simple = {
            "l": lambda: self._set_xlim_side(0, x), "r": lambda: self._set_xlim_side(2, x),
            "b": lambda: self.set_limits(ymin=y), "t": lambda: self.set_limits(ymax=y),
            "Z": lambda: self.set_limits(ymin=0.0), "T": lambda: self.set_limits(ymax=1.1),
            "N": lambda: self.set_limits(ymax=1.1), "y": self.autoscale_y,
            "i": lambda: self.zoom(False, x), "o": lambda: self.zoom(True, x),
            "[": lambda: self.pan(left=True), "]": lambda: self.pan(),
            "{": lambda: self.pan(left=True, noy=True), "}": lambda: self.pan(noy=True),
            "w": self.reset, "W": self.reset,
            ".": lambda: self.step_order(1), ",": lambda: self.step_order(-1),
            ">": lambda: self.step_order(1), "<": lambda: self.step_order(-1),
            "A": lambda: self.set_overview(not self.overview),
            "e": lambda: self.set_overlay("err", not self.overlays["err"]),
            "k": lambda: self.set_overlay("sky", not self.overlays["sky"]),
            "x": lambda: self.set_overlay("tel", not self.overlays["tel"]),
            "2": lambda: self.set_overlay("second", not self.overlays["second"]),
            "f": self._cycle_column,
            "M": lambda: self.mark_system("MgII", x), "C": lambda: self.mark_system("CIV", x),
            "F": lambda: self.mark_system("FeII", x),
            "d": lambda: self.delete_system(x), "D": self.clear_systems,
            "S": lambda: self.smooth(), "U": lambda: self.smooth(reset=True),
            "s": lambda: self.smooth(second=True), "u": lambda: self.smooth(second=True, reset=True),
            "h": self._toggle_hist, "H": self.show_help, "?": self.show_help,
            " ": lambda: self.say("Value: " + self.format_readout(x, y)),
            "n": lambda: self.snr_at(x),
            "L": lambda: self._set_z_line(x, self.line[1]),
            "*": lambda: self._set_z_line(x, 2799.4), "&": lambda: self._set_z_line(x, 5008.24),
            "m": self._toggle_lines,
            "P": self._save_key, "q": self.closeRequested.emit,
        }
        if ch in simple:
            simple[ch]()
            return True
        if ch in ("z", "a"):
            if self.pending is None:
                self.pending = (ch, x, y)
                self.l_mark.set_xdata([x, x])
                self.l_mark.set_visible(True)
                self.say("Zoom: press z at the opposite corner" if ch == "z" else "Stats: press a at the other end")
                self.canvas.draw_idle()
                return True
            _, px, py = self.pending
            self.pending = None
            self.l_mark.set_visible(False)
            if ch == "z":          # ximgd_setzoom, /plot
                if px != x and py != y:
                    m[0], m[2] = min(px, x), max(px, x)
                    m[1], m[3] = min(py, y), max(py, y)
                self.redraw()
            else:
                self.stats(px, x)
                self.canvas.draw_idle()
            return True
        return False

    def _toggle_hist(self) -> None:
        self.histogram = not self.histogram
        self.redraw()

    def _toggle_lines(self) -> None:
        self.show_lines = not self.show_lines
        self.redraw()

    def _cycle_column(self) -> None:
        if self.data is None or not self.data.columns:
            return
        cols = list(self.data.columns)
        self.set_column(cols[(cols.index(self.data.column) + 1) % len(cols)])

    def mark_system(self, ion: str, x: float) -> float:
        """m / c / f: mark absorption system ``ion`` with its anchor line at wavelength ``x``; returns z."""
        sysdef = SD.ABS_SYSTEMS[ion]
        z = x / sysdef["anchor"] - 1.0
        self.systems.append((ion, z))
        where = ", ".join(f"{name.split()[-1]} → {rest * (1 + z):.2f}" for name, rest in sysdef["lines"])
        self.say(f"{ion} at z = {z:.5f}  ({where} Å)")
        self.redraw()
        return z

    def delete_system(self, x: float) -> None:
        """d: remove the marked system with a line nearest to wavelength ``x``."""
        if not self.systems:
            self.say("No absorption systems marked")
            return
        dist = [min(abs(rest * (1 + z) - x) for _, rest in SD.ABS_SYSTEMS[ion]["lines"]) for ion, z in self.systems]
        ion, z = self.systems.pop(int(np.argmin(dist)))
        self.say(f"Removed {ion} at z = {z:.5f}")
        self.redraw()

    def clear_systems(self) -> None:
        """D: remove all marked absorption systems."""
        self.systems = []
        self.say("Removed all absorption systems")
        self.redraw()

    def _set_z_line(self, x: float, rest: float) -> None:
        self.set_z(SD.redshift_from(x, rest))
        self.say(f"zabs = {self.z:.6f}")

    def stats(self, xa: float, xb: float) -> dict:
        """``xsplot_stats``: 4-sigma clipped stats of the flux between two wavelengths (current order,
        or all orders in overview)."""
        lo, hi = min(xa, xb), max(xa, xb)
        ys = []
        for i, o in (enumerate(self.data.orders) if self.overview else [(self.iorder, self.current)]):
            sel = (o.wave >= lo) & (o.wave <= hi)
            ys.append(self._flux(i)[sel])
        y = np.concatenate(ys)
        mean, med, sig, n = SD.iterstat(y, 4.0)
        self.last_stats = {"mean": mean, "median": med, "sigma": sig, "n": n, "range": (lo, hi)}
        self.say(f"Stats (4 sig rejection) {lo:.2f}-{hi:.2f} Å, {n} px: median = {med:.5g}  mean = {mean:.5g}"
                 f"  sigma = {sig:.4g}")
        return self.last_stats

    def snr_at(self, x: float) -> float | None:
        """``x_specplot_SN``: median flux / median error over 51 pixels about the cursor."""
        hit = self.pixel_at(x)
        if hit is None:
            self.say("S/N: cursor is outside the spectrum")
            return None
        i, j = hit
        o = self.data.orders[i]
        if o.err is None:
            self.say("S/N: no error spectrum")
            return None
        sl = slice(max(j - 25, 0), min(j + 26, o.wave.size))
        noise = np.nanmedian(o.err[sl])
        sig = np.nanmedian(self._flux(i)[sl])
        snr = float(sig / noise) if noise and np.isfinite(noise) else float("nan")
        self.say(f"S/N per pixel at {o.wave[j]:.2f} Å: {snr:.2f}  (signal {sig:.4g}, noise {noise:.4g})")
        self.last_stats = {"snr": snr}
        return snr

    def _save_key(self) -> None:
        if self.save_dialog is not None:
            path = self.save_dialog()
        else:
            path = QFileDialog.getSaveFileName(self, "Save plot", "splot.pdf",
                                               "Images (*.pdf *.png *.svg *.eps)")[0]
        if path:
            self.save_figure(path)

    def show_help(self) -> None:
        """'H' / '?': non-modal help (``x_helpwidg``)."""
        if self.help_box is None:
            box = QDialog(self)
            box.setWindowTitle("Spectrum viewer keys")
            box.setModal(False)
            te = QPlainTextEdit(HELP_TEXT)
            te.setReadOnly(True)
            te.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            te.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
            fm = te.fontMetrics()
            lines = HELP_TEXT.splitlines()
            te.setMinimumSize(fm.horizontalAdvance("M") * (max(map(len, lines)) + 4),
                              min(fm.lineSpacing() * (len(lines) + 2), 900))
            ok = QPushButton("Close")
            ok.clicked.connect(box.close)
            lay = QVBoxLayout(box)
            lay.addWidget(te)
            lay.addWidget(ok, 0, Qt.AlignmentFlag.AlignRight)
            self.help_box, self.help_edit = box, te
        self.help_box.show()
        self.help_box.raise_()


class SpectrumWindow(QMainWindow):
    """Top-level window around a :class:`SpectrumViewer` (the ``x_splot`` window)."""

    closed = pyqtSignal()

    def __init__(self, data=None, parent=None, **kw):
        super().__init__(parent)
        self.viewer = SpectrumViewer(data, **kw)
        self.setCentralWidget(self.viewer)
        self.viewer.closeRequested.connect(self.close)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self._title()
        self.viewer.orderChanged.connect(lambda _i: self._title())
        self.resize(1100, 620)
        m = self.menuBar().addMenu("File")
        self._act(m, "Open spectrum...", self.on_open, "Ctrl+O")
        self._act(m, "Overlay second spectrum...", lambda: self._overlay("second"))
        self._act(m, "Overlay telluric spectrum...", lambda: self._overlay("tel"))
        self._act(m, "Save plot...", self.viewer._save_key, "Ctrl+S")
        m.addSeparator()
        self._act(m, "Close", self.close, "Ctrl+W")
        h = self.menuBar().addMenu("Help")
        self._act(h, "Key bindings", self.viewer.show_help)

    def closeEvent(self, ev) -> None:          # noqa: N802 (Qt name)
        super().closeEvent(ev)
        if ev.isAccepted():
            self.closed.emit()

    def _act(self, menu, text, slot, shortcut=None) -> QAction:
        a = QAction(text, self)
        a.setMenuRole(QAction.MenuRole.NoRole)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(lambda _=False: slot())
        menu.addAction(a)
        return a

    def _title(self) -> None:
        d = self.viewer.data
        self.setWindowTitle("Spectrum: " + (d.title if d is not None else "(empty)"))

    def _start_dir(self) -> str:
        d = self.viewer.data
        return os.path.dirname(d.path) if d is not None and d.path else os.getcwd()

    def on_open(self) -> None:
        f = QFileDialog.getOpenFileName(self, "Open spectrum", self._start_dir(), "FITS files (*.fits *.fits.gz)")[0]
        if f:
            self.viewer.set_data(f)
            self._title()

    def _overlay(self, which: str) -> None:
        f = QFileDialog.getOpenFileName(self, "Overlay spectrum", self._start_dir(), "FITS files (*.fits *.fits.gz)")[0]
        if f:
            (self.viewer.set_second if which == "second" else self.viewer.set_telluric)(f)


_windows: list[SpectrumWindow] = []      # keep references so windows are not garbage collected


def ensure_app() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv[:1])


def open_spectrum(src, err=None, *, title: str | None = None, second=None, telluric=None, order: int = 0,
                  order_number: int | None = None, column: str | None = None, overview: bool = False,
                  show: bool = True, block: bool = False, parent=None) -> SpectrumWindow:
    """Open a viewer window on ``src`` (path, ``SpecData``, arrays ``(wave, flux[, err])`` ...).

    ``err``: error array or file; ``second``: overlay (``x_splot`` ``YTWO``); ``telluric``:
    telluric spectrum overlay; ``order``: order index (``order_number``: physical order); ``column``: objstruct
    flux column; ``block``: wait until the window is closed (IDL ``/block``). Works offscreen.
    """
    ensure_app()
    w = SpectrumWindow(src, parent=parent, err=err, title=title, second=second, telluric=telluric, order=order,
                       order_number=order_number, column=column, overview=overview)
    _windows.append(w)
    ref = weakref.ref(w)
    w.closed.connect(lambda: _forget(ref()))
    if show or block:
        w.show()
        w.viewer.canvas.setFocus()
    if block and w.isVisible():
        loop = QEventLoop()
        w.closed.connect(loop.quit)
        loop.exec()
    return w


def _forget(win) -> None:
    """Drop a closed window from the module's keep-alive list (callers may still hold it)."""
    if win in _windows:
        _windows.remove(win)


def main(argv: list[str] | None = None) -> int:
    """``firehose-view <file>``: view a FIREHOSE 1D product (FSpec, Obj, Tel) or any 1-D FITS."""
    p = argparse.ArgumentParser(prog="firehose-view", description=__doc__.split("\n\n")[0])
    p.add_argument("file", help="FSpec _F.fits, Obj_####.fits, Tel_*.fits or any 1-D FITS")
    p.add_argument("--err", help="error spectrum file (default: _E.fits next to an _F.fits)")
    p.add_argument("--second", help="second spectrum to overlay")
    p.add_argument("--telluric", help="telluric spectrum to overlay (e.g. Tel_*_tellspec.fits)")
    p.add_argument("--order", type=int, default=0, help="order index to show (0 = first row)")
    p.add_argument("--order-number", type=int, help="physical order to show (FIRE echelle: 11-31)")
    p.add_argument("--column", choices=list(SD.OBJ_COLUMNS), help="objstruct flux column")
    p.add_argument("--overview", action="store_true", help="start in the all-orders overview")
    p.add_argument("--title")
    p.add_argument("--screenshot", metavar="PNG", help="render to an image and exit (no window)")
    a = p.parse_args(argv)
    app = ensure_app()
    w = open_spectrum(a.file, err=a.err, title=a.title, second=a.second, telluric=a.telluric, order=a.order,
                      order_number=a.order_number, column=a.column, overview=a.overview, show=a.screenshot is None)
    if a.screenshot:
        w.resize(1200, 650)
        w.viewer.redraw()
        w.grab().save(a.screenshot)
        print(a.screenshot)
        return 0
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
