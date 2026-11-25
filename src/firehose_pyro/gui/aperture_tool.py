"""Interactive object apertures: replacement for ``xatv_xy`` as used by ``Extract/fire_findobj.pro``
(``/INTER``, ``chkobj = 2`` "Interactive/User Fit", and ``PROF_TABINPUT``, ``chkobj = 3``
"Interpolation Table").

IDL workflow (``LowDispersion/xatv_xy.pro``, echelle keys) and its equivalent here:

* SPACE marks object positions in one or more orders (``xatv_xy_xyouts``) -> marks are point
  (or any) regions placed in ds9 and read with "Get marks from ds9", the ds9 crosshair
  ("Add crosshair"), or clicks on the spatial profile plot of the dialog.
* ``O`` (``xatv_xy_echprofset``) converts the marks to slit fractions and fits the fraction
  against order number (1 mark: that value; 2: their mean; 3: a line; more: an interactive
  ``x1dfit``) -> "Center vs order": mean / linear / quadratic fit.
* ``A`` (``xatv_xy_setaps``) sets the aperture centre (slit fraction, clipped to 0.05..0.95)
  and size in arcsec FWHM (converted per order with the fitted slit widths
  ``SLITWIDTH_FIT``: ``ap_rad = arcsec / 2.35 * 2 / (6 / slitwidth)``) or pixels radius
  (clipped to 1..30) -> the "Aperture" group.
* ``B``/``T`` mark the bottom/top of a wavelength range in one order; the spatial profile
  between them is "smashed", normalised and fitted with an interactive B-spline (``x1dfit``,
  ``func='BSPLIN'``), giving ``prof_fitstr`` -> the "Profile fit" group (rows instead of the
  wavelengths at the two marks, which is the same range inside one order).
* ``q`` ends; ``xatv_xy`` returns ``retx`` = the trace (2048 x 21), ``rety = findgen(2048)``,
  ``box_rad`` = ``ap_rad`` (10 if never set) and ``prof_fitstr`` if fitted -> "Use apertures".

Deviations (documented in ``docs/GUI_MAP.md``):

* The trace of each order is ``left + frac * (right - left)`` (sub-pixel); IDL took the integer
  column whose ``long_slits2x`` value was closest to ``frac``.
* IDL fitted the slit fraction against order and then used ``xprof[0]`` (the first order's
  value) for every order, which discards the fit; here each order gets its own fitted value.
* "Automatic finding" returns None, which makes ``fire_findobj`` use the automated finder
  (IDL crashed when no marks were made); "Skip exposure" skips the frame.

The pure functions (no Qt) are unit-tested; the dialog runs on the GUI thread.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

NORDERS = 21
TOP_ORDER = 31
# xatv_xy_setaps_event: least-squares fit to the measured slit widths (pixels), order 31 first
SLITWIDTH_FIT = np.array([78.1745, 76.7884, 75.4161, 74.0577, 72.7131, 71.3824, 70.0656, 68.7625, 67.4734,
                          66.1981, 64.9366, 63.6890, 62.4552, 61.2353, 60.0292, 58.8370, 57.6586, 56.4941,
                          55.3434, 54.2066, 53.0836])
SLIT_ARCSEC = 6.0
OVERLAY_TAGS = {"left", "right", "order", "trace", "aperture", "label", "tilt", "tiltpos", "mark"}


# ----------------------------------------------------------------- pure helpers
def edges_of(tset_slits) -> tuple[np.ndarray, np.ndarray]:
    """``(left, right)`` edge columns, each ``(norders, ny)``, from a SlitSet / (TraceSet, TraceSet)
    pair or already-evaluated arrays."""
    a, b = tset_slits[0], tset_slits[1]
    left = a.eval() if hasattr(a, "eval") else np.asarray(a)
    right = b.eval() if hasattr(b, "eval") else np.asarray(b)
    return np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)


def locate(x: float, y: float, left: np.ndarray, right: np.ndarray) -> tuple[int, float] | None:
    """Order index (0 = order 31) and slit fraction of the 0-based pixel ``(x, y)``, or None."""
    r = int(np.clip(round(y), 0, left.shape[1] - 1))
    inside = np.nonzero((left[:, r] <= x) & (x <= right[:, r]))[0]
    if inside.size == 0:
        return None
    k = int(inside[0])
    w = right[k, r] - left[k, r]
    return k, float((x - left[k, r]) / w) if w > 0 else 0.5


@dataclass
class Mark:
    """One object mark: order index ``k`` (0 = order 31), slit fraction, and where it came from."""
    k: int
    frac: float
    x: float = np.nan
    y: float = np.nan
    source: str = ""

    @property
    def order(self) -> int:
        return TOP_ORDER - self.k


def fit_center(marks: Sequence[Mark], how: str = "auto", default: float = 0.5,
               norders: int = NORDERS) -> np.ndarray:
    """Slit fraction of the aperture centre for every order (``xatv_xy_echprofset``).

    ``how``: ``'mean'``, ``'linear'``, ``'quadratic'`` or ``'auto'`` (IDL: 1 mark -> it,
    2 -> mean, 3 -> line, more -> ``x1dfit`` (here a quadratic)). No marks -> ``default``.
    The result is clipped to 0.05..0.95 as in ``xatv_xy_setaps_event``.
    """
    if not marks:
        return np.full(norders, float(np.clip(default, 0.05, 0.95)))
    k = np.array([m.k for m in marks], dtype=float)
    f = np.array([m.frac for m in marks], dtype=float)
    if how == "auto":
        how = "mean" if len(marks) <= 2 else ("linear" if len(marks) == 3 else "quadratic")
    deg = {"mean": 0, "linear": 1, "quadratic": 2}[how]
    deg = min(deg, len(np.unique(k)) - 1)
    if deg <= 0:
        out = np.full(norders, f.mean())
    else:
        out = np.polyval(np.polyfit(k, f, deg), np.arange(norders))
    return np.clip(out, 0.05, 0.95)


def aperture_radius(size: float, units: str = "pixels", norders: int = NORDERS) -> np.ndarray:
    """Boxcar radius per order in pixels (``xatv_xy_setaps_event``).

    ``units='arcsec'``: ``size`` is the FWHM in arcsec, ``radius = size / 2.35 * 2 /
    (6 / SLITWIDTH_FIT)``; ``'pixels'``: ``size`` is the radius, clipped to 1..30.
    """
    if units.startswith("arc"):
        return float(size) / 2.35 * 2.0 / (SLIT_ARCSEC / SLITWIDTH_FIT[:norders])
    return np.full(norders, float(np.clip(size, 1.0, 30.0)))


def traces_from_fractions(frac: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """``xx[k, row] = left + frac[k] * (right - left)`` (``retx`` of ``xatv_xy``, numpy ``(norders, ny)``)."""
    frac = np.asarray(frac, dtype=float)
    return left + frac[:, None] * (right - left)


def smash_profile(img: np.ndarray, left: np.ndarray, right: np.ndarray, k: int, rows: tuple[int, int] | None = None,
                  normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Spatial profile of order ``k`` between ``rows`` (``xatv_xy_profbox``).

    Pixels are binned by ``round(xfrac * width)`` with ``width = median(right - left)``; each bin is
    the mean of its pixels. ``normalize`` (IDL): reject outliers (3 sigma low, 5 high, robust
    sigma), subtract the median of the kept bins and divide by the absolute sum of the kept bins.
    Returns ``(xfrac, profile)`` with ``xfrac = arange(width) / width``.
    """
    ny, nx = img.shape
    width = int(np.median(right[k] - left[k]))
    r0, r1 = (0, ny - 1) if rows is None else (max(int(min(rows)), 0), min(int(max(rows)), ny - 1))
    sums = np.zeros(width)
    cnt = np.zeros(width)
    for r in range(r0, r1 + 1):
        lo, hi = int(np.ceil(left[k, r])), int(np.floor(right[k, r]))
        lo, hi = max(lo, 0), min(hi, nx - 1)
        if hi <= lo:
            continue
        w = right[k, r] - left[k, r]
        cols = np.arange(lo, hi + 1)
        b = np.round((cols - left[k, r]) / w * width).astype(int)
        ok = (b >= 0) & (b < width)
        v = img[r, cols[ok]]
        good = np.isfinite(v)
        np.add.at(sums, b[ok][good], v[good])
        np.add.at(cnt, b[ok][good], 1)
    prof = sums / np.maximum(cnt, 1.0)
    if normalize and width > 3:
        med = np.median(prof)
        mad = 1.4826 * np.median(np.abs(prof - med))
        sig = mad if mad > 0 else (np.std(prof) or 1.0)
        keep = (prof - med > -3.0 * sig) & (prof - med < 5.0 * sig)
        if keep.sum() >= 2:
            tot = abs(prof[keep].sum())
            prof = (prof - np.median(prof[keep])) / (tot if tot > 0 else 1.0)
    return np.arange(width) / width, prof


class ProfileFit:
    """Fitted slit profile ``f(xfrac)`` (IDL ``prof_fitstr`` + ``x_calcfit``): a cubic least-squares
    B-spline with interior knots every ``bkspace`` in slit fraction; 0 outside 0..1."""

    def __init__(self, x: np.ndarray, y: np.ndarray, bkspace: float = 0.1):
        from scipy.interpolate import LSQUnivariateSpline
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        knots = np.arange(x[0] + bkspace, x[-1] - bkspace / 2, bkspace)
        knots = knots[(knots > x[0]) & (knots < x[-1])]
        self.bkspace = bkspace
        self.spline = LSQUnivariateSpline(x, y, knots, k=3)
        self.x0, self.x1 = float(x[0]), float(x[-1])

    def __call__(self, xfrac) -> np.ndarray:
        xfrac = np.asarray(xfrac, dtype=float)
        out = self.spline(np.clip(xfrac, self.x0, self.x1))
        out = np.where((xfrac < 0) | (xfrac > 1), 0.0, out)
        return out.astype(np.float32)


def marks_from_regions(regions, left: np.ndarray, right: np.ndarray) -> tuple[list[Mark], int]:
    """Object marks from ds9 regions (anything not drawn by us); returns ``(marks, n_outside)``."""
    marks, outside = [], 0
    for r in regions:
        if set(r.tags) & OVERLAY_TAGS or r.shape in ("text", "segment", "polygon", "ruler", "compass"):
            continue
        x, y = r.center()
        loc = locate(x, y, left, right)
        if loc is None:
            outside += 1
            continue
        marks.append(Mark(loc[0], loc[1], x, y, "ds9"))
    return marks, outside


def boxcar_answer(frac: np.ndarray, box_rad: np.ndarray, left: np.ndarray, right: np.ndarray) -> dict:
    """The ``inter`` answer of the boxcar case: ``{'xx', 'yy', 'box_rad'}`` for ``fire_findobj``."""
    ny = left.shape[1]
    return {"xx": traces_from_fractions(frac, left, right), "yy": np.arange(ny, dtype=np.float64),
            "box_rad": np.asarray(box_rad, dtype=np.float64)}


# ----------------------------------------------------------------- dialog (Qt)
def _qt():
    from PyQt6 import QtCore, QtWidgets
    return QtCore, QtWidgets


class ApertureDialog:  # factory wrapper so the module imports without Qt
    """See :func:`build_aperture_dialog`."""

    @staticmethod
    def ask(img, waveimg, tset_slits, box_rad=None, title: str = "", mode: str = "xy", display=None, parent=None):
        """Run the dialog (GUI thread). Returns the ``inter`` answer dict, or None for "automatic";
        raises :class:`~firehose_pyro.echelle.pipeline.SkipExposure` for "Skip exposure"."""
        dlg = build_aperture_dialog(img, waveimg, tset_slits, box_rad, title, mode, display, parent)
        dlg.exec()
        if dlg.outcome == "skip":
            from firehose_pyro.echelle.pipeline import SkipExposure
            raise SkipExposure("user skipped this exposure in the aperture tool")
        return dlg.answer


def build_aperture_dialog(img, waveimg, tset_slits, box_rad=None, title="", mode="xy", display=None, parent=None):
    QtCore, W = _qt()
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    from firehose_pyro.gui.display import edge_regions, merge_regions, point_regions, trace_regions

    class _Dialog(W.QDialog):
        def __init__(self):
            super().__init__(parent)
            self.setWindowTitle("fire_findobj: interactive apertures")
            self.img = np.asarray(img, dtype=np.float64)
            self.left, self.right = edges_of(tset_slits)
            self.norders, self.ny = self.left.shape
            self.display = display
            self.marks: list[Mark] = []
            self.prof_fit: ProfileFit | None = None
            self.answer = None
            self.outcome = "cancel"
            self._profiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            self._build(title, mode, box_rad)
            self.show_profile()

        # -------------------------------------------------------------- layout
        def _build(self, title, mode, box_rad):
            lay = W.QVBoxLayout(self)
            head = W.QLabel((title + "\n" if title else "") +
                            "Mark the object in one or more orders: place point regions in ds9 and press "
                            "'Get marks from ds9', put the ds9 crosshair on it and press 'Add crosshair', or "
                            "click on the profile below.  Then set the aperture and press 'Use apertures'.")
            head.setWordWrap(True)
            lay.addWidget(head)
            row = W.QHBoxLayout()
            lay.addLayout(row, 1)

            # left column: marks table + buttons
            col = W.QVBoxLayout()
            row.addLayout(col)
            self.table = W.QTableWidget(0, 3)
            self.table.setHorizontalHeaderLabels(["Order", "Slit frac", "From"])
            self.table.verticalHeader().setVisible(False)
            self.table.itemChanged.connect(self._table_edited)
            col.addWidget(self.table, 1)
            bl = W.QGridLayout()
            self.b_ds9 = W.QPushButton("Get marks from ds9")
            self.b_ds9.clicked.connect(self.marks_from_ds9)
            self.b_cross = W.QPushButton("Add crosshair")
            self.b_cross.clicked.connect(self.mark_from_crosshair)
            self.b_add = W.QPushButton("Add row")
            self.b_add.setToolTip("Type an order and slit fraction (interpolation table)")
            self.b_add.clicked.connect(lambda: self.add_mark(Mark(self._k(), 0.5, source="table")))
            self.b_del = W.QPushButton("Remove selected")
            self.b_del.clicked.connect(self.remove_selected)
            self.b_clear = W.QPushButton("Clear")
            self.b_clear.clicked.connect(self.clear_marks)
            has_ds9 = bool(getattr(display, "interactive", False))
            self.b_ds9.setEnabled(has_ds9)
            self.b_cross.setEnabled(has_ds9)
            for i, b in enumerate((self.b_ds9, self.b_cross, self.b_add, self.b_del, self.b_clear)):
                bl.addWidget(b, i // 2, i % 2)
            col.addLayout(bl)

            g = W.QGroupBox("Aperture")
            gl = W.QFormLayout(g)
            self.center_how = W.QComboBox()
            self.center_how.addItems(["auto", "mean", "linear", "quadratic"])
            self.center_how.setToolTip("Slit fraction vs order from the marks (IDL: 1 mark = it, 2 = mean, 3 = line,"
                                       " more = fit)")
            gl.addRow("Center vs order:", self.center_how)
            self.center = W.QDoubleSpinBox()
            self.center.setRange(0.05, 0.95)
            self.center.setSingleStep(0.01)
            self.center.setDecimals(3)
            self.center.setValue(0.5)
            gl.addRow("Center if no marks (slit frac):", self.center)
            self.size = W.QDoubleSpinBox()
            self.size.setRange(0.1, 30.0)
            self.size.setDecimals(2)
            self.units = W.QComboBox()
            self.units.addItems(["Pixels (Radius)", "Arcsec (FWHM)"])
            br = np.atleast_1d(np.asarray(box_rad, dtype=float)) if box_rad is not None else np.array([0.0])
            self.size.setValue(float(br[0]) if br[0] >= 1 else 10.0)
            sz = W.QHBoxLayout()
            sz.addWidget(self.size)
            sz.addWidget(self.units)
            gl.addRow("Aperture size:", sz)
            col.addWidget(g)

            # right column: profile plot
            rc = W.QVBoxLayout()
            row.addLayout(rc, 2)
            pr = W.QHBoxLayout()
            pr.addWidget(W.QLabel("Order"))
            self.order_box = W.QSpinBox()
            self.order_box.setRange(TOP_ORDER - self.norders + 1, TOP_ORDER)
            self.order_box.setValue(TOP_ORDER - self.norders // 2)
            self.order_box.valueChanged.connect(lambda _v: self.show_profile())
            pr.addWidget(self.order_box)
            pr.addWidget(W.QLabel("Rows"))
            self.row0 = W.QSpinBox()
            self.row1 = W.QSpinBox()
            for s, v in ((self.row0, 0), (self.row1, self.ny - 1)):
                s.setRange(0, self.ny - 1)
                s.setValue(v)
                s.valueChanged.connect(lambda _v: self.show_profile())
                pr.addWidget(s)
            pr.addStretch(1)
            rc.addLayout(pr)
            self.fig = Figure(figsize=(6, 3.5))
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.ax = self.fig.add_subplot(111)
            self.canvas.mpl_connect("button_press_event", self._plot_click)
            rc.addWidget(self.canvas, 1)

            g2 = W.QGroupBox("Profile fit (B/T + x1dfit BSPLIN)")
            g2l = W.QHBoxLayout(g2)
            g2l.addWidget(W.QLabel("Knot spacing"))
            self.bkspace = W.QDoubleSpinBox()
            self.bkspace.setRange(0.02, 0.5)
            self.bkspace.setSingleStep(0.01)
            self.bkspace.setValue(0.1)
            g2l.addWidget(self.bkspace)
            self.b_fit = W.QPushButton("Fit profile")
            self.b_fit.clicked.connect(self.fit_profile)
            g2l.addWidget(self.b_fit)
            self.use_fit = W.QCheckBox("Extract with fitted profile")
            self.use_fit.setEnabled(False)
            g2l.addWidget(self.use_fit)
            g2l.addStretch(1)
            rc.addWidget(g2)

            self.status = W.QLabel("")
            lay.addWidget(self.status)
            bb = W.QHBoxLayout()
            self.b_show = W.QPushButton("Show in ds9")
            self.b_show.setEnabled(has_ds9)
            self.b_show.clicked.connect(self.show_in_ds9)
            self.b_ok = W.QPushButton("Use apertures")
            self.b_ok.setDefault(True)
            self.b_ok.clicked.connect(self.accept_apertures)
            self.b_auto = W.QPushButton("Automatic finding")
            self.b_auto.clicked.connect(self.use_automatic)
            self.b_skip = W.QPushButton("Skip exposure")
            self.b_skip.clicked.connect(self.skip)
            for b in (self.b_show, self.b_auto, self.b_skip):
                bb.addWidget(b)
            bb.addStretch(1)
            bb.addWidget(self.b_ok)
            lay.addLayout(bb)
            if mode == "proftable":
                self.status.setText("Interpolation table: add rows (order, slit fraction) or mark the object in "
                                    "several orders; the centre is fitted against order.")
            self.resize(1000, 620)

        def _k(self) -> int:
            return TOP_ORDER - self.order_box.value()

        # -------------------------------------------------------------- marks
        def add_mark(self, m: Mark) -> None:
            self.marks.append(m)
            self._refresh_table()

        def clear_marks(self) -> None:
            self.marks = []
            self._refresh_table()

        def remove_selected(self) -> None:
            rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
            for r in rows:
                if r < len(self.marks):
                    del self.marks[r]
            self._refresh_table()

        def _refresh_table(self) -> None:
            self.table.blockSignals(True)
            self.table.setRowCount(len(self.marks))
            for i, m in enumerate(self.marks):
                for j, v in enumerate((str(m.order), f"{m.frac:.3f}", m.source)):
                    it = W.QTableWidgetItem(v)
                    if j == 2:
                        it.setFlags(it.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                    self.table.setItem(i, j, it)
            self.table.blockSignals(False)
            self.show_profile()

        def _table_edited(self, item) -> None:
            i = item.row()
            if i >= len(self.marks):
                return
            try:
                if item.column() == 0:
                    o = int(item.text())
                    if TOP_ORDER - self.norders < o <= TOP_ORDER:
                        self.marks[i].k = TOP_ORDER - o
                elif item.column() == 1:
                    self.marks[i].frac = float(np.clip(float(item.text()), 0.0, 1.0))
            except ValueError:
                pass
            self._refresh_table()

        def marks_from_ds9(self) -> None:
            regs = self.display.get_regions()
            marks, outside = marks_from_regions(regs, self.left, self.right)
            self.marks = [m for m in self.marks if m.source != "ds9"] + marks
            self.status.setText(f"{len(marks)} mark(s) read from ds9" +
                                (f"; {outside} outside the orders ignored" if outside else ""))
            self._refresh_table()

        def mark_from_crosshair(self) -> None:
            xy = self.display.crosshair()
            loc = None if xy is None else locate(xy[0], xy[1], self.left, self.right)
            if loc is None:
                self.status.setText("The ds9 crosshair is not inside an order (ds9: Edit > Crosshair, click the "
                                    "object).")
                return
            self.add_mark(Mark(loc[0], loc[1], xy[0], xy[1], "crosshair"))

        def _plot_click(self, ev) -> None:
            if ev.inaxes is not self.ax or ev.xdata is None:
                return
            self.add_mark(Mark(self._k(), float(np.clip(ev.xdata, 0.0, 1.0)), source="plot"))

        # -------------------------------------------------------------- profile
        def profile(self, k: int):
            rows = (self.row0.value(), self.row1.value())
            key = (k, rows)
            if key not in self._profiles:
                self._profiles[key] = smash_profile(self.img, self.left, self.right, k, rows)
            return self._profiles[key]

        def show_profile(self) -> None:
            k = self._k()
            x, p = self.profile(k)
            ax = self.ax
            ax.clear()
            ax.plot(x, p, drawstyle="steps-mid", color="0.2", lw=1)
            frac = self.center_fractions()
            rad = self.radii()
            width = np.median(self.right[k] - self.left[k])
            ax.axvline(frac[k], color="tab:blue", lw=1.5)
            ax.axvspan(frac[k] - rad[k] / width, frac[k] + rad[k] / width, color="tab:blue", alpha=0.15)
            for m in self.marks:
                if m.k == k:
                    ax.axvline(m.frac, color="tab:red", ls="--", lw=1)
            if self.prof_fit is not None:
                xx = np.linspace(0, 1, 300)
                ax.plot(xx, self.prof_fit(xx), color="tab:orange", lw=1.5)
            ax.set_xlim(0, 1)
            ax.set_xlabel("slit fraction")
            ax.set_ylabel("normalized flux")
            ax.set_title(f"Order {TOP_ORDER - k}: spatial profile (click to mark)")
            self.fig.tight_layout()
            self.canvas.draw_idle()

        def fit_profile(self) -> None:
            x, p = self.profile(self._k())
            try:
                self.prof_fit = ProfileFit(x, p, self.bkspace.value())
            except Exception as e:  # noqa: BLE001 - shown to the user
                self.status.setText(f"Profile fit failed: {e}")
                return
            self.use_fit.setEnabled(True)
            self.use_fit.setChecked(True)
            self.status.setText(f"Profile fitted on order {self.order_box.value()}, rows "
                                f"{self.row0.value()}-{self.row1.value()}")
            self.show_profile()

        # -------------------------------------------------------------- result
        def center_fractions(self) -> np.ndarray:
            return fit_center(self.marks, self.center_how.currentText(), self.center.value(), self.norders)

        def radii(self) -> np.ndarray:
            units = "arcsec" if self.units.currentIndex() == 1 else "pixels"
            return aperture_radius(self.size.value(), units, self.norders)

        def current_answer(self) -> dict:
            if self.use_fit.isChecked() and self.prof_fit is not None:
                return {"prof_fit": self.prof_fit}
            return boxcar_answer(self.center_fractions(), self.radii(), self.left, self.right)

        def show_in_ds9(self) -> None:
            if self.display is None:
                return
            ans = boxcar_answer(self.center_fractions(), self.radii(), self.left, self.right)
            rad = np.repeat(ans["box_rad"][:, None], 2, axis=1)
            texts = [edge_regions(self.left, self.right, step=32), trace_regions(ans["xx"], rad, step=32)]
            for src, tag in (("ds9", None), ("crosshair", "mark")):     # ds9 marks stay readable as marks
                marks = [m for m in self.marks if np.isfinite(m.x) and m.source == src]
                if marks:
                    texts.append(point_regions([m.x for m in marks], [m.y for m in marks], color="magenta",
                                               shape="cross", tag=tag))
            self.display.regions(merge_regions(*texts))

        def accept_apertures(self) -> None:
            self.answer = self.current_answer()
            self.outcome = "ok"
            self.accept()

        def use_automatic(self) -> None:
            self.answer = None
            self.outcome = "auto"
            self.accept()

        def skip(self) -> None:
            self.answer = None
            self.outcome = "skip"
            self.reject()

    return _Dialog()


def make_findobj_inter(display=None, parent=None, bridge=None, limits: tuple[float, float] = (-100.0, 100.0)):
    """The ``PipelineCallbacks.findobj_inter`` callable for the GUI.

    Called on the worker thread as ``f(img, waveimg, tset, box_rad, title, mode)``: shows the
    sky-subtracted frame in ds9 (``xatv_xy, img_minsky, min=-100, max=100``) with the order
    edges, then runs :class:`ApertureDialog` on the GUI thread through ``bridge``.
    """
    def inter(img, waveimg, tset_slits, box_rad, title, mode="xy"):
        if display is not None and getattr(display, "interactive", False):
            left, right = edges_of(tset_slits)
            from firehose_pyro.gui.display import edge_regions
            display.show_image(img, title=title or "fire_findobj: interactive", limits=limits, mode=None)
            display.regions(edge_regions(left, right, step=32))
            display.set_mode("region")
        call = bridge.call if bridge is not None else (lambda fn, *a, **k: fn(*a, **k))
        return call(ApertureDialog.ask, img, waveimg, tset_slits, box_rad, title, mode, display, parent)
    return inter
