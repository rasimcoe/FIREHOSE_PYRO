"""Qt port of ``Spextool/pro/xscalelines.pro`` (the "Scale Lines" window of xtellcor).

Layout (IDL widget, top to bottom): Cancel, message line, a row with ``Vshift (km/s) :`` and
``Reset Control Points``, plot window 1 (scale factor vs wavelength with the control points),
a row with ``Spectrum:`` (Telluric / Object), ``Order:`` and ``Atmosphere``, plot window 2 (the
telluric spectrum ``1/tellcor``, or the object times the correction, with the H I lines labelled),
the ``X Min / X Max / Y Min / Y Max`` fields and Accept.

Numerics: control points and the tension-10 spline from
:mod:`firehose_pyro.telluric.scalelines`, the correction from
:func:`firehose_pyro.telluric.tellspec.telluric` (``xscalelines_maketelluric``), the ``e`` estimate
from :func:`~firehose_pyro.telluric.scalelines.estimate_scale` and the ``f`` cut regions from
:func:`~firehose_pyro.telluric.scalelines.apply_cutreg`. The panel returns a
:class:`~firehose_pyro.telluric.scalelines.ScaleLines` (control points, cut regions, vshift).

Deviations from IDL: a ``Point:``/``Scale:`` row edits the selected control point numerically
(IDL: drag only); ``i`` zooms in (IDL had only ``o``); the Throughputs toggle (SpeX ShortXD only)
is omitted; switching to the Object spectrum sets the y range from the 0.5/99.5% points
(IDL: min/max, dominated by hot pixels); cut regions are shaded.
"""
from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from firehose_pyro.telluric._numerics import interpspec, tabinv
from firehose_pyro.telluric.scalelines import (
    ScaleLines,
    apply_cutreg,
    estimate_scale,
    initial_control_points,
    make_scale,
)
from firehose_pyro.telluric.tellspec import telluric

from ._plotbase import COLORS, IdlPlotDialog, float_spin, labeled_field, make_canvas

HELP = """xscalelines: adjust the strength of the Vega H I lines order by order.

Upper window: the scale factor (EW of the A0 V lines / Vega lines) along the order,
a tension spline through the control points (green stars, one at each order end
and one at every H I line). Press the left button on a control point and drag it
up or down; the telluric spectrum is rebuilt on release. The Point/Scale row edits
the selected point numerically.

Lower window: the telluric spectrum (1/correction) or the object spectrum times the
correction ("Spectrum:" radio), H I lines dotted. Keys (pointer in a plot):
  e  estimate the scale: click both sides of an H I line (lower window); the control
     points inside are set so the line divides out
  f  fix: click the two ends of a region; the correction is interpolated linearly
     across it (cut region)
  u  undo the last cut region of this order
  x  x zoom    y  y zoom    z  box zoom (two clicks, lower window)
  i / o  zoom in / out     w  reset the ranges     c  clear the cursor mode
"Vshift (km/s)": Vega velocity (Enter to apply). "Reset Control Points": back to the
initial scale for this order. The X/Y Min/Max fields set the ranges (Enter)."""


class XscalelinesPanel(IdlPlotDialog):
    """``xscalelines``: ``scalelines()`` after ``exec() == Accepted``."""

    HELP = HELP
    linked_x = True

    def __init__(self, std, obj, bmag: float, vmag: float, kernels, initscale: float, vshift: float, vega,
                 hlines, hnames, atrans=None, scalelines: ScaleLines | None = None, parent=None):
        super().__init__("Xscalelines", parent)
        self.std, self.obj = std, obj
        self.stdmag, self.stdbmv = float(vmag), float(bmag) - float(vmag)
        self.kernels = kernels
        self.initscale = float(initscale)
        self.vega = vega
        self.hlines = np.asarray(hlines, dtype=np.float64)
        self.hnames = list(hnames)
        self.awave, self.atrans = (None, None) if atrans is None else (np.asarray(atrans[0]), np.asarray(atrans[1]))
        waves = [std.spec[i, 0].astype(np.float64) for i in range(std.norders)]
        if scalelines is None:
            scalelines = ScaleLines(initial_control_points(waves, self.hlines, self.initscale),
                                    [[] for _ in waves], float(vshift))
        self.cpoints = [np.array(c, dtype=np.float64) for c in scalelines.cpoints]
        self.cutreg = [list(c) for c in (scalelines.cutreg or [[] for _ in waves])]
        self.vshift = float(scalelines.vshift)
        self.stdidx = 0
        self.spectype = "Telluric"
        self.plotatmos = True
        self.modcpt = -1
        self.selcpt = -1
        self.ereg: list[float] = []
        self.yrange1 = [0.0, 1.0]
        self._build()
        self.update_order(0)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        top.addWidget(cancel)
        top.addStretch(1)
        top.addWidget(self.help_button())
        lay.addLayout(top)
        lay.addWidget(self.message)

        row = QHBoxLayout()
        w, self.vshift_fld = labeled_field("Vshift (km/s) :", f"{self.vshift:g}", 80)
        self.vshift_fld.returnPressed.connect(self.on_vshift)
        row.addWidget(w)
        b = QPushButton("Reset Control Points")
        b.clicked.connect(self.reset_control_points)
        row.addWidget(b)
        row.addSpacing(20)
        row.addWidget(QLabel("Point:"))
        self.point_dl = QComboBox()
        self.point_dl.currentIndexChanged.connect(self.on_point_selected)
        row.addWidget(self.point_dl)
        row.addWidget(QLabel("Scale:"))
        self.scale_spin = float_spin(-100.0, 100.0, 0.01, 4, self.initscale)
        self.scale_spin.valueChanged.connect(self.on_scale_edited)
        row.addWidget(self.scale_spin)
        row.addStretch(1)
        lay.addLayout(row)

        self.canvas1, (ax1,) = make_canvas(770, 170)
        self.add_window("scale", ax1, self.canvas1)
        lay.addWidget(self.canvas1, 2)

        row = QHBoxLayout()
        row.addWidget(QLabel("Spectrum:"))
        self.rb_tel = QRadioButton("Telluric")
        self.rb_obj = QRadioButton("Object")
        self.rb_tel.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.rb_tel, 0)
        grp.addButton(self.rb_obj, 1)
        grp.idClicked.connect(lambda i: self.set_spectype("Object" if i == 1 else "Telluric"))
        row.addWidget(self.rb_tel)
        row.addWidget(self.rb_obj)
        row.addSpacing(20)
        row.addWidget(QLabel("Order:"))
        self.order_dl = QComboBox()
        self.order_dl.addItems([f"{int(o):02d}" for o in self.std.orders])
        self.order_dl.currentIndexChanged.connect(self.update_order)
        row.addWidget(self.order_dl)
        self.atmos_cb = QCheckBox("Atmosphere")
        self.atmos_cb.setChecked(True)
        self.atmos_cb.toggled.connect(self.on_atmos)
        row.addWidget(self.atmos_cb)
        row.addStretch(1)
        lay.addLayout(row)

        self.canvas2, (ax2,) = make_canvas(770, 280)
        self.win_spec = self.add_window("spec", ax2, self.canvas2)
        self.ax_atmos = ax2.twinx()
        self.win_spec.twins = [self.ax_atmos]
        lay.addWidget(self.canvas2, 3)
        self.active = "spec"

        row = QHBoxLayout()
        self.minmax = {}
        for key in ("X Min", "X Max", "Y Min", "Y Max"):
            w, f = labeled_field(key + ":", "", 100)
            f.returnPressed.connect(lambda k=key: self.on_minmax(k))
            self.minmax[key] = f
            row.addWidget(w)
        lay.addLayout(row)

        acc = QPushButton("Accept")
        acc.clicked.connect(self.accept)
        lay.addWidget(acc)

    # ------------------------------------------------------------------ numerics (IDL procedures)
    def std_wave(self):
        return self.std.spec[self.stdidx, 0].astype(np.float64)

    def makescale(self) -> None:
        """``xscalelines_makescale``: tension spline through this order's control points."""
        self.scalespec = make_scale(self.cpoints[self.stdidx], self.std_wave())

    def maketelluric(self) -> None:
        """``xscalelines_maketelluric``: correction of this order, then the cut regions (no error)."""
        i = self.stdidx
        w = self.std_wave()
        tc, _, _ = telluric(w, self.std.spec[i, 1], self.std.spec[i, 2], self.stdmag, self.stdbmv,
                            self.kernels[i], self.scalespec, self.vega, self.vshift)
        if self.cutreg[i]:
            tc = apply_cutreg(w, tc, self.cutreg[i])
        self.tellspec = np.asarray(tc, dtype=np.float64)

    def makespec(self) -> None:
        """``xscalelines_makespec``: ``1/tellcor`` or object * correction (same order index)."""
        if self.spectype == "Telluric":
            with np.errstate(divide="ignore", invalid="ignore"):
                self.spec = (self.std_wave(), 1.0 / self.tellspec)
        else:
            ow = self.obj.spec[self.stdidx, 0]
            t, _ = interpspec(self.std_wave(), self.tellspec, ow)
            self.spec = (ow.astype(np.float64), self.obj.spec[self.stdidx, 1] * t)

    def getminmax(self) -> None:
        """``xscalelines_getminmax``: x = order range, y = [0, 99.9th percentile]."""
        wave, s = self.spec
        s = np.sort(s[np.isfinite(s)])
        mx = float(s[int(s.size * 0.999)]) if s.size else 1.0
        self.win_spec.set_abs([float(np.nanmin(wave)), float(np.nanmax(wave))], [0.0, mx])
        self.windows["scale"].set_abs(self.win_spec.xrange)

    def scalelines(self) -> ScaleLines:
        return ScaleLines([c.copy() for c in self.cpoints], [list(c) for c in self.cutreg], self.vshift)

    # ------------------------------------------------------------------ events
    def update_order(self, idx: int) -> None:
        """``'Order'``: new order index."""
        self.stdidx = int(idx)
        if self.order_dl.currentIndex() != self.stdidx:
            self.order_dl.blockSignals(True)
            self.order_dl.setCurrentIndex(self.stdidx)
            self.order_dl.blockSignals(False)
        self.modcpt = -1
        self.makescale()
        self.maketelluric()
        self.makespec()
        self.getminmax()
        self._fill_points()
        self.redraw()

    def recompute(self) -> None:
        self.makescale()
        self.maketelluric()
        self.makespec()
        self.redraw()

    def reset_control_points(self) -> None:
        self.cpoints[self.stdidx][1, :] = self.initscale
        self._fill_points()
        self.recompute()

    def set_spectype(self, spectype: str) -> None:
        self.spectype = spectype
        (self.rb_obj if spectype == "Object" else self.rb_tel).setChecked(True)
        xr = list(self.win_spec.xrange)
        self.makespec()
        self.getminmax()
        for w in self.windows.values():
            w.xrange = list(xr)
        wave, s = self.spec
        z = (wave > xr[0]) & (wave < xr[1]) & np.isfinite(s)
        if z.any():     # IDL: min/max in the x range; 0.5/99.5% points here (single hot pixels dominated)
            lo, hi = np.percentile(s[z], [0.5, 99.5])
            pad = 0.05 * (hi - lo)
            self.win_spec.yrange = [float(lo - pad), float(hi + pad)]
        self.redraw()

    def on_atmos(self, on: bool) -> None:
        self.plotatmos = bool(on)
        self.redraw()

    def on_vshift(self) -> None:
        try:
            self.set_vshift(float(self.vshift_fld.text()))
        except ValueError:
            self.vshift_fld.setText(f"{self.vshift:g}")

    def set_vshift(self, v: float) -> None:
        self.vshift = float(v)
        self.vshift_fld.setText(f"{self.vshift:g}")
        self.maketelluric()
        self.makespec()
        self.redraw()

    def on_minmax(self, key: str) -> None:
        """``xscalelines_minmaxevent`` (``crange``: min must stay below max)."""
        try:
            v = float(self.minmax[key].text())
        except ValueError:
            self.redraw()
            return
        w = self.win_spec
        if key == "X Min" and v < w.xrange[1]:
            for ww in self.windows.values():
                ww.xrange[0] = v
        elif key == "X Max" and v > w.xrange[0]:
            for ww in self.windows.values():
                ww.xrange[1] = v
        elif key == "Y Min" and v < w.yrange[1]:
            w.yrange[0] = v
        elif key == "Y Max" and v > w.yrange[0]:
            w.yrange[1] = v
        self.redraw()

    def _fill_points(self) -> None:
        cp = self.cpoints[self.stdidx]
        self.point_dl.blockSignals(True)
        self.point_dl.clear()
        for k in range(cp.shape[1]):
            name = ""
            near = np.flatnonzero(np.abs(self.hlines - cp[0, k]) < 1e-6)
            if near.size:
                name = " " + self.hnames[near[0]].strip()
            self.point_dl.addItem(f"{k}: {cp[0, k]:.5f}{name}")
        self.point_dl.blockSignals(False)
        self.selcpt = min(max(self.selcpt, 0), cp.shape[1] - 1)
        self.point_dl.setCurrentIndex(self.selcpt)
        self._sync_spin()

    def _sync_spin(self) -> None:
        cp = self.cpoints[self.stdidx]
        self.scale_spin.blockSignals(True)
        self.scale_spin.setValue(float(cp[1, self.selcpt]))
        self.scale_spin.blockSignals(False)

    def on_point_selected(self, k: int) -> None:
        if k >= 0:
            self.selcpt = k
            self._sync_spin()
            self.redraw()

    def on_scale_edited(self, v: float) -> None:
        self.set_control_point(self.selcpt, v)

    def set_control_point(self, k: int, value: float) -> None:
        """Set control point ``k`` of the current order to ``value`` and rebuild (drag + release)."""
        self.cpoints[self.stdidx][1, k] = float(value)
        self.selcpt = k
        self._sync_spin()
        self.recompute()

    def panel_key(self, ch: str) -> bool:
        if ch == "e":
            self.mode, self.ereg = "Estimate Scale", []
        elif ch == "f":
            self.mode, self.reg = "Fix", []
        elif ch == "u":
            self.undo_cut()
        elif ch == "c":
            self.mode, self.reg, self.ereg = "None", [], []
            self.redraw()
        else:
            return False
        return True

    def undo_cut(self) -> None:
        """``xscalelines_undocut``: drop the last cut region of this order."""
        if self.cutreg[self.stdidx]:
            self.cutreg[self.stdidx].pop()
        self.maketelluric()
        self.makespec()
        self.redraw()

    def add_cut(self, x0: float, x1: float) -> None:
        self.cutreg[self.stdidx].append(tuple(sorted([float(x0), float(x1)])))
        self.maketelluric()
        self.makespec()
        self.redraw()

    def estimate(self, x0: float, x1: float) -> None:
        """``xscalelines_estimatescale`` on ``[x0, x1]``."""
        ereg = sorted([float(x0), float(x1)])
        i = self.stdidx
        try:
            self.cpoints[i] = estimate_scale(self.cpoints[i], self.std_wave(), self.std.spec[i, 1], self.tellspec,
                                             ereg, self.hlines, self.kernels[i], self.vega, self.stdmag,
                                             self.stdbmv, self.vshift)
        except Exception as e:  # noqa: BLE001 - a failed Lorentzian fit leaves the points alone
            self.message.setText(f"Estimate failed: {e}")
        self._fill_points()
        self.recompute()

    def zoomable(self, win: str) -> bool:
        return win == "spec"

    def panel_click(self, win: str, x: float, y: float) -> bool:
        if win != "spec":
            return False
        if self.mode == "Estimate Scale":
            if not self.ereg:
                self.ereg = [x]
                self.redraw()
            else:
                x0 = self.ereg[0]
                self.ereg = []
                self.mode = "None"
                self.estimate(x0, x)
            return True
        if self.mode == "Fix":
            if not self.reg:
                self.reg = [(x, y)]
                self.redraw()
            else:
                x0 = self.reg[0][0]
                self.reg = []
                self.mode = "None"
                self.add_cut(x0, x)
            return True
        return False

    def _which_point(self, x: float) -> int:
        """``xscalelines_whichpoint``: last control point within 0.5% of the x range."""
        del_ = self.win_spec.xrange[1] - self.win_spec.xrange[0]
        idx = -1
        for k, cx in enumerate(self.cpoints[self.stdidx][0]):
            if cx - del_ * 0.005 < x < cx + del_ * 0.005:
                idx = k
        return idx

    def panel_press(self, win: str, x: float, y: float) -> bool:
        if win != "scale":
            return False
        self.modcpt = self._which_point(x)
        if self.modcpt >= 0:
            self.selcpt = self.modcpt
            self.point_dl.setCurrentIndex(self.selcpt)
        return self.modcpt >= 0

    def panel_drag(self, win: str, x: float, y: float) -> bool:
        if self.modcpt < 0:
            return False
        self.cpoints[self.stdidx][1, self.modcpt] = float(y)
        self.makescale()
        self._sync_spin()
        self.redraw_scale()
        return True

    def panel_release(self, win: str, x: float, y: float) -> bool:
        if self.modcpt < 0:
            return False
        self.modcpt = -1
        self.maketelluric()
        self.makespec()
        self.redraw()
        return True

    def cursor_text(self, win: str, x: float, y: float) -> str:
        wave, s = self.spec
        i = int(np.clip(np.round(tabinv(wave, np.array([x]))[0]), 0, wave.size - 1))
        txt = f"Cursor X: {x:.6g}, Y: {y:.6g}   "
        if win == "scale":
            return txt + f"Scale X: {wave[i]:.6g}, Scale Y: {self.scalespec[i]:.6g}"
        return txt + f"Spectrum X: {wave[i]:.6g}, Y: {s[i]:.6g}, Scale: {self.scalespec[i]:.6g}"

    # ------------------------------------------------------------------ drawing
    def redraw(self, which=None) -> None:
        self.redraw_scale()
        self.redraw_spec()
        w = self.win_spec
        for key, v in zip(("X Min", "X Max", "Y Min", "Y Max"), (*w.xrange, *w.yrange), strict=True):
            self.minmax[key].setText(f"{v:.6g}")

    def redraw_scale(self) -> None:
        """``xscalelines_plotscale``."""
        win = self.windows["scale"]
        ax = win.ax
        ax.clear()
        wave = self.std_wave()
        if self.modcpt == -1:
            mn, mx = float(np.nanmin(self.scalespec)), float(np.nanmax(self.scalespec))
            d = (mx - mn) * 0.3
            if d < 1e-2:
                d = 0.5
            self.yrange1 = [mn - d, mx + d]
        win.yrange = list(self.yrange1)
        ax.plot(wave, self.scalespec, color=COLORS["data"], drawstyle="steps-mid", lw=0.9)
        cp = self.cpoints[self.stdidx]
        inr = (cp[0] >= win.xrange[0]) & (cp[0] <= win.xrange[1])
        ax.plot(cp[0, inr], cp[1, inr], "*", color=COLORS["green"], ms=10)
        if 0 <= self.selcpt < cp.shape[1]:
            ax.plot([cp[0, self.selcpt]], [cp[1, self.selcpt]], "o", mfc="none", color=COLORS["red"], ms=12)
        ax.set_ylabel("Scale Factor")
        ax.set_title(f"Order {int(self.std.orders[self.stdidx]):02d}   [mode: {self.mode}]", fontsize=9, loc="left")
        win.apply()
        self.canvas1.draw_idle()

    def redraw_spec(self) -> None:
        """``xscalelines_plotspec``."""
        w = self.win_spec
        ax, axa = w.ax, self.ax_atmos
        ax.clear()
        axa.clear()
        if self.plotatmos and self.awave is not None:
            z = (self.awave < w.absxrange[1]) & (self.awave > w.absxrange[0])
            axa.plot(self.awave[z], self.atrans[z], color=COLORS["atmos"], drawstyle="steps-mid", lw=0.8)
            axa.set_ylim(0, 1)
        else:
            axa.set_yticks([])
        ax.set_zorder(axa.get_zorder() + 1)
        ax.patch.set_visible(False)
        wave, s = self.spec
        ax.plot(wave, s, color=COLORS["data"], drawstyle="steps-mid", lw=0.8)
        w.apply()
        ytop = w.yrange[1]
        z = np.flatnonzero((self.hlines < w.xrange[1]) & (self.hlines > w.xrange[0]))
        for k in z:
            h = self.hlines[k]
            i = int(np.clip(tabinv(wave, np.array([h]))[0], 0, wave.size - 1))
            ax.plot([h, h], [s[i] if np.isfinite(s[i]) else ytop, ytop], color=COLORS["green"], ls=":", lw=2)
            ax.text(h, ytop, " " + self.hnames[k].strip(), rotation=90, va="top", ha="right", color=COLORS["green"],
                    fontsize=8, clip_on=True)
        for a, b in self.cutreg[self.stdidx]:
            ax.axvspan(a, b, color=COLORS["region"], alpha=0.15, lw=0)
        marks = [r[0] for r in self.reg] + list(self.ereg)
        for m in marks:
            ax.axvline(m, color=COLORS["region"], ls="--", lw=1)
        ax.set_xlabel("microns")
        ax.set_ylabel("Arbitrary Flux" if self.spectype == "Object" else "counts")
        self.canvas2.draw_idle()
