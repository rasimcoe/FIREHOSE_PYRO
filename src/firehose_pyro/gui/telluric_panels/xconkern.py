"""Qt port of ``Spextool/pro/xconkern.pro`` (the "Construct Kernel" window of xtellcor).

Layout (IDL ``xconkern`` widget, top to bottom): Cancel, message line, ``Window:`` radio
(Spectrum / Normalized Spectrum) with the per-window controls (``Fit Degree`` droplist 1-15,
default 6, ``Fit Continuum``, ``Clear``; or the line-region ``Clear``), plot window 1, a row with
``Construct Kernel`` and ``Retry``, plot window 2 (``vegaconv``'s result plot) and Accept.

The numerics are the headless :func:`firehose_pyro.telluric.kernel.normalize_spectrum` and
:func:`~firehose_pyro.telluric.kernel.xconkern`; the panel returns a
:class:`~firehose_pyro.telluric.xtellcor.KernelChoice` (recorded in the tellspec header by the
writer) and the :class:`~firehose_pyro.telluric.kernel.KernelResult`.

Deviations from IDL (documented in ``HELP`` too):

* the normalised-window y range is computed from ``nflux - 1`` over the continuum-fit span
  (IDL computed it from ``nflux`` over the whole order but plots ``nflux - 1``, so its initial
  range missed the data);
* the kernel window shows a placeholder until a kernel is built;
* ``i``/``o`` zoom the x range when no zoom mode is active (IDL: no-op);
* a ``KernelChoice`` passed in (e.g. recorded in an existing tellspec header) pre-fills the
  regions and degree and runs Fit Continuum + Construct Kernel once (IDL started empty).
"""
from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from firehose_pyro.telluric._numerics import tabinv
from firehose_pyro.telluric.kernel import KernelResult, normalize_spectrum, xconkern
from firehose_pyro.telluric.xtellcor import KernelChoice

from ._plotbase import COLORS, IdlPlotDialog, make_canvas, robust_yrange

HELP = """xconkern: construct the convolution kernel from one H I line of the A0 V star.

1. Window "Spectrum": press 'n', then click the two ends of each continuum region
   (repeat for more regions). Choose the Fit Degree and press "Fit Continuum".
2. Window "Normalized Spectrum": press 's' and click the two ends of the line region.
3. Press "Construct Kernel" (or "Retry" to refit the continuum and rebuild).
   The lower window shows the A0 V line (black), Vega (red), the convolved Vega
   model (green) and the residuals (blue); +-1% dotted.
4. "Accept" returns the kernel (the choices are recorded in the tellspec header).

Keys (pointer in the plot):
  n  select continuum regions (Spectrum window; two clicks per region)
  s  select the line region (Normalized window; two clicks)
  m  modify: press on a region edge, release where it should go
  x  x zoom (two clicks)    y  y zoom (two clicks)    z  box zoom (two clicks)
  i / o  zoom in / out about the centre (x if no zoom mode is active)
  w  reset the ranges        c  clear the cursor mode
Mouse: left button only. Clicks act on release (as in IDL)."""


class XconkernPanel(IdlPlotDialog):
    """``xconkern``: returns ``choice()`` / ``kres`` (the KernelResult) after ``exec() == Accepted``."""

    HELP = HELP

    def __init__(self, wave, flux, vega, atrans=None, order: int | None = None,
                 choice: KernelChoice | None = None, xtitle: str = "microns", ytitle: str = "counts",
                 parent=None):
        super().__init__("Xconkern" + (f" (order {order})" if order is not None else ""), parent)
        self.wave = np.asarray(wave, dtype=np.float64)
        self.flux = np.asarray(flux, dtype=np.float64)
        self.vega = vega
        self.awave, self.atrans = (None, None) if atrans is None else (np.asarray(atrans[0]), np.asarray(atrans[1]))
        self.order = order
        self.xtitle, self.ytitle = xtitle, ytitle
        self.normreg: list[list[float]] = []
        self.linereg = [np.nan, np.nan]
        self.degree = 6
        self.coeffs = None
        self.nflux = self.flux.copy()
        self.plotnormfit = False
        self.plotnormspec = False
        self.modnormreg = False
        self.modlinereg = False
        self.fit_normreg: list[tuple[float, float]] = []
        self.fit_degree = 6
        self.kres: KernelResult | None = None
        self.activewin = 1
        self._build()
        good = self.wave[self.wave > 0]
        self.win1.set_abs([good.min(), good.max()], robust_yrange(self.flux[self.wave > 0]))
        self.win2_ranges = None        # (xrange, yrange, absxrange, absyrange) of the normalised window
        if choice is not None:
            self.prefill(choice)
        self.redraw()
        self.redraw_kernel()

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
        row.addWidget(QLabel("Window:"))
        self.rb_spec = QRadioButton("Spectrum")
        self.rb_norm = QRadioButton("Normalized Spectrum")
        self.rb_spec.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.rb_spec, 1)
        grp.addButton(self.rb_norm, 2)
        grp.idClicked.connect(self.set_window)
        row.addWidget(self.rb_spec)
        row.addWidget(self.rb_norm)
        self.stack = QStackedWidget()
        norminfo = QWidget()
        nl = QHBoxLayout(norminfo)
        nl.setContentsMargins(0, 0, 0, 0)
        nl.addWidget(QLabel("Fit Degree:"))
        self.degree_dl = QComboBox()
        self.degree_dl.addItems([str(i) for i in range(1, 16)])
        self.degree_dl.setCurrentIndex(5)
        self.degree_dl.currentIndexChanged.connect(lambda i: setattr(self, "degree", i + 1))
        nl.addWidget(self.degree_dl)
        b = QPushButton("Fit Continuum")
        b.clicked.connect(self.fit_continuum)
        nl.addWidget(b)
        b = QPushButton("Clear")
        b.clicked.connect(self.clear_normalization)
        nl.addWidget(b)
        lineinfo = QWidget()
        ll = QHBoxLayout(lineinfo)
        ll.setContentsMargins(0, 0, 0, 0)
        b = QPushButton("Clear")
        b.clicked.connect(self.clear_line_region)
        ll.addWidget(b)
        ll.addStretch(1)
        self.stack.addWidget(norminfo)
        self.stack.addWidget(lineinfo)
        row.addWidget(self.stack)
        row.addStretch(1)
        lay.addLayout(row)

        self.canvas1, (ax1,) = make_canvas(750, 260)
        self.win1 = self.add_window("plot", ax1, self.canvas1)
        self.ax_atmos = ax1.twinx()
        self.win1.twins = [self.ax_atmos]
        lay.addWidget(self.canvas1, 1)

        row = QHBoxLayout()
        b = QPushButton("Construct Kernel")
        b.clicked.connect(self.construct_kernel)
        row.addWidget(b)
        b = QPushButton("Retry")
        b.clicked.connect(self.retry)
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        self.canvas2, (ax2,) = make_canvas(750, 260)
        self.ax_kernel = ax2
        lay.addWidget(self.canvas2, 1)

        acc = QPushButton("Accept")
        acc.clicked.connect(self.on_accept)
        lay.addWidget(acc)

    # ------------------------------------------------------------------ state changes
    def set_window(self, which: int) -> None:
        """``'Plot Window'``: 1 = Spectrum, 2 = Normalized Spectrum (swaps the window's ranges)."""
        if which == self.activewin:
            return
        w = self.win1
        saved = (w.xrange, w.yrange, w.absxrange, w.absyrange)
        if which == 2:
            self.win1_ranges = saved
            if self.win2_ranges is None:
                self.win2_ranges = (list(w.xrange), [-1.0, 0.2], list(w.xrange), [-1.0, 0.2])
            w.xrange, w.yrange, w.absxrange, w.absyrange = map(list, self.win2_ranges)
        else:
            self.win2_ranges = saved
            w.xrange, w.yrange, w.absxrange, w.absyrange = map(list, self.win1_ranges)
        self.activewin = which
        (self.rb_norm if which == 2 else self.rb_spec).setChecked(True)
        self.stack.setCurrentIndex(which - 1)
        self.redraw()

    def prefill(self, choice: KernelChoice) -> None:
        self.normreg = [[float(a), float(b)] for a, b in choice.normreg]
        self.degree = int(choice.degree)
        self.degree_dl.setCurrentIndex(self.degree - 1)
        self.linereg = sorted(float(v) for v in choice.linereg)
        if self.normreg:
            self.fit_continuum()
            if np.all(np.isfinite(self.linereg)):
                self.construct_kernel()

    def add_normreg(self, x0: float, x1: float) -> None:
        """``xconkern_definenormreg``."""
        self.normreg.append(sorted([float(x0), float(x1)]))

    def fit_continuum(self) -> None:
        """``'Fit Continuum'`` = ``xconkern_normspec``: robust polynomial through the regions."""
        regs = [r for r in self.normreg if np.all(np.isfinite(r))]
        if not regs:
            self.message.setText("Please select a region")
            return
        try:
            self.nflux, self.coeffs = normalize_spectrum(self.wave, self.flux, regs, self.degree)
        except ValueError as e:
            self.message.setText(str(e))
            return
        self.fit_normreg = [tuple(r) for r in regs]
        self.fit_degree = self.degree
        self.plotnormfit = True
        self.plotnormspec = True
        # IDL took the 2/98% points of nflux (but plots nflux-1); here of nflux-1 over the
        # continuum-fit span, so the line is in view.
        lo, hi = min(r[0] for r in regs), max(r[1] for r in regs)
        sel = (self.wave >= lo) & (self.wave <= hi) & np.isfinite(self.nflux)
        t = np.sort(self.nflux[sel] if sel.sum() > 10 else self.nflux[np.isfinite(self.nflux)]) - 1.0
        n = t.size
        pad = 0.2 * (t[int(0.98 * n)] - t[int(0.02 * n)]) + 0.02
        yr = [float(t[int(0.02 * n)] - pad), float(t[int(0.98 * n)] + pad)]
        xr = list(self.win1.xrange if self.activewin == 1 else self.win1_ranges[0])
        self.win2_ranges = (xr, yr, xr, list(yr))
        if self.activewin == 2:
            w = self.win1
            w.xrange, w.yrange, w.absxrange, w.absyrange = xr, list(yr), list(xr), list(yr)
        self.mode = "None"
        self.redraw()

    def clear_normalization(self) -> None:
        self.normreg = []
        self.modnormreg = False
        self.plotnormfit = self.plotnormspec = False
        self.coeffs = None
        self.mode = "None"
        self.kres = None
        self.redraw()

    def clear_line_region(self) -> None:
        self.linereg = [np.nan, np.nan]
        self.redraw()

    def construct_kernel(self) -> None:
        """``xconkern_conkernel``: ``vegacorr`` + ``vegaconv`` on the current normalised spectrum."""
        if not np.all(np.isfinite(self.linereg)):
            self.error("Please select a line region.")
            return
        if not self.plotnormspec:
            self.error("Please fit the continuum first.")
            return
        try:
            self.kres = xconkern(self.wave, self.flux, self.vega, self.fit_normreg, self.linereg,
                                   degree=self.fit_degree, nflux=self.nflux)
        except Exception as e:   # noqa: BLE001 - a bad region choice must not kill the panel
            self.error(f"Kernel construction failed: {e}")
            return
        self.message.setText(f"Vshift = {self.kres.vshift:.3f} km/s, scale = {self.kres.scale:.4f}, "
                             f"max dev = {100 * self.kres.maxdev:.2f}%, rms dev = {100 * self.kres.rmsdev:.2f}%")
        self.redraw_kernel()

    def retry(self) -> None:
        if self.activewin == 1:
            self.fit_continuum()
        self.construct_kernel()

    def choice(self) -> KernelChoice:
        return KernelChoice(linereg=tuple(float(v) for v in self.linereg), normreg=list(self.fit_normreg),
                            degree=int(self.fit_degree), order=self.order)

    def on_accept(self) -> None:
        if self.kres is None:
            self.error("xconkern: ERROR! Complete all steps before accepting kernel!")
            return
        self.accept()

    # ------------------------------------------------------------------ interaction
    def panel_key(self, ch: str) -> bool:
        if ch == "m":
            self.plotnormfit = False if self.activewin == 1 else self.plotnormfit
            self.mode, self.reg = "Modify", []
        elif ch == "n":
            self.mode, self.reg = "Norm", []
        elif ch == "s":
            self.mode, self.reg = "Select Line", []
            self.linereg = [np.nan, np.nan]
            self.redraw()
        else:
            return False
        return True

    def _edge_tol(self) -> float:
        return 0.005 * (self.win1.xrange[1] - self.win1.xrange[0])

    def panel_press(self, win: str, x: float, y: float) -> bool:
        if self.mode != "Modify":
            return False
        tol = self._edge_tol()
        if self.activewin == 1:
            for r in self.normreg:      # xconkern_whichline
                for k in (0, 1):
                    if abs(x - r[k]) < tol:
                        r[k] = np.nan
                        self.modnormreg = True
        else:
            if not np.all(np.isfinite(self.linereg)):
                self.mode = "None"
                return False
            for k in (0, 1):
                if abs(x - self.linereg[k]) < tol:
                    self.linereg[k] = np.nan
                    self.modlinereg = True
        self.redraw()
        return self.modnormreg or self.modlinereg

    def panel_release(self, win: str, x: float, y: float) -> bool:
        if self.mode != "Modify":
            return False
        if self.activewin == 1 and self.modnormreg:
            for r in self.normreg:
                for k in (0, 1):
                    if not np.isfinite(r[k]):
                        r[k] = float(x)
                r.sort()
            self.modnormreg = False
        elif self.activewin == 2 and self.modlinereg:
            self.linereg = sorted(float(x) if not np.isfinite(v) else v for v in self.linereg)
            self.modlinereg = False
            self.mode = "None"
        self.redraw()
        return True

    def panel_click(self, win: str, x: float, y: float) -> bool:
        if self.activewin == 1 and self.mode == "Norm":
            if not self.reg:
                self.reg = [(x, y)]
                self.redraw()
            else:
                self.add_normreg(self.reg[0][0], x)
                self.reg = []
                self.redraw()
            return True
        if self.activewin == 2 and self.mode == "Select Line":
            if not np.isfinite(self.linereg[0]):
                self.linereg[0] = float(x)
            else:
                self.linereg = sorted([self.linereg[0], float(x)])
                self.mode = "None"
            self.redraw()
            return True
        return False

    def cursor_text(self, win: str, x: float, y: float) -> str:
        i = int(np.clip(np.round(tabinv(self.wave, np.array([x]))[0]), 0, self.wave.size - 1))
        yy = self.flux[i] if self.activewin == 1 else self.nflux[i] - 1.0
        return f"Cursor X: {x:.6g}, Y: {y:.6g}   Spectrum X: {self.wave[i]:.6g}, Y: {yy:.6g}"

    # ------------------------------------------------------------------ drawing
    def redraw(self, which=None) -> None:
        """``xconkern_plotupdate`` for the active window."""
        ax, axa = self.win1.ax, self.ax_atmos
        ax.clear()
        axa.clear()
        w = self.win1
        if self.activewin == 1:
            if self.awave is not None:
                z = (self.awave > w.xrange[0]) & (self.awave < w.xrange[1])
                axa.plot(self.awave[z], self.atrans[z], color=COLORS["atmos"], drawstyle="steps-mid", lw=0.8)
                axa.set_ylim(0, 1)
                axa.yaxis.tick_right()
                axa.yaxis.set_label_position("right")
                axa.set_ylabel("Atmos", color="0.5")
            ax.set_zorder(axa.get_zorder() + 1)
            ax.patch.set_visible(False)
            ax.plot(self.wave, self.flux, color=COLORS["data"], drawstyle="steps-mid", lw=0.8)
            base = w.yrange[0] + 0.1 * (w.yrange[1] - w.yrange[0])
            for r in self.normreg:
                for v in r:
                    if np.isfinite(v):
                        i = int(np.clip(tabinv(self.wave, np.array([v]))[0], 0, self.wave.size - 1))
                        ax.plot([v, v], [base, self.flux[i]], color=COLORS["region"], ls="--", lw=1)
                if np.all(np.isfinite(r)):
                    ax.plot(r, [base, base], color=COLORS["region"], lw=2)
            if self.mode == "Norm" and self.reg:
                ax.axvline(self.reg[0][0], color=COLORS["mark"], ls="--", lw=1)
            if self.plotnormfit and self.coeffs is not None:
                from firehose_pyro.telluric._numerics import poly
                ax.plot(self.wave, poly(self.wave, self.coeffs), color=COLORS["green"], lw=1)
            ax.set_ylabel(self.ytitle)
            title = "Spectrum"
        else:
            axa.set_yticks([])
            ax.plot(self.wave, self.nflux - 1.0, color=COLORS["data"], drawstyle="steps-mid", lw=0.8)
            ax.axhline(0.0, color=COLORS["green"], ls=":", lw=2)
            for v in self.linereg:
                if np.isfinite(v):
                    ax.axvline(v, color=COLORS["region"], ls="--", lw=1.2)
            ax.set_ylabel("Normalized Flux")
            title = "Normalized Spectrum (flux - 1)"
        if self.mode in ("XZoom", "Zoom") and self.reg:
            ax.axvline(self.reg[0][0], color=COLORS["cursor"], ls="--", lw=0.8)
        if self.mode == "YZoom" and self.reg:
            ax.axhline(self.reg[0][1], color=COLORS["cursor"], ls="--", lw=0.8)
        ax.set_xlabel(self.xtitle)
        ax.set_title(f"{title}   [mode: {self.mode}]", fontsize=9, loc="left")
        w.apply()
        self.canvas1.draw_idle()

    def redraw_kernel(self) -> None:
        """``vegaconv``'s result plot (``WID=plotwin2``)."""
        ax = self.ax_kernel
        ax.clear()
        r = self.kres
        if r is None or r.plot is None:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "Construct Kernel to see the A0 V line, Vega and the convolved model",
                    transform=ax.transAxes, ha="center", va="center", color="0.5")
            self.canvas2.draw_idle()
            return
        p = r.plot
        ax.plot(p["wldata"], p["fldata"], color=COLORS["data"], drawstyle="steps-mid", lw=0.9, label="A0 V")
        ax.plot(p["wldata"], p["rvega"], color=COLORS["red"], drawstyle="steps-mid", lw=0.9, label="Vega")
        ax.plot(p["wldata"], p["rcvega"], color=COLORS["green"], drawstyle="steps-mid", lw=0.9, label="Convolved Vega")
        ax.plot(p["wldata"], p["ratio"] - 1.0, color=COLORS["blue"], drawstyle="steps-mid", lw=0.9, label="Residuals")
        ax.axhline(0.01, color=COLORS["mark"], ls=":")
        ax.axhline(-0.01, color=COLORS["mark"], ls=":")
        ax.set_xlim(p["wmin"], p["wmax"])
        ax.set_ylim(-0.4, 0.1)
        ax.set_xlabel("wavelength (um)")
        ax.set_ylabel("Residual Flux")
        ax.text(0.03, 0.30, f"Max Deviation: {100 * r.maxdev:4.2f}%", transform=ax.transAxes)
        ax.text(0.03, 0.20, f"RMS Deviation: {100 * r.rmsdev:4.2f}%", transform=ax.transAxes)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        self.canvas2.draw_idle()
