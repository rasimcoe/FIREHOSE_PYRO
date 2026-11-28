"""Interactive arc-line identification: port of xidl ``x_identify`` (as ``fire_reidentify`` calls it) for the
low-dispersion (prism) mode.

IDL (``LowDispersion/x_identify.pro``, called with ``INLIN`` = the reidentified lines, ``INCALIB`` = the
archived fit): the arc spectrum is plotted against pixel (or wavelength once fitted) with the marked lines
labelled. Keys (case sensitive, as in IDL), in the plot window:

====  =======================================================
m     mark the line under the cursor (also: left click); choose its wavelength from the list
M     mark the line under the cursor, typing an approximate wavelength
d     delete the marked line nearest the cursor (5 px; 3 A in wavelength mode)
D     delete all marked lines
F     fit the marked lines (function/order/rejection from the fields), switch to wavelength
L     auto-identify more lines from the current fit (simplified ``x_templarc``)
f     flip the x axis
l/r   set the left/right plot limit at the cursor;  b/t  bottom/top
s     zoom region: two ``s`` presses at opposite corners
z     zoom about the cursor (+-25 px)
[ ]   pan left/right;  W  reset the plot
q     done (same as the Done button)
====  =======================================================

Port choices: IDL's ``x1dfit`` (a second interactive window opened by ``F``) is a residual panel under the
spectrum here; clicking a point in it rejects/restores that line. IDL's ``A`` key (template auto-ID with a
known dispersion) and the template-match "shift/stretch" controls are not ported (FIRE's call seeds the
lines from the archive, which makes them unnecessary). The science side is
:mod:`firehose_pyro.longslit.wavecal` (``LineState``, ``fit_lines``, ``auto_id_more``); the dialog is
passed to ``fire_wavesolve_ld(identify=...)`` through :func:`identify_callback`.
"""
from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from firehose_pyro.echelle import _idl_numerics as idl
from firehose_pyro.echelle.arcfit import FitStr, x_calcfit
from firehose_pyro.gui.telluric_panels._plotbase import IdlPlotDialog, float_spin, make_canvas
from firehose_pyro.longslit.wavecal import LineState, auto_id_more, fit_lines

FUNCS = ["POLY", "CHEBY", "LEGEND"]


class ArcIdentifyDialog(IdlPlotDialog):
    HELP = __doc__.split("Port choices")[0]

    def __init__(self, arc1d, lines: LineState, fitstr: FitStr, fit=None, parent=None, linpix: int = 5):
        super().__init__("x_identify: arc line identification", parent)
        self.quiet_errors = True
        self.fx = np.asarray(arc1d, dtype=np.float64)
        self.xdat = np.arange(self.fx.size, dtype=np.float64)
        self.lines = lines.copy()
        self.fitstr = fitstr.copy()
        self.fit = fit
        self.linpix = linpix
        self.calibrated = fit is not None
        self.wave = x_calcfit(self.xdat, fit.fitstr) if fit is not None else None
        self.waveplot = False                  # IDL flg_plot: start in pixels (flg_calib = 0 on entry)
        self.flip = False
        self.rejected: set[int] = set()        # list indices rejected by the user in the residual panel
        self.sreg: tuple[float, float] | None = None
        self.cursor = (0.0, 0.0)
        self._build()
        self.reset_screen()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Function"))
        self.func = QComboBox()
        self.func.addItems(FUNCS)
        self.func.setCurrentText(self.fitstr.func.strip().upper() if self.fitstr.func.strip().upper() in FUNCS
                                 else "POLY")
        row.addWidget(self.func)
        row.addWidget(QLabel("Order"))
        self.nord = QSpinBox()
        self.nord.setRange(1, 15)
        self.nord.setValue(int(self.fitstr.nord))
        row.addWidget(self.nord)
        row.addWidget(QLabel("Reject (sigma)"))
        self.sig = float_spin(1.0, 10.0, 0.5, 1, float(self.fitstr.hsig or 3.0))
        row.addWidget(self.sig)
        row.addStretch(1)
        self.fitbtn = QPushButton("Fit (F)")
        self.fitbtn.clicked.connect(lambda: self.key("F"))
        self.autobtn = QPushButton("Auto ID more (L)")
        self.autobtn.clicked.connect(lambda: self.key("L"))
        self.pixwav = QPushButton("Pixel/Wavelength")
        self.pixwav.clicked.connect(self.toggle_axis)
        self.flipbtn = QPushButton("FLIP")
        self.flipbtn.clicked.connect(lambda: self.key("f"))
        for b in (self.fitbtn, self.autobtn, self.pixwav, self.flipbtn, self.help_button()):
            b.setAutoDefault(False)
            row.addWidget(b)
        lay.addLayout(row)
        self.canvas, (ax1, ax2) = make_canvas(1000, 650, nrows=2, height_ratios=[3, 1])
        self.add_window("spec", ax1, self.canvas)
        self.add_window("resid", ax2, self.canvas)
        lay.addWidget(self.canvas, 1)
        bottom = QHBoxLayout()
        self.status = QLabel("")
        bottom.addWidget(self.message, 1)
        bottom.addWidget(self.status)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setAutoDefault(False)
        self.cancel_btn.clicked.connect(self.reject)
        self.done_btn = QPushButton("Done")
        self.done_btn.setAutoDefault(False)
        self.done_btn.clicked.connect(self.finish)
        bottom.addWidget(self.cancel_btn)
        bottom.addWidget(self.done_btn)
        lay.addLayout(bottom)

    # ------------------------------------------------------------------ helpers
    def current_fitstr(self) -> FitStr:
        fs = self.fitstr.copy()
        fs.func = self.func.currentText()
        fs.nord = int(self.nord.value())
        fs.hsig = fs.lsig = float(self.sig.value())
        fs.niter = fs.niter or 3
        fs.maxrej = fs.maxrej or 10
        fs.flg_rej = 1
        return fs

    def xaxis(self) -> np.ndarray:
        return self.wave if (self.waveplot and self.wave is not None) else self.xdat

    def x_to_pix(self, x: float) -> float:
        if not (self.waveplot and self.wave is not None):
            return x
        o = np.argsort(self.wave)
        return float(np.interp(x, self.wave[o], self.xdat[o]))

    def reset_screen(self) -> None:
        """``W`` / ``x_identify_Scr``: full x range, y from 0 to 1.1x the spectrum's robust maximum."""
        xa = self.xaxis()
        top = float(np.percentile(self.fx, 99.9)) * 1.1 or 1.0
        lo, hi = float(np.min(xa)), float(np.max(xa))
        self.windows["spec"].set_abs([hi, lo] if self.flip else [lo, hi], [min(-0.05 * top, self.fx.min()), top])
        self.redraw()

    def toggle_axis(self) -> None:
        if not self.waveplot and self.wave is None:
            self.message.setText("Fit the lines first (F)")
            return
        self.waveplot = not self.waveplot
        self.reset_screen()

    def marked_indices(self) -> np.ndarray:
        return np.flatnonzero(self.lines.marked)

    # ------------------------------------------------------------------ actions
    def mark_line(self, xcur: float, text: bool = False, wave: float | None = None) -> bool:
        """``x_identify_SetLine``: centroid within +-linpix of the cursor, then pick the wavelength."""
        pix = self.x_to_pix(xcur)
        c = int(round(pix))
        lo, hi = c - self.linpix, c + self.linpix
        if lo < 0 or hi > self.fx.size - 1:
            self.message.setText("SetLine: too close to the edge")
            return False
        center = idl.x_centspln(self.xdat[lo:hi + 1], self.fx[lo:hi + 1])
        if center == -1:
            center = float(c)
        if wave is None:
            wave = self._choose_wave(center, text)
            if wave is None:
                return False
        i = int(np.argmin(np.abs(self.lines.wave - wave)))
        self.lines.marked[i] = True
        self.lines.pix[i] = center
        self.rejected.discard(i)
        if self.wave is not None:
            self.lines.wave_fit[i] = float(x_calcfit(np.array([center]), self.fit.fitstr)[0])
        self.message.setText(f"Marked {self.lines.name[i]} {self.lines.wave[i]:.2f} at pixel {center:.2f}")
        self.redraw()
        return True

    def _choose_wave(self, center: float, text: bool) -> float | None:
        if text:                                 # 'M': type an approximate wavelength
            val, ok = QInputDialog.getDouble(self, "Mark line", "Approx wave:", 10000.0, 0.0, 1e6, 3)
            return float(val) if ok else None
        # x_slctline: the list, nearest to the predicted wavelength first once a fit exists
        order = np.arange(self.lines.wave.size)
        if self.wave is not None:
            pred = float(x_calcfit(np.array([center]), self.fit.fitstr)[0])
            order = np.argsort(np.abs(self.lines.wave - pred))
        items = [f"{self.lines.name[i]} {self.lines.wave[i]:.3f}" for i in order]
        item, ok = QInputDialog.getItem(self, "Choose arc line", "Line:", items, 0, False)
        if not ok:
            return None
        return float(self.lines.wave[order[items.index(item)]])

    def delete_line(self, xcur: float, all_lines: bool = False) -> None:
        """``x_identify_DelLine``."""
        if all_lines:
            self.lines.marked[:] = False
            self.rejected.clear()
            self.redraw()
            return
        gd = self.marked_indices()
        if gd.size == 0:
            return
        if self.waveplot and self.wave is not None:
            sep, tol = np.abs(self.lines.wave[gd] - xcur), 3.0
        else:
            sep, tol = np.abs(self.lines.pix[gd] - xcur), 5.0
        k = int(np.argmin(sep))
        if sep[k] < tol:
            self.lines.marked[gd[k]] = False
            self.rejected.discard(int(gd[k]))
            self.redraw()
        else:
            self.message.setText("DelLine: No nearby line")

    def fit_now(self) -> bool:
        """``x_identify_FitLines``: needs 3 lines; fit, set wavelengths, switch to wavelength."""
        use = np.array([i for i in self.marked_indices() if i not in self.rejected], dtype=int)
        if use.size < 3:
            self.message.setText("Need to ID at least 3 lines!")
            return False
        res = fit_lines(self.lines.pix[use], self.lines.wave[use], self.current_fitstr())
        if res is None:
            self.message.setText("Fit failed (too few lines for this order?)")
            return False
        self.fit, self.fit_idx = res, use
        self.fitstr = res.fitstr.copy()
        self.wave = x_calcfit(self.xdat, res.fitstr)
        self.lines.wave_fit[use] = x_calcfit(self.lines.pix[use], res.fitstr)
        self.calibrated = True
        self.status.setText(f"{res.gdpt.size}/{use.size} lines, rms {res.fitstr.rms:.2f} A")
        if not self.waveplot:
            self.waveplot = True
            self.flip = False
            self.reset_screen()
        else:
            self.redraw()
        return True

    def auto_more(self) -> None:
        if self.fit is None:
            self.message.setText("Fit first (F)")
            return
        n0 = int(self.lines.marked.sum())
        self.lines = auto_id_more(self.fx, self.lines, self.fit.fitstr, pksig=5.0, mxoff=3.0, linpix=self.linpix)
        self.message.setText(f"Auto ID: {int(self.lines.marked.sum()) - n0} more lines")
        self.redraw()

    def finish(self) -> None:
        """Done / ``q``: refit with the current lines if they changed since the last fit, then accept."""
        if not self.fit_now():
            if self.fit is None:
                self.message.setText("Need a fit with at least 3 lines before Done")
                return
        self.accept()

    def result(self):
        """``(LineState, FitRejResult)`` with the lines actually used in the fit marked."""
        st = self.lines.copy()
        use = getattr(self, "fit_idx", self.marked_indices())
        st.marked[:] = False
        st.marked[use] = True
        return st, self.fit

    # ------------------------------------------------------------------ IdlPlotDialog hooks
    def key(self, ch: str) -> None:                       # case-sensitive (IDL x_identify), no base lowercasing
        if not ch:
            return
        x, y = self.cursor
        w = self.windows["spec"]
        if self.sreg is not None and ch != "s":
            self.message.setText("Expecting another s !!")
            return
        if ch == "m":
            self.mark_line(x)
        elif ch == "M":
            self.mark_line(x, text=True)
        elif ch == "d":
            self.delete_line(x)
        elif ch == "D":
            self.delete_line(x, all_lines=True)
        elif ch == "F":
            self.fit_now()
        elif ch == "L":
            self.auto_more()
        elif ch == "f":
            self.flip = not self.flip
            w.xrange = w.xrange[::-1]
            self.redraw()
        elif ch in ("l", "r"):
            w.xrange[0 if (ch == "l") != self.flip else 1] = x
            self.redraw()
        elif ch in ("b", "t"):
            w.yrange[0 if ch == "b" else 1] = y
            self.redraw()
        elif ch == "s":
            if self.sreg is None:
                self.sreg = (x, y)
                self.message.setText("Region: press s at the opposite corner")
            else:
                (x0, y0), self.sreg = self.sreg, None
                if x0 != x:
                    w.xrange = sorted([x0, x], reverse=self.flip)
                if y0 != y:
                    w.yrange = sorted([y0, y])
                self.redraw()
        elif ch == "z":
            half = 25.0 * (float(np.median(np.abs(np.diff(self.wave)))) if self.waveplot and self.wave is not None
                           else 1.0)
            w.xrange = sorted([x - half, x + half], reverse=self.flip)
            self.redraw()
        elif ch in ("[", "]", "{", "}"):
            d = (w.xrange[1] - w.xrange[0]) * (-1 if ch in ("[", "{") else 1)
            w.xrange = [w.xrange[0] + d, w.xrange[1] + d]
            self.redraw()
        elif ch == "W":
            self.reset_screen()
        elif ch == "q":
            self.finish()
        else:
            self.message.setText(f"Keystroke not defined: {ch}")

    def _mpl_key(self, event) -> None:
        if event.inaxes is self.windows["spec"].ax and event.xdata is not None:
            self.cursor = (float(event.xdata), float(event.ydata))
        self.key(event.key or "")

    def panel_click(self, win: str, x: float, y: float) -> bool:
        if win == "spec":
            self.mark_line(x)
            return True
        if win == "resid" and self.fit is not None:       # x1dfit: toggle the nearest point
            use = getattr(self, "fit_idx", np.array([], int))
            if use.size == 0:
                return True
            xs = self.lines.pix[use] if not self.waveplot else self.lines.wave[use]
            k = int(np.argmin(np.abs(xs - x)))
            i = int(use[k])
            if i in self.rejected:
                self.rejected.discard(i)
            else:
                self.rejected.add(i)
            self.fit_now()
            return True
        return False

    def cursor_text(self, win: str, x: float, y: float) -> str:
        self.cursor = (x, y)
        if win == "spec" and self.wave is not None and not self.waveplot:
            return f"pixel {x:.2f}  wave {float(np.interp(x, self.xdat, self.wave)):.2f}  y {y:.4g}"
        return f"{'wave' if self.waveplot else 'pixel'} {x:.2f}  y {y:.4g}"

    def redraw(self, which=None) -> None:
        ws, wr = self.windows["spec"], self.windows["resid"]
        ax = ws.ax
        ax.clear()
        xa = self.xaxis()
        ax.step(xa, self.fx, where="mid", color="black", lw=0.8)
        ws.apply()
        ylo, yhi = ws.yrange
        span = yhi - ylo
        for i in self.marked_indices():
            p = self.lines.pix[i]
            xp = self.lines.wave[i] if (self.waveplot and self.wave is not None) else p
            pk = self.fx[int(np.clip(round(p), 0, self.fx.size - 1))]
            col = "0.6" if i in self.rejected else "tab:red"
            yy = min(pk + 0.1 * span, ylo + 0.85 * span)
            ax.plot([xp], [yy], marker="x", color=col, ms=6, ls="none")
            ax.text(xp, yy + 0.03 * span, f"{self.lines.name[i]} {self.lines.wave[i]:.1f}", rotation=90,
                    color=col, fontsize=7, ha="center", va="bottom", clip_on=True)
        ax.set_xlabel("wavelength (A)" if self.waveplot else "pixel")
        ax.set_ylabel("arc counts")
        ra = wr.ax
        ra.clear()
        use = getattr(self, "fit_idx", np.array([], int))
        if self.fit is not None and use.size:
            xs = self.lines.wave[use] if self.waveplot else self.lines.pix[use]
            res = self.lines.wave[use] - x_calcfit(self.lines.pix[use], self.fit.fitstr)
            rej_fit = np.zeros(use.size, bool)
            rej_fit[self.fit.rejpt] = True
            ra.axhline(0.0, color="0.5", lw=0.8)
            ra.plot(xs[~rej_fit], res[~rej_fit], "o", color="tab:blue", ms=4)
            if rej_fit.any():
                ra.plot(xs[rej_fit], res[rej_fit], "x", color="tab:orange", ms=6)
            ra.set_xlim(*ws.ax.get_xlim())
        ra.set_ylabel("resid (A)")
        self.canvas.draw_idle()


def identify_callback(parent=None):
    """``fire_wavesolve_ld(identify=...)``: open the dialog modally; None (keep automatic) on Cancel."""
    def _identify(arc1d, lines, fitstr, fit):
        dlg = ArcIdentifyDialog(arc1d, lines, fitstr, fit=fit, parent=parent)
        if dlg.exec():
            return dlg.result()
        return None
    return _identify
