"""Qt port of ``Spextool/pro/fire_xfindshift.pro`` ("Get Shift" in xtellcor and xtellcor_finish).

Layout (IDL widget): Cancel, a row with ``Auto Find``, the ``Shift:`` field and the RMS label,
the message line, plot window 1 (object spectrum and the scaled ``1/telluric``) with its
``X Min / X Max / Y Min / Y Max`` fields, plot window 2 (object * telluric, i.e. the corrected
spectrum, updated live) with its ``Y Min / Y Max`` fields, and Accept.

Numerics: :func:`firehose_pyro.telluric.shift.shift_spec` (``fire_xfindshift_shiftspec``),
:func:`~firehose_pyro.telluric.shift.autofind` (``Auto Find``, over the ``s`` region) and
:func:`~firehose_pyro.telluric.shift.allshift` (``Auto-fit All Orders``).

Port additions (IDL edited one order per window and only through the text field):

* an ``Order:`` droplist to move between orders without closing the window; Accept returns
  the shifts of all orders;
* a slider and a spin box next to the ``Shift:`` field (live preview while dragging);
* ``Copy Shift to All Orders`` (the evident intent of a dead ``'Shift All'`` case in
  ``fire_xtellcor_event``) and ``Auto-fit All Orders`` (``fire_xtellcor_allshift``);
* ``i``/``o`` zoom keys (commented out in IDL).
The ``1/telluric`` overlay is scaled to the object with a sigma-clipped least-squares factor
(IDL ``robustsfactor``; display only).
"""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout

from firehose_pyro.telluric._numerics import interpspec, moments
from firehose_pyro.telluric.shift import allshift, autofind, shift_spec

from ._plotbase import COLORS, IdlPlotDialog, float_spin, labeled_field, make_canvas

HELP = """fire_xfindshift: find the pixel shift between the telluric correction and the object.

Upper window: object spectrum (black) and the scaled 1/telluric spectrum (green).
Lower window: object * telluric (the corrected spectrum) for the current shift.
Change the shift with the Shift field (Enter), the spin box or the slider; the lower
window updates live. "Auto Find" searches shift-1.5 .. shift+1.5 px for the minimum
RMS of the corrected spectrum over the selected region (default: whole order).
Order: move to another order (each order keeps its shift). "Copy Shift to All Orders"
sets every order to this shift; "Auto-fit All Orders" runs the FIRE auto-fit
(fire_xtellcor_allshift) on all orders. Accept returns all shifts.

Keys (pointer in a plot):
  s  select the Auto Find region (two clicks, upper window)
  x  x zoom    y  y zoom (lower window: its own y range)    z  box zoom (upper window)
  i / o  zoom in / out     w  reset the ranges     c  clear mode and region"""


def robust_scale(data, model, nsig: float = 5.0, niter: int = 5) -> float:
    """Sigma-clipped least-squares factor ``s`` with ``data ~ s * model`` (stand-in for ``robustsfactor``)."""
    d, m = np.asarray(data, dtype=np.float64), np.asarray(model, dtype=np.float64)
    good = np.isfinite(d) & np.isfinite(m)
    s = 1.0
    for _ in range(niter):
        if good.sum() < 3:
            break
        s = float(np.sum(d[good] * m[good]) / np.sum(m[good] ** 2))
        r = d - s * m
        mad = 1.4826 * np.median(np.abs(r[good] - np.median(r[good])))
        if mad == 0:
            break
        new = good & (np.abs(r) < nsig * mad)
        if new.sum() == good.sum():
            break
        good = new
    return s


class XfindshiftPanel(IdlPlotDialog):
    """``fire_xfindshift`` over all orders of ``obj``; ``shifts`` after ``exec() == Accepted``.

    ``tellspec``: ``(norders, 3, npix)`` correction; ``tel_index[i]``: its order for object order
    ``i`` (``None``: order not corrected, shown without correction).
    """

    HELP = HELP
    linked_x = True

    def __init__(self, obj, tellspec, shifts, order_index: int = 0, tel_index=None, parent=None,
                 title: str = "fire_xfindshift", allshift_windows: bool = True):
        super().__init__(title, parent)
        self.allshift_windows = allshift_windows     # False: IDL's whole-order auto-fit (PUNCHLIST 48)
        self.obj = obj
        self.tellspec = np.asarray(tellspec, dtype=np.float32)
        self.tel_index = list(range(obj.norders)) if tel_index is None else list(tel_index)
        self.shifts = np.array(shifts, dtype=np.float64)
        self.idx = int(order_index)
        self.srange = [np.nan, np.nan]
        self._build()
        self.set_order(self.idx)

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

        row = QHBoxLayout()
        row.addWidget(QLabel("Order:"))
        self.order_dl = QComboBox()
        self.order_dl.addItems([f"{int(o):02d}" for o in self.obj.orders])
        self.order_dl.currentIndexChanged.connect(self.set_order)
        row.addWidget(self.order_dl)
        b = QPushButton("Auto Find")
        b.clicked.connect(self.auto_find)
        row.addWidget(b)
        w, self.shift_fld = labeled_field("Shift:", "0.0", 90)
        self.shift_fld.returnPressed.connect(self.on_shift_field)
        row.addWidget(w)
        self.shift_spin = float_spin(-10.0, 10.0, 0.01, 3)
        self.shift_spin.valueChanged.connect(self.set_shift)
        row.addWidget(self.shift_spin)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(-300, 300)        # 0.01 px steps, +-3 px
        self.slider.setMinimumWidth(200)
        self.slider.valueChanged.connect(lambda v: self.set_shift(v / 100.0))
        row.addWidget(self.slider, 1)
        self.rms = QLabel("")
        self.rms.setMinimumWidth(170)
        row.addWidget(self.rms)
        lay.addLayout(row)
        lay.addWidget(self.message)

        self.canvas1, (ax1,) = make_canvas(750, 230)
        self.add_window("spec", ax1, self.canvas1)
        lay.addWidget(self.canvas1, 1)
        row = QHBoxLayout()
        self.fields = {}
        for key in ("X Min", "X Max", "Y1 Min", "Y1 Max"):
            w, f = labeled_field(key.replace("1", "") + ":", "", 100)
            f.returnPressed.connect(lambda k=key: self.on_minmax(k))
            self.fields[key] = f
            row.addWidget(w)
        lay.addLayout(row)
        self.canvas2, (ax2,) = make_canvas(750, 230)
        self.add_window("resid", ax2, self.canvas2)
        lay.addWidget(self.canvas2, 1)
        row = QHBoxLayout()
        for key in ("Y2 Min", "Y2 Max"):
            w, f = labeled_field(key.replace("2", "") + ":", "", 100)
            f.returnPressed.connect(lambda k=key: self.on_minmax(k))
            self.fields[key] = f
            row.addWidget(w)
        row.addStretch(1)
        b = QPushButton("Copy Shift to All Orders")
        b.clicked.connect(self.copy_to_all)
        row.addWidget(b)
        b = QPushButton("Auto-fit All Orders")
        b.clicked.connect(self.auto_fit_all)
        row.addWidget(b)
        lay.addLayout(row)
        acc = QPushButton("Accept")
        acc.clicked.connect(self.accept)
        lay.addWidget(acc)

    # ------------------------------------------------------------------ per-order setup
    def set_order(self, idx: int) -> None:
        """Load object order ``idx`` (``fire_xfindshift_setup``)."""
        self.idx = int(idx)
        if self.order_dl.currentIndex() != self.idx:
            self.order_dl.blockSignals(True)
            self.order_dl.setCurrentIndex(self.idx)
            self.order_dl.blockSignals(False)
        i = self.idx
        self.objwave = self.obj.spec[i, 0].astype(np.float64)
        self.objflux_raw = self.obj.spec[i, 1].astype(np.float64)
        mean, _, _ = moments(self.objflux_raw)
        self.objflux = self.objflux_raw / mean
        z = self.tel_index[i]
        if z is None:
            self.telflux = np.ones_like(self.objwave, dtype=np.float32)
        else:
            self.telflux, _ = interpspec(self.tellspec[z, 0], self.tellspec[z, 1], self.obj.spec[i, 0], float32=True)
        gd = np.isfinite(self.telflux) & (self.telflux > 0)
        self.dtelflux = np.full_like(self.objflux, np.nan)
        if gd.any():
            s = robust_scale(self.objflux[gd], 1.0 / self.telflux[gd])
            self.dtelflux[gd] = s / self.telflux[gd]
        t = np.sort(np.concatenate([self.objflux, self.dtelflux]))
        t = t[np.isfinite(t)]
        n = t.size
        ymin, ymax = t[max(int(0.01 * n), 0)], t[min(int(0.99 * n), n - 1)]
        buf = 0.15 * (ymax - ymin)
        xr = [float(np.nanmin(self.objwave)), float(np.nanmax(self.objwave))]
        self.srange = list(xr)
        self.windows["spec"].set_abs(xr, [ymin - buf, ymax + buf])
        self.windows["resid"].set_abs(xr)
        self.shift = float(self.shifts[i])
        self.shiftspec()
        zz = (self.objwave < xr[1]) & (self.objwave > xr[0]) & np.isfinite(self.divspec)
        med = float(np.median(self.divspec[zz]))
        mad = 1.482 * float(np.median(np.abs(self.divspec[zz] - med)))
        self.windows["resid"].set_abs(None, [med - 5 * mad, med + 5 * mad])
        self._sync_controls()
        self.update_rms()
        self.redraw()

    def shiftspec(self) -> None:
        """``fire_xfindshift_shiftspec``: shifted correction times the normalised object."""
        self.shtelflux = shift_spec(self.telflux, self.shift)
        self.divspec = self.objflux * self.shtelflux

    def update_rms(self) -> float:
        lo, hi = (self.srange if np.all(np.isfinite(self.srange))
                  else (np.nanmin(self.objwave), np.nanmax(self.objwave)))
        z = (self.objwave > lo) & (self.objwave < hi)
        _, _, sd = moments(self.divspec[z])
        self.rms.setText(f"RMS:  {sd:.6g}")
        return sd

    # ------------------------------------------------------------------ events
    def set_shift(self, value: float) -> None:
        """New shift for the current order (field, spin box, slider): live preview."""
        value = float(value)
        if value == self.shift and self.shifts[self.idx] == value:
            return
        self.shift = value
        self.shifts[self.idx] = value
        self.shiftspec()
        self._sync_controls()
        self.update_rms()
        self.redraw()

    def on_shift_field(self) -> None:
        try:
            self.set_shift(float(self.shift_fld.text()))
        except ValueError:
            self._sync_controls()

    def _sync_controls(self) -> None:
        for w in (self.shift_spin, self.slider):
            w.blockSignals(True)
        self.shift_spin.setValue(self.shift)
        self.slider.setValue(int(round(np.clip(self.shift, -3, 3) * 100)))
        self.shift_fld.setText(f"{self.shift:g}")
        for w in (self.shift_spin, self.slider):
            w.blockSignals(False)

    def auto_find(self) -> float:
        """``Auto Find`` (``fire_xfindshift_autofind``) over the selected region."""
        srange = tuple(self.srange) if np.all(np.isfinite(self.srange)) else None
        best = autofind(self.objwave, self.objflux_raw, self.telflux, initshift=self.shift, srange=srange)
        self.set_shift(best)
        return best

    def copy_to_all(self) -> None:
        self.shifts[:] = self.shift
        self.message.setText(f"Shift {self.shift:g} copied to all orders")

    def auto_fit_all(self) -> None:
        """``fire_xtellcor_allshift`` (FIRE windows applied unless ``allshift_windows=False``, the IDL bug)."""
        tel = np.zeros((self.obj.norders,) + self.tellspec.shape[1:], dtype=np.float32)
        for i, z in enumerate(self.tel_index):
            if z is not None:
                tel[i] = self.tellspec[z]
        self.shifts = allshift(self.obj.spec, self.obj.orders, tel, self.shifts, use_wave_window=self.allshift_windows)
        self.shift = np.nan                         # force the refresh
        self.set_shift(self.shifts[self.idx])
        self.message.setText("Auto-fit all orders: " + " ".join(f"{s:.2f}" for s in self.shifts))

    def on_minmax(self, key: str) -> None:
        try:
            v = float(self.fields[key].text())
        except ValueError:
            self.redraw()
            return
        s, r = self.windows["spec"], self.windows["resid"]
        if key == "X Min" and v < s.xrange[1]:
            s.xrange[0] = r.xrange[0] = v
        elif key == "X Max" and v > s.xrange[0]:
            s.xrange[1] = r.xrange[1] = v
        elif key == "Y1 Min" and v < s.yrange[1]:
            s.yrange[0] = v
        elif key == "Y1 Max" and v > s.yrange[0]:
            s.yrange[1] = v
        elif key == "Y2 Min" and v < r.yrange[1]:
            r.yrange[0] = v
        elif key == "Y2 Max" and v > r.yrange[0]:
            r.yrange[1] = v
        self.redraw()

    def panel_key(self, ch: str) -> bool:
        if ch == "c":
            self.mode, self.reg = "None", []
            self.srange = [np.nan, np.nan]
            self.redraw()
        elif ch == "s":
            self.mode, self.reg = "Select", []
            self.srange = [np.nan, np.nan]
            self.redraw()
        else:
            return False
        return True

    def zoomable(self, win: str) -> bool:
        return win == "spec" or self.mode == "YZoom"

    def panel_click(self, win: str, x: float, y: float) -> bool:
        if win == "spec" and self.mode == "Select":
            if not np.isfinite(self.srange[0]):
                self.srange[0] = float(x)
            else:
                self.srange = sorted([self.srange[0], float(x)])
                self.mode = "None"
                self.update_rms()
            self.redraw()
            return True
        return False

    def cursor_text(self, win: str, x: float, y: float) -> str:
        return f"Cursor X: {x:.6g}"

    # ------------------------------------------------------------------ drawing
    def redraw(self, which=None) -> None:
        s, r = self.windows["spec"], self.windows["resid"]
        ax = s.ax
        ax.clear()
        ax.plot(self.objwave, self.objflux, color=COLORS["data"], drawstyle="steps-mid", lw=0.8,
                label="Object Spectrum")
        ax.plot(self.objwave, self.dtelflux, color=COLORS["green"], drawstyle="steps-mid", lw=0.8,
                label="1/Telluric Spectrum")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.set_ylabel("Arbitrary Flux")
        ax.set_title(f"Order {int(self.obj.orders[self.idx]):02d}   shift {self.shift:.3f} px   [mode: {self.mode}]",
                     fontsize=9, loc="left")
        ax2 = r.ax
        ax2.clear()
        ax2.plot(self.objwave, self.divspec, color=COLORS["data"], drawstyle="steps-mid", lw=0.8)
        ax2.set_title("Object * Telluric", fontsize=9)
        ax2.set_xlabel("microns")
        ax2.set_ylabel("Arbitrary Flux")
        for v in self.srange:
            if np.isfinite(v):
                ax.axvline(v, color=COLORS["region"], ls="--", lw=1)
                ax2.axvline(v, color=COLORS["region"], ls="--", lw=1)
        for m in self.reg:
            ax.axvline(m[0], color=COLORS["cursor"], ls="--", lw=0.8)
        s.apply()
        r.apply()
        self.canvas1.draw_idle()
        self.canvas2.draw_idle()
        for key, v in zip(("X Min", "X Max", "Y1 Min", "Y1 Max", "Y2 Min", "Y2 Max"),
                          (*s.xrange, *s.yrange, *r.yrange), strict=True):
            self.fields[key].setText(f"{v:.6g}")
